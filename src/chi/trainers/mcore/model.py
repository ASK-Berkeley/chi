# SPDX-License-Identifier: Apache-2.0
"""The Megatron-Core module of a Chi network.

:class:`McoreChiModel` puts a :class:`~chi.trainers.toolkit.model.ChiTrainModel` (the training network of the model package plus the
trainer's losses) inside a :class:`~megatron.core.transformer.module.MegatronModule`, so that Megatron's data-parallel wrapper,
distributed optimizer, distributed checkpointing and pretrain loop drive the same forward and loss as the toolkit trainer. There
is no second implementation of the network here: the decoder, the list attention, the heads and their losses are the model
package's and :mod:`chi.trainers.toolkit`'s.

What Megatron sees:

* parameters: the network's, in the dtypes the model package keeps them (fp32 masters; the ``Bf16Backbone`` route rounds the GEMM
  operands at use). Megatron is therefore run without ``--bf16`` / ``--fp16``; :meth:`bfloat16` and :meth:`half` refuse, so a
  ``Float16Module`` cast cannot silently downcast the fp64 normaliser and element-reference tables.
* parallelism: data parallel only. Tensor, pipeline and context parallel sizes other than 1 are refused at build.
* parameter and checkpoint names: those of the toolkit trainer's :class:`ChiTrainModel`, ``potential.<name>`` (the native Chi
  checkpoint names behind a fixed prefix; see :func:`native_state_dict`) and the loss coefficients under ``group_losses.*``: the
  module registers the train model's two children itself, so the optimizer groups, the weight-decay policy and the checkpoint
  interchange match names the same way in both trainers. Every tensor is replicated.
"""

from __future__ import annotations

from typing import Any

import torch
from megatron.core import parallel_state
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
from nvalchemi_models.models.chi import ChiConfig
from nvalchemi_models.models.chi.training import (
    ChiRuntimeOptions,
    DirectStepCudaGraph,
    ForceVjpCudaGraph,
    build_training_potential,
    prepare_for_training,
    round_weights_to_bf16_,
)

from chi.config.precision import BF16_BACKBONE_POLICIES, FP32
from chi.config.runconfig import make_model_config
from chi.finetune.init import init_from_checkpoint
from chi.trainers.toolkit.main import effective_init_from_checkpoint
from chi.trainers.toolkit.model import ChiTrainModel
from chi.trainers.toolkit.model_build import runtime_options, split_model_config
from chi.trainers.toolkit.routes import routes_line, training_routes


__all__ = [
    "NATIVE_PREFIX",
    "McoreChiModel",
    "build_mcore_model",
    "check_data_parallel_only",
    "load_native_state_dict",
    "native_state_dict",
]

# CUDA-graph routes left out under Megatron: both record param-gradient producing regions, which Megatron's data-parallel
# gradient hooks (bucketed all-reduce on param.main_grad) have not been validated against
_UNVALIDATED_ROUTES = (DirectStepCudaGraph, ForceVjpCudaGraph)

# the prefix of the network's tensors in this module's (and in ChiTrainModel's) state dict
NATIVE_PREFIX = "potential."


def check_data_parallel_only() -> None:
    """Refuse a Megatron parallel layout other than data parallel (the network has no tensor- or pipeline-parallel form)."""
    if not parallel_state.model_parallel_is_initialized():
        return
    sizes = {
        "tensor_model_parallel_size": parallel_state.get_tensor_model_parallel_world_size(),
        "pipeline_model_parallel_size": parallel_state.get_pipeline_model_parallel_world_size(),
        "context_parallel_size": parallel_state.get_context_parallel_world_size(),
    }
    bad = {k: v for k, v in sizes.items() if v != 1}
    if bad:
        raise ValueError(f"the Chi network trains data parallel only; got {bad}")


class McoreChiModel(MegatronModule):
    """A :class:`ChiTrainModel` as a Megatron module.

    Args:
        config: Megatron's transformer config (Megatron reads its distributed-training fields: the grad finalizer, timers,
            the no-sync function; the network's own shape comes from the Chi config inside ``train_model``).
        train_model: The network with its losses (:func:`chi.trainers.toolkit.model_build.build_train_model`).
        pg_collection: The process groups Megatron hands the model provider (kept for its train loop).
    """

    def __init__(
        self, config: TransformerConfig, train_model: ChiTrainModel, pg_collection: Any | None = None
    ) -> None:
        super().__init__(config=config)
        check_data_parallel_only()
        # Megatron's train loop reads the model chunk's process groups (``get_attr_wrapped_model(model, "pg_collection")``)
        self.pg_collection = pg_collection
        # the train model's children are registered here, under the names they have in ChiTrainModel; the train model itself is
        # held unregistered (its forward / loss code is what runs)
        self.potential = train_model.potential
        self.group_losses = train_model.group_losses
        object.__setattr__(self, "train_model", train_model)
        # Megatron's finalizer reads these on every model chunk: no tied input / output embedding, one stage
        self.share_embeddings_and_output_weights = False
        self.pre_process = True
        self.post_process = True

    # ------------------------------------------------------------------ forward / loss
    def forward(self, batch: Any) -> dict:
        """The training forward: predictions with the per-task losses under ``out["loss"]`` (also under ``torch.no_grad()`` for
        validation; the gradient heads re-enable autograd inside the network). With a distillation projection
        (``distill_proj``, hidden-matching distillation) the student's projected node representations are under
        ``out["distill_pred"]``."""
        out = self.train_model(batch, mode="train")
        proj = getattr(self, "distill_proj", None)
        if proj is not None:
            out["distill_pred"] = proj(out["node_reps"])
        return out

    def compute_loss(self, tasks: Any, predictions: dict, batch: Any) -> dict[str, torch.Tensor]:
        """The per-task losses of :meth:`forward` (``tasks`` is unused: the losses are routed by the stacked head groups)."""
        del tasks, batch
        return predictions["loss"]

    def compute_metrics(
        self, task: Any, predictions: dict, batch: Any, dataset_name: str | None = None, eval_group: str | None = None
    ) -> dict:
        return self.train_model.compute_metrics(task, predictions, batch, dataset_name, eval_group)

    def denormalize_predictions(self, predictions: dict, batch: Any) -> dict:
        return self.train_model.denormalize_predictions(predictions, batch)

    def adapt_input(self, batch: Any, **kwargs: Any) -> Any:
        return self.train_model.adapt_input(batch, **kwargs)

    def no_weight_decay(self) -> set[str]:
        return set(self.train_model.no_weight_decay())

    def set_input_tensor(self, input_tensor: Any) -> None:
        """Megatron's pipeline hook: a single stage never receives an input tensor."""
        tensors = input_tensor if isinstance(input_tensor, list) else [input_tensor]
        if any(t is not None for t in tensors):
            raise RuntimeError("McoreChiModel runs as one pipeline stage; it never takes an input tensor")

    # ------------------------------------------------------------------ dtypes
    def bfloat16(self) -> McoreChiModel:
        raise RuntimeError(
            "McoreChiModel keeps the network's own dtypes (fp32 masters, fp64 tables): run Megatron without --bf16 / --fp16 "
            "and take the bf16 backbone from the Bf16Backbone training route"
        )

    def half(self) -> McoreChiModel:
        raise RuntimeError("McoreChiModel does not train in fp16")

    # ------------------------------------------------------------------ distributed checkpointing
    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple[Any, ...] = (), metadata: dict | None = None
    ) -> dict[str, Any]:
        """Every tensor replicated across the data-parallel ranks (one logical copy in the checkpoint)."""
        tp_group = dp_cp_group = None
        if parallel_state.model_parallel_is_initialized():
            tp_group = parallel_state.get_tensor_model_parallel_group()
            dp_cp_group = (metadata or {}).get("dp_cp_group") or parallel_state.get_data_parallel_group(
                with_context_parallel=True
            )
        return make_sharded_tensors_for_checkpoint(
            self.state_dict(prefix="", keep_vars=True),
            prefix,
            {},
            sharded_offsets,
            tp_group=tp_group,
            dp_cp_group=dp_cp_group,
        )


def build_mcore_model(
    run_cfg: Any,
    config: TransformerConfig,
    *,
    device: torch.device,
    distill: dict | None = None,
    init_from: str | None = "run",
    rank: int = 0,
    pg_collection: Any | None = None,
) -> tuple[McoreChiModel, list[str]]:
    """A fresh :class:`McoreChiModel` from the run config, prepared like the toolkit trainer's; returns ``(model, route report)``.

    The same steps as :func:`chi.trainers.toolkit.main.main`, in its order: the network from the run config (construction fields ->
    ``ChiConfig``, run-time options bound at build); ``training.hooks.init_from_checkpoint`` on a fresh run (a native
    checkpoint's weights); the training routes of :func:`chi.trainers.toolkit.routes.training_routes`; under the bf16-backbone policy the
    masters of the bf16-stored weights rounded to bf16 (after the ``Bf16Backbone`` route; a resume then loads its exact
    masters over them).

    ``init_from``: ``"run"`` (default) takes ``training.hooks.init_from_checkpoint`` of ``run_cfg`` (ignored on a resume); a path
    takes that checkpoint (a student of a multi-student run); ``None`` none.
    """
    fields = make_model_config(run_cfg, trainer="mcore")
    # the derived policy: the bf16 backbone when model.routes.bf16_backbone is on, else training.precision.policy
    policy = str(fields.get("precision_policy") or FP32)
    if policy not in (FP32, *BF16_BACKBONE_POLICIES):
        raise ValueError(
            f"training.precision.policy={policy!r}: the Megatron trainer runs fp32, or the bf16 backbone "
            "(model.routes.bf16_backbone: true)"
        )
    construction, rest, loss_specs = split_model_config(fields)
    potential = build_training_potential(ChiConfig(**construction), runtime_options(rest), device=device)
    train_model = ChiTrainModel(potential, loss_specs).to(device)
    trainer_options = {k: v for k, v in rest.items() if k not in ChiRuntimeOptions.model_fields}

    if init_from == "run":
        t_cfg = run_cfg.training
        init_from = effective_init_from_checkpoint(
            t_cfg.hooks.get("init_from_checkpoint"), t_cfg.checkpoint.get("load"), rank
        )
    if init_from:
        init_from_checkpoint(
            train_model, str(init_from), extra_missing_ok=("distill_proj.",) if distill is not None else (), rank=rank
        )

    routes = training_routes(trainer_options, direct_forces=bool(potential.config.direct_forces), device=device)
    left_out = [type(r).__name__ for r in routes if isinstance(r, _UNVALIDATED_ROUTES)]
    routes = [r for r in routes if not isinstance(r, _UNVALIDATED_ROUTES)]
    report = [routes_line(trainer_options), *prepare_for_training(potential, routes)]
    if left_out:
        report.append(f"left out under Megatron (not validated with its gradient hooks): {', '.join(left_out)}")
    if policy in BF16_BACKBONE_POLICIES:
        n = int(round_weights_to_bf16_(potential))
        report.append(f"bf16 backbone: {n / 1e6:.1f}M master elements pre-rounded to bf16 at build")
    model = McoreChiModel(config, train_model, pg_collection=pg_collection)
    if distill is not None:
        from chi.distill.distill import DistillProjection

        model.distill_proj = DistillProjection(
            int(potential.config.hidden_size), int(distill["teacher_hidden"]), distill["form"], distill["init"]
        ).to(device)
        report.append(
            f"distillation projection: {distill['form']} ({distill['init']}) -> teacher hidden {distill['teacher_hidden']}"
        )
        if init_from:
            from chi.distill.distill import load_distill_proj

            if load_distill_proj(model, str(init_from)):
                report.append(f"distillation projection loaded from beside {init_from}")
    return model, report


def native_state_dict(model_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The network's tensors of a :class:`McoreChiModel` state dict, under their native Chi names (what
    ``ChiModel.potential.load_state_dict`` takes). The loss coefficients are dropped."""
    return {k[len(NATIVE_PREFIX) :]: v for k, v in model_state.items() if k.startswith(NATIVE_PREFIX)}


def load_native_state_dict(model: McoreChiModel, native: dict[str, torch.Tensor], *, strict: bool = True) -> None:
    """Load native Chi network tensors (``ChiModel.potential.state_dict()``) into ``model``'s network."""
    missing, unexpected = model.potential.load_state_dict(native, strict=strict)
    if strict and (missing or unexpected):  # load_state_dict raised already; kept for strict=False callers' symmetry
        raise RuntimeError(f"native state dict mismatch: missing={missing}, unexpected={unexpected}")
