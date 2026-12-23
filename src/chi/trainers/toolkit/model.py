# SPDX-License-Identifier: Apache-2.0
"""The training module of a Chi network.

:class:`ChiTrainModel` wraps the network a :class:`~nvalchemi_models.models.chi.ChiModel` trains (``model.potential``, a
:class:`~nvalchemi_models.models.chi.training.ChiForAtomisticsBase`) and adds what the trainers need and the model package does not
ship: the per-task losses of every stacked head group (:mod:`chi.trainers.toolkit.stacked_loss`), the metrics, the weight-decay exemptions, and
the ``forward(batch, mode=...)`` entry the toolkit training / validation functions call. The network is registered as ``potential``,
so a state dict of this module holds the network's tensors under ``potential.<name>``, the key layout of a native Chi checkpoint,
plus the loss coefficients under ``group_losses.<head>.*``.

Loss specs (per head of the run config's ``heads`` block): ``energy_loss_kind`` (default ``per_atom_mae``), ``forces_loss_kind`` /
``stress_loss_kind`` (default ``l2_norm``) and per slot ``energy_coef`` / ``forces_coef`` / ``stress_coef`` (default 1.0).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from nvalchemi.models.base import BaseModelMixin, ModelConfig
from nvalchemi_models.models.chi.training import ChiForAtomisticsBase, output_names
from torch import nn

from chi.trainers.toolkit.metrics_core import compute_loss as _compute_loss
from chi.trainers.toolkit.metrics_core import compute_metrics as _compute_metrics
from chi.trainers.toolkit.nonfinite import NONFINITE_KEY
from chi.trainers.toolkit.stacked_loss import BatchedLoss, GroupLoss


__all__ = ["LOSS_SPEC_KEYS", "LOSS_SLOT_KEYS", "ChiTrainModel", "split_loss_specs"]

LOSS_SPEC_KEYS = ("energy_loss_kind", "forces_loss_kind", "stress_loss_kind")
LOSS_SLOT_KEYS = ("energy_coef", "forces_coef", "stress_coef")


def split_loss_specs(heads: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """``heads`` of a run config -> (the heads block without loss keys, for the model construction; ``{head: loss spec}``)."""
    model_heads: dict[str, Any] = {}
    losses: dict[str, dict[str, Any]] = {}
    for name, spec in heads.items():
        spec = dict(spec)
        loss = {k: spec.pop(k) for k in LOSS_SPEC_KEYS if k in spec}
        slots = []
        coefs = []
        for slot in spec.get("slots", []) or []:
            slot = dict(slot)
            coefs.append({k: float(slot.pop(k)) for k in LOSS_SLOT_KEYS if k in slot})
            slots.append(slot)
        if "slots" in spec:
            spec["slots"] = slots
        loss["slots"] = coefs
        model_heads[name] = spec
        losses[name] = loss
    return model_heads, losses


def _group_loss(group: nn.Module, spec: Mapping[str, Any]) -> GroupLoss:
    k = int(group.head.num_slots)
    coefs = list(spec.get("slots", [])) or [{}] * k
    if len(coefs) != k:
        raise ValueError(f"loss spec has {len(coefs)} slots, the head group has {k}")

    def coef(name: str) -> torch.Tensor:
        return torch.tensor([float(c.get(name, 1.0)) for c in coefs])

    gradient = hasattr(group, "forces_loss_sigma") or type(group).__name__.startswith("Gradient")
    energy = (
        BatchedLoss(
            num_slots=k, loss_kind=spec.get("energy_loss_kind", "per_atom_mae"), coefficients=coef("energy_coef")
        )
        if group.has_energy
        else None
    )
    forces = (
        BatchedLoss(
            num_slots=k,
            loss_kind=spec.get("forces_loss_kind", "l2_norm"),
            coefficients=coef("forces_coef"),
            mean_over_positions=True,
        )
        if group.has_forces
        else None
    )
    stress = (
        BatchedLoss(num_slots=k, loss_kind=spec.get("stress_loss_kind", "l2_norm"), coefficients=coef("stress_coef"))
        if group.has_stress
        else None
    )
    return GroupLoss(group, energy_loss=energy, forces_loss=forces, stress_loss=stress, gradient=gradient)


class ChiTrainModel(nn.Module, BaseModelMixin):
    """A Chi network with its training losses (see the module docstring).

    Args:
        potential: The network (``ChiModel.potential``).
        loss_specs: ``{head name: loss spec}`` from :func:`split_loss_specs` (missing heads: the defaults).
    """

    def __init__(
        self,
        potential: ChiForAtomisticsBase,
        loss_specs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self.potential = potential
        specs = dict(loss_specs or {})
        self.group_losses = nn.ModuleDict(
            {name: _group_loss(group, specs.get(name, {})) for name, group in potential.heads.items()}
        )
        # the toolkit's TrainingStrategy accepts only BaseModelMixin models: the outputs are the heads' target fields; every
        # other input is optional (the batch adapter fills the defaults)
        outputs = frozenset(output_names(heads=potential.heads))
        self.model_config = ModelConfig(
            outputs=outputs,
            active_outputs=set(outputs),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            required_inputs=frozenset(),
            optional_inputs=frozenset({"cell", "pbc", "charge", "spin", "dataset_id", "energy", "forces", "stress"}),
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=None,
        )

    # ------------------------------------------------------------------ the network's surface the trainers read
    @property
    def config(self):
        return self.potential.config

    @property
    def heads(self) -> nn.ModuleDict:
        return self.potential.heads

    @property
    def _stacked_task_to_group(self) -> dict:
        return self.potential._stacked_task_to_group

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return self.potential.embedding_shapes

    def compute_embeddings(self, data, **kwargs: Any):
        return self.potential.compute_embeddings(data, **kwargs)

    @property
    def _has_gradient_head(self) -> bool:
        return bool(getattr(self.potential, "_has_gradient_head", False))

    def adapt_input(self, data, **kwargs: Any):
        return self.potential.adapt_input(data, **kwargs)

    def denormalize_predictions(self, predictions: dict, batch) -> dict:
        return self.potential.denormalize_predictions(predictions, batch)

    def _run_backbone(self, data) -> dict:
        return self.potential._run_backbone(data)

    # ------------------------------------------------------------------ forward
    def forward(self, data, mode: str = "inference", tasks: list | None = None) -> dict:
        """``"inference"``: the network's raw predictions; ``"train"``: predictions with the per-task losses under ``out["loss"]``;
        ``"eval"`` (``tasks`` required): as ``"train"`` plus per-(task, dataset) metrics under ``out["metrics"]``."""
        if mode == "train":
            return self._train_forward(data)
        if mode == "eval":
            return self._eval_forward(data, tasks)
        if mode != "inference":
            raise ValueError(f"forward(): unknown mode={mode!r}; expected 'inference', 'train', or 'eval'")
        return self.potential(self.adapt_input(data))

    def _train_forward(self, data) -> dict:
        batch = self.adapt_input(data)
        out = self.potential(batch)
        nonfinite: dict[str, torch.Tensor] = {}
        out["loss"] = self.compute_loss(out, batch, nonfinite=nonfinite)
        out[NONFINITE_KEY] = (
            nonfinite  # per task: non-finite predictions on supervised entries (the training loop's guard)
        )
        return out

    def _eval_forward(self, data, tasks) -> dict:
        if tasks is None:
            raise ValueError("forward(mode='eval', ...) requires tasks")
        batch = self.adapt_input(data)
        out = self.potential(batch)
        out["loss"] = self.compute_loss(out, batch)
        per_task: dict[str, dict[str, dict]] = {}
        for task in tasks:
            for dataset in set(batch.dataset_name):
                if any(d in dataset for d in task.datasets):
                    per_task.setdefault(task.name, {})[dataset] = self.compute_metrics(task, out, batch, dataset)
        out["metrics"] = per_task
        return out

    def compute_loss(self, predictions, batch, nonfinite: dict | None = None) -> dict:
        return _compute_loss(self, predictions, self.adapt_input(batch), nonfinite)

    def compute_metrics(
        self, task, predictions, batch, dataset_name: str | None = None, eval_group: str | None = None
    ):
        return _compute_metrics(self, task, predictions, self.adapt_input(batch), dataset_name, eval_group)

    # ------------------------------------------------------------------ weight decay
    # SPDX-SnippetBegin
    # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
    # SPDX-License-Identifier: MIT
    # (derived from fairchem/core/models/escaip/utils/nn_utils.py, no_weight_decay; see NOTICE)
    @torch.jit.ignore(drop=False)
    def no_weight_decay(self):
        no_wd_list = []
        named_parameters_list = [name for name, _ in self.named_parameters()]
        for module_name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm, nn.RMSNorm)):
                for parameter_name, _ in module.named_parameters():
                    if isinstance(module, nn.Linear) and "weight" in parameter_name:
                        continue
                    global_parameter_name = module_name + "." + parameter_name
                    if global_parameter_name not in named_parameters_list:
                        raise RuntimeError(
                            f"no_weight_decay: {global_parameter_name!r} is not a parameter name of the model"
                        )
                    no_wd_list.append(global_parameter_name)
        no_wd_suffixes = (
            ".cutoff",
            ".raw_alpha_cutoff",
            ".raw_beta_cutoff",
        )
        no_wd_list.extend(name for name in named_parameters_list if name.endswith(no_wd_suffixes))
        # SPDX-SnippetEnd
        for head_name, head in self.potential.heads.items():  # the heads are never weight-decayed here
            for param_name, _ in head.named_parameters():
                no_wd_list.append(f"potential.heads.{head_name}.{param_name}")
        return set(no_wd_list)
