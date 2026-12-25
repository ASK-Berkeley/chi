# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trainer-agnostic Hydra run-config surface, shared by both Chi entry points
(``chi.trainers.toolkit.main`` and ``chi.trainers.mcore.pretrain``).
torch-only by design.

Invariants are checked where each value is consumed, not in an upfront
``validate`` pass. The resolved config is shared with trainer callbacks via the
``set_active_run_config`` / ``get_active_run_config`` singleton.
"""

from __future__ import annotations

import datetime
import logging
import os
import uuid
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from chi.config.precision import (
    ALL_POLICIES,
    BF16_BACKBONE_FP32_RESIDUAL,
    FP32,
    FP32_WITH_BF16_ATTN_MLP,
)


# Active run config, mirroring the multi-process trainer's ``_GLOBAL_ARGS`` / ``get_args()``.
# Set once in the entrypoint; read by model_provider / forward_step / hooks.
logger = logging.getLogger(__name__)
_ACTIVE_RUN_CONFIG: DictConfig | None = None


# TODO: redesign alongside the rank-0 logger; this is enough to get going.
def _get_timestamp_uid() -> str:
    """Sortable, multi-rank-stable run id from SLURM / torchelastic env (fallback:
    local datetime+uuid), so every rank agrees without a broadcast."""
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")
    if job_id:
        start_ts = os.environ.get("SLURM_JOB_START_TIME")
        if start_ts and start_ts.isdigit():
            dt = datetime.datetime.fromtimestamp(int(start_ts))
            return f"{dt:%Y-%m-%d-%H%M%S}-{job_id}"
        return f"job-{job_id}"
    rdzv = os.environ.get("TORCHELASTIC_RUN_ID")
    if rdzv:
        return f"torchrun-{rdzv}"
    return f"{datetime.datetime.now():%Y-%m-%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def build_resolved_config(cfg: DictConfig | dict[str, Any], *, world_size: int = 1) -> DictConfig:
    """Resolve interpolations, derive packing/batch dims, and stamp
    ``job.timestamp_id``; returns the same (mutated) ``DictConfig``.

    ``world_size`` is only needed for ``global_batch_size``; defaults to 1 so
    config-composition tests resolve without a distributed launch.
    """
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"build_resolved_config expects DictConfig, got {type(cfg).__name__}")

    OmegaConf.resolve(cfg)
    from chi.config.finetune import extend_run_config_for_finetune

    extend_run_config_for_finetune(cfg)  # training.finetune.new_slot: the base groups + the new slot's group
    _derive_packing_and_batch_dims(cfg, world_size=world_size)

    # ``open_dict`` scope keeps struct mode on elsewhere (typos like
    # ``cfg.training.precison`` still raise).
    with open_dict(cfg):
        if "job" not in cfg:
            cfg.job = OmegaConf.create({})
    with open_dict(cfg.job):
        if not cfg.job.get("timestamp_id"):
            cfg.job.timestamp_id = _get_timestamp_uid()

    return cfg


def _data_parallel_size(cfg: DictConfig, world_size: int) -> int:
    """Pure data-parallel world size: ``world_size // (TP * PP * CP)``."""
    p = cfg.training.parallel
    model_parallel = (
        int(p.tensor_model_parallel_size) * int(p.pipeline_model_parallel_size) * int(p.context_parallel_size)
    )
    if model_parallel <= 0 or world_size % model_parallel != 0:
        raise ValueError(
            f"world_size={world_size} is not divisible by TP*PP*CP={model_parallel}; "
            "cannot derive the data-parallel size for global_batch_size."
        )
    return world_size // model_parallel


def _derive_packing_and_batch_dims(cfg: DictConfig, *, world_size: int) -> None:
    """Make ``data.packing.max_atoms_per_rank`` the single packing knob.

    Fills these only when left ``null`` (explicit YAML/CLI wins):

    - ``fixed_num_packs``       = ``max_atoms_per_rank // max_atoms_per_pack + 1``
    - ``max_samples_per_batch`` = ``max_atoms_per_rank // max(1, min_atoms)``
      (all-min-size worst case, so the sample cap never binds before the budget).
    - ``micro_batch_size``      = ``fixed_num_packs`` (one pack == one micro-batch sample).
    - ``global_batch_size``     = ``micro_batch_size * data_parallel_size * num_microbatches``.
    """
    packing = cfg.get("data", {}).get("packing") if "data" in cfg else None
    if packing is None:
        return
    per_rank = int(packing.max_atoms_per_rank)
    per_pack = int(packing.max_atoms_per_pack)
    if per_rank <= 0 or per_pack <= 0:
        raise ValueError(
            f"data.packing.max_atoms_per_rank ({per_rank}) and max_atoms_per_pack ({per_pack}) must be positive."
        )
    min_atoms = int(packing.get("min_atoms", 0) or 0)
    with open_dict(packing):
        if packing.get("fixed_num_packs") is None:
            packing.fixed_num_packs = per_rank // per_pack + 1
        if packing.get("max_samples_per_batch") is None:
            # Clamp to >=1 so a large min_atoms can't derive a 0 cap.
            packing.max_samples_per_batch = max(1, per_rank // max(1, min_atoms))

    batch = cfg.get("training", {}).get("batch") if "training" in cfg else None
    if batch is None:
        return
    with open_dict(batch):
        fixed_num_packs = int(packing.fixed_num_packs)
        if batch.get("micro_batch_size") is None:
            batch.micro_batch_size = fixed_num_packs
        elif int(batch.micro_batch_size) != fixed_num_packs:
            # One pack == one micro-batch sample; the packing layer owns P.
            raise ValueError(
                f"training.batch.micro_batch_size ({int(batch.micro_batch_size)}) must equal "
                f"data.packing.fixed_num_packs ({fixed_num_packs}); one pack is one micro-batch "
                "sample. Override data.packing.fixed_num_packs or max_atoms_per_rank instead."
            )
        if batch.get("global_batch_size") is None:
            num_microbatches = int(batch.get("num_microbatches", 1) or 1)
            if num_microbatches <= 0:
                raise ValueError(f"training.batch.num_microbatches must be positive; got {num_microbatches}.")
            dp = _data_parallel_size(cfg, world_size)
            batch.global_batch_size = int(batch.micro_batch_size) * dp * num_microbatches


def _normalizer_to_dict(norm: Any) -> dict[str, Any] | None:
    """Flatten a supervision ``normalizer`` block into the slot-dict shape."""
    if norm is None:
        return None
    stats = norm.get("stats", {}) or {}
    return {
        "transform": norm.get("transform", "linear"),
        # TODO: default_dataset is carried but not yet consumed.
        "default_dataset": norm.get("default_dataset"),
        "dataset_stats": {ds: {"mean": float(s.mean), "std": float(s.std)} for ds, s in stats.items()},
    }


def _element_refs_to_dict(refs: Any) -> dict[str, Any] | None:
    """Flatten a supervision ``element_refs`` block into the slot-dict shape."""
    if refs is None:
        return None
    items = refs.get("refs", {}) or {}
    return {
        # TODO: default_dataset is carried but not yet consumed.
        "default_dataset": refs.get("default_dataset"),
        "dataset_element_references": {ds: list(vec) for ds, vec in items.items()},
    }


def derive_heads_spec(
    supervision: DictConfig,
    *,
    regress_stress: bool,
    direct_forces: bool = True,
) -> dict[str, Any]:
    """Build the ``ChiConfig.heads`` dict from supervision groups.

    The stack kind comes from the model config: ``regress_stress`` picks EF vs
    EFS, ``direct_forces`` picks direct heads vs the gradient (autograd) head.
    Each group becomes one slot, fields keyed off ``out.property``.

    Gradient kinds (``direct_forces=False``) predict forces/stress as autograd
    derivatives of the denormalized energy, and those predictions STAY in
    physical units — a forces/stress normalizer is never applied to them. Such a
    normalizer is legal only as a mean-0 LINEAR σ table driving the loss-side
    magnitude-arcsinh transform ``T(v)=v̂·asinh(‖v‖/σ)`` (both sides of the
    residual, so the loss stays rotation-invariant and conservation is
    untouched); every other shape — arcsinh, non-zero mean, non-positive or
    non-finite σ — is rejected here, early, by
    ``head_kinds.validate_gradient_loss_weight_spec``.

    TODO: multiple stacks / multi-level-of-theory supervision.
    """
    groups = list(supervision.groups) if "groups" in supervision else []
    if not groups:
        raise ValueError("supervision.groups is empty; declare at least one group with energy/forces outputs.")

    if direct_forces:
        if regress_stress:
            stack_name, kind = "efs_stack", "stacked_direct_energy_force_stress"
        else:
            stack_name, kind = "ef_stack", "stacked_direct_energy_force"
    else:  # noqa: PLR5501 — parallel structure
        if regress_stress:
            stack_name, kind = "grad_efs_stack", "stacked_gradient_energy_force_stress"
        else:
            stack_name, kind = "grad_ef_stack", "stacked_gradient_energy_force"

    _ALLOWED_LOSS_KINDS = {"per_atom_mae", "l2_norm"}
    # The stack-wide loss knobs are constants (global mean denominator, heavy-atom energy normalisation, the
    # force loss and metrics skip fixed atoms). A supervision YAML may still spell their fixed value; anything else is a
    # recipe this model no longer implements.
    for key in _RETIRED_SUPERVISION_KNOBS:
        if key in supervision and supervision.get(key) is not True:
            raise ValueError(
                f"supervision.{key}={supervision.get(key)!r}: not supported, the loss is always {key}=true."
            )

    seen_task_names: set[str] = set()
    stack_loss_kind: dict[str, str] = {}  # per branch; TODO: today the last group wins
    slots: list[dict[str, Any]] = []
    for group in groups:
        group_datasets = list(group.datasets)
        # Carry the group's datasets onto the slot so target routing keys off
        # explicit membership, not normalizer coverage (an absent/partial
        # normalizer would otherwise silently drop a dataset's labels).
        slot: dict[str, Any] = {"datasets": group_datasets}
        if group.get("detach_backbone_datasets"):
            raise ValueError(
                f"supervision group '{group.name}' detach_backbone_datasets: not supported; every dataset trains "
                "the backbone."
            )
        seen_props: set[str] = set()
        for out in group.outputs.values():
            prop = out.property
            if prop in seen_props:
                raise ValueError(
                    f"supervision group '{group.name}' has two outputs with "
                    f"property='{prop}'; one property maps to one slot field."
                )
            seen_props.add(prop)

            # Task names key the prediction + per-task metric dicts, so must be unique.
            task_name = out.get("task")
            if not task_name:
                raise ValueError(f"supervision group '{group.name}' output property='{prop}' is missing 'task'.")
            if task_name in seen_task_names:
                raise ValueError(
                    f"task name {task_name!r} (supervision group '{group.name}', "
                    f"property='{prop}') is already used by another output; "
                    "task names must be globally unique."
                )
            seen_task_names.add(task_name)
            slot[f"{prop}_task"] = task_name

            loss = out.get("loss") or {}
            slot[f"{prop}_coef"] = float(loss.get("coefficient", 1.0))
            retired = sorted(set(loss) & _RETIRED_LOSS_KEYS)
            if retired:
                raise ValueError(
                    f"supervision group '{group.name}' output '{prop}' loss.{retired}: not supported (no per-dataset "
                    "coefficients, no low-force weighting)."
                )
            kind_val = loss.get("kind")  # required per output
            if kind_val not in _ALLOWED_LOSS_KINDS:
                raise ValueError(
                    f"supervision group '{group.name}' output '{prop}' "
                    f"requires loss.kind to be one of {sorted(_ALLOWED_LOSS_KINDS)}; "
                    f"got {kind_val!r}."
                )
            stack_loss_kind[prop] = kind_val

            # Reduction: the global mean (``per_structure`` is not supported). Atom-level losses divide by the batch's
            # supervised atom count, sample-level ones by its sample count (``BatchedLoss``).
            reduction_val = loss.get("reduction", "mean")
            if reduction_val != "mean":
                raise ValueError(
                    f"supervision group '{group.name}' output '{prop}' loss.reduction={reduction_val!r}: only 'mean' "
                    "is supported (per_structure is not supported)."
                )

            # Stats / element-refs are indexed per dataset — keys must be in the group.
            normalizer = out.get("normalizer")
            if normalizer is not None:
                for ds in (normalizer.get("stats", {}) or {}).keys():
                    if ds not in group_datasets:
                        raise ValueError(
                            f"supervision group '{group.name}' output '{prop}' "
                            f"normalizer references dataset '{ds}' outside "
                            f"group.datasets ({group_datasets})."
                        )
            norm_dict = _normalizer_to_dict(normalizer)
            if norm_dict is not None:
                if prop == "energy" and norm_dict["transform"] == "arcsinh":
                    raise ValueError(
                        f"supervision group '{group.name}' energy normalizer transform 'arcsinh' (the summed-energy "
                        "arcsinh, not additive over sub-systems) is not supported; use 'arcsinh_atom' or 'linear'."
                    )
                if not direct_forces and prop in ("forces", "stress"):
                    # Gradient heads predict forces/stress in physical units, so a
                    # normalizer is legal only as a mean-0 LINEAR σ table driving the
                    # magnitude-arcsinh loss. Same predicate the head builder applies —
                    # enforced here too so a bad YAML dies during Hydra composition.
                    pass  # the heads spec is validated by the model package when it builds the head groups
                slot[f"{prop}_normalizer"] = norm_dict

            element_refs = out.get("element_refs")
            if element_refs is not None:
                if prop != "energy":  # element refs are an energy-only per-element offset
                    raise ValueError(
                        f"supervision group '{group.name}' output '{prop}' has "
                        "element_refs but only 'energy' supports element references."
                    )
                for ds in (element_refs.get("refs", {}) or {}).keys():
                    if ds not in group_datasets:
                        raise ValueError(
                            f"supervision group '{group.name}' output '{prop}' "
                            f"element_refs references dataset '{ds}' outside "
                            f"group.datasets ({group_datasets})."
                        )
            refs_dict = _element_refs_to_dict(element_refs)
            if refs_dict is not None:
                slot[f"{prop}_element_references"] = refs_dict
        slots.append(slot)

    stack: dict[str, Any] = {"kind": kind, "slots": slots}
    for prop, loss_kind in stack_loss_kind.items():
        stack[f"{prop}_loss_kind"] = loss_kind
    return {stack_name: stack}


def resolve_entry_catalog_split(
    entry: Any,
    catalog_entry: Any,
    *,
    dataset: str,
    stream_key: str,
) -> tuple[str, Any]:
    """Resolve one mixture entry's catalog split — the entry's own ``split:`` wins
    over the stream key default, so one val stream can fan out across a dataset's
    distinct catalog splits.

    ``MicrobatchStream`` duplicates this inline and must stay consistent, as must
    ``derive_eval_group_map``'s label defaulting so labels and readers agree.

    Returns ``(entry_split, catalog_split)``; raises ``ValueError`` naming
    dataset + split when the catalog lacks the split (or it has no ``src``).
    """
    entry_split = str(entry.get("split", stream_key))
    catalog_split = catalog_entry.splits.get(entry_split)
    if catalog_split is None or not catalog_split.get("src"):
        raise ValueError(
            f"data.catalog.{dataset}.splits.{entry_split}.src is required "
            f"(split entry {entry_split!r} for stream split {stream_key})."
        )
    return entry_split, catalog_split


def derive_eval_group_map(run_cfg: DictConfig, *, split: str = "val") -> dict[str, list[str]]:
    """Base dataset -> sorted eval-group labels (``"{dataset}_{split}"``) for a mixture.

    Flat underscore join matching the multi-process trainer's per-split names (shared wandb key shape).
    Derived purely from static config so every rank builds identical key sets —
    required by the wandb hook's DP-symmetric all-reduce.
    """
    data = run_cfg.get("data") if run_cfg is not None else None
    mixture = data.get(split) if data is not None else None
    sampling = mixture.get("sampling") if mixture is not None else None
    entries = list(sampling.get("entries") or []) if sampling is not None else []
    by_base: dict[str, set[str]] = {}
    for e in entries:
        base = str(e["dataset"])
        by_base.setdefault(base, set()).add(f"{base}_{str(e.get('split', split))}")
    return {base: sorted(labels) for base, labels in by_base.items()}


def derive_eval_groups(run_cfg: DictConfig, *, split: str = "val") -> list[str]:
    """Sorted unique eval-group labels — flattened ``derive_eval_group_map``.

    Mirrors the per-reader label list ``chi.data.microbatch`` builds.
    """
    groups = derive_eval_group_map(run_cfg, split=split)
    return sorted({label for labels in groups.values() for label in labels})


def derive_task_metadata(supervision: DictConfig) -> list[dict[str, Any]]:
    """Per-output task records for the metrics path — one dict per supervised output,
    matching the task interface ``chi.trainers.toolkit.metrics_core`` consumes."""
    out: list[dict[str, Any]] = []
    for group in supervision.groups:
        out.extend(
            {
                "name": sout.task,
                "level": sout.level,
                "property": sout.property,
                "metrics": list(sout.get("metrics", []) or []),
                "datasets": list(group.datasets),
                "inference_only": bool(sout.get("inference_only", False)),
            }
            for sout in group.outputs.values()
        )
    return out


# Accepted ``training.precision.policy`` strings (the names and the per-policy rules live in
# ``chi.config.precision``). The model policies ("fp32-with-bf16-attn-mlp", "bf16-backbone-fp32-residual") are baked
# into the toolkit's model config as ``ChiConfig.precision_policy``. The toolkit-only legacy "bf16" autocast policy
# is rejected as unknown.
_PRECISION_POLICIES = ALL_POLICIES
# The policies the HF model runs itself (the rest map to "fp32" on the model).
_MODEL_POLICIES = (FP32_WITH_BF16_ATTN_MLP, BF16_BACKBONE_FP32_RESIDUAL)

# Supervision keys of the unsupported loss knobs (``derive_heads_spec`` refuses them).
_RETIRED_SUPERVISION_KNOBS = ("global_denominator", "norm_energy_by_heavy", "free_atoms_only")
_RETIRED_LOSS_KEYS = frozenset({"coefficient_by_dataset", "lowf_scale", "lowf_power"})


def _plain(value: Any) -> Any:
    """OmegaConf containers -> plain Python (lists stay lists, scalars pass through)."""
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


# ``model.routes``: which of the model package's training routes a run turns on. ``backend`` picks the line: ``cute`` (default) =
# every route at the value the shipped training roots use for the run's head kind and precision class (:func:`route_defaults`);
# ``torch`` = every kernel route off (the torch reference; the double backward on its reference). The other keys are expert
# overrides on top; null keeps the backend's default. A bare YAML ``off`` arrives as False; ``off`` (or false) means the route
# is not passed to ``prepare_for_training``.
ROUTE_BACKENDS = ("cute", "torch")
ROUTE_MODES: dict[str, tuple[str, ...]] = {
    "fused_list_attention": ("off", "auto", "kernel"),
    "fused_image_lists": ("off", "auto", "kernel"),
    "fused_head_gemm": ("off", "auto", "kernel"),
    "double_backward": ("off", "auto", "kernel", "reference"),  # gradient heads only
    "fused_norms": ("off", "auto", "kernel"),
    "fused_swiglu": ("off", "auto", "kernel"),
    "fast_weight_gradient": ("off", "auto", "kernel"),
}
KERNEL_ROUTES = tuple(ROUTE_MODES)  # all of them run CuTe kernels; backend: torch turns them off
ROUTE_FLAGS = ("bf16_backbone", "compiled_force_vjp", "force_vjp_cuda_graph", "direct_step_cuda_graph")


def route_defaults(
    *, direct_forces: bool = True, high_precision: bool = False, finetune: bool = False
) -> dict[str, Any]:
    """The routes of ``backend: cute`` for a head kind and precision class: what the shipped roots train with.

    Gradient heads add the fused norms (direct pre-training keeps them off) and, on the default class, the compiled force vjp.
    The high-precision class (``bf16w`` / ``six_term``) runs without the bf16 backbone and eager: Inductor does not reproduce
    the bf16w GEMMs' eager numerics, and compiling them is not faster. A fine-tune (``training.finetune.enabled``) keeps the
    compiled force vjp without its CUDA graph: with most parameters frozen, the graph's memory pool keeps a tensor it does not
    track."""
    compiled_vjp = not direct_forces and not high_precision
    return {
        "fused_list_attention": "auto",
        "fused_image_lists": "auto",
        "fused_head_gemm": "auto",
        "double_backward": "auto",
        "fused_norms": "off" if direct_forces and not high_precision else "auto",
        "fused_swiglu": "auto",
        "fast_weight_gradient": "off",
        "bf16_backbone": not high_precision,
        "compiled_force_vjp": compiled_vjp,
        "force_vjp_cuda_graph": not (finetune and compiled_vjp),
        "direct_step_cuda_graph": True,
    }


ROUTE_DEFAULTS: dict[str, Any] = route_defaults()  # direct heads, default class
# the routes that run torch.compile; backend: torch defaults them off
COMPILED_ROUTES = ("compiled_force_vjp", "force_vjp_cuda_graph", "direct_step_cuda_graph")


def resolve_routes(model_cfg: Any, *, finetune: bool = False) -> dict[str, Any]:
    """The ``model.routes`` block resolved: ``backend``'s routes for the model's head kind (``direct_forces``), precision class
    (:func:`high_precision_line`) and ``finetune`` (``training.finetune.enabled``: :func:`finetune_enabled`), then the per-route
    overrides. An unknown key or value is refused, naming the allowed set; so
    is a kernel route turned on under ``backend: torch``. ``backend: torch`` also runs eager (:data:`COMPILED_ROUTES` off); an
    explicit true turns one back on."""
    raw = _plain(model_cfg.get("routes") if hasattr(model_cfg, "get") else None) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"model.routes must be a mapping, got {type(raw).__name__}")
    raw = dict(raw)
    allowed = sorted(["backend", *ROUTE_MODES, *ROUTE_FLAGS])
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(f"unknown model.routes key(s) {unknown}; allowed: {allowed}")
    backend = str(raw.pop("backend", None) or "cute")
    if backend not in ROUTE_BACKENDS:
        raise ValueError(f"model.routes.backend must be one of {ROUTE_BACKENDS}, got {backend!r}")
    get = model_cfg.get if hasattr(model_cfg, "get") else lambda k, d=None: d
    out = route_defaults(
        direct_forces=bool(get("direct_forces", True)),
        high_precision=high_precision_line(model_cfg),
        finetune=finetune,
    )
    if backend == "torch":
        # every kernel route off, and eager: torch.compile of the reference path (the step graph, the force vjp) takes tens of
        # minutes per shape
        out.update(dict.fromkeys(KERNEL_ROUTES, "off"))
        out.update(dict.fromkeys(COMPILED_ROUTES, False))
    for key, value in raw.items():
        if value is None:  # null: the backend's default (the model group lists every key so a plain override composes)
            continue
        if key in ROUTE_MODES:
            mode = "off" if value is False else str(value)
            if mode not in ROUTE_MODES[key]:
                raise ValueError(f"model.routes.{key} must be one of {ROUTE_MODES[key]}, got {value!r}")
            if backend == "torch" and mode not in ("off", "reference"):
                raise ValueError(
                    f"model.routes.{key}: {mode} runs a CuTe kernel, and model.routes.backend is torch (every kernel route off); "
                    f"use model.routes.backend: cute, or drop the {key} override"
                )
            out[key] = mode
        else:
            if not isinstance(value, bool):
                raise ValueError(f"model.routes.{key} must be true or false, got {value!r}")
            out[key] = value
    return out


def _model_opt(model_cfg: DictConfig, key: str, default: Any) -> Any:
    """``model_cfg[key]``, falling back to ``default`` ONLY when it is absent or null.

    Deliberately not ``model_cfg.get(key) or default``. ``or`` tests falsiness, so an
    explicit ``0``, ``""`` or ``false`` is silently replaced by the default: a typo'd
    ``disp_rbf_count: 0`` would quietly train the 32-basis model, and a knob whose 0 is
    meaningful could not be set at all. Absent means default; present means present, and
    an invalid present value must fail its own downstream validation rather than be
    rewritten into a valid one here.
    """
    value = model_cfg.get(key)
    return default if value is None else value


# dataset names a release file of an older generation used, and the name the configs use now
RENAMED_DATASETS = {"omol_relax_v7": "omol_relax"}


def check_dataset_maps(run_cfg: DictConfig) -> None:
    """Every dataset the resolved ``head_group_datasets`` names must be in ``data.dataset_order``: the model refuses the build
    otherwise (``data.dataset_embedding_groups`` may name datasets a root does not train; the model ignores those). The error
    names the dataset, and when the order holds the older name of a renamed dataset, the file generation these configs need."""
    order = {str(d) for d in run_cfg.data.dataset_order}
    maps = {"model.head_group_datasets / head_group_slots": resolve_head_group_datasets(run_cfg) or {}}
    old = {new: o for o, new in RENAMED_DATASETS.items() if o in order}
    problems = []
    for where, mapping in maps.items():
        unknown = sorted(str(d) for d in mapping if str(d) not in order)
        if not unknown:
            continue
        msg = f"{where} names dataset(s) {unknown}, which are not in data.dataset_order"
        hints = [
            f"the dataset order has {old[d]!r}, the name a release file of an older generation uses for {d!r}: use a current "
            f"release file (dataset {d!r}), or a chi version whose configs name {old[d]!r}"
            for d in unknown
            if d in old
        ]
        problems.append(msg + (f"; {'; '.join(hints)}" if hints else ""))
    if problems:
        raise ValueError("; ".join(problems) + f" (data.dataset_order: {sorted(order)})")


def resolve_head_group_datasets(run_cfg: DictConfig) -> dict[str, list[int]] | None:
    """``model.head_group_slots`` (supervision group name -> allowed head-group indices)
    resolved to the dataset level (``ChiConfig.head_group_datasets``), merged with an
    explicit ``model.head_group_datasets`` (dataset name -> groups; wins on conflict).

    Only meaningful with ``model.head_cutoff_caps``; returns ``None`` when neither key is
    set. A slot name must be a supervision group; a dataset in no listed slot keeps every
    head group (the model's default for unlisted datasets).
    """
    model_cfg = run_cfg.model
    slots = model_cfg.get("head_group_slots")
    explicit = model_cfg.get("head_group_datasets")
    if not slots and not explicit:
        return None
    out: dict[str, list[int]] = {}
    if slots:
        groups = {str(g.name): [str(d) for d in (g.get("datasets") or [])] for g in run_cfg.supervision.groups}
        for slot_name, allowed in dict(slots).items():
            if str(slot_name) not in groups:
                raise KeyError(
                    f"model.head_group_slots names slot {slot_name!r}, which is not a supervision group "
                    f"({sorted(groups)})"
                )
            for ds in groups[str(slot_name)]:
                out[ds] = [int(a) for a in allowed]
    if explicit:
        for ds, allowed in dict(explicit).items():
            out[str(ds)] = [int(a) for a in allowed]
    return out


def _resolve_spin_override(run_cfg: DictConfig) -> dict[str, float] | None:
    """``data.spin_override`` (dataset name -> spin MULTIPLICITY, >= 1) validated against ``data.dataset_order``; ``None`` when unset."""
    so = run_cfg.data.get("spin_override")
    if not so:
        return None
    known = {str(d) for d in run_cfg.data.dataset_order}
    out: dict[str, float] = {}
    for name, val in dict(so).items():
        if str(name) not in known:
            raise KeyError(
                f"data.spin_override names dataset {name!r}, which is not in data.dataset_order ({sorted(known)})"
            )
        if float(val) < 1:
            raise ValueError(f"data.spin_override[{name!r}] is a spin multiplicity and must be >= 1; got {val!r}")
        out[str(name)] = float(val)
    return out


def _resolve_fmax_filter(run_cfg: DictConfig) -> dict[str, float] | None:
    """``data.filters.fmax`` (dataset name -> max free-atom |F|, eV/A) validated against
    ``data.dataset_order``; ``None`` when unset. A misspelt dataset would otherwise filter
    nothing and look like a null result."""
    filters = run_cfg.data.get("filters")
    fmax = filters.get("fmax") if filters is not None else None
    if not fmax:
        return None
    known = {str(d) for d in run_cfg.data.dataset_order}
    out: dict[str, float] = {}
    for name, thr in dict(fmax).items():
        if str(name) not in known:
            raise KeyError(
                f"data.filters.fmax names dataset {name!r}, which is not in data.dataset_order ({sorted(known)})"
            )
        if float(thr) <= 0:
            raise ValueError(f"data.filters.fmax[{name!r}] must be positive (eV/A); got {thr!r}")
        out[str(name)] = float(thr)
    return out


# The two precision CLASSES (weights stay bf16 GEMM operands everywhere): DEFAULT = the bf16
# line (bf16 attention, bf16 GEMMs); HIGH-PRECISION (MD, relaxation, the gradient fine-tune) = bf16x3 on every
# decoder linear (``linear_gemm_impl: bf16w``, 3 activation terms) + the six-term kernels on the activation side
# (``kernel_precision: six_term``: attention fwd / bwd / double backward). TF32 is not a class: a run config on the
# high-precision line must turn it off (:func:`resolve_precision_env`).
HIGH_PRECISION_LINEAR_IMPLS = ("bf16w",)


def high_precision_line(model_cfg: Any) -> bool:
    """Whether a ``model:`` block (or an ``ChiConfig``) runs the high-precision line: the six-term list kernels or
    fp32-class decoder linears (``bf16w``)."""
    get = model_cfg.get if hasattr(model_cfg, "get") else lambda k, d=None: getattr(model_cfg, k, d)
    return (
        str(get("kernel_precision", "bf16") or "bf16") == "six_term"
        or str(get("linear_gemm_impl", "torch") or "torch") in HIGH_PRECISION_LINEAR_IMPLS
    )


def resolve_precision_env(run_cfg: DictConfig) -> tuple[bool, bool]:
    """``(tf32, cublas_emulate_fp32)`` of a run: ``training.precision.tf32`` (default true: the bf16-line pre-training
    root's fp32 remainder) and ``training.precision.cublas_emulate_fp32`` (default false). Both trainers apply them
    before the first CUDA GEMM (``chi.trainers.shared.tf32``). A run on the high-precision line (:func:`high_precision_line`)
    with TF32 on is REFUSED: TF32 is not a precision class, and its 10-bit products under fp32-class
    linears would put the floor back where the class removed it."""
    prec = (run_cfg.get("training") or {}).get("precision") or {}
    tf32 = bool(prec.get("tf32", True))
    emulate = bool(prec.get("cublas_emulate_fp32", False))
    if tf32 and high_precision_line(run_cfg.model):
        raise ValueError(
            "training.precision.tf32=true on the high-precision line (model.kernel_precision=six_term or "
            "model.linear_gemm_impl=bf16w): TF32 is not a precision class. Set "
            "training.precision.tf32=false (and training.precision.cublas_emulate_fp32=true for the fp32 remainder, "
            "as configs/chi/commonchem_gradft_high_precision.yaml does)."
        )
    if emulate and tf32:
        raise ValueError(
            "training.precision.cublas_emulate_fp32=true needs training.precision.tf32=false (TF32 would serve the fp32 "
            "GEMMs the emulation is for)"
        )
    return tf32, emulate


def _rbf_width_floor(v):
    """``model.disp_rbf_width_floor`` (None | float | list) as plain Python."""
    if v is None or isinstance(v, (int, float)):
        return v
    return [float(x) for x in v]


def make_model_config(run_cfg: DictConfig, *, trainer: str = "toolkit") -> dict[str, Any]:
    """Build the ``ChiConfig`` (model + packing + derived heads) from the run config.

    torch-only; shared by both trainers' entrypoints. Config class
    imported lazily so config-only consumers skip the transformers import.

    ``precision_policy`` is derived here and passed into the constructor so its guard runs -- ``chi.config.precision.validate_policy``
    (a post-construction write would bypass it). Missing ``precision:`` -> "fp32". Both trainers (``trainer``: ``"toolkit"``
    or ``"mcore"``) get the same fields. torch.compile is not a model field: it runs inside the training routes
    (``model.routes.direct_step_cuda_graph``, ``model.routes.compiled_force_vjp``).
    """
    if trainer not in ("toolkit", "mcore"):
        raise ValueError(f"Unknown trainer {trainer!r}; expected 'toolkit' or 'mcore'.")
    model_cfg = run_cfg.model
    packing_cfg = run_cfg.data.packing
    if run_cfg.data.get("dataset_embedding_designated"):
        # The alias-remap embedding (full-size table, each group pointed at a designated split's row) is not supported.
        # Refuse rather than build the group-merge table silently: a different embedding shape for that run.
        raise ValueError(
            "data.dataset_embedding_designated (the alias-remap dataset embedding) is not supported; "
            "use dataset_embedding_groups (group-merge)"
        )
    # both trainers build the same network
    training_cfg = run_cfg.get("training") or {}
    policy = str((training_cfg.get("precision") or {}).get("policy") or FP32)
    if policy not in _PRECISION_POLICIES:
        raise ValueError(
            f"Unknown training.precision.policy {policy!r}; expected one of {sorted(_PRECISION_POLICIES)}."
        )
    routes = resolve_routes(model_cfg, finetune=finetune_enabled(run_cfg))
    if policy == BF16_BACKBONE_FP32_RESIDUAL:
        raise ValueError(
            "training.precision.policy=bf16-backbone-fp32-residual is replaced by model.routes.bf16_backbone: true "
            "(training.precision.policy keeps fp32 | fp32-with-bf16-attn-mlp)"
        )
    # the policy name the network, the EMA roles and the rounding of the bf16 masters read: derived from the route
    precision_policy = (
        BF16_BACKBONE_FP32_RESIDUAL if routes["bf16_backbone"] else (policy if policy in _MODEL_POLICIES else FP32)
    )
    fields = dict(  # noqa: C408 (keyword list mirrors the construction fields)
        hidden_size=model_cfg.hidden_size,
        intermediate_size=model_cfg.intermediate_size,
        num_hidden_layers=model_cfg.num_hidden_layers,
        num_attention_heads=model_cfg.num_attention_heads,
        head_dim=model_cfg.head_dim,
        rms_norm_eps=model_cfg.rms_norm_eps,
        max_num_elements=model_cfg.max_num_elements,
        # The model's precision policy, baked in as explicit casts at fixed rounding points (not an
        # autocast hook), so torch.compile sees a static graph; validated by the constructor.
        precision_policy=precision_policy,
        learnable_cutoff_init=model_cfg.learnable_cutoff_init,
        envelope_alpha_init=model_cfg.get("envelope_alpha_init", 7.5),
        envelope_beta_init=model_cfg.get("envelope_beta_init", 5.0),
        # Disp-envelope cutoff INIT, independent of the attention layers' shared
        # `learnable_cutoff_init`. Unset -> the shared value.
        embedding_learnable_cutoff_init=model_cfg.get("embedding_learnable_cutoff_init"),
        linear_bias_min_value=model_cfg.linear_bias_min_value,
        pairwise_disp_hidden_size=model_cfg.pairwise_disp_hidden_size,
        # Layer-0 moment embedding. These MUST be threaded explicitly: this function enumerates fields, so a
        # model_cfg key with no line here lands on the Hydra config, reads back correctly in a dry run, and still
        # never reaches the model. The value is 32. Kept in step
        # with ChiConfig's default and configs/chi/model/1.5B_list_gated.yaml -- a
        # disagreement here would silently benchmark or train a 4x-wider basis than
        # the configuration that was intended.
        disp_rbf_count=int(_model_opt(model_cfg, "disp_rbf_count", 32)),
        disp_rbf_width_floor=_rbf_width_floor(_model_opt(model_cfg, "disp_rbf_width_floor", None)),
        # Layer-0 cutoff groups (the embedding twin of head_cutoff_caps); the dataset rule is
        # head_group_datasets (resolved from model.head_group_slots / head_group_datasets).
        embed_cutoff_caps=(
            [float(c) for c in model_cfg.get("embed_cutoff_caps")]
            if model_cfg.get("embed_cutoff_caps") is not None
            else None
        ),
        embed_group_rbf_radius_scale=float(_model_opt(model_cfg, "embed_group_rbf_radius_scale", 0.8)),
        # data.filters.fmax: {dataset: max free-atom |F| in eV/A}; train-collate sample filter.
        fmax_filter=_resolve_fmax_filter(run_cfg),
        spin_override=_resolve_spin_override(run_cfg),
        # Canonical (Niggli) cells are a DATA knob mirrored onto the model config (pbc_canonical_cell below) so
        # inference applies the same preprocessing.
        # Lattice-image list path + per-image radial gate (see
        # the model config). Every key threaded explicitly: a missing line here would silently train
        # the control while the config dump showed the knob.
        lattice_max_neighbors=int(_model_opt(model_cfg, "lattice_max_neighbors", 1024)),
        list_slots=_model_opt(model_cfg, "list_slots", None),
        # the list kernels' capacity C (512 / 768 / 1024): the config field existed but this builder never
        # threaded it, so ``model.list_attn_capacity`` was silently ignored
        list_attn_capacity=int(_model_opt(model_cfg, "list_attn_capacity", 1024)),
        envelope_cutoff_max=float(_model_opt(model_cfg, "envelope_cutoff_max", 6.0)),
        attn_radial_gate=int(_model_opt(model_cfg, "attn_radial_gate", 0)),
        attn_radial_gate_lmax=int(_model_opt(model_cfg, "attn_radial_gate_lmax", 0)),
        lattice_overflow_check=str(_model_opt(model_cfg, "lattice_overflow_check", "sync")),
        # skip the dense (P, N, N) geometry wherever the fused list kernels serve the step (absent: true)
        attn_radial_gate_clamp=float(_model_opt(model_cfg, "attn_radial_gate_clamp", 10.0)),
        # the smooth cutoff is the only one; ``model.attn_cutoff_mode`` reaches the constructor through
        # _removed_model_fields (its migration drops smooth, refuses hard); a model block without both keys trained hard
        attn_cutoff_delta=_attn_cutoff_delta(model_cfg),
        attn_logit_cap=_model_opt(model_cfg, "attn_logit_cap", 10.0),
        pbc_canonical_cell=bool(run_cfg.data.get("canonical_cell", False)),
        # Direction in the attention value + intensive direct stress.
        attn_dir_value=bool(_model_opt(model_cfg, "attn_dir_value", False)),
        attn_dir_value_lmax=int(_model_opt(model_cfg, "attn_dir_value_lmax", 3)),
        attn_dir_value_cubic_scale=float(_model_opt(model_cfg, "attn_dir_value_cubic_scale", 1.0)),
        # the model package's training routes (model.routes), validated above
        routes=routes,
        # Per-head cutoff groups + per-dataset head masks.
        head_cutoff_caps=(
            tuple(float(c) for c in model_cfg.head_cutoff_caps) if model_cfg.get("head_cutoff_caps") else None
        ),
        head_group_sizes=(
            tuple(int(n) for n in model_cfg.head_group_sizes) if model_cfg.get("head_group_sizes") else None
        ),
        head_group_cutoff_init=(
            tuple(float(c) for c in model_cfg.head_group_cutoff_init)
            if model_cfg.get("head_group_cutoff_init")
            else None
        ),
        head_group_datasets=resolve_head_group_datasets(run_cfg),
        head_intermediate_scale=model_cfg.head_intermediate_scale,
        linear_gemm_impl=str(_model_opt(model_cfg, "linear_gemm_impl", "torch")),
        head_down_mult=_model_opt(model_cfg, "head_down_mult", None),
        head_down_mult_ref_fan_in=int(_model_opt(model_cfg, "head_down_mult_ref_fan_in", 4096)),
        dataset_list=list(run_cfg.data.dataset_order),
        num_datasets_for_embedding=len(run_cfg.data.dataset_order) or 1,
        # Optional dataset -> embedding-group map (embedding-only merge); absent ->
        # each dataset its own embedding row.
        dataset_embedding_groups=(
            dict(run_cfg.data.dataset_embedding_groups) if run_cfg.data.get("dataset_embedding_groups") else None
        ),
        regress_forces=model_cfg.regress_forces,
        regress_stress=model_cfg.regress_stress,
        direct_forces=model_cfg.direct_forces,
        # Gradient-head knobs (inert unless direct_forces=false).
        # the dense groups on periodic samples: plain (the plain-distance route, refused for periodic samples of a
        # dense dataset) | image_sum (the exact periodic image sum, canonical path, opt-in; geometry/image_columns.py)
        dense_periodic=str(model_cfg.get("dense_periodic", "plain")),
        # the kernel line's switches
        kernel_precision=str(_model_opt(model_cfg, "kernel_precision", "bf16")),
        gradient_force_sigma_floor=model_cfg.get("gradient_force_sigma_floor"),
        gradient_stress_sigma_floor=model_cfg.get("gradient_stress_sigma_floor"),
        heads=derive_heads_spec(
            run_cfg.supervision,
            regress_stress=model_cfg.regress_stress,
            direct_forces=model_cfg.direct_forces,
        ),
        max_atoms_per_pack=packing_cfg.max_atoms_per_pack,
        max_num_samples_per_batch=packing_cfg.max_samples_per_batch,
        fixed_num_packs=packing_cfg.fixed_num_packs,
    )
    if routes["bf16_backbone"]:
        gap = bf16_backbone_layout_gap(fields)
        if gap is not None:
            if (_plain(model_cfg.get("routes")) or {}).get("bf16_backbone") is not None:
                raise ValueError(
                    f"model.routes.bf16_backbone: true needs the fused list attention layout, and this model is outside it: {gap}; "
                    "set model.routes.bf16_backbone: false, or leave it null (the default follows the layout)"
                )
            fields["routes"] = {**routes, "bf16_backbone": False}
            fields["precision_policy"] = policy if policy in _MODEL_POLICIES else FP32
    check_dataset_maps(run_cfg)  # last: the other refusals keep their precedence
    return fields


def finetune_enabled(run_cfg: Any) -> bool:
    """Whether the run is a fine-tune (``training.finetune.enabled``)."""
    ft = ((run_cfg.get("training") or {}) if hasattr(run_cfg, "get") else {}).get("finetune")
    return bool(ft is not None and ft.get("enabled", False))


def run_routes(run_cfg: DictConfig) -> dict[str, Any]:
    """The routes a run trains with: :func:`resolve_routes` with the run's fine-tune default and the model layout rule of
    :func:`make_model_config` (needs the model package)."""
    return make_model_config(run_cfg)["routes"]


def bf16_backbone_layout_gap(fields: dict[str, Any]) -> str | None:
    """Why the model of ``fields`` (:func:`make_model_config`'s output) cannot run the bf16 backbone, or ``None``. The backbone
    covers the fused list attention layout only (head cutoff groups, the radial gate, the v3 list layer: the model package's
    list-layer contract); ``model.routes.bf16_backbone`` defaults to false outside it."""
    from nvalchemi_models.models.chi import ChiConfig
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.training import ChiRuntimeOptions

    # the construction fields and the run-time options (the contract reads both: lattice_max_neighbors is run-time)
    skip = ("heads", "precision_policy", "routes")
    construction = {k: v for k, v in fields.items() if k in ChiConfig.model_fields and k not in skip}
    runtime = {
        k: v for k, v in fields.items() if k in ChiRuntimeOptions.model_fields and v is not None
    }  # None = default
    settings = ChiSettings(**construction, **runtime)
    if settings.head_cutoff_caps is None:
        return (
            "the model has no head cutoff groups (model.head_cutoff_caps: null), so it runs the dense torch attention"
        )
    return settings.list_attn_contract_violation()


def _attn_cutoff_delta(model_cfg: DictConfig) -> float:
    """``model.attn_cutoff_delta`` (the smooth attention cutoff is the only one; a model block without it predates it)."""
    delta = model_cfg.get("attn_cutoff_delta")
    if delta is None:
        raise ValueError("model: no attn_cutoff_delta: a pre-smooth run config (the hard cutoff was removed)")
    return float(delta)


def check_site_paths(run_cfg: Any) -> None:
    """A training run needs a dataset root and a run directory: ``cluster.data_path_full`` and ``cluster.run_dir``. Unset, the
    run stops here, naming both ways to set them, instead of reading a relative path that is not a Zarr store."""
    cluster = run_cfg.get("cluster") or {}
    missing = [
        f"cluster.{key}"
        for key in ("data_path_full", "run_dir")
        if key in cluster and cluster.get(key) in (None, "", "None")
    ]
    if missing:
        raise ValueError(
            f"the site paths are not set: {', '.join(missing)}. Copy configs/chi/cluster/example.yaml to configs/chi/cluster/<name>.yaml, "
            "fill the two paths and select it with `cluster=<name>`, or pass cluster.data_path_full=... cluster.run_dir=... on the command line"
        )


# Directories that live on one node: a sampler index cached there is rebuilt by every other node and by the next job on
# another node.
NODE_LOCAL_PREFIXES = ("/dev/shm", "/tmp", "/var/tmp", "/run")


def check_sampler_index_cache(run_cfg: Any) -> str | None:
    """The warning for a training run whose sampler index is not cached across runs, or ``None``; logged on rank 0.

    ``data.packing.index_cache_dir`` null: every rank builds the epoch index inline at every start. A node-local directory
    (``NODE_LOCAL_PREFIXES``) or the node-local staging root (``cluster.sampler_index_root``): only this node, in this boot,
    finds it again. The persistent cache belongs on the shared filesystem (the default, ``${cluster.run_dir}/sampler_index_cache``).
    """
    packing = ((run_cfg.get("data") or {}).get("packing")) or {}
    cache = packing.get("index_cache_dir")
    staging = str((run_cfg.get("cluster") or {}).get("sampler_index_root") or "/dev/shm/sampler_index")
    if cache in (None, "", "None"):
        text = (
            "data.packing.index_cache_dir is null: every rank builds the sampler index at every start and nothing is cached; "
            "set it to a shared-filesystem directory (default ${cluster.run_dir}/sampler_index_cache)"
        )
    else:
        path = os.path.normpath(os.path.abspath(str(cache)))
        local = [
            p for p in (*NODE_LOCAL_PREFIXES, os.path.normpath(staging)) if path == p or path.startswith(p + os.sep)
        ]
        if not local:
            return None
        text = (
            f"data.packing.index_cache_dir={cache} is node-local ({local[0]}): other nodes and later jobs on other nodes build "
            "the sampler index again; set it to a shared-filesystem directory (default ${cluster.run_dir}/sampler_index_cache)"
        )
    if os.environ.get("RANK", "0") in ("", "0"):
        logger.warning("%s", text)
    return text


# ``training.toolkit``: the keys the toolkit trainer reads. Any other key is refused (a key it would not read is a silent no-op).
TOOLKIT_KEYS = ("sharding", "ddp_bucket_cap_mb", "compile_cache_dir", "pg_timeout_min", "enable_cudnn_sdp")


def check_toolkit_keys(run_cfg: Any) -> None:
    """Refuse an unknown ``training.toolkit`` key, naming the allowed set."""
    toolkit = (run_cfg.get("training") or {}).get("toolkit") or {}
    unknown = sorted(set(toolkit) - set(TOOLKIT_KEYS))
    if unknown:
        raise ValueError(f"unknown training.toolkit key(s) {unknown}; allowed: {sorted(TOOLKIT_KEYS)}")


def check_one_stop(run_cfg: Any) -> None:
    """A run stops on ONE schedule knob: ``training.schedule.train_iters`` (optimizer steps) or ``train_samples``.

    Both set is refused, naming both values: the roots set one and null the other, so a second one comes from another
    layer (a command-line override), and silently letting either win stops the run somewhere the user did not ask for.
    """
    sched = ((run_cfg.get("training") or {}).get("schedule")) or {}
    iters, samples = sched.get("train_iters"), sched.get("train_samples")
    if iters is not None and samples is not None:
        raise ValueError(
            f"training.schedule sets both train_iters={iters} and train_samples={samples}; a run stops on one. "
            "To stop after a number of optimizer steps add training.schedule.train_samples=null; to stop after a "
            "number of samples add training.schedule.train_iters=null."
        )


FINETUNE_KEYS = (
    "enabled",
    "base",
    "lora",
    "head_lr_mult",
    "save_mode",
    "freeze_backbone",
    "new_slot",
    "extra_slots",
    "fit_refs",
    "seed",
    "adapter_weights",
    "adapter_use_ema",
)  # the training.finetune block of configs/chi/training/default.yaml


def check_finetune_keys(run_cfg: Any) -> None:
    """Refuse an unknown ``training.finetune`` key, naming the allowed set."""
    ft = (run_cfg.get("training") or {}).get("finetune") or {}
    unknown = sorted(set(ft) - set(FINETUNE_KEYS))
    if unknown:
        raise ValueError(f"unknown training.finetune key(s) {unknown}; allowed: {sorted(FINETUNE_KEYS)}")


def check_finetune_exportable(run_cfg: Any) -> None:
    """Refuse at config load a ``training.finetune`` TRAINING run whose result no export tool writes (an eval-only or a ``fit_refs``
    job trains nothing and passes): LoRA on a trainable backbone (``freeze_backbone: false`` is a FULL fine-tune, exported as one
    standalone file by ``scripts/export_finetune_variant.py``; an adapter on a backbone that also trains is neither form), and a run
    without LoRA on an existing slot with the backbone frozen (``new_slot.into``: the base slots' rows are masked, so it would train
    nothing). The bf16 backbone rule is :func:`check_finetune_bf16_backbone` (it needs the run's effective routes)."""
    ft = (run_cfg.get("training") or {}).get("finetune")
    if ft is None or not ft.get("enabled", False):
        return
    if ((run_cfg.get("training") or {}).get("schedule") or {}).get("eval_only") or (ft.get("fit_refs") or {}).get(
        "out"
    ):
        return
    lora_on = bool((ft.get("lora") or {}).get("enabled", False))
    full = not bool(ft.get("freeze_backbone", True))
    if full and lora_on:
        raise ValueError(
            "training.finetune.freeze_backbone=false with training.finetune.lora: a full fine-tune trains the whole network, a LoRA "
            "adapter rides a frozen backbone. Set training.finetune.lora.enabled=false for a full fine-tune, or keep the backbone "
            "frozen for a LoRA fine-tune."
        )
    if full and str(ft.get("save_mode", "adapter")) != "adapter":
        raise ValueError(
            "training.finetune.freeze_backbone=false needs training.finetune.save_mode=adapter: its checkpoints hold the trained "
            "tensors and the base record that scripts/export_finetune_variant.py exports as a standalone file."
        )
    if not full and not lora_on and ((ft.get("new_slot") or {}).get("into")):
        raise ValueError(
            "training.finetune.new_slot.into without training.finetune.lora trains nothing (the base slots' rows are frozen): enable "
            "training.finetune.lora to adapt an existing slot, or train a new slot (new_slot.name) for a head-only fine-tune."
        )


def check_finetune_bf16_backbone(run_cfg: Any, bf16_backbone: bool) -> None:
    """A ``training.finetune`` run on the bf16 backbone it trains with (``bf16_backbone``: the effective route,
    ``make_model_config(run_cfg)["routes"]``, which follows the model layout) runs, with a notice: the pre-round moves the base's
    backbone weights to bf16 before the first step. LoRA rides the route (the model package composes ``W + scale * B @ A`` in fp32
    and rounds it once per GEMM)."""
    if not bf16_backbone or not finetune_enabled(run_cfg):
        return
    logger.warning(
        "fine-tune on the bf16 backbone: the backbone weights are rounded to bf16 before the first step, so the run starts "
        "near, not at, the release"
    )


def validate_trainer_knobs(run_cfg: DictConfig, trainer: str) -> None:
    """Raise on a knob set to a NON-DEFAULT value that ``trainer`` would silently ignore.

    Only active values raise, so every default root passes on both trainers. The knobs checked are:

    * toolkit: nothing of ``training.hooks.distill`` (online hidden distillation runs on both trainers); a multi-student
      config needs ``training.toolkit.sharding: ddp`` there (the students train as one composite module), refused here so a
      root that cannot start fails without a GPU;
    * the multi-process trainer: ``data.packing.val_fixed_num_packs`` other than ``train``, toolkit test-only).
    * the multi-process trainer: ``training.hooks.distill.teacher_targets`` other than ``none`` with distillation on (the
      teacher's forces / stress targets are trained by the toolkit trainer only).
      (``training.optimizer.no_decay_lr_mult`` and ``training.toolkit.qk_gain`` are not supported.)

    ``training.distributed.use_distributed_optimizer`` is deliberately NOT checked:
    ``training/default.yaml`` sets it true under the default ``toolkit.sharding: ddp``, and it is
    memory-only.
    """
    if trainer not in ("toolkit", "mcore"):
        raise ValueError(f"validate_trainer_knobs: trainer must be 'toolkit' or 'mcore'; got {trainer!r}")
    check_one_stop(run_cfg)
    check_toolkit_keys(run_cfg)
    check_finetune_keys(run_cfg)
    ft = (run_cfg.get("training") or {}).get("finetune")
    lora = (ft or {}).get("lora") if ft is not None and ft.get("enabled", False) else None
    if lora is not None and lora.get("enabled", False) and str(ft.get("save_mode", "adapter")) != "adapter":
        raise ValueError(
            "training.finetune.lora needs training.finetune.save_mode=adapter: a LoRA run saves adapter-only checkpoints, which "
            "chi.export.finetune_variant turns into a native checkpoint serving the adapter as a variant preset (a full save has no slot "
            "for the adapter tensors)."
        )
    check_finetune_exportable(run_cfg)
    model_cfg = run_cfg.get("model") or {}
    ft_routes = resolve_routes(model_cfg, finetune=True) if finetune_enabled(run_cfg) else None
    if (
        ft_routes is not None and ft_routes["compiled_force_vjp"] and ft_routes["force_vjp_cuda_graph"]
    ):  # only set explicitly
        raise ValueError(
            "training.finetune with the CUDA-graphed force vjp (model.routes.force_vjp_cuda_graph=true) is not supported: with most "
            "parameters frozen the graph's memory pool keeps a tensor it does not track and the first steps fail. Set "
            "model.routes.force_vjp_cuda_graph=false or leave it null (a fine-tune's default; the compiled force vjp stays on)."
        )
    hooks_distill = ((run_cfg.get("training") or {}).get("hooks") or {}).get("distill") or {}
    if trainer == "toolkit" and hooks_distill.get("enabled", False) and len(hooks_distill.get("students") or []) > 1:
        sharding = str(((run_cfg.get("training") or {}).get("toolkit") or {}).get("sharding", "ddp"))
        if sharding != "ddp":
            raise ValueError(
                f"multi-student distillation on the toolkit trainer supports training.toolkit.sharding=ddp only (got {sharding}): "
                "the students train as one composite module"
            )
    bad: list[str] = []
    if trainer == "mcore":
        val_packs = ((run_cfg.get("data") or {}).get("packing") or {}).get("val_fixed_num_packs")
        if val_packs is not None and str(val_packs) != "train":
            bad.append(
                "data.packing.val_fixed_num_packs (toolkit test-only; multi-process trainer val packs are the train shape)"
            )
        ft = (run_cfg.get("training") or {}).get("finetune")
        if ft is not None and ft.get("enabled", False):
            bad.append("training.finetune.enabled (the LoRA / new-slot fine-tune is toolkit-trainer only)")
        distill = ((run_cfg.get("training") or {}).get("hooks") or {}).get("distill") or {}
        targets = str(distill.get("teacher_targets", "none"))
        if distill.get("enabled", False) and targets != "none":
            bad.append(
                f"training.hooks.distill.teacher_targets={targets} (the teacher's forces / stress targets are toolkit-trainer "
                "only: python -m chi.trainers.toolkit.main)"
            )
    if bad:
        raise ValueError(
            f"knobs the {trainer} trainer would ignore are set: {bad}. Unset them (or run the other trainer)."
        )


def resume_iteration(load_path: str | None) -> int | None:
    """Latest iteration from a ``load`` dir's ``latest_checkpointed_iteration.txt``,
    or ``None`` (absent / non-numeric). Both trainers share this multi-process-trainer-style marker
    for wandb resume lineage."""
    if not load_path:
        return None
    tracker = os.path.join(str(load_path), "latest_checkpointed_iteration.txt")
    try:
        with open(tracker) as handle:
            content = handle.read().strip()
    except OSError:
        return None
    return int(content) if content.isdigit() else None


def derive_wandb_settings(cfg: DictConfig) -> dict[str, str | None] | None:
    """Shared wandb run identity ``{project, entity, name, save_dir}`` so toolkit and
    the multi-process trainer runs are named/stored identically and overlay.

    - ``name``: ``logging.wandb.run_name`` → ``job.run_name`` → ``"chi_mcore"``,
      suffixed ``_resume@{iter}`` on resume — unless ``logging.wandb.resume_same_run``
      (then the launcher owns continuation via ``WANDB_RUN_ID`` + ``WANDB_RESUME``).
    - ``save_dir``: ``logging.wandb.save_dir`` → ``<run_output_dir>/wandb``.

    Returns ``None`` when wandb is disabled (or the logging block is absent).
    """
    training = cfg.get("training") or {}
    log_cfg = training.get("logging")
    wandb_cfg = log_cfg.get("wandb") if log_cfg is not None else None
    if wandb_cfg is None or not wandb_cfg.get("enabled", False):
        return None
    name = wandb_cfg.get("run_name") or (cfg.get("job") or {}).get("run_name") or "chi_mcore"
    checkpoint = training.get("checkpoint") or {}
    load_path = checkpoint.get("load")
    resume_iter = resume_iteration(load_path if load_path not in (None, "") else None)
    if resume_iter is not None and not bool(wandb_cfg.get("resume_same_run", False)):
        name = f"{name}_resume@{resume_iter}"
    return {
        "project": str(wandb_cfg.get("project") or "chi"),
        "entity": str(wandb_cfg.entity) if wandb_cfg.get("entity") else None,
        "name": str(name),
        "save_dir": str(wandb_cfg.get("save_dir") or os.path.join(run_output_dir(cfg), "wandb")),
    }


def run_output_dir(cfg: DictConfig) -> str:
    """Per-run output dir ``<cluster.run_dir>/<run_name>/<timestamp_id>`` (``./logs`` when ``cluster.run_dir`` is unset; a training run refuses that earlier, ``check_site_paths``)."""
    cluster = cfg.get("cluster")
    run_dir = cluster.get("run_dir") if cluster is not None else None
    if not run_dir:
        run_dir = "./logs"
    job = cfg.get("job") or {}
    run_name = job.get("run_name") or "chi_mcore"
    timestamp_id = job.get("timestamp_id") or "run"
    return os.path.join(str(run_dir), str(run_name), str(timestamp_id))


def set_active_run_config(run_cfg: DictConfig) -> None:
    """Install the active run config, read back via ``get_active_run_config``."""
    global _ACTIVE_RUN_CONFIG
    _ACTIVE_RUN_CONFIG = run_cfg


def get_active_run_config() -> DictConfig:
    """Return the active run config, or raise if the entrypoint never set it."""
    if _ACTIVE_RUN_CONFIG is None:
        raise RuntimeError(
            "No active run config. Call set_active_run_config() in the entrypoint before any code reads it."
        )
    return _ACTIVE_RUN_CONFIG


def has_active_run_config() -> bool:
    """True once ``set_active_run_config`` has installed a config."""
    return _ACTIVE_RUN_CONFIG is not None


def clear_active_run_config() -> None:
    """Test-only helper — production code never clears."""
    global _ACTIVE_RUN_CONFIG
    _ACTIVE_RUN_CONFIG = None


__all__ = [
    "bf16_backbone_layout_gap",
    "check_sampler_index_cache",
    "finetune_enabled",
    "run_routes",
    "build_resolved_config",
    "clear_active_run_config",
    "derive_eval_groups",
    "derive_heads_spec",
    "derive_task_metadata",
    "high_precision_line",
    "get_active_run_config",
    "has_active_run_config",
    "make_model_config",
    "resolve_entry_catalog_split",
    "resolve_precision_env",
    "resolve_routes",
    "route_defaults",
    "run_output_dir",
    "set_active_run_config",
]

# Re-exported so downstreams can type-check what they pass around.
__all__ += ["DictConfig", "ListConfig"]
