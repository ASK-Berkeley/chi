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

"""
Packed-batch loss & metrics of a Chi network under training.

Every task is owned by a ``StackedHeadGroup``: ``compute_loss`` calls each
group's ``compute_losses`` once; ``compute_metrics`` denormalizes through the
group's ``denormalize`` + router before MAE/RMSE.

Packed-batch shapes: atom-level ``(num_packs, max_atoms, …)``; graph-level
``(num_samples, …)``; metadata ``atom_mask (P, N) bool``, ``sample_id (P, N)
long`` (``-1`` at padding), ``natoms (num_samples,)``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import wraps

import torch

from chi.trainers.shared import distributed as dist_utils


# SPDX-SnippetBegin
# SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# (derived from fairchem/core/units/mlip_unit/_metrics.py; see NOTICE)
# Metric primitives (inlined from fairchem's mlip_unit._metrics — same semantics
# so wandb val/* series stay comparable across trainer generations)


@dataclass
class Metrics:
    """DP-reducible metric accumulator: ``metric = total / numel``."""

    metric: float = 0.0
    total: float = 0.0
    numel: int = 0

    def __iadd__(self, other: Metrics) -> Metrics:
        self.total += other.total
        self.numel += other.numel
        self.metric = self.total / self.numel
        return self


def _metrics_dict(metric_fun: Callable) -> Callable:
    """Wrap an elementwise-error fn into a ``Metrics`` aggregate."""

    @wraps(metric_fun)
    def wrapped_metrics(
        prediction: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
        key: Hashable = None,
        **kwargs,
    ) -> Metrics:
        error = metric_fun(prediction, target, key, **kwargs)
        # One host sync: mean = total/numel (numel > 0 — compute_metrics
        # early-returns on empty outputs).
        total = torch.sum(error).item()
        numel = error.numel()
        return Metrics(metric=total / numel, total=total, numel=numel)

    return wrapped_metrics


@_metrics_dict
def mae(prediction, target, key=None) -> torch.Tensor:
    return torch.abs(target[key] - prediction[key])


@_metrics_dict
def mse(prediction, target, key=None) -> torch.Tensor:
    return (target[key] - prediction[key]) ** 2


@_metrics_dict
def rmse(prediction, target, key=None) -> torch.Tensor:
    return torch.sqrt(((target[key] - prediction[key]) ** 2).sum(dim=-1))


@_metrics_dict
def per_atom_mae(prediction, target, key=None) -> torch.Tensor:
    return torch.abs(target[key] - prediction[key]) / target["natoms"]


@_metrics_dict
def per_atom_mse(prediction, target, key=None) -> torch.Tensor:
    return ((target[key] - prediction[key]) / target["natoms"]) ** 2


@_metrics_dict
def cosine_similarity(prediction, target, key=None) -> torch.Tensor:
    # fp32 to avoid 0/nan in low precision.
    return torch.cosine_similarity(prediction[key].float(), target[key].float())


@_metrics_dict
def magnitude_error(prediction, target, key=None, p: int = 2) -> torch.Tensor:
    if prediction[key].shape[1] <= 1:
        raise ValueError(f"{key}: expected more than one column, got shape {tuple(prediction[key].shape)}")
    return torch.abs(torch.norm(prediction[key], p=p, dim=-1) - torch.norm(target[key], p=p, dim=-1))


_METRIC_FNS: dict[str, Callable] = {
    "mae": mae,
    "mse": mse,
    "rmse": rmse,
    "per_atom_mae": per_atom_mae,
    "per_atom_mse": per_atom_mse,
    "cosine_similarity": cosine_similarity,
    "magnitude_error": magnitude_error,
}


def get_metrics_fn(function_name: str) -> Callable:
    """Explicit metric dispatch (replaces fairchem's ``globals()`` lookup)."""
    try:
        return _METRIC_FNS[function_name]
    except KeyError:
        raise ValueError(f"Unknown metric function name {function_name!r}; available: {sorted(_METRIC_FNS)}") from None


# SPDX-SnippetEnd


# Per-task masks (helpers for compute_metrics)


def _task_finite_mask(batch, task) -> torch.Tensor:
    """Base finite-target mask; atom-level collapses the trailing component dim
    (one non-finite component disqualifies the whole atom)."""
    finite = torch.isfinite(batch[task.name])
    if task.level == "atom":
        return finite.all(dim=-1) if finite.dim() >= 2 else finite
    return finite


def _apply_per_sample_filter(batch, task, base, labels, label) -> torch.Tensor:
    """Broadcast a per-sample ``label == labels[i]`` filter onto ``base``.

    Shared by the ``dataset_name`` and ``eval_group`` masks. ``labels`` covers
    only real samples; the match mask is built over the padded ``sample_mask``
    length (padding → False) to align with ``base``/``sample_id`` indexing."""
    num_samples = int(batch.sample_mask.shape[0])
    matches = torch.tensor(
        [name == label for name in labels],
        dtype=torch.bool,
        device=base.device,
    )
    sys_mask = torch.zeros(num_samples, dtype=torch.bool, device=base.device)
    sys_mask[: matches.shape[0]] = matches
    if task.level == "atom":
        sid = batch.sample_id.clamp(min=0)
        return sys_mask[sid] & base
    if "stress" in task.name:
        return sys_mask.view(num_samples, -1).expand(base.shape) & base
    return sys_mask & base


def _metric_mask(
    batch,
    task,
    dataset_name: str | None = None,
    eval_group: str | None = None,
) -> torch.Tensor:
    """Per-(label, task) output mask (eager-only): finite-target mask ∧ optional
    per-sample label filter. ``eval_group`` (per-split ``batch.eval_group``) wins
    over ``dataset_name`` (base ``batch.dataset_name``) when both set."""
    base = _task_finite_mask(batch, task)
    # Atom-level padding is pre-filled with finite 0.0, so fold in ``atom_mask``
    # to exclude padding (forces preds aren't atom-masked, so padding would
    # otherwise leak into logged force metrics).
    if task.level == "atom":
        base = base & batch.atom_mask
    if eval_group is not None:
        return _apply_per_sample_filter(batch, task, base, list(batch.eval_group), eval_group)
    if dataset_name is None:
        return base
    return _apply_per_sample_filter(batch, task, base, list(batch.dataset_name), dataset_name)


def compute_loss(
    model,
    predictions: dict,
    batch,
    nonfinite: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Per-task loss over a packed batch; each stacked group runs one batched pass
    emitting all its per-task losses (routing from the head's ``slot_specs``). ``nonfinite``: filled with each task's count of
    non-finite predictions on supervised entries (:meth:`GroupLoss.forward`)."""
    batch_size = batch.sample_mask.sum()
    if dist_utils.is_initialized():
        # One collective for the energy / stress per-sample denominator of every group (BatchedLoss.forward reads it).
        batch_size._chi_global = dist_utils.all_reduce(batch_size)

    loss_dict: dict[str, torch.Tensor] = {}
    stacks = predictions.get("__stacks__", {}) or {}
    for head_name, stacked in stacks.items():
        loss_dict.update(model.group_losses[head_name](stacked, batch, batch_size, nonfinite))
    return loss_dict


def _denormalized_routed(model, group, predictions, batch, cache: dict):
    """Group-wide ``denormalize`` + route, memoized on the per-batch ``cache``.

    The denorm/undo is identical across a batch's O(tasks × labels)
    ``compute_metrics`` calls. Entries revalidate by identity, so a swapped
    ``__stacks__`` entry or different batch can't serve a stale denorm.
    """
    head_name = next(n for n, h in model.heads.items() if h is group)
    stacked = predictions["__stacks__"][head_name]
    entry = cache.get(head_name)
    if entry is not None and entry[0] is stacked and entry[1] is batch:
        return entry[2]
    routed = group.route_predictions(group.denormalize(stacked, batch))
    cache[head_name] = (stacked, batch, routed)
    return routed


def compute_metrics(
    model,
    task,
    predictions: dict,
    batch,
    dataset_name: str | None = None,
    eval_group: str | None = None,
    cache: dict | None = None,
) -> dict[str, Metrics]:
    """Per-task metric aggregation.

    Predictions are denormalized via the owning group's ``denormalize`` + router,
    then masked (finite target ∧ optional label filter). ``eval_group`` wins over
    ``dataset_name`` when both set.

    ``cache`` memoizes denorm+route across ONE batch's (task, label) grid (pass a
    fresh dict per batch). When ``None``, a sidecar dict on ``predictions``
    (``"__denorm_cache__"``) is used.
    """
    output_mask = _metric_mask(batch, task, dataset_name, eval_group)
    group = getattr(model, "_stacked_task_to_group", {}).get(task.name)  # None: a task with no owning group

    sid = batch.sample_id.clamp(min=0)
    atom_natoms = batch.natoms[sid]  # (P, N)

    # ``target_mask`` indexes target/pred; differs from ``output_mask`` for stress.
    target_mask = output_mask
    if task.level == "atom":
        # Atom-level metrics follow the force loss: atoms fixed in the reference DFT are skipped.
        output_mask = output_mask & (batch.fixed == 0)
        target_mask = output_mask
        natoms_masked = atom_natoms[output_mask]
        output_size = int(natoms_masked.numel())
    elif "stress" in task.name:
        # Stress is per-sample Voigt-6. Index by the PER-SAMPLE mask (all 6
        # components finite) to keep ``(S_valid, 6)`` — a full ``(S, 6)`` mask
        # flattens to ``(6*S_valid,)``, breaking ``rmse``'s ``sum(dim=-1)`` and
        # natoms alignment.
        target_mask = output_mask.all(dim=1)
        natoms_masked = batch.natoms[target_mask]
        output_size = int(target_mask.sum().item())
    else:
        natoms_masked = batch.natoms[output_mask]
        output_size = int(output_mask.sum().item())

    if output_size == 0:
        return {metric_name: Metrics() for metric_name in task.metrics}

    target_masked = batch[task.name][target_mask]
    if group is not None:
        if cache is None:
            cache = predictions.setdefault("__denorm_cache__", {}) if isinstance(predictions, dict) else {}
        routed = _denormalized_routed(model, group, predictions, batch, cache)
        pred = routed[task.name][task.property]
    else:
        # No clone: the boolean index below copies, nothing downstream mutates it.
        pred = predictions[task.name][task.property]
    pred_masked = pred[target_mask]

    if target_masked.shape != pred_masked.shape:
        raise ValueError(f"shape mismatch for {task} target: target: {target_masked.shape}, pred: {pred_masked.shape}")

    target_dict = {task.property: target_masked, "natoms": natoms_masked}
    pred_dict = {task.property: pred_masked}

    metrics: dict[str, Metrics] = {}
    for metric_name in task.metrics:
        metric_fn = get_metrics_fn(metric_name)
        metrics[metric_name] = metric_fn(pred_dict, target_dict, key=task.property)
    return metrics


__all__ = [
    "Metrics",
    "compute_loss",
    "compute_metrics",
    "get_metrics_fn",
]
