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

"""Trainer-agnostic training features shared by both entry points.

``GradientSpikeSkipper`` (DP-consistent inputs required) and
``collect_default_metric_tensors`` (per-task metrics as DP-reducible
``(total, numel)`` tensors). Torch-only: no multi-process-trainer imports, no nvalchemi.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch

from chi.config.runconfig import derive_eval_group_map, derive_task_metadata, get_active_run_config


__all__ = [
    "DeviceGradSpikeSkipper",
    "GradientSpikeSkipper",
    "McoreTask",
    "collect_default_metric_tensors",
    "spike_skipper_kwargs",
    "task_eval_groups",
]


@dataclass
class McoreTask:
    """Minimal task object accepted by ``chi.trainers.toolkit.metrics_core.compute_metrics``."""

    name: str
    level: str
    property: str
    metrics: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    inference_only: bool = False


class GradientSpikeSkipper:
    """Merged gradient- and loss-spike detector (HF-compatible).

    A spike on either the clipped grad norm (``> grad_avg * factor``) or the loss
    (``> loss_avg * loss_factor``, when that arm is enabled) skips the step; both share
    one consecutive-skip counter and the run stops after ``max_consecutive`` skips.
    Inputs must be globally consistent across ranks. Spiking values never enter the
    history windows (would poison the means).
    """

    def __init__(
        self,
        *,
        window: int,
        factor: float,
        skip_steps: int,
        max_consecutive: int,
        loss_factor: float | None = None,
        loss_window: int | None = None,
        loss_skip_steps: int | None = None,
        force_skip_at: Iterable[int] = (),
    ) -> None:
        if window <= 0:
            raise ValueError("grad spike window must be positive")
        if factor <= 0:
            raise ValueError("grad spike factor must be positive")
        if loss_factor is not None and float(loss_factor) <= 0:
            raise ValueError("grad spike loss_factor must be positive (or null to disable the loss arm)")
        # Deterministic spike injection (training.hooks.grad_spike_skip.force_skip_at): these steps are spikes,
        # whatever the history -- the parity A/Bs force the same skips on both trainers.
        self.force_skip_at = frozenset(int(x) for x in force_skip_at)
        self.window = window
        self.factor = factor
        self.skip_steps = skip_steps
        self.max_consecutive = max_consecutive
        self.loss_factor = None if loss_factor is None else float(loss_factor)
        self.loss_window = int(loss_window) if loss_window else window
        self.loss_skip_steps = int(loss_skip_steps) if loss_skip_steps is not None else skip_steps
        self.grad_history: list[float] = []
        self.loss_history: list[float] = []
        self.consecutive = 0

    def _spike(self, reason: str, step: int) -> tuple[bool, str]:
        self.consecutive += 1
        msg = f"{reason}; skipping optimizer step ({self.consecutive}/{self.max_consecutive})"
        if self.consecutive >= self.max_consecutive:
            raise RuntimeError(f"Training stopped due to consecutive spikes: {msg}")
        return True, msg

    def check(
        self,
        grad_norm: float | torch.Tensor | None,
        loss: float | torch.Tensor | None,
        step: int,
    ) -> tuple[bool, str]:
        if int(step) in self.force_skip_at:
            return self._spike(f"forced skip at step {step} (force_skip_at)", step)
        grad_norm_val = None if grad_norm is None else float(grad_norm)
        # Non-finite grad: skip immediately, never enter history.
        if grad_norm_val is not None and not math.isfinite(grad_norm_val):
            return self._spike(f"non-finite gradient at step {step}: grad_norm={grad_norm_val!r}", step)

        # Gradient arm.
        grad_spike = False
        grad_avg = 0.0
        if grad_norm_val is not None and step >= self.skip_steps and len(self.grad_history) >= self.window:
            grad_avg = sum(self.grad_history) / len(self.grad_history)
            grad_spike = grad_norm_val > grad_avg * self.factor

        # Loss arm (optional); non-finite loss is a spike.
        loss_val: float | None = None if loss is None else float(loss)
        loss_spike = False
        loss_avg = 0.0
        loss_nonfinite = False
        if self.loss_factor is not None and loss_val is not None:
            if not math.isfinite(loss_val):
                loss_spike = True
                loss_nonfinite = True
                loss_val = None  # don't append a poisoned value
            elif step >= self.loss_skip_steps and len(self.loss_history) >= self.loss_window:
                loss_avg = sum(self.loss_history) / len(self.loss_history)
                loss_spike = loss_val > loss_avg * self.loss_factor

        if grad_spike or loss_spike:
            parts: list[str] = []
            if grad_spike:
                parts.append(
                    f"grad_norm={grad_norm_val:.6g}, grad_avg={grad_avg:.6g}, "
                    f"grad_ratio={grad_norm_val / max(grad_avg, 1.0e-12):.3f}"
                )
            if loss_nonfinite:
                parts.append("loss=non-finite")
            elif loss_spike:
                parts.append(
                    f"loss={loss_val:.6g}, loss_avg={loss_avg:.6g}, loss_ratio={loss_val / max(loss_avg, 1.0e-12):.3f}"
                )
            kind = "gradient" if grad_spike else "loss"
            return self._spike(f"{kind} spike at step {step}: " + "; ".join(parts), step)

        # No spike: reset the streak and extend both history windows.
        self.consecutive = 0
        if grad_norm_val is not None:
            self.grad_history.append(grad_norm_val)
            if len(self.grad_history) > self.window:
                self.grad_history.pop(0)
        if self.loss_factor is not None and loss_val is not None:
            self.loss_history.append(loss_val)
            if len(self.loss_history) > self.loss_window:
                self.loss_history.pop(0)
        return False, ""


class DeviceGradSpikeSkipper:
    """``GradientSpikeSkipper`` decided ON THE DEVICE (gradient arm + optional loss arm).

    Same rules, no host read. Gradient arm: a step is a spike when its grad norm is
    non-finite, or when ``step >= skip_steps``, the history holds ``window`` values and
    ``norm > mean(history) * factor``. Loss arm (``loss_factor`` set): a non-finite loss is
    a spike, and so is ``loss > mean(loss_history) * loss_factor`` once
    ``step >= loss_skip_steps`` and ``loss_window`` values are held. Spikes never enter
    either history and bump the shared consecutive counter; a clean step resets the
    counter and pushes its norm (and finite loss) into ring buffers of the last ``window``
    / ``loss_window`` values. Everything lives in device tensors, so the decision can gate
    the optimizer kernel (TE FusedAdam's capturable no-op flag) while the host runs ahead;
    the host learns the outcome one step late from a pinned copy
    (the multi-process trainer async step boundary), which is when ``max_consecutive`` is enforced.

    ``check`` returns the skip flag as a ``(1,)`` float32 tensor (1.0 = skip).
    """

    def __init__(
        self,
        *,
        window: int,
        factor: float,
        skip_steps: int,
        max_consecutive: int,
        device: torch.device | str,
        loss_factor: float | None = None,
        loss_window: int | None = None,
        loss_skip_steps: int | None = None,
        force_skip_at: Iterable[int] = (),
    ) -> None:
        if window <= 0:
            raise ValueError("grad spike window must be positive")
        if factor <= 0:
            raise ValueError("grad spike factor must be positive")
        if loss_factor is not None and float(loss_factor) <= 0:
            raise ValueError("grad spike loss_factor must be positive (or null to disable the loss arm)")
        # As GradientSpikeSkipper: a listed step is a spike. Compared with the host int ``step``, so no sync and
        # graph-safe.
        self.force_skip_at = frozenset(int(x) for x in force_skip_at)
        self.window = int(window)
        self.factor = float(factor)
        self.skip_steps = int(skip_steps)
        self.max_consecutive = int(max_consecutive)
        self.loss_factor = None if loss_factor is None else float(loss_factor)
        self.loss_window = int(loss_window) if loss_window else self.window
        self.loss_skip_steps = int(loss_skip_steps) if loss_skip_steps is not None else self.skip_steps
        dev = torch.device(device)
        self.history = torch.zeros(self.window, dtype=torch.float32, device=dev)
        self.count = torch.zeros((), dtype=torch.long, device=dev)  # valid history entries
        self.write_idx = torch.zeros((), dtype=torch.long, device=dev)  # ring write position
        self.loss_history = torch.zeros(self.loss_window, dtype=torch.float32, device=dev)
        self.loss_count = torch.zeros((), dtype=torch.long, device=dev)
        self.loss_write_idx = torch.zeros((), dtype=torch.long, device=dev)
        self.consecutive = torch.zeros((), dtype=torch.long, device=dev)
        # Published by check(): the running means the last decision was made against.
        self.last_mean = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.last_loss_mean = torch.zeros((1,), dtype=torch.float32, device=dev)

    @staticmethod
    def _ring_push(
        history: torch.Tensor, write_idx: torch.Tensor, count: torch.Tensor, value: torch.Tensor, keep: torch.Tensor
    ) -> None:
        """Write ``value`` at ``write_idx`` and advance, only where ``keep`` (0-dim bool).

        The index goes in as a 1-D tensor (``index_select`` / ``index_copy_``): indexing
        with a 0-dim integer CUDA tensor makes PyTorch read it back as a Python int, i.e.
        a device sync -- exactly the boundary wait this class exists to remove.
        """
        idx = write_idx.reshape(1)
        current = history.index_select(0, idx)
        history.index_copy_(0, idx, torch.where(keep.reshape(1), value.reshape(1), current))
        advance = keep.to(torch.long)
        write_idx.copy_((write_idx + advance) % history.numel())
        count.copy_(torch.clamp(count + advance, max=history.numel()))

    @torch.no_grad()
    def check(self, grad_norm: torch.Tensor, loss: torch.Tensor | None, step: int) -> torch.Tensor:
        """Decide + update state for one step.

        ``grad_norm`` a 1-element device tensor; ``loss`` a 1-element device tensor (the
        global-mean step loss) or ``None`` when the loss arm is off / nothing was recorded.
        """
        norm = grad_norm.reshape(1).to(torch.float32)
        finite = torch.isfinite(norm)
        mean = self.history.sum().reshape(1) / torch.clamp(self.count.to(torch.float32), min=1.0)
        self.last_mean.copy_(mean)
        spike = ~finite
        if int(step) >= self.skip_steps:
            spike = spike | ((self.count >= self.window) & (norm > mean * self.factor))
        loss_v: torch.Tensor | None = None
        if self.loss_factor is not None and loss is not None:
            loss_v = loss.reshape(1).to(torch.float32)
            loss_finite = torch.isfinite(loss_v)
            loss_mean = self.loss_history.sum().reshape(1) / torch.clamp(self.loss_count.to(torch.float32), min=1.0)
            self.last_loss_mean.copy_(loss_mean)
            loss_spike = ~loss_finite
            if int(step) >= self.loss_skip_steps:
                loss_spike = loss_spike | (
                    (self.loss_count >= self.loss_window) & (loss_v > loss_mean * self.loss_factor)
                )
            spike = spike | loss_spike
        if int(step) in self.force_skip_at:
            spike = torch.ones_like(spike)
        keep = (~spike).reshape(())  # clean step: extend the histories, reset the streak
        self._ring_push(self.history, self.write_idx, self.count, norm.reshape(()), keep)
        if loss_v is not None:
            self._ring_push(self.loss_history, self.loss_write_idx, self.loss_count, loss_v.reshape(()), keep)
        self.consecutive.copy_(
            torch.where(spike.reshape(()), self.consecutive + 1, torch.zeros_like(self.consecutive))
        )
        return spike.to(torch.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "history": self.history.detach().cpu(),
            "count": int(self.count.item()),
            "write_idx": int(self.write_idx.item()),
            "loss_history": self.loss_history.detach().cpu(),
            "loss_count": int(self.loss_count.item()),
            "loss_write_idx": int(self.loss_write_idx.item()),
            "consecutive": int(self.consecutive.item()),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for hist_name, count_name, idx_name in (
            ("history", "count", "write_idx"),
            ("loss_history", "loss_count", "loss_write_idx"),
        ):
            if hist_name not in state:
                continue
            target = getattr(self, hist_name)
            hist = state[hist_name].to(target.device, torch.float32)
            n = min(hist.numel(), target.numel())
            target.zero_()
            target[:n] = hist[:n]
            getattr(self, count_name).fill_(min(int(state[count_name]), target.numel()))
            getattr(self, idx_name).fill_(int(state[idx_name]) % target.numel())
        self.consecutive.fill_(int(state["consecutive"]))

    def load_host_state(self, grad_history: list[float], loss_history: list[float], consecutive: int) -> None:
        """Seed the ring buffers from a host ``GradientSpikeSkipper``'s state (its lists, oldest first).

        The migration of a toolkit checkpoint written before the device skipper: the last ``window`` (``loss_window``)
        values fill slots ``0..k-1`` and the write position is ``k mod window``, so the next push overwrites the
        oldest value once the buffer is full -- the host list's FIFO order.
        """
        for hist_name, count_name, idx_name, values in (
            ("history", "count", "write_idx", list(grad_history)),
            ("loss_history", "loss_count", "loss_write_idx", list(loss_history)),
        ):
            target = getattr(self, hist_name)
            values = values[-target.numel() :]
            target.zero_()
            if values:
                target[: len(values)] = torch.tensor(values, dtype=torch.float32, device=target.device)
            getattr(self, count_name).fill_(len(values))
            getattr(self, idx_name).fill_(len(values) % target.numel())
        self.consecutive.fill_(int(consecutive))


def spike_skipper_kwargs(cfg: Any) -> dict[str, Any]:
    """The skipper constructor arguments of ``training.hooks.grad_spike_skip``, shared by every skipper both
    trainers build (host, the multi-process trainer async boundary's device skipper, the toolkit's device skipper)."""
    get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: getattr(cfg, k, d))
    return {
        "window": int(get("window")),
        "factor": float(get("factor")),
        "skip_steps": int(get("skip_steps")),
        "max_consecutive": int(get("max_consecutive")),
        "loss_factor": get("loss_factor"),
        "loss_window": get("loss_window"),
        "loss_skip_steps": get("loss_skip_steps"),
        "force_skip_at": [int(x) for x in (get("force_skip_at") or [])],
    }


# Single-slot cache: (active run config, fallback metric names) -> task list. The
# supervision tree is static once the run config is installed, and
# ``derive_task_metadata``'s OmegaConf traversal is too slow to repeat per validation
# batch. Holding the config reference keeps the ``is`` check sound.
_TASK_CACHE: tuple[Any, tuple[str, ...], list[McoreTask]] | None = None


def _metric_tasks_from_supervision(metric_names: list[str]) -> list[McoreTask]:
    """Derive the per-supervision-output ``McoreTask`` list once.

    Per-output ``metrics: [...]`` from the supervision YAML wins; the global
    ``hooks.metrics.names`` list is a fallback when it's empty. Cached per (active run
    config, fallback names).
    """

    global _TASK_CACHE
    cfg = get_active_run_config()
    names = tuple(metric_names)
    if _TASK_CACHE is not None and _TASK_CACHE[0] is cfg and _TASK_CACHE[1] == names:
        return _TASK_CACHE[2]
    tasks = [
        McoreTask(
            name=t["name"],
            level=t["level"],
            property=t["property"],
            metrics=t["metrics"] or list(metric_names),
            datasets=t["datasets"],
            inference_only=t["inference_only"],
        )
        for t in derive_task_metadata(cfg.supervision)
    ]
    _TASK_CACHE = (cfg, names, tasks)
    return tasks


# Single-slot cache: active run config -> {task name -> sorted eval-group list}.
# The grid is the full config grid (not per-batch), so every rank enumerates the
# SAME (eval_group, task, metric) keys — the wandb stacked all-reduce needs
# DP-identical key sets.
_EVAL_GROUP_CACHE: tuple[Any, dict[str, list[str]]] | None = None


def task_eval_groups(task: McoreTask) -> list[str]:
    """Sorted ``"{dataset}_{split}"`` eval-group labels owned by ``task``.

    From the val mixture, filtered to ``task.datasets``. Built from static config (not
    any batch) so the key set is identical on every rank.
    """
    global _EVAL_GROUP_CACHE
    cfg = get_active_run_config()
    if _EVAL_GROUP_CACHE is None or _EVAL_GROUP_CACHE[0] is not cfg:
        # base -> labels from the mixture entries (labels are a flat underscore join,
        # not parseable back into dataset + split).
        _EVAL_GROUP_CACHE = (cfg, derive_eval_group_map(cfg, split="val"))
    by_base = _EVAL_GROUP_CACHE[1]
    return sorted({grp for ds in task.datasets for grp in by_base.get(ds, [])})


def collect_default_metric_tensors(
    model: Any,
    predictions: dict[str, Any],
    batch: Any,
    *,
    allow_per_split: bool = True,
) -> dict[str, torch.Tensor]:
    metrics_cfg = get_active_run_config().training.hooks.metrics
    if not metrics_cfg.enabled:
        return {}
    metric_names = [name.strip() for name in metrics_cfg.names if name.strip()]
    if not metric_names:
        return {}
    tasks = _metric_tasks_from_supervision(metric_names)
    # Per-split keying is opt-in AND needs the datapath's per-sample
    # meta["eval_group"] label; either off -> aggregate keys.
    # ``allow_per_split=False`` forces the per-dataset branch: TRAIN batches are labelled
    # too, but their "{ds}_train" labels are outside the val grid.
    eval_groups = getattr(batch, "eval_group", None)
    per_split = allow_per_split and bool(metrics_cfg.get("per_split", False)) and eval_groups is not None
    # Per-sub-dataset breakdown: per-LoT aggregate plus one key per dataset in each task's
    # group. Off when per_split is on or the batch has no ``dataset_name`` sidecar. Absent
    # datasets emit (0, 0) so the key set stays identical across microbatches / DP ranks.
    per_dataset = bool(metrics_cfg.get("per_dataset", True)) and not per_split
    # One denormalize+route per stacked group per batch: ``compute_metrics`` memoizes the
    # group-wide denorm on this per-batch sidecar and the metric grid below re-reads it.
    # Installed FRESH per pass so it never carries a stale entry across batches.
    if isinstance(predictions, dict):
        predictions["__denorm_cache__"] = {}
    present: set[str] = set()
    if per_dataset:
        ds_names = getattr(batch, "dataset_name", None)
        if ds_names is None:
            per_dataset = False  # no dataset_name sidecar -> per-LoT only
        else:
            present = set(ds_names)
    names: list[str] = []
    values: list[float] = []
    for task in tasks:
        if task.name not in predictions:
            continue
        if per_split:
            # One (total, numel) per (eval_group, task, metric). Key shape
            # ``{label}/{task}_{metric}`` matches the multi-process trainer per-dataset breakdown so both
            # trainers' charts overlay. The eval-group set is the full CONFIG grid (not
            # this batch) so every rank emits the same keys; absent groups drop at
            # numel==0.
            for grp in task_eval_groups(task):
                metrics = model.compute_metrics(task, predictions, batch, eval_group=grp)
                for metric_name, metric in metrics.items():
                    names.append(f"{grp}/{task.name}_{metric_name}")
                    values.append(float(metric.total))
                    values.append(float(metric.numel))
        else:
            metrics = model.compute_metrics(
                task,
                predictions,
                batch,
                dataset_name=metrics_cfg.dataset_name,
            )
            for metric_name, metric in metrics.items():
                names.append(f"{task.name}_{metric_name}")
                values.append(float(metric.total))
                values.append(float(metric.numel))
            # Per-sub-dataset breakdown over the task's full group dataset list.
            if per_dataset:
                for ds in task.datasets:
                    if ds in present:
                        ds_metrics = model.compute_metrics(task, predictions, batch, dataset_name=ds)
                        for metric_name, metric in ds_metrics.items():
                            names.append(f"{ds}/{task.name}_{metric_name}")
                            values.append(float(metric.total))
                            values.append(float(metric.numel))
                    else:
                        for metric_name in task.metrics:
                            names.append(f"{ds}/{task.name}_{metric_name}")
                            values.append(0.0)
                            values.append(0.0)
    if not names:
        return {}
    # One packed H2D copy per batch. Each value is a (2,) [total, numel] view into the
    # shared buffer — consumers read/sum/clone, never mutate in place.
    device = next(model.parameters()).device
    packed = torch.tensor(values, dtype=torch.float32, device=device).view(-1, 2)
    return {name: packed[i] for i, name in enumerate(names)}
