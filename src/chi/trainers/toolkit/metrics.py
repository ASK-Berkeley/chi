# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validation task-metrics accumulation for the toolkit trainer.

Per batch ``collect_default_metric_tensors`` calls ``model.compute_metrics`` for
every supervised task and packs each metric into a DP-reducible ``(total, numel)``
tensor; this module accumulates those across one validation pass, and at
AFTER_VALIDATION the wandb hook drains them via a stacked SUM all-reduce into
``val/{task}_{metric}``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from chi.trainers.shared.features import collect_default_metric_tensors


__all__ = ["TrainMetricsRecorder", "ValidationMetricsAccumulator"]


def collect_metric_tensors(model: Any, predictions: Any, batch: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
    """``collect_default_metric_tensors`` for one model, or per student for a multi-student composite
    (``predictions["students"][name]``; keys prefixed ``<name>/``)."""
    students = getattr(getattr(model, "module", model), "students", None)
    if students is None:
        return collect_default_metric_tensors(model, predictions, batch, **kwargs)
    out: dict[str, torch.Tensor] = {}
    for name, student in students.items():
        tensors = collect_default_metric_tensors(student, predictions["students"][name], batch, **kwargs)
        out.update({f"{name}/{k}": v for k, v in tensors.items()})
    return out


def _is_padding_duplicate(batch: Any) -> bool:
    """True when the sampler marked ``batch`` a rank-equalizing wrap duplicate.

    ``ToolkitBatchSampler`` (``drop_last=False``) repeats the epoch's first batches
    so every rank yields the same count; accumulators skip them so full-validation
    metrics count each global batch once.
    """
    meta = getattr(batch, "meta", None)
    return bool(meta.get("is_padding_duplicate", False)) if isinstance(meta, dict) else False


class ValidationMetricsAccumulator:
    """``ValidationConfig.batch_callback`` summing per-metric ``(total, numel)``
    tensors over one validation pass.

    Wrap-padding duplicate batches contribute only their KEYS (zeros), never values
    — each global batch counts once, while the drain-side stacked all-reduce keeps
    a DP-identical key set even on an all-padding rank. ``drain()`` returns and
    clears the sums.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self._sums: dict[str, torch.Tensor] = {}
        # val samples the val collate dropped (pack overflow, a non-finite position / cell), wrap duplicates excluded
        self._dropped = 0

    def __call__(self, *, batch: Any, predictions: Any, **kwargs: Any) -> None:
        tensors = collect_metric_tensors(self.model, predictions, batch)
        if _is_padding_duplicate(batch):
            tensors = {name: torch.zeros_like(value) for name, value in tensors.items()}
        else:
            meta = getattr(batch, "meta", None)
            if isinstance(meta, dict):
                self._dropped += int(meta.get("num_samples_dropped", 0) or 0) + int(
                    meta.get("num_samples_dropped_nonfinite", 0) or 0
                )
        for name, value in tensors.items():
            if name in self._sums:
                self._sums[name] = self._sums[name] + value
            else:
                self._sums[name] = value.clone()

    def drain(self) -> dict[str, torch.Tensor]:
        """Return the per-key ``(total, numel)`` sums and clear state.

        The clear is load-bearing: the accumulator lives the whole run, so without
        it each pass would re-report the previous pass's sums.
        """
        sums = self._sums
        self._sums = {}
        return sums

    def drain_dropped(self) -> int:
        """This rank's dropped val samples since the last drain (the hook DP-sums it), then reset."""
        dropped, self._dropped = self._dropped, 0
        return dropped


def _detach_tree(obj: Any) -> Any:
    """Detach every tensor in a (possibly nested) predictions mapping.

    The capture outlives the training step; graph-attached tensors would keep the
    autograd graph alive into the next step. Handles the dataclass values the train
    output carries (``StackedPredictions``).
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, dict):
        return {k: _detach_tree(v) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(
            obj, **{f.name: _detach_tree(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        )
    return obj


class TrainMetricsRecorder:
    """Physical train metrics (``train/{ds}/{task}_{metric}``), multi-process trainer parity.

    The toolkit's hooks never see the training_fn output, so this is a
    side-channel: the training fn ``capture``s each microbatch's (predictions,
    batch) (detach, no metric math) and the wandb hook ``collect``s on log steps
    only, paying ``compute_metrics``'s host syncs at the multi-process trainer's cadence. Under grad
    accumulation only the step's LAST microbatch is sampled (multi-process trainer sums all;
    identical when ``num_microbatches=1``).

    ``collect`` forces the per-dataset branch (``allow_per_split=False``): train
    batches carry train-split ``eval_group`` labels outside the val grid, so it
    emits per-dataset ``{ds}/{task}_{metric}`` keys (absent → ``(0, 0)``) that keep
    the stacked all-reduce DP-symmetric.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self._last: tuple[Any, Any] | None = None

    def capture(self, predictions: Any, batch: Any) -> None:
        # node_reps (P, N, H) is the one large tensor metrics never read; drop it
        # (else retained a whole step), detach the rest.
        slim = dict(predictions) if isinstance(predictions, dict) else predictions
        if isinstance(slim, dict):
            slim.pop("node_reps", None)
            if isinstance(slim.get("students"), dict):  # multi-student: each student's own output
                slim["students"] = {
                    n: {k: v for k, v in o.items() if k != "node_reps"} if isinstance(o, dict) else o
                    for n, o in slim["students"].items()
                }
        self._last = (_detach_tree(slim), batch)

    def collect(self) -> dict[str, torch.Tensor]:
        """Compute the captured microbatch's ``(total, numel)`` metric sums.

        Clears the capture either way so predictions/batch never outlive the flush.
        """
        last, self._last = self._last, None
        if last is None:
            return {}
        predictions, batch = last
        with torch.no_grad():
            # Per-dataset branch: train eval_group labels lie outside the val grid;
            # the multi-process trainer's train keys are per-dataset.
            return collect_metric_tensors(self.model, predictions, batch, allow_per_split=False)
