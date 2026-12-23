# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``training_fn`` for driving a Chi model through the toolkit's TrainingStrategy."""

from __future__ import annotations

from typing import Any

import torch

from chi.trainers.toolkit.losses import loss_prediction_key
from chi.trainers.toolkit.nonfinite import record as record_nonfinite
from chi.trainers.toolkit.step_graph import prepare as prepare_step_graph
from chi.trainers.toolkit.step_graph import recover as recover_step_graph
from chi.trainers.toolkit.step_graph import train_step_of


__all__ = ["make_capturing_training_fn", "chi_training_fn", "chi_validation_fn", "set_validation_zero_losses"]

# Pass-through loss components the TRAIN step adds that validation has no value for (the distillation hidden term: no teacher in
# validation, the multi-process trainer reports the supervised total there): validated as exact zeros so the composed loss sees every key.
_VALIDATION_ZERO_LOSSES: tuple[str, ...] = ()


def set_validation_zero_losses(tasks: tuple[str, ...]) -> None:
    global _VALIDATION_ZERO_LOSSES
    _VALIDATION_ZERO_LOSSES = tuple(tasks)


def _with_extra_terms(model: Any, out: dict, batch: Any, losses: dict) -> dict[str, torch.Tensor]:
    """The loss keys of the step (``loss/<task>``)."""
    return {loss_prediction_key(task): value for task, value in losses.items()}


def chi_training_fn(model: Any, batch: Any) -> dict[str, torch.Tensor]:
    """Forward + internal loss in one compiled region.

    Calls ``model(batch, mode="train")`` (the lazily-compiled
    ``forward + compute_loss`` region) and flattens the per-task loss dict under
    ``loss/<task>`` for the ``ChiTaskLoss`` identity components. Only loss scalars
    are returned — stacked tensors / node reps stay out so hooks never retain them
    past the step.
    """
    # profiler stage range (a no-op without an active profiler): forward + energy backward + loss of the step; the
    # toolkit's loss.backward and Optimizer.step# follow, so a trace splits into forward / force double backward / optimizer
    step = train_step_of(model)
    with torch.profiler.record_function("chi::forward_and_loss"):
        try:
            out = prepare_step_graph(model, step, batch)(
                batch
            )  # direct heads: this step's (graphed or plain) train forward
        except RuntimeError as exc:  # a cudagraph recording failure: rerun this step on the plain compiled region
            if not recover_step_graph(model, exc):
                raise
            out = prepare_step_graph(model, step, batch)(batch)
    losses = out.get("loss") if isinstance(out, dict) else None
    if not losses:
        raise RuntimeError(
            "model(batch, mode='train') returned no per-task losses under "
            "out['loss']; training requires at least one stacked head "
            "task."
        )
    record_nonfinite(out)  # the step's non-finite prediction counts, for the training loop's guard (device tensors)
    return _with_extra_terms(model, out, batch, losses)


def chi_validation_fn(model: Any, batch: Any) -> dict[str, Any]:
    """Validation forward: loss keys PLUS the full predictions dict.

    The identity-loss components read only ``loss/<task>`` (so validation loss
    matches training exactly); the extra entries feed ``model.compute_metrics``.
    """
    with torch.profiler.record_function("chi::val_forward_and_loss"):
        out = model(batch, mode="train")  # validation: the plain region, never the graphs
    losses = out.get("loss") if isinstance(out, dict) else None
    if not losses:
        raise RuntimeError(
            "model(batch, mode='train') returned no per-task losses under out['loss'] during validation."
        )
    merged = dict(out)
    merged.update({loss_prediction_key(task): value for task, value in losses.items()})
    if _VALIDATION_ZERO_LOSSES:
        ref = next(iter(losses.values()))
        for task in _VALIDATION_ZERO_LOSSES:
            merged.setdefault(loss_prediction_key(task), torch.zeros((), dtype=ref.dtype, device=ref.device))
    return merged


def make_capturing_training_fn(recorder: Any):
    """``chi_training_fn`` variant that side-channels train predictions.

    The toolkit's ``TrainContext`` never carries the training_fn output, so this
    seam hands the full ``out`` dict + batch to the ``TrainMetricsRecorder`` (the
    wandb hook computes on log steps only) before stripping to the loss keys.
    """

    def training_fn(model: Any, batch: Any) -> dict[str, torch.Tensor]:
        step = train_step_of(model)
        with torch.profiler.record_function("chi::forward_and_loss"):
            try:
                out = prepare_step_graph(model, step, batch)(batch)
            except RuntimeError as exc:
                if not recover_step_graph(model, exc):
                    raise
                out = prepare_step_graph(model, step, batch)(batch)
        losses = out.get("loss") if isinstance(out, dict) else None
        if not losses:
            raise RuntimeError(
                "model(batch, mode='train') returned no per-task losses under "
                "out['loss']; training requires at least one stacked head "
                "task."
            )
        recorder.capture(out, batch)
        record_nonfinite(out)
        return _with_extra_terms(model, out, batch, losses)

    return training_fn
