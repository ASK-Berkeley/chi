# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pass-through loss components bridging the model's stacked losses into the toolkit's
``ComposedLossFunction``.

The model computes its own per-task losses inside the compiled forward
(coefficients, normalizers, masking, the ``(K,)`` all-reduce all in
``BatchedLoss``), but the toolkit routes loss through ``TrainingStrategy.loss_fn``.
The bridge is one ``ChiTaskLoss`` identity component per task: the training_fn
copies each precomputed scalar under ``loss/<task>`` and the component returns it
untouched, so the toolkit total is exactly ``sum(out["loss"].values())`` while
per-component diagnostics still surface every task.

Built with ``normalize_weights=False`` and unit weights: per-task coefficients are
already applied in ``BatchedLoss``, so re-weighting here would double-scale.
"""

from __future__ import annotations

from typing import Any

import torch
from nvalchemi.training.losses import (
    BaseLossFunction,
    ComposedLossFunction,
    ReductionContext,
)


__all__ = [
    "LOSS_KEY_PREFIX",
    "ChiTaskLoss",
    "build_stacked_loss_fn",
    "loss_prediction_key",
    "stacked_task_names",
]

LOSS_KEY_PREFIX = "loss/"


def loss_prediction_key(task: str) -> str:
    """Predictions-dict key carrying the precomputed loss for ``task``."""
    return f"{LOSS_KEY_PREFIX}{task}"


class ChiTaskLoss(BaseLossFunction):
    """Identity pass-through for one per-task loss.

    The "prediction" is already a scalar loss (``out["loss"][task]``), so every
    template hook is a no-op: ``validate`` skips the shape check, ``mask``/
    ``reduce`` bypass the validity-weighted mean (which would wrongly divide the
    scalar by the mask size).

    ``target_key`` must name an attribute on every batch (``ComposedLossFunction``
    does ``getattr(batch, target_key)`` with no fallback); ``cell`` exists on both
    ``ChiBatch`` and the toolkit ``Batch``.

    Args:
        task: Task name; the prediction key is ``loss/<task>``.
        target_key: Existing batch attribute for target routing. Default ``"cell"``.
    """

    requires_eval_grad = False

    def __init__(self, *, task: str, target_key: str = "cell") -> None:
        super().__init__()
        self.task = task
        self.prediction_key = loss_prediction_key(task)
        self.target_key = target_key

    def validate(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """No-op: pred is a scalar loss; the routed target is unused."""

    def mask(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ctx: ReductionContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """All-true mask shaped like ``pred`` (not ``target``)."""
        return torch.ones_like(pred, dtype=torch.bool)

    def compute_residual(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return the precomputed scalar loss unchanged."""
        return pred

    def reduce(
        self,
        residual: torch.Tensor,
        valid: torch.Tensor,
        ctx: ReductionContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Identity reduction; ``residual`` is already the scalar loss."""
        return residual

    def extra_repr(self) -> str:
        return f"task={self.task!r}, target_key={self.target_key!r}"


def stacked_task_names(model: Any) -> tuple[str, ...]:
    """Every task name across the model's stacked head groups.

    Iterates heads/slots/branches in ``compute_losses`` key order.
    """
    names: list[str] = []
    students = getattr(model, "students", None)
    if students is not None:  # multi-student composite: "<student>/<task>"
        return tuple(f"{n}/{t}" for n, s in students.items() for t in stacked_task_names(s))
    for head_name in sorted(model.heads.keys()):
        head = model.heads[head_name]
        for slot in getattr(head, "slot_specs", ()):
            for attr in ("energy_task", "forces_task", "stress_task"):
                task = getattr(slot, attr, None)
                if task:
                    names.append(task)
    if not names:
        raise ValueError("Model has no stacked head tasks; cannot build a pass-through loss function.")
    return tuple(names)


def build_stacked_loss_fn(
    model: Any,
    *,
    target_key: str = "cell",
    extra_tasks: tuple[str, ...] = (),
) -> ComposedLossFunction:
    """One ``ChiTaskLoss`` per stacked task (plus ``extra_tasks``, e.g. the distillation ``distill_hidden`` term the
    training_fn adds under ``loss/<task>``), summed with unit weights."""
    tasks = (*stacked_task_names(model), *extra_tasks)
    return ComposedLossFunction(
        [ChiTaskLoss(task=task, target_key=target_key) for task in tasks],
        weights=[1.0] * len(tasks),
        normalize_weights=False,
    )
