# SPDX-License-Identifier: Apache-2.0
"""Non-finite predictions on supervised entries: the train step's per-task counts, handed from the training function to the
training loop's guard (:class:`chi.trainers.toolkit.hooks.nonfinite_hook.NonFinitePredictionHook`).

The loss turns a non-finite slot loss into 0 (``BatchedLoss.forward``'s ``nan_to_num``), so a slot whose predictions went NaN /
inf would otherwise train on silently. The counts are 0-dim int64 DEVICE tensors taken inside the train forward (they ride out of
a compiled or captured region as outputs, under ``out[NONFINITE_KEY]``); nothing here reads them on the host."""

from __future__ import annotations

from collections.abc import Mapping

import torch


__all__ = ["NONFINITE_KEY", "record", "take"]

NONFINITE_KEY = "nonfinite_predictions"

_pending: dict[str, torch.Tensor] | None = None


def record(out: Mapping) -> None:
    """Hold this step's counts (``out[NONFINITE_KEY]``; nothing when the output carries none) until the guard takes them."""
    global _pending
    counts = out.get(NONFINITE_KEY) if isinstance(out, Mapping) else None
    _pending = dict(counts) if counts else None


def take() -> dict[str, torch.Tensor] | None:
    """This step's counts, once (``None`` when the step recorded none)."""
    global _pending
    out, _pending = _pending, None
    return out
