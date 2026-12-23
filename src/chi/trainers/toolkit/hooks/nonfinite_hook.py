# SPDX-License-Identifier: Apache-2.0
"""The training loop's guard against non-finite predictions on supervised entries.

The loss zeroes a non-finite slot loss (``BatchedLoss.forward``'s ``nan_to_num``), so without this a slot whose predictions went
NaN / inf trains on with a silent zero loss. Each train step's per-task counts (:mod:`chi.trainers.toolkit.nonfinite`, device tensors taken
before that ``nan_to_num``) are accumulated ON THE DEVICE, together with the length of the current run of consecutive batches
with a nonzero count; the host reads them once per ``log_interval`` batches (one copy, plus one all-reduce across data-parallel
ranks), so a clean run adds no per-step host sync. Nonzero counts are logged by task. When the run of consecutive nonzero batches
reaches ``max_consecutive`` (the spike skipper's setting, read whether or not the skipper is enabled) the run stops with a
``RuntimeError`` -- at the first log boundary at or after that batch, so up to one ``log_interval`` late.
"""

from __future__ import annotations

import logging

import torch
from nvalchemi.hooks._context import TrainContext
from nvalchemi.training._stages import TrainingStage

from chi.trainers.shared import distributed as dist_utils
from chi.trainers.toolkit.nonfinite import take


__all__ = ["NonFinitePredictionHook"]

logger = logging.getLogger(__name__)


class NonFinitePredictionHook:
    """AFTER_BATCH: accumulate the step's non-finite prediction counts; at each ``log_interval`` log the nonzero ones and stop
    the run after ``max_consecutive`` consecutive batches with any."""

    frequency = 1
    stage = TrainingStage.AFTER_BATCH

    def __init__(self, max_consecutive: int, log_interval: int = 1, *, rank: int = 0) -> None:
        if int(max_consecutive) < 1:
            raise ValueError(f"max_consecutive must be >= 1, got {max_consecutive}")
        self.max_consecutive = int(max_consecutive)
        self.log_interval = max(1, int(log_interval))
        self.rank = rank
        self._tasks: list[str] | None = None
        self._window: torch.Tensor | None = None  # (T,) per-task counts since the last drain
        self._run: torch.Tensor | None = None  # () consecutive batches with a nonzero count, so far
        self._longest: torch.Tensor | None = None  # () the longest such run since the last drain
        self._batches = 0
        self._missing = 0  # train steps that recorded no counts (a forward without stacked heads)
        self._warned = False

    def _accumulate(self, counts: dict[str, torch.Tensor]) -> None:
        if self._tasks is None:
            self._tasks = sorted(counts)
        if sorted(counts) != self._tasks:
            raise RuntimeError(f"non-finite guard: the step's tasks changed: {sorted(counts)} vs {self._tasks}")
        vec = torch.stack([counts[t].to(torch.int64).reshape(()) for t in self._tasks])
        bad = (vec.sum() > 0).to(torch.int64)
        if self._window is None:
            self._window = torch.zeros_like(vec)
            self._run = torch.zeros((), dtype=torch.int64, device=vec.device)
            self._longest = torch.zeros_like(self._run)
        self._window = self._window + vec
        self._run = (self._run + 1) * bad  # reset to 0 on a clean batch
        self._longest = torch.maximum(self._longest, self._run)

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        counts = take()
        if counts:
            self._accumulate(counts)
        else:
            self._missing += 1
        self._batches += 1
        if ctx.batch_count % self.log_interval:
            return
        self.drain(int(ctx.step_count))

    def drain(self, step: int) -> None:
        """Read the window (the one host copy), log nonzero counts, raise past ``max_consecutive``; reset the window."""
        if self._missing and self._window is None:
            if self.rank == 0 and not self._warned:
                self._warned = True
                logger.warning(
                    "non-finite guard: %d train steps carried no prediction counts (a forward that reports none, e.g. the distillation "
                    "composite): not checked (logged once)",
                    self._missing,
                )
            self._missing, self._batches = 0, 0
            return
        if self._window is None:
            return
        window, longest = self._window, self._longest
        if dist_utils.is_initialized():  # every rank decides alike (a lone rank raising would hang the others)
            window = dist_utils.all_reduce(window.clone())
            longest = dist_utils.all_reduce(longest.clone(), op=torch.distributed.ReduceOp.MAX)
        vals = torch.cat([window, longest.reshape(1)]).tolist()
        per_task, run = dict(zip(self._tasks, vals[:-1], strict=True)), int(vals[-1])
        n = self._batches
        self._window = torch.zeros_like(self._window)
        self._longest = self._run.clone()  # a run still going carries into the next window
        self._batches = 0
        bad = {t: int(c) for t, c in per_task.items() if c}
        if bad and self.rank == 0:
            logger.warning(
                "step %d: non-finite predictions on supervised entries in the last %d batches (their loss counts as 0): %s; "
                "longest run of consecutive batches with any: %d (stop at %d)",
                step, n, bad, run, self.max_consecutive,
            )  # fmt: skip
        if run >= self.max_consecutive:
            raise RuntimeError(
                f"Training stopped: non-finite predictions on supervised entries in {run} consecutive batches "
                f"(max_consecutive {self.max_consecutive}; per-task counts over the last {n} batches {bad}); "
                "checked at the log interval, so up to one log_interval after the limit was reached"
            )
