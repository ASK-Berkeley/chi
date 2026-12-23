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

"""Save before the slurm wall.

A resume-chain segment that slurm kills at its time limit loses every step since the last interval save (half an
interval on average). This hook saves one more checkpoint ``margin_s`` seconds before the job's end, through the same save
path as an interval save (the checkpoint hook's ``save_now``: the EMA, the marker file and retention included, so a
resume from it is unchanged), then stops training cleanly with exit code 0 so the next segment of the chain starts at once.

The job end comes from slurm: ``SLURM_JOB_END_TIME``, else ``squeue -o %L`` for ``SLURM_JOB_ID``. Outside slurm there is
none and the hook is a no-op. Rank 0 resolves it once and broadcasts it; every ``CHECK_EVERY_STEPS`` optimizer steps rank 0
compares the clock with ``end - margin_s`` and broadcasts the verdict, so all ranks save at the same step. Both
broadcasts are host side on a gloo coordination group: no device sync, no NCCL traffic.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import torch
from nvalchemi.hooks import TrainContext
from nvalchemi.training import TrainingStage

from chi.trainers.shared.distributed import get_rank, is_initialized


__all__ = [
    "CHECK_EVERY_STEPS",
    "StepSaver",
    "WallTimeSaveDone",
    "WallTimeSaveHook",
    "parse_squeue_left",
    "slurm_job_end_epoch",
]

logger = logging.getLogger(__name__)

# The wall is checked at optimizer steps that are multiples of this: about 20 s at one second per step, which the
# margin covers. Keyed on the (rank-identical) step count, so every rank reaches the broadcast together.
CHECK_EVERY_STEPS = 20

_LEFT_RE = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$")


class WallTimeSaveDone(Exception):
    """Raised by :class:`WallTimeSaveHook` after its save: the trainer's ``main`` catches it and returns (exit code 0)."""


class StepSaver(Protocol):
    """What the hook needs of the checkpoint hook: save at ``step`` now (False when that step is already saved)."""

    def save_now(self, ctx: TrainContext, step: int) -> bool: ...


def parse_squeue_left(text: str) -> float | None:
    """``squeue -o %L`` time left (``[D-][HH:]MM:SS``) in seconds; ``None`` for UNLIMITED / INVALID / NOT_SET."""
    m = _LEFT_RE.match(text.strip())
    if m is None:
        return None
    days, hours, minutes, seconds = (int(g) if g else 0 for g in m.groups())
    return float(((days * 24 + hours) * 60 + minutes) * 60 + seconds)


def slurm_job_end_epoch(
    env: Mapping[str, str] | None = None,
    *,
    now: Callable[[], float] = time.time,
    run: Callable[..., Any] = subprocess.run,
) -> float | None:
    """The slurm job's end as epoch seconds, or ``None`` when not under slurm / unlimited.

    Order: ``SLURM_JOB_END_TIME``, then ``squeue`` for ``SLURM_JOB_ID`` (the time left, so no timezone parsing).
    """
    env = os.environ if env is None else env
    for key in ("SLURM_JOB_END_TIME",):
        raw = (env.get(key) or "").strip()
        if raw:
            try:
                return float(raw)
            except ValueError:
                logger.warning("ignoring %s=%r (not epoch seconds)", key, raw)
    job_id = (env.get("SLURM_JOB_ID") or "").strip()
    if not job_id or shutil.which("squeue") is None:
        return None
    try:
        out = run(["squeue", "-h", "-j", job_id, "-o", "%L"], capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    left = parse_squeue_left(str(out.stdout).splitlines()[0] if str(out.stdout).strip() else "")
    return None if left is None else now() + left


def _broadcast_from_rank0(values: list[float], group: Any) -> list[float]:
    """Rank 0's ``values`` on every rank (host-side broadcast on ``group``; identity single-process or without a group)."""
    if group is None or not is_initialized():
        return values
    t = torch.tensor(values, dtype=torch.float64)
    torch.distributed.broadcast(t, src=0, group=group)
    return [float(v) for v in t.tolist()]


class WallTimeSaveHook:
    """Save at the current optimizer step ``margin_s`` before the slurm wall, then stop (:class:`WallTimeSaveDone`).

    Register it AFTER the checkpoint hook (its logging siblings then see the step first). Stages:
    BEFORE_TRAINING (resolve + broadcast the job end, record the restored step), AFTER_BATCH (the check). It acts only
    on a batch whose optimizer step ran in THIS process (a gradient-accumulation window is then empty, as at an
    interval save) and fires once.
    """

    frequency = 1
    stage = None  # dispatched via _runs_on_stage

    _STAGES = frozenset({TrainingStage.BEFORE_TRAINING, TrainingStage.AFTER_BATCH})

    def __init__(
        self,
        checkpoint_hook: StepSaver,
        *,
        margin_s: float,
        end_epoch_fn: Callable[[], float | None] = slurm_job_end_epoch,
        clock: Callable[[], float] = time.time,
        check_every: int = CHECK_EVERY_STEPS,
        coordination_group_fn: Callable[[], Any] = lambda: None,
    ) -> None:
        if not margin_s > 0:
            raise ValueError(f"margin_s must be > 0; got {margin_s}")
        if check_every < 1:
            raise ValueError(f"check_every must be >= 1; got {check_every}")
        self.checkpoint_hook = checkpoint_hook
        self.margin_s = float(margin_s)
        self.check_every = int(check_every)
        self._end_epoch_fn = end_epoch_fn
        self._clock = clock
        self._coordination_group_fn = coordination_group_fn
        self.end_epoch: float | None = None  # None = inactive (not under slurm)
        self._prev_step: int | None = None
        self.triggered = False

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if stage is TrainingStage.BEFORE_TRAINING:
            self._setup(ctx)
        elif stage is TrainingStage.AFTER_BATCH:
            self._after_batch(ctx)

    def _setup(self, ctx: TrainContext) -> None:
        self._prev_step = int(ctx.step_count)
        end = self._end_epoch_fn() if get_rank() == 0 else None
        # 0.0 encodes "none" so every rank agrees on whether the hook is active (and on the same end time)
        (end_b,) = _broadcast_from_rank0(
            [float(end) if end is not None and math.isfinite(end) else 0.0], self._coordination_group_fn()
        )
        self.end_epoch = end_b if end_b > 0 else None
        if get_rank() != 0:
            return
        if self.end_epoch is None:
            logger.info(
                "save_before_wall_s=%g: no slurm job end time found (not under slurm?); the wall-time save is off.",
                self.margin_s,
            )
            return
        left = self.end_epoch - self._clock()
        logger.info(
            "Wall-time save armed: job ends in %.0f s; saving and stopping once %.0f s remain "
            "(checked every %d optimizer steps).",
            left,
            self.margin_s,
            self.check_every,
        )
        if left <= self.margin_s:
            logger.warning(
                "Wall-time save: only %.0f s left at start (<= the %.0f s margin); it fires at the first check.",
                left,
                self.margin_s,
            )

    def _after_batch(self, ctx: TrainContext) -> None:
        if self.end_epoch is None or self.triggered:
            return
        step = int(ctx.step_count)
        advanced = self._prev_step is not None and step != self._prev_step
        self._prev_step = step
        if not advanced or step % self.check_every:
            return
        left = self.end_epoch - self._clock() if get_rank() == 0 else math.inf
        (flag,) = _broadcast_from_rank0([1.0 if left <= self.margin_s else 0.0], self._coordination_group_fn())
        if not flag:
            return
        self.triggered = True
        if get_rank() == 0:
            logger.info(
                "WALL-TIME SAVE: %.0f s left (margin %.0f s) at step %d: saving a checkpoint and stopping "
                "(exit 0; the next chain segment resumes from it).",
                left,
                self.margin_s,
                step,
            )
        t0 = time.perf_counter()
        saved = self.checkpoint_hook.save_now(ctx, step)
        if get_rank() == 0:
            logger.info(
                "WALL-TIME SAVE done at step %d (%s, %.1f s); stopping training.",
                step,
                "saved" if saved else "already saved by the interval cadence",
                time.perf_counter() - t0,
            )
        raise WallTimeSaveDone(step)
