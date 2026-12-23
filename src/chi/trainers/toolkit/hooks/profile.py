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

"""One ``torch.profiler`` chrome trace per training segment (toolkit trainer).

An AFTER_BATCH hook: at the end of batch ``trace_step - 1`` of THIS process (a resume is a fresh process, so every
segment traces once) it starts the profiler, lets ``trace_steps`` whole batches (forward, loss, backward, optimizer step,
hooks) run under it, then exports ``<trace_dir>/<run>_step<N>_rank<r>.pt.trace.json`` and, when a wandb run is live on this
rank, logs the file as an artifact. Only the selected ranks (default rank 0) profile at all, so no collective is involved
and the other ranks pay nothing.
"""

from __future__ import annotations

import atexit
import logging
import time
from pathlib import Path
from typing import Any

import torch
from nvalchemi.hooks import TrainContext
from nvalchemi.training import TrainingStage


__all__ = ["TraceHook"]

logger = logging.getLogger(__name__)


class TraceHook:
    """Capture ``trace_steps`` batches starting at batch ``trace_step`` of this process.

    Args:
        trace_step: 1-based batch index (within this process) of the first traced
            batch; ``0`` disables.
        trace_steps: number of consecutive batches in the trace window.
        trace_dir: output directory (created on export).
        rank: this process's global rank.
        run_name: file-name prefix.
        ranks: ranks that trace (others never start the profiler); rank 0 only by default.
        record_shapes: record operator input shapes (GEMM attribution by shape; about twice the trace size).
        with_stack: record Python stacks on host and autograd nodes (debug).
        job_tag: appended to the file name (``_job<tag>``) so a resumed segment that re-traces the same step does not
            overwrite the earlier file; empty for none.
        activities: profiler activities (CPU + CUDA by default; tests pass CPU only).
    """

    frequency = 1
    stage = TrainingStage.AFTER_BATCH

    def __init__(
        self,
        trace_step: int,
        trace_steps: int = 2,
        *,
        trace_dir: str,
        rank: int = 0,
        run_name: str = "run",
        ranks: tuple[int, ...] = (0,),
        record_shapes: bool = False,
        with_stack: bool = False,
        job_tag: str = "",
        activities: Any | None = None,
    ) -> None:
        self.trace_step = int(trace_step)
        self.trace_steps = max(1, int(trace_steps))
        self.trace_dir = Path(trace_dir)
        self.rank = int(rank)
        self.run_name = run_name
        self.ranks = tuple(ranks)
        self.record_shapes = bool(record_shapes)
        self.with_stack = bool(with_stack)
        self.job_tag = str(job_tag)
        if activities is None:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.activities = activities
        self._seen = 0  # batches observed by this process
        self._in_window = 0
        self._prof: Any = None
        self._done = self.trace_step <= 0 or self.rank not in self.ranks
        self.last_path: Path | None = None

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if self._done:
            return
        self._seen += 1
        if self._prof is not None:
            self._in_window += 1
            if self._in_window >= self.trace_steps:
                self._finish(ctx)
            return
        if self._seen == self.trace_step - 1:
            self._start()

    def _start(self) -> None:
        self._prof = torch.profiler.profile(
            activities=self.activities,
            record_shapes=self.record_shapes or self.with_stack,
            profile_memory=False,
            with_stack=self.with_stack,
        )
        self._prof.__enter__()
        self._t0 = time.perf_counter()
        # a run that ends INSIDE the window (a short segment) would otherwise exit with the profiler still active, and
        # the profiler's teardown can then crash the process
        atexit.register(self.close)
        logger.info("TraceHook: profiling the next %d batch(es) on rank %d", self.trace_steps, self.rank)

    def close(self) -> None:
        """Stop a profiler window cut short by the end of the process, discarding the partial trace. A no-op once the window is closed."""
        prof, self._prof = self._prof, None
        self._done = True
        if prof is None:
            return
        try:
            prof.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001 -- teardown must never take the process down
            logger.warning("TraceHook: stopping the profiler failed: %s", exc)
            return
        logger.warning("TraceHook: the run ended inside the trace window; the partial trace is discarded")

    def _finish(self, ctx: TrainContext) -> None:
        atexit.unregister(self.close)
        prof = self._prof
        self._prof = None
        self._done = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall = time.perf_counter() - self._t0
        prof.__exit__(None, None, None)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        tag = f"_job{self.job_tag}" if self.job_tag else ""
        path = self.trace_dir / f"{self.run_name}_step{int(ctx.step_count):07d}_rank{self.rank:05d}{tag}.pt.trace.json"
        try:
            prof.export_chrome_trace(str(path))
        except Exception as exc:  # noqa: BLE001 -- profiling must never take the run down
            logger.warning("TraceHook: export failed: %s", exc)
            return
        self.last_path = path
        logger.info(
            "TraceHook: %d batch(es) in %.2fs -> %s (%.1f MB)",
            self.trace_steps,
            wall,
            path,
            path.stat().st_size / 1e6,
        )
        self._log_artifact(path, int(ctx.step_count))

    def _log_artifact(self, path: Path, step: int) -> None:
        try:
            import wandb

            run = wandb.run
        except Exception:  # noqa: BLE001
            return
        if run is None:
            return
        try:
            art = wandb.Artifact(f"trace-{self.run_name}-step{step}", type="chrome-trace")
            art.add_file(str(path))
            run.log_artifact(art)
        except Exception as exc:  # noqa: BLE001 -- a failed upload is not worth a dead run
            logger.warning("TraceHook: wandb artifact failed: %s", exc)
