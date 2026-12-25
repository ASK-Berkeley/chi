# SPDX-License-Identifier: Apache-2.0
"""The first step's start-up lines (:mod:`chi.startup`), and a line when a rank's first step runs long: the first step
builds the sampler index (when not cached) and compiles the kernels and step graphs, and a silent rank looks hung."""

from __future__ import annotations

import logging
import threading

from nvalchemi.hooks import TrainContext
from nvalchemi.training import TrainingStage

from chi import startup


__all__ = ["FirstStepNoticeHook"]

logger = logging.getLogger(__name__)


class FirstStepNoticeHook:
    """BEFORE_BATCH of the first step starts a timer; AFTER_BATCH stops it. When it fires (``after_s``), the rank logs once,
    naming the start-up stage running then. The first step's start and end are the start-up's last two lines."""

    frequency = 1
    stage = None
    _STAGES = frozenset({TrainingStage.BEFORE_BATCH, TrainingStage.AFTER_BATCH, TrainingStage.AFTER_TRAINING})

    def __init__(self, rank: int, after_s: float = 120.0) -> None:
        self.rank, self.after_s = rank, after_s
        self._timer: threading.Timer | None = None
        self._armed = False
        self._done = False

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def _notice(self) -> None:
        logger.info(
            "rank %d: the first step has run for %.0f s; running now: %s (it can take many minutes)",
            self.rank,
            self.after_s,
            startup.current_stage() or "kernel and graph compilation",
        )

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if stage is TrainingStage.BEFORE_BATCH and not self._armed:
            self._armed = True
            startup.first_step_started()
            self._timer = threading.Timer(self.after_s, self._notice)
            self._timer.daemon = True
            self._timer.start()
        elif stage is not TrainingStage.BEFORE_BATCH and self._armed and not self._done:
            self._done = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if stage is TrainingStage.AFTER_BATCH:
                startup.first_step_done()
