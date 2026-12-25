# SPDX-License-Identifier: Apache-2.0
"""FirstStepNoticeHook: one log line when the first step outlasts the timer, none when it ends in time."""

from __future__ import annotations

import logging
import time

from nvalchemi.training import TrainingStage

from chi.trainers.toolkit.hooks.first_step import FirstStepNoticeHook


def test_a_long_first_step_logs_once_and_a_short_one_stays_silent(caplog):
    caplog.set_level(logging.INFO, logger="chi.trainers.toolkit.hooks.first_step")
    slow = FirstStepNoticeHook(rank=3, after_s=0.05)
    slow(None, TrainingStage.BEFORE_BATCH)
    time.sleep(0.3)
    slow(None, TrainingStage.AFTER_BATCH)
    slow(None, TrainingStage.BEFORE_BATCH)  # the second step does not re-arm
    time.sleep(0.2)
    assert [r.getMessage() for r in caplog.records if "running now" in r.getMessage()] == [
        "rank 3: the first step has run for 0 s; running now: kernel and graph compilation (it can take many minutes)"
    ]
    caplog.clear()
    fast = FirstStepNoticeHook(rank=0, after_s=0.2)
    fast(None, TrainingStage.BEFORE_BATCH)
    fast(None, TrainingStage.AFTER_BATCH)
    time.sleep(0.4)
    assert not [r for r in caplog.records if "running now" in r.getMessage()]
