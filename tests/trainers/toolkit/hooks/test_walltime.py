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

"""``WallTimeSaveHook``: the squeue text parse, the job-end lookup, the margin logic, the single save and the stop.
CPU-only, single-process (the broadcasts are identities there)."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
from nvalchemi.training import TrainingStage

from chi.trainers.toolkit.hooks.walltime import (
    WallTimeSaveDone,
    WallTimeSaveHook,
    parse_squeue_left,
    slurm_job_end_epoch,
)


class _Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class _Saver:
    def __init__(self) -> None:
        self.saved: list[int] = []

    def save_now(self, ctx, step):
        self.saved.append(step)
        return True


def _ctx(step):
    return SimpleNamespace(step_count=step)


def test_parse_squeue_left():
    assert parse_squeue_left("3:59:12") == 3 * 3600 + 59 * 60 + 12
    assert parse_squeue_left("1-02:03:04") == 86400 + 2 * 3600 + 3 * 60 + 4
    assert parse_squeue_left("05:30") == 330
    assert parse_squeue_left(" 0:10:00 ") == 600
    assert parse_squeue_left("UNLIMITED") is None
    assert parse_squeue_left("INVALID") is None
    assert parse_squeue_left("") is None


def test_end_epoch_order_and_no_slurm(monkeypatch):
    assert slurm_job_end_epoch({}) is None  # not under slurm
    assert slurm_job_end_epoch({"SLURM_JOB_END_TIME": "777"}) == 777.0
    assert slurm_job_end_epoch({"SLURM_JOB_END_TIME": "not-a-number"}) is None
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/squeue")

    def fake_run(cmd, **kw):
        assert cmd[:4] == ["squeue", "-h", "-j", "42"]
        return SimpleNamespace(stdout="0:10:00\n")

    # squeue: the time left, added to the clock
    assert slurm_job_end_epoch({"SLURM_JOB_ID": "42"}, now=lambda: 1000.0, run=fake_run) == 1600.0
    # the environment's end time wins over squeue
    assert slurm_job_end_epoch({"SLURM_JOB_ID": "42", "SLURM_JOB_END_TIME": "5"}, run=fake_run) == 5.0
    assert (
        slurm_job_end_epoch({"SLURM_JOB_ID": "42"}, run=lambda cmd, **kw: SimpleNamespace(stdout="UNLIMITED\n"))
        is None
    )

    def broken(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 20)

    assert slurm_job_end_epoch({"SLURM_JOB_ID": "42"}, run=broken) is None


def test_no_environment_internals_are_read():
    # a launcher-specific variable is not consulted: only slurm's own
    assert slurm_job_end_epoch({"JOB_END_EPOCH": "1234.5"}) is None


def test_noop_without_slurm():
    saver = _Saver()
    wall = WallTimeSaveHook(saver, margin_s=300.0, end_epoch_fn=lambda: None, clock=_Clock(0.0), check_every=5)
    wall(_ctx(0), TrainingStage.BEFORE_TRAINING)
    assert wall.end_epoch is None
    for step in range(1, 30):
        wall(_ctx(step), TrainingStage.AFTER_BATCH)
    assert saver.saved == []


def test_triggers_once_saves_at_the_check_step_and_stops(caplog):
    saver, clock = _Saver(), _Clock(0.0)
    wall = WallTimeSaveHook(saver, margin_s=300.0, end_epoch_fn=lambda: 10_000.0, clock=clock, check_every=5)
    wall(_ctx(0), TrainingStage.BEFORE_TRAINING)
    caplog.set_level("INFO")
    # plenty of time left: no save at any check
    for step in range(1, 12):
        wall(_ctx(step), TrainingStage.AFTER_BATCH)
    assert saver.saved == []
    # inside the margin, but between checks (step 12): nothing yet
    clock.t = 9_800.0
    wall(_ctx(12), TrainingStage.AFTER_BATCH)
    assert saver.saved == []
    # a batch that ran no optimizer step (same step_count): no save either
    wall(_ctx(12), TrainingStage.AFTER_BATCH)
    assert saver.saved == []
    # the next check step fires once and stops
    with pytest.raises(WallTimeSaveDone) as stop:
        wall(_ctx(15), TrainingStage.AFTER_BATCH)
    assert stop.value.args == (15,) and saver.saved == [15] and wall.triggered
    assert sum("WALL-TIME SAVE:" in r.message for r in caplog.records) == 1
    # fired already: later calls are inert
    wall(_ctx(20), TrainingStage.AFTER_BATCH)
    assert saver.saved == [15]


def test_margin_boundary_is_inclusive():
    saver, clock = _Saver(), _Clock(0.0)
    wall = WallTimeSaveHook(saver, margin_s=300.0, end_epoch_fn=lambda: 1_000.0, clock=clock, check_every=1)
    wall(_ctx(0), TrainingStage.BEFORE_TRAINING)
    clock.t = 699.0  # 301 s left
    wall(_ctx(1), TrainingStage.AFTER_BATCH)
    assert saver.saved == []
    clock.t = 700.0  # exactly the margin
    with pytest.raises(WallTimeSaveDone):
        wall(_ctx(2), TrainingStage.AFTER_BATCH)


def test_argument_validation():
    with pytest.raises(ValueError, match="margin_s"):
        WallTimeSaveHook(_Saver(), margin_s=0)
    with pytest.raises(ValueError, match="check_every"):
        WallTimeSaveHook(_Saver(), margin_s=1.0, check_every=0)
