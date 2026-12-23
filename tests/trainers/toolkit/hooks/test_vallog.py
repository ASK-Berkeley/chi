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

"""ValLogHook: the validation curve line, the best tracking, the patience stop, and the repeated terminal validation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from nvalchemi.training import TrainingStage

from chi.trainers.toolkit.hooks.vallog import EarlyStopDone, ValLogHook


class _Acc:
    def __init__(self, values):
        self.values = list(values)

    def drain(self):
        v = self.values.pop(0)
        return {"t_forces_mae": torch.tensor([v, 1.0], dtype=torch.float64), "t_energy_mae": torch.tensor([0.1, 1.0])}

    def drain_dropped(self):
        return 0


def _ctx(step):
    return SimpleNamespace(step_count=step, validation={"total_loss": 1.0})


def test_curve_best_and_patience(tmp_path):
    hook = ValLogHook(_Acc([0.5, 0.4, 0.45, 0.46]), rank=0, out_dir=str(tmp_path), patience=2)
    stage = TrainingStage.AFTER_VALIDATION
    hook(_ctx(250), stage)
    hook(_ctx(500), stage)
    assert hook.best == pytest.approx(0.4) and hook.best_step == 500 and hook.bad == 0
    hook(_ctx(750), stage)
    assert hook.bad == 1
    with pytest.raises(EarlyStopDone) as stop:
        hook(_ctx(1000), stage)
    assert stop.value.args == (500,)
    rows = [json.loads(line) for line in (tmp_path / "val_curve.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [250, 500, 750, 1000]
    assert rows[-1]["watched"] == "t_forces_mae" and rows[-1]["best_step"] == 500 and rows[-1]["bad_evals"] == 2


def test_the_terminal_validation_repeating_a_step_is_not_a_patience_tick(tmp_path):
    hook = ValLogHook(_Acc([0.5, 0.6, 0.6]), rank=0, out_dir=str(tmp_path), patience=2)
    stage = TrainingStage.AFTER_VALIDATION
    hook(_ctx(250), stage)
    hook(_ctx(500), stage)
    assert hook.bad == 1
    hook(_ctx(500), stage)  # the toolkit's terminal pass at the same step
    assert hook.bad == 1


def test_no_patience_never_stops_and_nonzero_rank_writes_nothing(tmp_path):
    hook = ValLogHook(_Acc([0.5, 0.6, 0.7]), rank=1, out_dir=str(tmp_path))
    for step in (1, 2, 3):
        hook(_ctx(step), TrainingStage.AFTER_VALIDATION)
    assert hook.bad == 2
    assert not (tmp_path / "val_curve.jsonl").exists()
