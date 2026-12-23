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

"""
Unit tests for the identity pass-through loss bridging Chi's internal
stacked losses into the toolkit's ``ComposedLossFunction``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from nvalchemi.training.losses import ComposedLossFunction

from chi.trainers.toolkit.losses import (
    ChiTaskLoss,
    build_stacked_loss_fn,
    loss_prediction_key,
    stacked_task_names,
)
from chi.trainers.toolkit.training_fn import chi_training_fn


def _fake_batch() -> SimpleNamespace:
    return SimpleNamespace(cell=torch.eye(3).unsqueeze(0))


def test_identity_loss_passes_scalar_through():
    loss = ChiTaskLoss(task="e_all")
    pred = torch.tensor(1.5, requires_grad=True)
    out = loss(pred, torch.zeros(2, 3, 3))
    assert out is pred  # untouched, gradient-carrying
    assert loss.per_sample_loss is None
    assert loss.prediction_key == "loss/e_all"


def test_identity_loss_ignores_target_shape():
    loss = ChiTaskLoss(task="t")
    # Wildly mismatched target shape must not trip strict validation.
    out = loss(torch.tensor(2.0), torch.zeros(7, 5))
    assert float(out) == 2.0


def test_composed_total_is_sum_of_task_losses():
    tasks = ["e_all", "f_all", "s_all"]
    loss_fn = ComposedLossFunction(
        [ChiTaskLoss(task=t) for t in tasks],
        weights=[1.0] * len(tasks),
        normalize_weights=False,
    )
    values = {"e_all": 0.5, "f_all": 0.25, "s_all": 0.125}
    predictions = {loss_prediction_key(t): torch.tensor(v) for t, v in values.items()}
    targets = {"cell": _fake_batch().cell}
    out = loss_fn(predictions, targets, step=0, epoch=0)
    assert float(out["total_loss"]) == pytest.approx(sum(values.values()))
    per_comp = out["per_component_unweighted"]
    assert len(per_comp) == len(tasks)
    assert sorted(float(v) for v in per_comp.values()) == sorted(values.values())
    # normalize_weights=False keeps unit weights — no sum-to-one rescale.
    assert all(w == 1.0 for w in out["per_component_weight"].values())


def test_stacked_task_names_from_slot_specs():
    slot_a = SimpleNamespace(energy_task="e0", forces_task="f0", stress_task=None)
    slot_b = SimpleNamespace(energy_task="e1", forces_task="f1", stress_task="s1")
    model = SimpleNamespace(heads={"ef_stack": SimpleNamespace(slot_specs=(slot_a, slot_b))})
    assert stacked_task_names(model) == ("e0", "f0", "e1", "f1", "s1")
    loss_fn = build_stacked_loss_fn(model)
    assert [c.task for c in loss_fn.components] == ["e0", "f0", "e1", "f1", "s1"]


def test_stacked_task_names_requires_tasks():
    model = SimpleNamespace(heads={})
    with pytest.raises(ValueError, match="no stacked head tasks"):
        stacked_task_names(model)


def test_training_fn_flattens_model_losses():
    losses = {"e_all": torch.tensor(0.5), "f_all": torch.tensor(0.25)}

    class FakeModel:
        def __call__(self, batch, mode="inference"):
            assert mode == "train"
            return {"loss": losses, "node_reps": torch.zeros(1)}

    preds = chi_training_fn(FakeModel(), _fake_batch())
    assert set(preds) == {"loss/e_all", "loss/f_all"}
    assert float(preds["loss/e_all"]) == 0.5


def test_training_fn_rejects_lossless_output():
    class FakeModel:
        def __call__(self, batch, mode="inference"):
            return {"loss": {}}

    with pytest.raises(RuntimeError, match="no per-task losses"):
        chi_training_fn(FakeModel(), _fake_batch())
