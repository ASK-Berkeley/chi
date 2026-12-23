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

"""Prediction dumps: the flat record of a microbatch, its target masks and the torch.save round trip. CPU-only."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from chi.trainers.shared.pred_dump import batch_from_record, dump_record, flatten_predictions


@dataclasses.dataclass
class _Batch:
    pos: torch.Tensor
    atom_mask: torch.Tensor
    natoms: torch.Tensor
    num_packs: int
    targets: dict
    meta: dict


def _batch():
    return _Batch(
        pos=torch.zeros(1, 3, 3),
        atom_mask=torch.tensor([[True, True, False]]),
        natoms=torch.tensor([2]),
        num_packs=1,
        targets={"omol": torch.tensor([[1.0], [float("nan")]])},
        meta={"sid": [1, 2], "names": ["a", "b"], "bad": object(), "nested": {"k": (1, 2)}},
    )


def _den():
    return {
        "omol": {"energy": torch.tensor([[1.5], [2.5]], dtype=torch.float32), "label": "skipped"},
        "head_outputs": {"x": torch.zeros(1)},
        "__stacks__": {},
        "node_reps": torch.ones(1, 3, 2),
    }


def test_flatten_predictions_skips_non_task_entries_and_non_tensors():
    flat = flatten_predictions(_den())
    assert list(flat) == ["pred/omol/energy"]


def test_record_has_predictions_target_masks_and_batch_fields():
    rec = dump_record(_den(), _batch(), node_reps=True)
    assert rec["pred/omol/energy"].dtype == torch.float64
    assert rec["target_ok/omol/energy"].tolist() == [True, False]
    assert rec["info/node_reps"].shape == (1, 3, 2)
    assert rec["batch.atom_mask"].tolist() == [[True, True, False]] and rec["batch.natoms"].tolist() == [2]
    assert rec["input/pos"].shape == (1, 3, 3) and rec["input_int/num_packs"] == 1
    assert rec["input_target/omol"].shape == (2, 1)
    assert rec["input_meta"] == {"sid": [1, 2], "names": ["a", "b"], "nested": {"k": (1, 2)}}  # plain values only


def test_record_without_inputs_or_node_reps_is_smaller():
    rec = dump_record(_den(), _batch(), inputs=False)
    assert not any(k.startswith(("input", "info/")) for k in rec)


def test_torch_save_round_trip(tmp_path):
    rec = dump_record(_den(), _batch())
    torch.save(rec, tmp_path / "r.pt")
    back = torch.load(tmp_path / "r.pt", weights_only=False)
    assert torch.equal(back["pred/omol/energy"], rec["pred/omol/energy"]) and back["input_int/num_packs"] == 1


def test_batch_from_record_needs_the_inputs():
    rec = dump_record(_den(), _batch(), inputs=False)
    with pytest.raises(KeyError, match="no batch inputs"):
        batch_from_record(rec)


def test_batch_from_record_rebuilds_a_chi_batch(monkeypatch):
    seen = {}

    class _Fake:
        def __init__(self, **kw):
            seen.update(kw)

    import sys
    import types

    mod = types.ModuleType("nvalchemi_models.models.chi.training")
    mod.ChiBatch = _Fake
    monkeypatch.setitem(sys.modules, "nvalchemi_models", types.ModuleType("nvalchemi_models"))
    monkeypatch.setitem(sys.modules, "nvalchemi_models.models", types.ModuleType("nvalchemi_models.models"))
    monkeypatch.setitem(sys.modules, "nvalchemi_models.models.chi", types.ModuleType("nvalchemi_models.models.chi"))
    monkeypatch.setitem(sys.modules, "nvalchemi_models.models.chi.training", mod)
    rec = dump_record(_den(), _batch())
    batch_from_record(rec, float_dtype=torch.float64)
    assert seen["pos"].dtype == torch.float64 and seen["num_packs"] == 1
    assert seen["targets"]["omol"].shape == (2, 1) and seen["meta"]["sid"] == [1, 2]
