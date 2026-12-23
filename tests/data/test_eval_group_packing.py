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

"""Per-sample ``eval_group`` reporting label threaded through ``pack_batch``.

Two splits of one dataset must carry distinct per-sample ``meta['eval_group']``
labels while sharing the base ``dataset_id`` (the model's ``(K, D)`` tables index
by ``dataset_id``, so the per-split label rides a separate channel).
"""

from __future__ import annotations

import torch
from nvalchemi.data import Batch

from chi.data import pack_batch
from tests.data import make_toolkit_atomic_data


def _sample_with_eval_group(num_nodes, *, system_index, dataset_id, eval_group_id):
    """Toolkit ``AtomicData`` with ``dataset_id`` + numeric ``eval_group_id``
    (mirrors ``MultiToolkitDataset.__getitem__``)."""
    data = make_toolkit_atomic_data(
        num_nodes,
        system_index=system_index,
        dataset_id=dataset_id,
    )
    data.add_system_property(
        "eval_group_id",
        torch.tensor([[eval_group_id]], dtype=torch.long),
    )
    return data


def test_eval_group_label_is_per_sample_while_dataset_id_is_shared():
    """Two samples from one base dataset (dataset_id 0) but two distinct splits
    (eval_group_id 0/1) get distinct eval_group labels and a shared dataset_id."""
    samples = [
        _sample_with_eval_group(3, system_index=0, dataset_id=0, eval_group_id=0),
        _sample_with_eval_group(4, system_index=1, dataset_id=0, eval_group_id=1),
    ]
    batch = Batch.from_data_list(samples)

    packed = pack_batch(
        batch,
        max_atoms_per_pack=16,
        fixed_num_packs=2,
        dataset_id_to_name={0: "ds"},
        eval_group_id_to_name={0: "ds.splitA", 1: "ds.splitB"},
    )

    # The reporting label is per-sample and split-specific.
    assert packed.eval_group == ["ds.splitA", "ds.splitB"]
    assert packed.meta["eval_group"] == ["ds.splitA", "ds.splitB"]
    # dataset_id (the model's table index) stays the BASE dataset for both.
    assert packed.dataset_id[:2].tolist() == [0, 0]
    # dataset_name stays the base dataset, parallel to eval_group.
    assert packed.meta["dataset_name"] == ["ds", "ds"]
    # eval_group_id is local to packing — never a public ChiBatch field.
    assert "eval_group_id" not in set(packed.keys())


def test_eval_group_omitted_when_map_not_provided():
    """Without ``eval_group_id_to_name`` (the multi-process trainer / legacy path), no
    ``eval_group`` label is built even if samples stamp ``eval_group_id``."""
    samples = [
        _sample_with_eval_group(2, system_index=0, dataset_id=0, eval_group_id=0),
        _sample_with_eval_group(3, system_index=1, dataset_id=0, eval_group_id=1),
    ]
    batch = Batch.from_data_list(samples)

    packed = pack_batch(
        batch,
        max_atoms_per_pack=16,
        fixed_num_packs=2,
        dataset_id_to_name={0: "ds"},
    )

    assert packed.eval_group is None
    assert "eval_group" not in packed.meta


def test_eval_group_label_length_matches_real_samples_under_padding():
    """``eval_group`` covers only the real (pre-padding) samples, parallel to
    ``dataset_name`` — even when ``max_num_samples`` pads the per-sample dim."""
    samples = [
        _sample_with_eval_group(3, system_index=0, dataset_id=0, eval_group_id=0),
        _sample_with_eval_group(2, system_index=1, dataset_id=0, eval_group_id=1),
    ]
    batch = Batch.from_data_list(samples)

    packed = pack_batch(
        batch,
        max_atoms_per_pack=16,
        fixed_num_packs=2,
        max_num_samples=7,
        dataset_id_to_name={0: "ds"},
        eval_group_id_to_name={0: "ds.splitA", 1: "ds.splitB"},
    )

    assert packed.num_samples == 7
    assert packed.sample_mask.shape[0] == 7
    # One label per REAL sample, not per padded slot.
    assert packed.eval_group == ["ds.splitA", "ds.splitB"]
    assert len(packed.eval_group) == len(packed.meta["dataset_name"])
