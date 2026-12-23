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

"""``MultiToolkitDataset`` eval-group stamping + local id namespace.

The per-reader ``eval_groups`` label is a reporting-only sidecar. The dataset
builds a LOCAL ``eval_group_id`` namespace (``sorted(unique)``), stamps it as a
per-sample numeric system property (parallel to ``dataset_id``), and exposes the
id->name map. ``None`` (multi-process trainer path) stamps nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from chi.data.multi_dataset import MultiToolkitDataset


class _FakeReader:
    """Minimal nvalchemi-style reader: ``len`` + ``natoms`` + ``_load_sample``."""

    def __init__(self, natoms: list[int]) -> None:
        self.natoms = np.asarray(natoms, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.natoms)

    def _load_sample(self, index: int) -> dict[str, torch.Tensor]:
        n = int(self.natoms[index])
        return {
            "positions": torch.zeros((n, 3), dtype=torch.float32),
            "atomic_numbers": torch.ones((n,), dtype=torch.long),
            "cell": torch.eye(3, dtype=torch.float32).reshape(1, 3, 3),
            "pbc": torch.zeros((1, 3), dtype=torch.bool),
            "charge": torch.zeros((1, 1), dtype=torch.float32),
            "spin": torch.ones((1, 1), dtype=torch.float32),
        }


def _system_prop(data, name: str) -> int:
    """Read a stamped system property back as a python int."""
    return int(data[name].reshape(-1)[0].item())


def test_eval_group_id_namespace_is_sorted_unique():
    """The local id namespace is ``sorted(unique(eval_groups))`` — shared by the
    stamped ids and the id->name map (no drift)."""
    readers = [_FakeReader([2]), _FakeReader([3]), _FakeReader([2])]
    dataset = MultiToolkitDataset(
        readers,
        dataset_ids=[0, 0, 0],
        ratios=[1.0, 1.0, 1.0],
        # Deliberately out of sorted order; the namespace must sort them.
        eval_groups=["ds_val_b", "ds_val_a", "ds_val_b"],
    )

    assert dataset.eval_group_id_to_name == {0: "ds_val_a", 1: "ds_val_b"}


def test_getitem_stamps_eval_group_id_parallel_to_dataset_id():
    """Each sample carries a numeric ``eval_group_id`` (local namespace) AND its
    base ``dataset_id`` — distinct channels, so both survive the collater."""
    readers = [_FakeReader([2]), _FakeReader([3])]
    dataset = MultiToolkitDataset(
        readers,
        dataset_ids=[0, 0],  # same base dataset, two splits
        ratios=[1.0, 1.0],
        eval_groups=["ds_val_a", "ds_val_b"],
    )

    # One sample per reader: reader 0 -> global idx 0, reader 1 -> global idx 1.
    data0, _ = dataset[0]
    data1, _ = dataset[1]

    assert _system_prop(data0, "dataset_id") == 0
    assert _system_prop(data1, "dataset_id") == 0
    # eval_group_id reflects the per-reader split (sorted: val_a=0, val_b=1).
    assert _system_prop(data0, "eval_group_id") == 0
    assert _system_prop(data1, "eval_group_id") == 1


def test_no_eval_groups_stamps_nothing_mcore_path():
    """``eval_groups=None`` (multi-process trainer mixtures) stamps no ``eval_group_id`` and
    exposes a ``None`` name map."""
    readers = [_FakeReader([2]), _FakeReader([3])]
    dataset = MultiToolkitDataset(
        readers,
        dataset_ids=[0, 1],
        ratios=[1.0, 1.0],
    )

    assert dataset.eval_group_id_to_name is None
    data0, _ = dataset[0]
    # No eval_group_id system property is stamped (dataset_id still is).
    assert "eval_group_id" not in data0.system_properties
    assert "dataset_id" in data0.system_properties


def test_eval_groups_length_must_match_readers():
    readers = [_FakeReader([2]), _FakeReader([3])]
    with pytest.raises(ValueError, match="one label per reader"):
        MultiToolkitDataset(
            readers,
            dataset_ids=[0, 1],
            ratios=[1.0, 1.0],
            eval_groups=["only.one"],
        )
