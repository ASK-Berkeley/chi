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

from __future__ import annotations

import torch
from nvalchemi.data import AtomicData, Batch

from tests.data import (
    make_nan_label_toolkit_batch,
    make_toolkit_atomic_data,
    make_toolkit_batch,
    make_variable_size_toolkit_batch,
)


def test_toolkit_atomic_data_uses_custom_property_apis():
    data = make_toolkit_atomic_data(3, dataset_id=7)

    assert isinstance(data, AtomicData)
    assert "local_node_id" in data.__node_keys__
    assert "dataset_id" in data.__system_keys__
    assert data.local_node_id.shape == (3,)
    assert data.dataset_id.shape == (1, 1)
    assert data.dataset_id.dtype == torch.long


def test_multi_system_fixture_instantiates_real_toolkit_batch():
    batch = make_toolkit_batch((2, 3), dataset_ids=(4, 5))

    assert isinstance(batch, Batch)
    assert batch.num_graphs == 2
    assert batch.num_nodes == 5
    assert batch.batch_ptr.tolist() == [0, 2, 5]
    assert batch.batch_idx.tolist() == [0, 0, 1, 1, 1]
    assert batch.num_nodes_per_graph.tolist() == [2, 3]
    assert batch.positions.shape == (5, 3)
    assert batch.atomic_numbers.shape == (5,)
    assert batch.cell.shape == (2, 3, 3)
    assert batch.pbc.shape == (2, 3)
    assert batch.charge.shape == (2, 1)
    assert batch.spin.shape == (2, 1)
    assert batch.dataset_id.tolist() == [[4], [5]]
    assert batch.local_node_id.tolist() == [0, 1, 0, 1, 2]


def test_variable_size_fixture_preserves_graph_and_node_order():
    batch = make_variable_size_toolkit_batch()

    assert isinstance(batch, Batch)
    assert batch.num_graphs == 3
    assert batch.num_nodes == 7
    assert batch.batch_ptr.tolist() == [0, 1, 5, 7]
    assert batch.num_nodes_per_graph.tolist() == [1, 4, 2]

    data_list = batch.to_data_list()
    assert [data.num_nodes for data in data_list] == [1, 4, 2]
    assert [int(data.dataset_id.item()) for data in data_list] == [0, 1, 2]


def test_optional_labels_can_be_absent_from_toolkit_batch():
    batch = make_toolkit_batch((2, 2), include_optional=False)

    assert isinstance(batch, Batch)
    assert "energy" not in batch
    assert "forces" not in batch
    assert "stress" not in batch
    assert batch.dataset_id.tolist() == [[0], [1]]


def test_nan_label_fixture_preserves_nan_numeric_targets():
    batch = make_nan_label_toolkit_batch()

    assert isinstance(batch, Batch)
    assert batch.energy.shape == (2, 1)
    assert batch.forces.shape == (5, 3)
    assert batch.stress.shape == (2, 3, 3)
    assert torch.isnan(batch.energy).all()
    assert torch.isnan(batch.forces[0]).all()
    assert torch.isnan(batch.stress).all()


def test_fixture_batch_contains_no_string_fields():
    batch = make_toolkit_batch((2, 1))

    for name, value in batch:
        assert name not in {"dataset_name", "split_name", "formula"}
        assert not isinstance(value, str)
        assert isinstance(value, torch.Tensor)
