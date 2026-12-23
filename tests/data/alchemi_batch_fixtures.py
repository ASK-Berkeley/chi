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

"""Toolkit-backed ALCHEMI batch fixtures for migration tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from nvalchemi.data import AtomicData, Batch

from chi.data.toolkit_compat import attach_node_property


__all__ = [
    "make_nan_label_toolkit_batch",
    "make_toolkit_atomic_data",
    "make_toolkit_batch",
    "make_variable_size_toolkit_batch",
]


def make_toolkit_atomic_data(
    num_nodes: int = 2,
    *,
    system_index: int = 0,
    dataset_id: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    include_optional: bool = True,
    nan_labels: bool = False,
) -> AtomicData:
    """Create one real toolkit ``AtomicData`` sample with numeric custom fields."""

    if num_nodes <= 0:
        raise ValueError(f"num_nodes must be positive; got {num_nodes}.")

    node_index = torch.arange(num_nodes, device=device, dtype=torch.long)
    atomic_numbers = (node_index % 8) + 1
    positions = torch.arange(num_nodes * 3, device=device, dtype=dtype).reshape(num_nodes, 3) / 10.0 + float(
        system_index
    )
    cell = torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * float(system_index + 1)
    pbc = torch.tensor([[True, True, False]], device=device)
    charge = torch.tensor([[float(system_index)]], device=device, dtype=dtype)
    spin = torch.tensor([[float(system_index) * 0.5]], device=device, dtype=dtype)

    fields: dict[str, torch.Tensor] = {
        "atomic_numbers": atomic_numbers,
        "positions": positions,
        "cell": cell,
        "pbc": pbc,
        "charge": charge,
        "spin": spin,
    }

    if include_optional:
        energy = torch.tensor([[float(system_index) - 1.0]], device=device, dtype=dtype)
        forces = torch.arange(num_nodes * 3, device=device, dtype=dtype).reshape(num_nodes, 3) / 100.0 + float(
            system_index
        )
        stress = torch.arange(9, device=device, dtype=dtype).reshape(1, 3, 3) / 1000.0 + float(system_index)

        if nan_labels:
            energy.fill_(torch.nan)
            forces[0, :] = torch.nan
            stress.fill_(torch.nan)

        fields.update(
            {
                "energy": energy,
                "forces": forces,
                "stress": stress,
            }
        )

    data = AtomicData(**fields)
    attach_node_property(data, "local_node_id", node_index)
    data.add_system_property(
        "dataset_id",
        torch.tensor(
            [[system_index if dataset_id is None else dataset_id]],
            device=device,
            dtype=torch.long,
        ),
    )
    return data


def make_toolkit_batch(
    num_nodes_per_graph: Sequence[int] = (2, 3),
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    include_optional: bool = True,
    nan_labels: bool = False,
    dataset_ids: Sequence[int] | None = None,
) -> Batch:
    """Create a real toolkit ``Batch`` from ``AtomicData`` samples."""

    counts = tuple(int(count) for count in num_nodes_per_graph)
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("num_nodes_per_graph must contain positive counts.")
    if dataset_ids is not None and len(dataset_ids) != len(counts):
        raise ValueError(
            "dataset_ids must have the same length as num_nodes_per_graph; "
            f"got {len(dataset_ids)} ids for {len(counts)} graphs."
        )

    data_list = [
        make_toolkit_atomic_data(
            count,
            system_index=system_index,
            dataset_id=None if dataset_ids is None else int(dataset_ids[system_index]),
            device=device,
            dtype=dtype,
            include_optional=include_optional,
            nan_labels=nan_labels,
        )
        for system_index, count in enumerate(counts)
    ]
    return Batch.from_data_list(data_list, device=device)


def make_variable_size_toolkit_batch(**kwargs: Any) -> Batch:
    """Create a three-system toolkit batch with nonuniform atom counts."""

    return make_toolkit_batch((1, 4, 2), **kwargs)


def make_nan_label_toolkit_batch(**kwargs: Any) -> Batch:
    """Create a toolkit batch containing ``nan`` numeric labels."""

    return make_toolkit_batch((2, 3), nan_labels=True, **kwargs)
