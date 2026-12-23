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

import pytest
from nvalchemi.data import Batch

from chi.data import (
    ToolkitBatchSampler,
    collate_toolkit_atom_budget_samples,
    make_toolkit_atom_budget_dataloader,
    megatron_data_parallel_sampler_kwargs,
)
from tests.data import make_toolkit_atomic_data


def test_toolkit_batch_sampler_respects_atom_budget_without_shuffle():
    dataset = _FakeToolkitDataset([2, 5, 3, 4])
    sampler = ToolkitBatchSampler(
        dataset,
        max_atoms_per_rank=7,
        max_atoms_per_pack=5,
        shuffle=False,
        max_num_samples_per_batch=2,
    )

    assert list(sampler) == [[0, 1], [2, 3]]


def test_toolkit_batch_sampler_start_global_batch_skips_consumed_batches():
    """Resume skip: start_global_batch drops the first N global batches (DP-invariant)."""
    dataset = _FakeToolkitDataset([2, 5, 3, 4])
    kwargs = {"max_atoms_per_rank": 7, "max_atoms_per_pack": 5, "shuffle": False, "max_num_samples_per_batch": 2}
    full = ToolkitBatchSampler(dataset, **kwargs)
    assert list(full) == [[0, 1], [2, 3]]
    assert full.num_global_batches() == 2

    resumed = ToolkitBatchSampler(dataset, start_global_batch=1, **kwargs)
    assert list(resumed) == [[2, 3]]
    assert len(resumed) == 1
    # num_global_batches reports the pre-skip total (used to size the skip).
    assert resumed.num_global_batches() == 2


def test_toolkit_batch_sampler_uses_bulk_named_natoms_metadata():
    dataset = _BulkNamedMetadataDataset([2, 5, 3, 4])
    sampler = ToolkitBatchSampler(
        dataset,
        max_atoms_per_rank=7,
        max_atoms_per_pack=5,
        shuffle=False,
        max_num_samples_per_batch=2,
    )

    dataset.calls.clear()

    assert list(sampler) == [[0, 1], [2, 3]]
    assert dataset.calls == [("natoms", (0, 1, 2, 3))]
    assert dataset.items_loaded == 0


def test_toolkit_batch_sampler_rejects_datasets_without_bulk_natoms_metadata():
    no_metadata = _NoMetadataDataset([2, 3, 4])
    with pytest.raises(TypeError, match="get_metadata"):
        list(ToolkitBatchSampler(no_metadata, max_atoms_per_rank=8, max_atoms_per_pack=5, shuffle=False))
    assert no_metadata.items_loaded == 0

    wrong_length = _BulkNamedMetadataDataset([2, 3, 4])
    wrong_length.get_metadata = lambda attr, indices: [1]  # one count for three indices
    with pytest.raises(ValueError, match="expected 3 integer counts"):
        list(ToolkitBatchSampler(wrong_length, max_atoms_per_rank=8, max_atoms_per_pack=5, shuffle=False))


def test_toolkit_batch_sampler_filters_samples_larger_than_pack_capacity():
    dataset = _FakeToolkitDataset([2, 5, 3])
    sampler = ToolkitBatchSampler(
        dataset,
        max_atoms_per_rank=5,
        max_atoms_per_pack=4,
        shuffle=False,
    )

    assert list(sampler) == [[0, 2]]
    assert sampler.samples_filtered == 1


def test_toolkit_batch_sampler_caps_samples_per_batch():
    dataset = _FakeToolkitDataset([1, 1, 1])
    sampler = ToolkitBatchSampler(
        dataset,
        max_atoms_per_rank=99,
        max_atoms_per_pack=8,
        shuffle=False,
        max_num_samples_per_batch=2,
    )

    assert list(sampler) == [[0, 1], [2]]
    assert sampler.samples_capped == 1


def test_collate_toolkit_atom_budget_samples_yields_real_toolkit_batch():
    dataset = _FakeToolkitDataset([2, 3])

    batch = collate_toolkit_atom_budget_samples([dataset[0], dataset[1]])

    assert isinstance(batch, Batch)
    assert batch.num_graphs == 2
    assert batch.num_nodes == 5


def test_make_toolkit_atom_budget_dataloader_uses_torch_batch_sampler_fallback():
    dataset = _FakeToolkitDataset([2, 3])
    sampler = ToolkitBatchSampler(
        dataset,
        max_atoms_per_rank=5,
        max_atoms_per_pack=4,
        shuffle=False,
    )

    seen = []

    def collate_fn(samples):
        seen.append(len(samples))
        return collate_toolkit_atom_budget_samples(samples)

    loader = make_toolkit_atom_budget_dataloader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )
    batches = list(loader)

    assert getattr(loader, "pin_memory", False) is True
    assert seen == [2]
    assert isinstance(batches[0], Batch)


def test_megatron_data_parallel_sampler_kwargs_uses_dp_group():
    parallel_state = _FakeParallelState(world_size=3, rank=1)

    sampler_kwargs = megatron_data_parallel_sampler_kwargs(
        with_context_parallel=True,
        partial_data_parallel=True,
        parallel_state_module=parallel_state,
    )

    assert sampler_kwargs == {"num_replicas": 3, "rank": 1}
    assert parallel_state.world_size_call == (True, True)
    assert parallel_state.rank_call == (True, True)


class _FakeToolkitDataset:
    def __init__(self, natoms: list[int]) -> None:
        self.natoms = list(natoms)

    def __len__(self) -> int:
        return len(self.natoms)

    def __getitem__(self, index: int):
        return (
            make_toolkit_atomic_data(
                self.natoms[index],
                system_index=index,
                dataset_id=0,
            ),
            {"natoms": self.natoms[index]},
        )

    def get_metadata(self, attr: str, indices):
        assert attr == "natoms"
        return [self.natoms[index] for index in indices]


class _BulkNamedMetadataDataset(_FakeToolkitDataset):
    def __init__(self, natoms: list[int]) -> None:
        super().__init__(natoms)
        self.calls: list[tuple[str, tuple[int, ...]]] = []
        self.items_loaded = 0

    def __getitem__(self, index: int):
        self.items_loaded += 1
        return super().__getitem__(index)

    def get_metadata(self, attr: str, indices):  # type: ignore[override]
        index_tuple = tuple(indices)
        self.calls.append((attr, index_tuple))
        if attr == "natoms":
            return [self.natoms[index] for index in index_tuple]
        return None


class _NoMetadataDataset:
    """Samples only (no ``get_metadata``): the old load-the-sample fallback's shape."""

    def __init__(self, natoms: list[int]) -> None:
        self.natoms = list(natoms)
        self.items_loaded = 0

    def __len__(self) -> int:
        return len(self.natoms)

    def __getitem__(self, index: int):
        self.items_loaded += 1
        return make_toolkit_atomic_data(self.natoms[index], system_index=index, dataset_id=0), {}


class _FakeParallelState:
    def __init__(self, *, world_size: int, rank: int) -> None:
        self.world_size = world_size
        self.rank = rank
        self.world_size_call: tuple[bool, bool] | None = None
        self.rank_call: tuple[bool, bool] | None = None

    def get_data_parallel_world_size(
        self,
        *,
        with_context_parallel: bool = False,
        partial_data_parallel: bool = False,
    ) -> int:
        self.world_size_call = (with_context_parallel, partial_data_parallel)
        return self.world_size

    def get_data_parallel_rank(
        self,
        *,
        with_context_parallel: bool = False,
        partial_data_parallel: bool = False,
    ) -> int:
        self.rank_call = (with_context_parallel, partial_data_parallel)
        return self.rank
