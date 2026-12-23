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

"""``ToolkitBatchSampler`` arithmetic rank slice + padding-duplicate flags.

The lazy ``__iter__`` replaced a materialized rank slice; these tests pin exact
parity with the old semantics (the oracle below is that verbatim) across world
sizes, remainders, drop_last, and resume offsets.
"""

from __future__ import annotations

import math

import pytest

from chi.data import ToolkitBatchSampler


class _MetadataOnlyDataset:
    """natoms metadata only — the sampler never loads actual samples."""

    def __init__(self, natoms):
        self.natoms = list(natoms)

    def __len__(self):
        return len(self.natoms)

    def get_metadata(self, attr, idx):
        assert attr == "natoms"
        return [self.natoms[i] for i in idx]


def _materialized_reference(batches, *, rank, num_replicas, drop_last, start):
    """The pre-change ``_slice_for_rank`` + prefix skip, kept as the oracle."""
    if not batches:
        return []
    if drop_last:
        num_samples = len(batches) // num_replicas
    else:
        num_samples = math.ceil(len(batches) / num_replicas)
    total_size = num_samples * num_replicas
    batch_indices = list(range(len(batches)))
    if drop_last:
        batch_indices = batch_indices[:total_size]
    else:
        padding_size = total_size - len(batch_indices)
        if padding_size > 0:
            repeat = (batch_indices * math.ceil(padding_size / len(batch_indices)))[:padding_size]
            batch_indices += repeat
    rank_batches = [batches[i] for i in batch_indices[rank:total_size:num_replicas]]
    return rank_batches[start:]


def _make_sampler(num_batches, **kwargs):
    # 2 atoms per sample under a 2-atom budget -> exactly one batch per sample,
    # so the global batch count is controlled directly.
    dataset = _MetadataOnlyDataset([2] * num_batches)
    return ToolkitBatchSampler(dataset, max_atoms_per_rank=2, max_atoms_per_pack=2, **kwargs)


@pytest.mark.parametrize("num_batches", [1, 2, 5, 7, 8, 13])
@pytest.mark.parametrize("num_replicas", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("drop_last", [False, True])
def test_lazy_rank_slice_matches_materialized_oracle(num_batches, num_replicas, drop_last):
    for rank in range(num_replicas):
        sampler = _make_sampler(
            num_batches,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=False,
            drop_last=drop_last,
        )
        expected = _materialized_reference(
            sampler._ensure_batches(collective=True),
            rank=rank,
            num_replicas=num_replicas,
            drop_last=drop_last,
            start=0,
        )
        assert list(sampler) == expected
        assert len(sampler) == len(expected)


@pytest.mark.parametrize("num_batches,num_replicas", [(7, 3), (8, 3), (5, 4), (2, 8)])
def test_lazy_rank_slice_matches_oracle_after_resume_skip(num_batches, num_replicas):
    consumed_per_rank = 1
    for rank in range(num_replicas):
        sampler = _make_sampler(
            num_batches,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=False,
            start_global_batch=consumed_per_rank * num_replicas,
        )
        expected = _materialized_reference(
            sampler._ensure_batches(collective=True),
            rank=rank,
            num_replicas=num_replicas,
            drop_last=False,
            start=consumed_per_rank,
        )
        assert list(sampler) == expected


def test_lazy_rank_slice_matches_oracle_with_shuffle():
    dataset = _MetadataOnlyDataset([1, 3, 2, 1, 4, 2, 3, 1, 2, 4, 1])
    for rank in range(3):
        sampler = ToolkitBatchSampler(
            dataset,
            max_atoms_per_rank=4,
            max_atoms_per_pack=4,
            num_replicas=3,
            rank=rank,
            shuffle=True,
            seed=11,
        )
        sampler.set_epoch_and_start_iteration(2, 0)
        expected = _materialized_reference(
            sampler._ensure_batches(collective=True), rank=rank, num_replicas=3, drop_last=False, start=0
        )
        assert list(sampler) == expected


# ---------------------------------------------------------------------------
# padding_duplicate_positions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_batches,num_replicas", [(7, 3), (5, 4), (2, 8), (1, 2)])
def test_padding_positions_flag_exactly_the_wrap_duplicates(num_batches, num_replicas):
    remainder = num_batches % num_replicas
    per_rank = math.ceil(num_batches / num_replicas)
    unflagged: list[list[int]] = []
    flagged_global = 0
    for rank in range(num_replicas):
        sampler = _make_sampler(num_batches, num_replicas=num_replicas, rank=rank, shuffle=False)
        emitted = list(sampler)
        assert len(emitted) == per_rank  # equal per-rank counts (collective symmetry)
        positions = sampler.padding_duplicate_positions()
        if remainder == 0 or rank < remainder:
            assert positions == frozenset()
        else:
            assert positions == frozenset({per_rank - 1})
        flagged_global += len(positions)
        unflagged.extend(batch for i, batch in enumerate(emitted) if i not in positions)
    # Unflagged batches cover every global batch exactly once.
    assert sorted(idx for batch in unflagged for idx in batch) == list(range(num_batches))
    assert flagged_global == (0 if remainder == 0 else num_replicas - remainder)


def test_padding_positions_empty_for_drop_last_and_exact_division():
    sampler = _make_sampler(6, num_replicas=3, rank=2, shuffle=False)
    assert sampler.padding_duplicate_positions() == frozenset()
    sampler = _make_sampler(7, num_replicas=3, rank=2, shuffle=False, drop_last=True)
    assert sampler.padding_duplicate_positions() == frozenset()


def test_padding_positions_follow_resume_skip():
    # 7 batches, W=3 -> rank 2's last per-rank position is the duplicate. After
    # consuming 2 per-rank batches, only the duplicate remains, at position 0.
    sampler = _make_sampler(7, num_replicas=3, rank=2, shuffle=False, start_global_batch=6)
    assert len(list(sampler)) == 1
    assert sampler.padding_duplicate_positions() == frozenset({0})
