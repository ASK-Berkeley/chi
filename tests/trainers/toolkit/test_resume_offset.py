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

"""Per-rank -> global resume-offset conversion for the train stream.

The strategy's ``batch_count`` is PER-RANK while
``ToolkitBatchSampler.start_global_batch`` is a GLOBAL offset (rank r consumes
global batches ``r, r+W, ...``), so resume multiplies by the save-time DP world
size (``_resume_global_batch_offset``). Pins the sampler+conversion contract:
resuming with the converted offset yields exactly the remaining per-rank
sequence a continuous run would.
"""

from __future__ import annotations

import logging

import pytest

from chi.data import ToolkitBatchSampler
from chi.trainers.toolkit.main import _resume_global_batch_offset


class _MetadataOnlyDataset:
    """natoms metadata only — the sampler never loads actual samples."""

    def __init__(self, natoms):
        self.natoms = list(natoms)

    def __len__(self):
        return len(self.natoms)

    def get_metadata(self, attr, idx):
        assert attr == "natoms"
        return [self.natoms[i] for i in idx]


def _rank_stream(dataset, *, rank, num_replicas, start_global_batch=0):
    sampler = ToolkitBatchSampler(
        dataset,
        max_atoms_per_rank=4,
        max_atoms_per_pack=4,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=False,
        start_global_batch=start_global_batch,
    )
    return list(sampler)


def test_converted_offset_continues_each_ranks_stream():
    world = 3
    consumed_per_rank = 2  # the strategy's per-rank batch_count at save time
    dataset = _MetadataOnlyDataset([2] * 24)  # 12 global batches of 2 samples

    state = {"batch_count": consumed_per_rank, "dp_world_size": world}
    offset = _resume_global_batch_offset(state, world)
    assert offset == consumed_per_rank * world

    for rank in range(world):
        full = _rank_stream(dataset, rank=rank, num_replicas=world)
        assert len(full) == 4
        resumed = _rank_stream(dataset, rank=rank, num_replicas=world, start_global_batch=offset)
        # Same remaining sequence as a continuous run, on every rank.
        assert resumed == full[consumed_per_rank:]
        # The pre-fix behavior — feeding the per-rank counter straight into
        # the global offset — replays already-consumed data instead.
        under_skipped = _rank_stream(dataset, rank=rank, num_replicas=world, start_global_batch=consumed_per_rank)
        assert under_skipped != full[consumed_per_rank:]


def test_single_replica_offset_is_identity():
    assert _resume_global_batch_offset({"batch_count": 7, "dp_world_size": 1}, 1) == 7


def test_legacy_checkpoint_without_world_size_assumes_current(caplog):
    state = {"batch_count": 5, "dp_world_size": None}
    with caplog.at_level(logging.WARNING, logger="chi.trainers.toolkit.main"):
        assert _resume_global_batch_offset(state, 4) == 20
    assert any("dp_world_size" in r.getMessage() for r in caplog.records)

    # Single-process resume of a legacy checkpoint is exact: no warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="chi.trainers.toolkit.main"):
        assert _resume_global_batch_offset(state, 1) == 5
    assert not caplog.records


def test_world_size_mismatch_raises():
    # Deliberate hard error: the restored per-rank batch_count would be
    # re-saved against the new world size and mis-skip the NEXT resume.
    with pytest.raises(RuntimeError, match="saved at DP world size 8"):
        _resume_global_batch_offset({"batch_count": 5, "dp_world_size": 8}, 4)


# ---------------------------------------------------------------------------
# Multi-epoch resume: MicrobatchStream._resolve_resume_position
# ---------------------------------------------------------------------------

from omegaconf import OmegaConf  # noqa: E402

from chi.data.microbatch import MicrobatchStream  # noqa: E402


def _bare_stream(natoms, *, world, rank, consumed, cache=None, seed=0):
    """MicrobatchStream with only the attrs the resume-resolve path reads."""
    stream = object.__new__(MicrobatchStream)
    stream.run_cfg = OmegaConf.create(
        {
            "data": {
                "packing": {
                    "max_atoms_per_rank": 4,
                    "max_atoms_per_pack": 4,
                    "min_atoms": 0,
                    "max_samples_per_batch": None,
                }
            },
            "job": {"seed": seed},
        }
    )
    stream.split = "train"
    stream.dataset = _MetadataOnlyDataset(natoms)
    stream.num_replicas = world
    stream.rank = rank
    stream.epoch = 0
    stream._start_global_batch = consumed
    stream._epoch_counts_cache = str(cache) if cache else None
    return stream


# Heterogeneous sizes so packing gives per-epoch-varying batch counts (making
# the multi-epoch map a walk, not a division).
_NATOMS = [1, 3, 2, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2, 2, 1, 4, 3, 1]


def _epoch_counts(world, n_epochs):
    counts = []
    for epoch in range(n_epochs):
        stream = _bare_stream(_NATOMS, world=world, rank=0, consumed=0)
        counts.append(stream._build_sampler(epoch, 0).num_global_batches())
    return counts


def test_multi_epoch_resume_resolves_epoch_and_offset():
    world = 3
    e0, e1 = _epoch_counts(world, 2)
    import math

    served_e0 = math.ceil(e0 / world) * world
    k = min(4, e1 - 1)  # within-epoch-1 global offset
    stream = _bare_stream(_NATOMS, world=world, rank=0, consumed=served_e0 + k)
    stream._resolve_resume_position()
    assert (stream.epoch, stream._start_global_batch) == (1, k)


def test_multi_epoch_resume_matches_continuous_per_rank_stream():
    world = 3
    e0, _ = _epoch_counts(world, 2)
    import math

    served_e0 = math.ceil(e0 / world) * world
    consumed_in_e1_per_rank = 2
    consumed = served_e0 + consumed_in_e1_per_rank * world

    for rank in range(world):
        stream = _bare_stream(_NATOMS, world=world, rank=rank, consumed=consumed)
        stream._resolve_resume_position()
        assert stream.epoch == 1
        resumed = list(stream._build_sampler(stream.epoch, stream._start_global_batch))
        full_e1 = list(stream._build_sampler(1, 0))
        assert resumed == full_e1[consumed_in_e1_per_rank:]


def test_resume_in_padded_tail_starts_next_epoch():
    world = 4
    e0, _ = _epoch_counts(world, 2)
    import math

    served_e0 = math.ceil(e0 / world) * world
    if served_e0 == e0:
        pytest.skip("epoch 0 count divides the world size; no padded tail")
    # Offsets inside [e0, served_e0) are wrap-padding duplicates.
    stream = _bare_stream(_NATOMS, world=world, rank=0, consumed=e0)
    stream._resolve_resume_position()
    assert (stream.epoch, stream._start_global_batch) == (1, 0)


def test_epoch_counts_cache_roundtrip(tmp_path):
    import json
    import math

    world = 3
    e0, e1 = _epoch_counts(world, 2)
    served_e0 = math.ceil(e0 / world) * world
    cache = tmp_path / "epoch_batch_counts.json"

    stream = _bare_stream(_NATOMS, world=world, rank=0, consumed=served_e0 + 1, cache=cache)
    stream._resolve_resume_position()
    payload = json.loads(cache.read_text())
    assert payload["counts"]["0"] == e0
    assert payload["counts"]["1"] == e1

    # Second resolve consumes the cache: no fresh sampler walks needed.
    stream2 = _bare_stream(_NATOMS, world=world, rank=0, consumed=served_e0 + 1, cache=cache)
    stream2._build_sampler = None  # would raise if the walk recomputed
    stream2._resolve_resume_position()
    assert (stream2.epoch, stream2._start_global_batch) == (1, 1)

    # A stale fingerprint (different seed) is ignored, not trusted.
    stream3 = _bare_stream(_NATOMS, world=world, rank=0, consumed=1, cache=cache, seed=99)
    stream3._resolve_resume_position()
    assert stream3.epoch == 0
