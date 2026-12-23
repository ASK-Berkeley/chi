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

"""Collective shared-index fallback (``ToolkitBatchSampler._load_or_prepare_batches``).

The shared bucket shuffle and the inline ``torch.randperm`` build are different
permutations, so a rank falling back alone desynchronizes the global schedule. On
the ITERATION path the fix all-reduces a failure flag: if ANY rank failed, ALL
discard the shared index and rebuild inline from the same seed. COUNT PROBES can
run on a subset of ranks, so they never enter that collective — a failed probe
raises ``SharedIndexUnavailable`` instead of packing a different-count inline
permutation.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

import chi.data.batch_sampler as batch_sampler_mod
import chi.data.shared_index_store as store
from chi.data.batch_sampler import ToolkitBatchSampler
from chi.data.index_cache import SharedIndexUnavailable


class _MetadataOnlyDataset:
    """natoms metadata only — the sampler never loads actual samples."""

    def __init__(self, natoms):
        self.natoms = list(natoms)

    def __len__(self):
        return len(self.natoms)

    def get_metadata(self, attr, idx):
        assert attr == "natoms"
        return [self.natoms[i] for i in idx]


_NATOMS = [1, 3, 2, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2, 2]


def _make_sampler(*, rank=0, num_replicas=1, index_cache_dir=None, cache_key=None, **extra):
    sampler = ToolkitBatchSampler(
        _MetadataOnlyDataset(_NATOMS),
        max_atoms_per_rank=4,
        max_atoms_per_pack=4,
        num_replicas=num_replicas,
        rank=rank,
        seed=7,
        shuffle=True,
        index_cache_dir=index_cache_dir,
        cache_key=cache_key,
        **extra,
    )
    sampler.set_epoch_and_start_iteration(0, 0)
    return sampler


def test_load_failure_falls_back_inline_without_dist(tmp_path, monkeypatch, capsys):
    """Single-process projection: local failure -> inline build, loudly.

    ``list(iter(...))`` not ``list(...)``: the latter length-hints via __len__ (a
    PROBE that raises on a broken cache); the iteration fallback starts at __iter__.
    """

    def _boom(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(store, "load_shared_index", _boom)
    sampler = _make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="flt")
    inline = _make_sampler()  # no cache dir -> pure _prepare_batches path
    assert list(iter(sampler)) == list(inline)
    out = capsys.readouterr().out
    assert "shared index unavailable" in out
    assert "No space left on device" in out


def test_none_result_counts_as_failure_and_falls_back(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(store, "load_shared_index", lambda *a, **k: None)
    sampler = _make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="flt2")
    inline = _make_sampler()
    assert list(iter(sampler)) == list(inline)
    assert "no shared index staged" in capsys.readouterr().out


def test_require_staged_index_refuses_the_inline_fallback(tmp_path, monkeypatch):
    """``data.packing.require_staged_index`` true: a failed staging stops the run instead of building the index inline."""
    monkeypatch.setattr(store, "load_shared_index", lambda *a, **k: None)
    sampler = _make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="req", require_staged_index=True)
    with pytest.raises(SharedIndexUnavailable, match=r"data\.packing\.require_staged_index=true forbids the inline"):
        list(iter(sampler))


def test_the_staging_root_reaches_the_loader_and_defaults_to_dev_shm(tmp_path, monkeypatch):
    """``cluster.sampler_index_root`` travels with the sampler into ``load_shared_index``; absent, the default root."""
    seen = []

    def _spy(*args, **kwargs):
        seen.append(kwargs.get("staging_root"))
        return None

    monkeypatch.setattr(store, "load_shared_index", _spy)
    for root in (str(tmp_path / "nvme"), None):
        list(iter(_make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="root", staging_root=root)))
    assert seen[0] == str(tmp_path / "nvme") and seen[1] is None
    assert store.staging_root_of({"cluster": {"sampler_index_root": "/x"}}) == "/x"
    assert store.staging_root_of({"cluster": {}}) == store.DEFAULT_STAGING_ROOT == "/dev/shm/sampler_index"


def test_fallback_flag_logic_projection():
    """The flag decision itself: failure -> True, success -> False (no dist)."""
    sampler = _make_sampler()
    assert sampler._shared_index_failed_anywhere("simulated") is True
    assert sampler._shared_index_failed_anywhere(None) is False


def test_flag_collective_runs_on_success_and_failure_world1(tmp_path, monkeypatch):
    """With a (trivial) world the collective runs symmetrically on both paths."""
    owns_pg = not torch.distributed.is_initialized()
    if owns_pg:
        torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", world_size=1, rank=0)
    try:
        calls: list[float] = []
        real_all_reduce = torch.distributed.all_reduce

        def _spy(tensor, *args, **kwargs):
            calls.append(float(tensor))
            return real_all_reduce(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.distributed, "all_reduce", _spy)
        sampler = _make_sampler()
        assert sampler._shared_index_failed_anywhere(None) is False
        assert sampler._shared_index_failed_anywhere("simulated") is True
        assert calls == [0.0, 1.0]  # ran on BOTH the success and failure paths
    finally:
        if owns_pg:
            torch.distributed.destroy_process_group()


# ---------------------------------------------------------------------------
# Count probes: collective-free, raise instead of falling back
# ---------------------------------------------------------------------------


def _spy_sampler_all_reduce(monkeypatch):
    """Record every ``all_reduce`` the sampler issues (module-bound import)."""
    calls: list[float] = []
    real = batch_sampler_mod.all_reduce

    def _spy(value, *args, **kwargs):
        calls.append(float(value))
        return real(value, *args, **kwargs)

    monkeypatch.setattr(batch_sampler_mod, "all_reduce", _spy)
    return calls


def test_probe_failure_raises_without_entering_collective(tmp_path, monkeypatch):
    """PROBE: shared-index failure -> SharedIndexUnavailable; the flag all-reduce is
    never entered and no inline permutation is built (its count differs, corrupting
    resume offsets). ITERATION on the same sampler still gets the collective
    fallback."""
    owns_pg = not torch.distributed.is_initialized()
    if owns_pg:
        torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", world_size=1, rank=0)
    try:
        calls = _spy_sampler_all_reduce(monkeypatch)

        def _boom(*args, **kwargs):
            raise OSError("No space left on device")

        monkeypatch.setattr(store, "load_shared_index", _boom)
        sampler = _make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="probe")
        with pytest.raises(SharedIndexUnavailable, match="count probe"):
            sampler.num_global_batches()
        with pytest.raises(SharedIndexUnavailable, match="count probe"):
            len(sampler)
        assert calls == []  # no collective on the probe path

        # Iteration keeps the collective fallback: one flag all-reduce then
        # the identical-seed inline build. (iter() first; list() re-raises via __len__.)
        assert list(iter(sampler)) == list(_make_sampler())
        assert calls == [1.0]
    finally:
        if owns_pg:
            torch.distributed.destroy_process_group()


def test_probe_success_is_collective_free_and_counts_shared_index(tmp_path, monkeypatch):
    """A healthy probe reads the shared index (never the inline permutation —
    the counts differ) without touching any collective."""
    owns_pg = not torch.distributed.is_initialized()
    if owns_pg:
        torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", world_size=1, rank=0)
    try:
        calls = _spy_sampler_all_reduce(monkeypatch)
        fake_shared = [[0], [1], [2]]
        monkeypatch.setattr(store, "load_shared_index", lambda *a, **k: fake_shared)
        sampler = _make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="probeok")
        assert sampler.num_global_batches() == len(fake_shared)
        assert calls == []
    finally:
        if owns_pg:
            torch.distributed.destroy_process_group()


def test_probe_built_cache_does_not_bypass_iteration_collective(tmp_path, monkeypatch):
    """Guarantee: a successful probe pre-populates the batch cache, but
    the first ITERATION call re-runs the shared-vs-inline decision collectively
    (fresh load + flag all-reduce); steady-state iteration then reuses it."""
    owns_pg = not torch.distributed.is_initialized()
    if owns_pg:
        torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", world_size=1, rank=0)
    try:
        calls = _spy_sampler_all_reduce(monkeypatch)
        loads: list[dict] = []
        fake_shared = [[0], [1]]

        def _load(*args, **kwargs):
            loads.append(kwargs)
            return fake_shared

        monkeypatch.setattr(store, "load_shared_index", _load)
        sampler = _make_sampler(index_cache_dir=str(tmp_path / "idx"), cache_key="rerun")

        assert sampler.num_global_batches() == 2  # probe: loads, no collective
        assert (len(loads), calls) == (1, [])

        assert list(sampler) == fake_shared  # iteration re-decides collectively
        assert (len(loads), calls) == (2, [0.0])

        assert list(sampler) == fake_shared  # steady state: cache reused as-is
        assert (len(loads), calls) == (2, [0.0])
    finally:
        if owns_pg:
            torch.distributed.destroy_process_group()


# ---------------------------------------------------------------------------
# 2-process gloo: one rank fails -> BOTH ranks converge on the inline build
# ---------------------------------------------------------------------------


def _rank_entry(rank: int, world: int, tmp_dir: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{tmp_dir}/pg",
        world_size=world,
        rank=rank,
    )
    try:
        import chi.data.shared_index_store as index_cache_mod

        fake_shared = [[999]]  # what a healthy rank would have used

        def _load(*args, **kwargs):
            if rank == 1:
                raise OSError("No space left on device (simulated, rank 1)")
            return fake_shared

        index_cache_mod.load_shared_index = _load
        sampler = _make_sampler(
            rank=rank,
            num_replicas=world,
            index_cache_dir=os.path.join(tmp_dir, "idx"),
            cache_key="spawn",
        )
        batches = sampler._ensure_batches(collective=True)  # the iteration path
        with open(os.path.join(tmp_dir, f"rank{rank}.json"), "w") as f:
            json.dump([list(batch) for batch in batches], f)
    finally:
        torch.distributed.destroy_process_group()


def test_one_failed_rank_forces_identical_inline_build_on_all_ranks(tmp_path):
    world = 2
    torch.multiprocessing.spawn(_rank_entry, args=(world, str(tmp_path)), nprocs=world, join=True)

    schedules = []
    for rank in range(world):
        with open(tmp_path / f"rank{rank}.json") as f:
            schedules.append(json.load(f))
    # Both ranks abandoned the shared index (rank 0's load succeeded!) and built
    # the SAME inline permutation.
    assert schedules[0] == schedules[1]
    assert schedules[0] != [[999]]
    inline = _make_sampler()._ensure_batches(collective=True)
    assert schedules[0] == [list(batch) for batch in inline]
