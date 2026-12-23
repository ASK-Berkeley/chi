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

"""LOCAL_RANK-0 staging failures must leave a ``.failed`` marker (no peer hang).

Peers poll for up to ``_HANDSHAKE_TIMEOUT_S`` (1800 s in prod). Before the marker,
a rank-0 staging crash (builder raise, ENOSPC, corrupt ``meta.json``) let rank 0
fail into the collective fallback while peers kept polling past the collective
timeout — a disk hiccup became a hard distributed abort. Now every rank-0 exit
leaves a marker, peers treat ``.failed`` as immediate ``SharedIndexUnavailable``,
and a fresh attempt clears any stale marker.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest

import chi.data.shared_index_store as store
from chi.data.batch_sampler import ToolkitBatchSampler
from chi.data.index_cache import SharedIndexUnavailable
from chi.data.index_kernels import build_index
from chi.data.shared_index_store import load_shared_index, save_index


class _SynthDataset:
    """``len`` + vectorized ``get_metadata("natoms", idx)`` — enough to build."""

    def __init__(self, natoms) -> None:
        self._natoms = np.asarray(natoms, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._natoms.shape[0])

    def get_metadata(self, attr: str, idx):  # noqa: ANN001
        if attr != "natoms":
            return None
        return self._natoms[np.asarray(idx, dtype=np.int64)]


_EPOCH = 3
_BUILD_KW = {
    "max_atoms_per_rank": 64,
    "max_atoms_per_pack": 20,
    "min_atoms": 0,
    "max_num_samples_per_batch": 6,
    "shuffle": True,
    "seed": 7,
    "epoch": _EPOCH,
}


@pytest.fixture(autouse=True)
def _hermetic_shm(tmp_path, monkeypatch):
    """Stage into tmp (not /dev/shm) and bound any regression to seconds, not 1800 s."""
    monkeypatch.setattr(store, "DEFAULT_STAGING_ROOT", str(tmp_path / "shm"))
    monkeypatch.setattr(store, "_HANDSHAKE_TIMEOUT_S", 3.0)
    monkeypatch.setattr(store, "_HANDSHAKE_POLL_S", 0.05)


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    return _SynthDataset(rng.integers(1, 30, size=400))


def _shm_epoch_dir(cache_key: str, epoch: int = _EPOCH) -> str:
    return os.path.join(store.DEFAULT_STAGING_ROOT, store._job_id(), cache_key, f"e{epoch}")


def _markers(cache_key: str, epoch: int = _EPOCH) -> set[str]:
    shm = _shm_epoch_dir(cache_key, epoch)
    return {name for name in (".ready", ".absent", ".failed") if os.path.exists(os.path.join(shm, name))}


def _save_entry(dataset, tmp_path) -> str:
    flat, offsets, meta = build_index(dataset, **_BUILD_KW)
    cache_dir = str(tmp_path / "key")
    save_index(cache_dir, _EPOCH, flat, offsets, meta)
    return cache_dir


def test_builder_crash_leaves_failed_marker(dataset, tmp_path):
    """An uncaught builder() raise must still signal the intra-node peers."""

    def _boom():
        raise RuntimeError("simulated builder crash")

    with pytest.raises(RuntimeError, match="simulated builder crash"):
        load_shared_index(
            str(tmp_path / "missing"),
            _EPOCH,
            cache_key="bcrash",
            num_virtual=len(dataset),
            builder=_boom,
        )
    assert _markers("bcrash") == {".failed"}


def test_peer_await_fails_fast_on_failed_marker(dataset, tmp_path, monkeypatch):
    """A simulated peer raises SharedIndexUnavailable promptly — no timeout wait."""

    def _boom():
        raise RuntimeError("simulated builder crash")

    with pytest.raises(RuntimeError):
        load_shared_index(str(tmp_path / "missing"), _EPOCH, cache_key="peer", num_virtual=len(dataset), builder=_boom)

    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    t0 = time.monotonic()
    with pytest.raises(SharedIndexUnavailable, match="failed to stage"):
        load_shared_index(str(tmp_path / "missing"), _EPOCH, cache_key="peer", num_virtual=len(dataset), builder=_boom)
    # Marker fail-fast, not the (already tiny) poll deadline.
    assert time.monotonic() - t0 < 1.0


def test_shm_copy_failure_leaves_failed_marker(dataset, tmp_path, monkeypatch):
    """ENOSPC while copying the staged arrays (cache-hit path) must mark .failed."""
    cache_dir = _save_entry(dataset, tmp_path)

    def _enospc(src, dst, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store.shutil, "copyfile", _enospc)
    with pytest.raises(OSError, match="No space left"):
        load_shared_index(cache_dir, _EPOCH, cache_key="enospc", num_virtual=len(dataset))
    assert _markers("enospc") == {".failed"}


def _corrupt_fingerprint(cache_dir: str) -> None:
    meta_path = os.path.join(cache_dir, f"e{_EPOCH}", "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    meta["reader_real_sizes"] = 42  # scalar where `[int(v) for v in stored]` expects a list
    with open(meta_path, "w") as f:
        json.dump(meta, f)


def test_corrupt_meta_fingerprint_rebuilds_with_builder(dataset, tmp_path):
    """A meta.json with a garbage fingerprint field is a STALE entry, not a crash:
    ``_cache_entry_ok`` returns False (no escaping TypeError) and the builder
    self-heals — ``.ready``, never ``.failed``."""
    cache_dir = _save_entry(dataset, tmp_path)
    _corrupt_fingerprint(cache_dir)

    shared = load_shared_index(
        cache_dir,
        _EPOCH,
        cache_key="cmeta",
        num_virtual=len(dataset),
        reader_fingerprint={"reader_real_sizes": [len(dataset)]},
        builder=lambda: build_index(dataset, **_BUILD_KW),
    )
    assert shared is not None
    assert len(shared) > 0
    assert _markers("cmeta") == {".ready"}


def test_corrupt_meta_fingerprint_without_builder_marks_absent(dataset, tmp_path):
    """No builder + garbage fingerprint -> the agree-to-fallback ``.absent``
    protocol (all ranks see None), same as any other stale entry."""
    cache_dir = _save_entry(dataset, tmp_path)
    _corrupt_fingerprint(cache_dir)

    shared = load_shared_index(
        cache_dir,
        _EPOCH,
        cache_key="cmeta0",
        num_virtual=len(dataset),
        reader_fingerprint={"reader_real_sizes": [len(dataset)]},
    )
    assert shared is None
    assert _markers("cmeta0") == {".absent"}


def test_stale_failed_marker_cleared_on_fresh_attempt(dataset, tmp_path):
    """A .failed from a previous attempt must not poison a healthy rebuild."""
    shm = _shm_epoch_dir("stale")
    os.makedirs(shm)
    store._touch(os.path.join(shm, ".failed"))

    shared = load_shared_index(
        str(tmp_path / "missing"),
        _EPOCH,
        cache_key="stale",
        num_virtual=len(dataset),
        builder=lambda: build_index(dataset, **_BUILD_KW),
    )
    assert shared is not None
    assert len(shared) > 0
    assert _markers("stale") == {".ready"}


def test_absent_marker_still_wins_over_nothing(dataset, tmp_path):
    """No entry + no builder stays the .absent (agree-to-fallback) protocol."""
    shared = load_shared_index(
        str(tmp_path / "missing"), _EPOCH, cache_key="absent", num_virtual=len(dataset), builder=None
    )
    assert shared is None
    assert _markers("absent") == {".absent"}


def test_sampler_peer_falls_back_inline_promptly_after_rank0_crash(tmp_path, monkeypatch):
    """End-to-end: rank-0 crash -> peer sampler degrades to the inline build fast."""
    natoms = [1, 3, 2, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2, 2]
    dataset = _SynthDataset(natoms)
    cache_dir = str(tmp_path / "idx")

    def _boom():
        raise RuntimeError("simulated builder crash")

    with pytest.raises(RuntimeError):
        load_shared_index(cache_dir, 0, cache_key="speer", num_virtual=len(dataset), builder=_boom)

    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    def _make(**extra):
        sampler = ToolkitBatchSampler(
            _SynthDataset(natoms), max_atoms_per_rank=4, max_atoms_per_pack=4, seed=7, shuffle=True, **extra
        )
        sampler.set_epoch_and_start_iteration(0, 0)
        return sampler

    t0 = time.monotonic()
    peer = _make(index_cache_dir=cache_dir, cache_key="speer")
    inline = _make()  # no cache dir -> pure _prepare_batches path
    # iter() first: list() would length-hint through the probing __len__, which
    # raises on a broken cache; the inline fallback under test lives in __iter__.
    assert list(iter(peer)) == list(inline)
    assert time.monotonic() - t0 < 2.0  # fail-fast marker, not the poll deadline
