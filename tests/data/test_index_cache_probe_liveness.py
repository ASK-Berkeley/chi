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

"""Builder-liveness protocol for count probes (``.building`` + ``_await_marker(probe=True)``).

A count probe (``collective=False``) can run on a subset of ranks, so no marker may
ever appear. Before this protocol the probe slept the full ``_HANDSHAKE_TIMEOUT_S``
(1800 s) until the NCCL watchdog aborted the healthy ranks first, masking the loud
``SharedIndexUnavailable``. Now ``_builder_prepare`` touches ``.building`` before any
work and clears it on exit; a probe fails fast after ``_PROBE_GRACE_S`` unless a
FRESH ``.building`` shows a live builder (a stale one is a crashed builder and must
not extend the wait). Iteration waits keep the full deadline (the collective
fallback bounds them).
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

import chi.data.shared_index_store as store
from chi.data.batch_sampler import ToolkitBatchSampler
from chi.data.index_cache import SharedIndexUnavailable
from chi.data.index_kernels import build_index
from chi.data.shared_index_store import load_shared_index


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
    """Stage into tmp and test-scale the timing constants.

    Grace (0.4 s) << deadline (8 s), so the two outcomes are distinguishable by
    elapsed time: a grace-bounded raise lands under 3 s, a deadline-bounded one
    can't land before 8 s.
    """
    monkeypatch.setattr(store, "DEFAULT_STAGING_ROOT", str(tmp_path / "shm"))
    monkeypatch.setattr(store, "_HANDSHAKE_TIMEOUT_S", 8.0)
    monkeypatch.setattr(store, "_HANDSHAKE_POLL_S", 0.05)
    monkeypatch.setattr(store, "_PROBE_GRACE_S", 0.4)


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    return _SynthDataset(rng.integers(1, 30, size=400))


def _as_probing_peer(monkeypatch):
    """Simulate a non-builder rank: LOCAL_RANK != 0 never enters staging."""
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")


def _shm_epoch_dir(cache_key: str, epoch: int = _EPOCH) -> str:
    return os.path.join(store.DEFAULT_STAGING_ROOT, store._job_id(), cache_key, f"e{epoch}")


def test_probe_with_no_builder_in_flight_fails_fast(dataset, tmp_path, monkeypatch):
    """The masked-diagnostic scenario: a lone probing peer, nobody staging ->
    raise within the grace, not the (production 1800 s) handshake deadline."""
    _as_probing_peer(monkeypatch)
    t0 = time.monotonic()
    with pytest.raises(SharedIndexUnavailable, match="no builder in flight"):
        load_shared_index(str(tmp_path / "missing"), _EPOCH, cache_key="lone", num_virtual=len(dataset), probe=True)
    assert time.monotonic() - t0 < 3.0  # grace-bounded, nowhere near the 8 s deadline


def test_probe_with_fresh_building_waits_until_ready(dataset, tmp_path, monkeypatch):
    """A fresh .building = legitimate build in flight (the all-ranks-probe
    first-resume case): the probe outlives the grace and succeeds once .ready
    lands."""
    _as_probing_peer(monkeypatch)
    shm = _shm_epoch_dir("wait")
    os.makedirs(shm)
    flat, offsets, _ = build_index(dataset, **_BUILD_KW)
    store._stage_arrays_to_shm(shm, flat=flat, offsets=offsets)
    store._touch(os.path.join(shm, ".building"))

    delay = 1.2  # several grace periods past the fast-path raise point

    def _finish_build():
        time.sleep(delay)
        store._touch(os.path.join(shm, ".ready"))

    worker = threading.Thread(target=_finish_build)
    t0 = time.monotonic()
    worker.start()
    try:
        shared = load_shared_index(
            str(tmp_path / "missing"), _EPOCH, cache_key="wait", num_virtual=len(dataset), probe=True
        )
    finally:
        worker.join()
    assert shared is not None
    assert len(shared) > 0
    assert time.monotonic() - t0 >= 1.0  # actually waited well past the 0.4 s grace


def test_stale_building_does_not_extend_probe_wait(dataset, tmp_path, monkeypatch):
    """.building from a crashed previous run (mtime older than the handshake
    timeout, backdated via os.utime) is NOT a live builder: the probe still
    fails within the grace."""
    _as_probing_peer(monkeypatch)
    shm = _shm_epoch_dir("staleb")
    os.makedirs(shm)
    marker = os.path.join(shm, ".building")
    store._touch(marker)
    backdate = time.time() - (store._HANDSHAKE_TIMEOUT_S + 60.0)
    os.utime(marker, (backdate, backdate))

    t0 = time.monotonic()
    with pytest.raises(SharedIndexUnavailable, match="no builder in flight"):
        load_shared_index(str(tmp_path / "missing"), _EPOCH, cache_key="staleb", num_virtual=len(dataset), probe=True)
    assert time.monotonic() - t0 < 3.0  # grace-bounded despite the stale marker


def test_iteration_wait_keeps_full_deadline(dataset, tmp_path, monkeypatch):
    """probe=False (ITERATION) never takes the fast path: with no builder in
    flight it polls out the full handshake deadline, then times out loudly —
    the collective fallback is what bounds iteration waits."""
    _as_probing_peer(monkeypatch)
    monkeypatch.setattr(store, "_HANDSHAKE_TIMEOUT_S", 1.0)
    t0 = time.monotonic()
    with pytest.raises(SharedIndexUnavailable, match="Timed out"):
        load_shared_index(str(tmp_path / "missing"), _EPOCH, cache_key="iterw", num_virtual=len(dataset))
    assert time.monotonic() - t0 >= 1.0  # full deadline, no grace fast path


def test_builder_lifecycle_removes_building_marker(dataset, tmp_path):
    """LOCAL_RANK 0's terminal exits supersede .building: success leaves only
    .ready, a staging crash only .failed — a finished attempt can never be
    mistaken for an in-flight build by a later probe."""
    shared = load_shared_index(
        str(tmp_path / "missing"),
        _EPOCH,
        cache_key="life",
        num_virtual=len(dataset),
        builder=lambda: build_index(dataset, **_BUILD_KW),
    )
    assert shared is not None
    shm = _shm_epoch_dir("life")
    assert os.path.exists(os.path.join(shm, ".ready"))
    assert not os.path.exists(os.path.join(shm, ".building"))

    def _boom():
        raise RuntimeError("simulated builder crash")

    with pytest.raises(RuntimeError, match="simulated builder crash"):
        load_shared_index(
            str(tmp_path / "missing2"), _EPOCH, cache_key="life2", num_virtual=len(dataset), builder=_boom
        )
    shm2 = _shm_epoch_dir("life2")
    assert os.path.exists(os.path.join(shm2, ".failed"))
    assert not os.path.exists(os.path.join(shm2, ".building"))


def test_stale_building_superseded_by_fresh_build(dataset, tmp_path):
    """A leftover stale .building must not poison a healthy rebuild: the fresh
    attempt refreshes it (mtime), stages, and exits with .ready only."""
    shm = _shm_epoch_dir("heal")
    os.makedirs(shm)
    marker = os.path.join(shm, ".building")
    store._touch(marker)
    backdate = time.time() - (store._HANDSHAKE_TIMEOUT_S + 60.0)
    os.utime(marker, (backdate, backdate))

    shared = load_shared_index(
        str(tmp_path / "missing"),
        _EPOCH,
        cache_key="heal",
        num_virtual=len(dataset),
        builder=lambda: build_index(dataset, **_BUILD_KW),
    )
    assert shared is not None
    assert not os.path.exists(marker)
    assert os.path.exists(os.path.join(shm, ".ready"))


def test_sampler_count_probe_fails_fast_when_nobody_builds(tmp_path, monkeypatch):
    """End-to-end: the multi-process trainer ``_count_fn`` fallback probing on ONE rank (nobody
    staging) raises the loud ``SharedIndexUnavailable`` within the grace instead of
    stalling into the other ranks' collective watchdog."""
    _as_probing_peer(monkeypatch)
    sampler = ToolkitBatchSampler(
        _SynthDataset([1, 3, 2, 1, 4, 2, 3, 1, 2, 4]),
        max_atoms_per_rank=4,
        max_atoms_per_pack=4,
        seed=7,
        shuffle=True,
        index_cache_dir=str(tmp_path / "idx"),
        cache_key="cprobe",
    )
    sampler.set_epoch_and_start_iteration(0, 0)
    t0 = time.monotonic()
    with pytest.raises(SharedIndexUnavailable, match="count probe") as excinfo:
        sampler.num_global_batches()
    assert "no builder in flight" in str(excinfo.value)  # the liveness diagnostic rode along
    assert time.monotonic() - t0 < 3.0
