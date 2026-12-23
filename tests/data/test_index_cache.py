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

import numpy as np
import pytest

from chi.data.batch_sampler import ToolkitBatchSampler
from chi.data.index_cache import dataset_reader_fingerprint, read_cached_num_batches
from chi.data.index_kernels import build_index
from chi.data.shared_index_store import cleanup_job_shm, load_shared_index, save_index


class _FakeReader:
    """Minimal nvalchemi-Reader stand-in: ``__len__`` + ``natoms``."""

    def __init__(self, natoms):
        self._n = np.asarray(natoms, dtype=np.int64)

    def __len__(self):
        return int(self._n.shape[0])

    @property
    def natoms(self):
        return self._n


def test_multitoolkit_get_metadata_bulk_matches_per_index():
    from chi.data.multi_dataset import MultiToolkitDataset

    # Oversampling (ratio > 1) makes readers wrap (virtual > real), exercising the
    # modulo in the (reader, internal) -> global-frame mapping.
    readers = [_FakeReader([3, 1, 4, 1, 5]), _FakeReader([9, 2, 6]), _FakeReader([5, 3])]
    ds = MultiToolkitDataset(readers, dataset_ids=[0, 1, 2], ratios=[2.0, 1.5, 3.0])
    n = len(ds)

    bulk = ds.get_metadata("natoms", np.arange(n))
    ref = np.array([ds.get_metadata("natoms", i) for i in range(n)], dtype=np.int64)
    assert np.array_equal(bulk, ref)  # O(N) bulk path == per-index path
    # unsorted subset, too
    sub = np.array([7, 0, n - 1, 3, 12 % n], dtype=np.int64)
    assert np.array_equal(ds.get_metadata("natoms", sub), ref[sub])


class _SynthDataset:
    """``len`` + vectorized ``get_metadata("natoms", idx)`` — enough to build the index."""

    def __init__(self, natoms: np.ndarray) -> None:
        self._natoms = np.asarray(natoms, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._natoms.shape[0])

    def get_metadata(self, attr: str, idx):  # noqa: ANN001
        if attr != "natoms":
            return None
        return self._natoms[np.asarray(idx, dtype=np.int64)]


_PARAMS = {
    "max_atoms_per_rank": 64,
    "max_atoms_per_pack": 20,
    "min_atoms": 0,
    "max_num_samples_per_batch": 6,
}


def _expand(flat: np.ndarray, offsets: np.ndarray) -> list[list[int]]:
    return [flat[offsets[b] : offsets[b + 1]].tolist() for b in range(offsets.shape[0] - 1)]


def _ref_sampler(dataset, *, seed=7, epoch=3, shuffle=True, **extra):
    sampler = ToolkitBatchSampler(dataset, shuffle=shuffle, seed=seed, **_PARAMS, **extra)
    sampler.set_epoch_and_start_iteration(epoch, 0)
    return sampler


def _build(sampler, *, shuffle):
    return build_index(
        sampler.dataset,
        max_atoms_per_rank=sampler.max_atoms_per_rank,
        max_atoms_per_pack=sampler.max_atoms_per_pack,
        min_atoms=sampler.min_atoms,
        max_num_samples_per_batch=sampler.max_num_samples_per_batch,
        shuffle=shuffle,
        seed=sampler.seed,
        epoch=sampler.epoch,
    )


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    # mix of in-budget systems plus some > max_atoms_per_pack to exercise the filter
    return _SynthDataset(rng.integers(1, 30, size=4000))


def test_build_index_packing_matches_inline_prepare_batches(dataset):
    # Packing parity on a fixed order (shuffle=False): the shuffle algorithm
    # differs from _prepare_batches, so only the packing logic must match.
    sampler = _ref_sampler(dataset, shuffle=False)
    ref = sampler._prepare_batches()  # list[list[int]]
    flat, offsets, meta = _build(sampler, shuffle=False)
    assert _expand(flat, offsets) == ref
    assert meta["num_batches"] == len(ref)
    assert meta["samples_filtered"] == sampler.samples_filtered


def test_build_index_shuffle_is_valid_permutation(dataset):
    sampler = _ref_sampler(dataset)
    natoms = dataset._natoms
    kept = {int(i) for i in np.nonzero((natoms > 0) & (natoms <= sampler.max_atoms_per_pack))[0]}

    flat, offsets, _ = _build(sampler, shuffle=True)
    members = [idx for b in _expand(flat, offsets) for idx in b]
    assert set(members) == kept  # every kept sample appears exactly once
    assert len(members) == len(kept)

    flat2, offsets2, _ = _build(sampler, shuffle=True)  # deterministic in (seed, epoch)
    assert _expand(flat, offsets) == _expand(flat2, offsets2)

    other = _ref_sampler(dataset, seed=sampler.seed + 1)
    assert _expand(*_build(other, shuffle=True)[:2]) != _expand(flat, offsets)  # seed varies


def test_save_then_shared_load_roundtrip(dataset, tmp_path):
    sampler = _ref_sampler(dataset)
    flat, offsets, meta = build_index(
        dataset,
        max_atoms_per_rank=sampler.max_atoms_per_rank,
        max_atoms_per_pack=sampler.max_atoms_per_pack,
        min_atoms=sampler.min_atoms,
        max_num_samples_per_batch=sampler.max_num_samples_per_batch,
        shuffle=True,
        seed=sampler.seed,
        epoch=sampler.epoch,
    )
    ref = _expand(flat, offsets)
    cache_dir = str(tmp_path / "key")
    save_index(cache_dir, sampler.epoch, flat, offsets, meta)
    try:
        shared = load_shared_index(cache_dir, sampler.epoch, cache_key="rt", num_virtual=len(dataset))
        assert shared is not None
        assert len(shared) == len(ref)
        assert [shared[b] for b in range(len(shared))] == ref
        # resume global-batch skip uses a trailing slice
        sub = shared[2:]
        assert len(sub) == len(ref) - 2
        assert sub[0] == ref[2]
    finally:
        cleanup_job_shm()


def test_shared_load_num_virtual_mismatch_is_rejected(dataset, tmp_path):
    sampler = _ref_sampler(dataset)
    flat, offsets, meta = build_index(
        dataset,
        max_atoms_per_rank=sampler.max_atoms_per_rank,
        max_atoms_per_pack=sampler.max_atoms_per_pack,
        min_atoms=sampler.min_atoms,
        max_num_samples_per_batch=sampler.max_num_samples_per_batch,
        shuffle=True,
        seed=sampler.seed,
        epoch=sampler.epoch,
    )
    cache_dir = str(tmp_path / "key")
    save_index(cache_dir, sampler.epoch, flat, offsets, meta)
    try:
        # No builder + stale num_virtual -> agree to fall back (None), don't load junk.
        shared = load_shared_index(cache_dir, sampler.epoch, cache_key="mm", num_virtual=len(dataset) + 1)
        assert shared is None
    finally:
        cleanup_job_shm()


def test_autobuild_persists_on_cache_miss(dataset, tmp_path):
    sampler = _ref_sampler(dataset)
    cache_dir = str(tmp_path / "missing")  # nothing precomputed here
    try:
        shared = load_shared_index(
            cache_dir,
            sampler.epoch,
            cache_key="ab",
            num_virtual=len(dataset),
            builder=lambda: _build(sampler, shuffle=True),
        )
        assert shared is not None
        assert (tmp_path / "missing" / f"e{sampler.epoch}" / "flat_index.npy").exists()  # persisted
        # Loaded index == a fresh deterministic build with the same params.
        assert [shared[b] for b in range(len(shared))] == _expand(*_build(sampler, shuffle=True)[:2])
    finally:
        cleanup_job_shm()


class _SynthMultiDataset(_SynthDataset):
    """Adds the ``MultiToolkitDataset`` reader-identity surface to the synth set."""

    def __init__(self, natoms: np.ndarray, real_sizes: list[int]) -> None:
        super().__init__(natoms)
        assert sum(real_sizes) == len(self)
        self.real_sizes = list(real_sizes)
        self._bounds = np.concatenate([[0], np.cumsum(real_sizes)])

    def total_atoms_per_reader(self) -> list[int]:
        return [int(self._natoms[lo:hi].sum()) for lo, hi in zip(self._bounds[:-1], self._bounds[1:])]


def _save_multi(dataset, tmp_path, *, epoch=3):
    sampler = _ref_sampler(dataset, epoch=epoch)
    flat, offsets, meta = _build(sampler, shuffle=True)
    cache_dir = str(tmp_path / "key")
    save_index(cache_dir, epoch, flat, offsets, meta)
    return cache_dir, meta


def test_build_index_meta_carries_reader_fingerprint(dataset):
    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    sampler = _ref_sampler(multi)
    _, _, meta = _build(sampler, shuffle=True)
    assert meta["reader_real_sizes"] == [1500, 2500]
    assert meta["reader_total_atoms"] == multi.total_atoms_per_reader()


def test_reader_fingerprint_mismatch_is_rejected(dataset, tmp_path):
    """A dataset whose frames changed under a fixed config -> loud fallback."""
    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, _ = _save_multi(multi, tmp_path)
    # Same lengths (num_virtual matches) but different frames -> digest differs.
    changed = _SynthMultiDataset(dataset._natoms[::-1].copy() + 1, [1500, 2500])
    assert dataset_reader_fingerprint(changed) != dataset_reader_fingerprint(multi)
    try:
        shared = load_shared_index(
            cache_dir,
            3,
            cache_key="fpmm",
            num_virtual=len(changed),
            reader_fingerprint=dataset_reader_fingerprint(changed),
        )
        assert shared is None  # no builder -> agree to fall back, don't load junk
    finally:
        cleanup_job_shm()


def test_matching_reader_fingerprint_is_accepted(dataset, tmp_path):
    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, _ = _save_multi(multi, tmp_path)
    try:
        shared = load_shared_index(
            cache_dir,
            3,
            cache_key="fpok",
            num_virtual=len(multi),
            reader_fingerprint=dataset_reader_fingerprint(multi),
        )
        assert shared is not None
    finally:
        cleanup_job_shm()


def test_legacy_meta_without_fingerprint_is_accepted_with_warning(dataset, tmp_path, capsys):
    """Do NOT force a rebuild of a pre-existing production index: legacy
    ``meta.json`` (no per-reader fields) loads on the weaker check, loudly."""
    import json
    import os

    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, meta = _save_multi(multi, tmp_path)
    meta_path = os.path.join(cache_dir, "e3", "meta.json")
    legacy = {k: v for k, v in meta.items() if not k.startswith("reader_")}
    with open(meta_path, "w") as f:
        json.dump(legacy, f)
    try:
        shared = load_shared_index(
            cache_dir,
            3,
            cache_key="fplg",
            num_virtual=len(multi),
            reader_fingerprint=dataset_reader_fingerprint(multi),
        )
        assert shared is not None
        out = capsys.readouterr().out
        assert "predates the per-reader freshness field" in out
        assert "num_virtual-only" in out
    finally:
        cleanup_job_shm()


def test_read_cached_num_batches_miss_is_quiet_but_corruption_is_loud(dataset, tmp_path, capsys):
    """A missing epoch is a quiet ``None`` miss; any OTHER swallowed error (corrupt
    JSON, shared-filesystem EIO) must be logged loudly — a rank-local ``None`` sends only that
    rank down the count-probe fallback, so the divergence source must be visible."""
    import json
    import os

    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, meta = _save_multi(multi, tmp_path)
    capsys.readouterr()  # drain build_index's phase prints

    assert read_cached_num_batches(cache_dir, 3) == meta["num_batches"]
    assert read_cached_num_batches(cache_dir, 4) is None  # not precomputed
    assert capsys.readouterr().out == ""  # both healthy paths stay quiet

    meta_path = os.path.join(cache_dir, "e3", "meta.json")
    with open(meta_path, "w") as f:
        f.write("{not json")
    assert read_cached_num_batches(cache_dir, 3) is None
    out = capsys.readouterr().out
    assert "failed reading" in out
    assert meta_path in out

    with open(meta_path, "w") as f:
        json.dump({"num_batches": "garbage"}, f)
    assert read_cached_num_batches(cache_dir, 3) is None
    assert "failed reading" in capsys.readouterr().out


def test_read_cached_num_batches_rejects_stale_fingerprint(dataset, tmp_path, capsys):
    """The resume fast path applies the same staleness check as staging: else ranks
    whose meta read succeeds consume a stale count while a probing rank rebuilds a
    different one — diverged resume offsets. A mismatching fingerprint rejects the
    count loudly (None), identically on every rank (shared meta file)."""
    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, meta = _save_multi(multi, tmp_path)
    capsys.readouterr()  # drain build_index's phase prints

    # Healthy: a matching dataset source returns the count, quietly.
    assert read_cached_num_batches(cache_dir, 3, fingerprint_source=multi) == meta["num_batches"]
    assert capsys.readouterr().out == ""

    # Same lengths (num_virtual matches) but different frames -> stale.
    changed = _SynthMultiDataset(dataset._natoms[::-1].copy() + 1, [1500, 2500])
    assert read_cached_num_batches(cache_dir, 3, fingerprint_source=changed) is None
    out = capsys.readouterr().out
    assert "STALE" in out
    assert "count probe" in out

    # The zero-arg-callable source form behaves identically.
    stale_fp = dataset_reader_fingerprint(changed)
    assert read_cached_num_batches(cache_dir, 3, fingerprint_source=lambda: stale_fp) is None
    assert "STALE" in capsys.readouterr().out


def test_read_cached_num_batches_legacy_meta_accepted_with_warning(dataset, tmp_path, capsys):
    """Legacy meta.json without per-reader fields still returns the count (no forced
    rebuild over a metadata gap), with the weaker-check warning."""
    import json
    import os

    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, meta = _save_multi(multi, tmp_path)
    meta_path = os.path.join(cache_dir, "e3", "meta.json")
    legacy = {k: v for k, v in meta.items() if not k.startswith("reader_")}
    with open(meta_path, "w") as f:
        json.dump(legacy, f)
    capsys.readouterr()

    assert read_cached_num_batches(cache_dir, 3, fingerprint_source=multi) == meta["num_batches"]
    out = capsys.readouterr().out
    assert "predates the per-reader freshness field" in out


def test_read_cached_num_batches_fingerprint_is_memoized_and_lazy(dataset, tmp_path):
    """A dataset source goes through ``memoized_reader_fingerprint``: the per-reader
    natoms sums run at most once per process, and a plain miss (FileNotFoundError)
    never pays the fingerprint compute at all."""
    multi = _CountingMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, meta = _save_multi(multi, tmp_path)  # build_index computes once for the stamp
    multi.fingerprint_calls = 0

    assert read_cached_num_batches(cache_dir, 99, fingerprint_source=multi) is None
    assert multi.fingerprint_calls == 0  # quiet miss short-circuits before the sums

    for _ in range(3):
        assert read_cached_num_batches(cache_dir, 3, fingerprint_source=multi) == meta["num_batches"]
    assert multi.fingerprint_calls == 1  # once per process, not once per epoch probe


@pytest.mark.parametrize("garbage", [42, "12x", {"a": 1}])
def test_malformed_fingerprint_value_rebuilds_instead_of_crashing(dataset, tmp_path, capsys, garbage):
    """A malformed stored fingerprint value behaves like corrupt JSON:
    ``_cache_entry_ok`` returns False (loud warning) and the rebuild self-heals —
    not a TypeError/ValueError that drives every epoch into inline fallback."""
    import json
    import os

    multi = _SynthMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, _ = _save_multi(multi, tmp_path)
    meta_path = os.path.join(cache_dir, "e3", "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    meta["reader_real_sizes"] = garbage
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    sampler = _ref_sampler(multi)
    try:
        shared = load_shared_index(
            cache_dir,
            3,
            cache_key=f"fpmal{type(garbage).__name__}",
            num_virtual=len(multi),
            reader_fingerprint=dataset_reader_fingerprint(multi),
            builder=lambda: _build(sampler, shuffle=True),
        )
        assert shared is not None  # self-healed via rebuild
        out = capsys.readouterr().out
        assert "malformed" in out
        assert "reader_real_sizes" in out
        # The rebuild persisted a healthy meta.json over the corrupt one.
        with open(meta_path) as f:
            assert json.load(f)["reader_real_sizes"] == [1500, 2500]
    finally:
        cleanup_job_shm()


class _CountingMultiDataset(_SynthMultiDataset):
    """Counts fingerprint computations (each one sums every reader's natoms)."""

    def __init__(self, natoms: np.ndarray, real_sizes: list[int]) -> None:
        super().__init__(natoms, real_sizes)
        self.fingerprint_calls = 0

    def total_atoms_per_reader(self) -> list[int]:
        self.fingerprint_calls += 1
        return super().total_atoms_per_reader()


def test_sampler_fingerprint_is_lazy_and_memoized(dataset, tmp_path, monkeypatch):
    """The sampler hands ``load_shared_index`` a zero-arg callable: ranks that never
    consume it never pay the natoms sums, and the process-level memo (keyed by the
    dataset object) caps the consuming path at one compute per process per dataset —
    even across the per-epoch sampler rebuilds the multi-process trainer does."""
    import chi.data.shared_index_store as store

    multi = _CountingMultiDataset(dataset._natoms, [1500, 2500])
    sampler = ToolkitBatchSampler(multi, seed=7, **_PARAMS, index_cache_dir=str(tmp_path / "idx"), cache_key="lazy")
    captured: list[dict] = []
    fake = object()

    def _fake_load(*args, **kwargs):
        captured.append(kwargs)
        return fake

    monkeypatch.setattr(store, "load_shared_index", _fake_load)
    sampler.set_epoch_and_start_iteration(0, 0)
    assert sampler._ensure_batches(collective=True) is fake
    sampler.set_epoch_and_start_iteration(1, 0)
    assert sampler._ensure_batches(collective=True) is fake
    assert len(captured) == 2
    assert multi.fingerprint_calls == 0  # two epoch loads, never consumed -> never computed

    fingerprint = captured[0]["reader_fingerprint"]
    assert callable(fingerprint)
    expected = dataset_reader_fingerprint(_SynthMultiDataset(dataset._natoms, [1500, 2500]))
    assert fingerprint() == expected
    assert captured[1]["reader_fingerprint"]() == expected  # same memo across epochs
    assert multi.fingerprint_calls == 1  # at most once per process

    # A new sampler over the same dataset reuses the process-level memo: the
    # natoms sums never rerun.
    sampler2 = ToolkitBatchSampler(multi, seed=7, **_PARAMS, index_cache_dir=str(tmp_path / "idx"), cache_key="lazy2")
    sampler2.set_epoch_and_start_iteration(2, 0)
    assert sampler2._ensure_batches(collective=True) is fake
    assert captured[2]["reader_fingerprint"]() == expected
    assert multi.fingerprint_calls == 1  # once per process per DATASET, not per sampler


def test_memoized_reader_fingerprint_is_per_dataset(dataset):
    """Direct memo contract: repeat calls hit the memo; a distinct dataset object
    computes its own fingerprint (no cross-dataset aliasing)."""
    from chi.data.index_cache import memoized_reader_fingerprint

    multi_a = _CountingMultiDataset(dataset._natoms, [1500, 2500])
    multi_b = _CountingMultiDataset(dataset._natoms, [2000, 2000])
    assert memoized_reader_fingerprint(multi_a) == memoized_reader_fingerprint(multi_a)
    assert multi_a.fingerprint_calls == 1
    assert memoized_reader_fingerprint(multi_b)["reader_real_sizes"] == [2000, 2000]
    assert multi_b.fingerprint_calls == 1
    assert multi_a.fingerprint_calls == 1


def test_fingerprint_consumed_once_on_real_staging_path(dataset, tmp_path, monkeypatch):
    """LOCAL_RANK 0's cache-hit load resolves the lazy fingerprint exactly once
    (inside ``_builder_prepare`` / ``_cache_entry_ok``) and accepts the entry."""
    import chi.data.index_cache as index_cache
    import chi.data.shared_index_store as store

    multi = _CountingMultiDataset(dataset._natoms, [1500, 2500])
    cache_dir, _ = _save_multi(multi, tmp_path)  # build_index stamps meta
    multi.fingerprint_calls = 0
    monkeypatch.setattr(store, "DEFAULT_STAGING_ROOT", str(tmp_path / "shm"))

    sampler = _ref_sampler(multi, index_cache_dir=cache_dir, cache_key="lazyhit")
    shared = sampler._ensure_batches(collective=True)
    assert isinstance(shared, index_cache._SharedBatchIndex)
    assert len(shared) > 0
    assert multi.fingerprint_calls == 1


def test_sampler_with_cache_matches_inline_iteration(dataset, tmp_path):
    """End-to-end: the cache path (load -> shared wrapper -> rank-slice -> iterate)
    matches the inline build. shuffle=False so build_index packing equals
    _prepare_batches, isolating the cache plumbing."""
    common = {"num_replicas": 3, "rank": 2}
    inline = _ref_sampler(dataset, shuffle=False, **common)
    inline.set_epoch_and_start_iteration(0, 0)
    ref = list(inline)

    cached = ToolkitBatchSampler(
        dataset,
        shuffle=False,
        seed=7,
        **_PARAMS,
        **common,
        index_cache_dir=str(tmp_path / "e2e"),
        cache_key="e2e",
    )
    cached.set_epoch_and_start_iteration(0, 0)
    try:
        assert list(cached) == ref
    finally:
        cleanup_job_shm()
