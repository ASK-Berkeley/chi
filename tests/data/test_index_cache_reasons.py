# SPDX-License-Identifier: Apache-2.0
"""The sampler index cache across runs: the start-up lines name a hit or the reason of a miss, and a cached index is the
same bytes as a rebuilt one."""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

from chi.data.index_kernels import build_index
from chi.data.shared_index_store import cache_miss_reason, cleanup_job_shm, load_shared_index


_PARAMS = {"max_atoms_per_rank": 64, "max_atoms_per_pack": 20, "min_atoms": 0, "max_num_samples_per_batch": 6}
_FIELDS = {
    "dataset_order": ["a", "b"],
    "max_atoms_per_rank": 64,
    "max_atoms_per_pack": 20,
    "seed": 7,
    "split": "train",
}


class _Synth:
    def __init__(self, natoms: np.ndarray) -> None:
        self._natoms = np.asarray(natoms, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._natoms.shape[0])

    def get_metadata(self, attr: str, idx):  # noqa: ANN001
        return self._natoms[np.asarray(idx, dtype=np.int64)] if attr == "natoms" else None


@pytest.fixture
def dataset():
    return _Synth(np.random.default_rng(0).integers(1, 30, size=4000))


def _builder(dataset, seed=7, epoch=0):
    return lambda: build_index(dataset, **_PARAMS, shuffle=True, seed=seed, epoch=epoch)


def _load(cache_dir, dataset, root, fields=_FIELDS, seed=7):
    return load_shared_index(
        str(cache_dir),
        0,
        cache_key=os.path.basename(str(cache_dir)),
        num_virtual=len(dataset),
        builder=_builder(dataset, seed=seed),
        staging_root=str(root),
        key_fields=fields,
    )


def _sha(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_cold_then_warm_logs_build_then_hit_and_the_cached_bytes_are_a_rebuild(dataset, tmp_path, capsys):
    base = tmp_path / "cache"
    try:
        cold = _load(base / "k1", dataset, tmp_path / "shm1")
        out = capsys.readouterr().out
        assert "[chi startup] sampler index: building (no cached index for key k1 under" in out
        assert "nothing is cached there yet" in out
        assert "[chi startup] sampler index: done in" in out and "batches" in out
        assert (base / "k1" / "key.json").exists()

        cleanup_job_shm(str(tmp_path / "shm1"))
        warm = _load(base / "k1", dataset, tmp_path / "shm2")
        out = capsys.readouterr().out
        assert f"[chi startup] sampler index: loading from cache {base / 'k1' / 'e0'}" in out
        assert "building" not in out
        assert [cold[b] for b in range(len(cold))] == [warm[b] for b in range(len(warm))]

        # the cached files are byte-identical to an index rebuilt from scratch with the same inputs
        flat, offsets, _ = _builder(dataset)()
        rebuilt = tmp_path / "rebuilt"
        rebuilt.mkdir()
        np.save(rebuilt / "flat_index.npy", flat)
        np.save(rebuilt / "offsets.npy", offsets)
        for name in ("flat_index.npy", "offsets.npy"):
            assert _sha(base / "k1" / "e0" / name) == _sha(rebuilt / name)
    finally:
        cleanup_job_shm(str(tmp_path / "shm1"))
        cleanup_job_shm(str(tmp_path / "shm2"))


def test_a_miss_names_the_key_fields_that_changed(dataset, tmp_path, capsys):
    base = tmp_path / "cache"
    try:
        _load(base / "k1", dataset, tmp_path / "shm")
        capsys.readouterr()
        changed = {**_FIELDS, "max_atoms_per_rank": 700, "seed": 8}
        _load(base / "k2", dataset, tmp_path / "shm", fields=changed, seed=8)
        out = capsys.readouterr().out
        assert "the closest cached key k1 differs in max_atoms_per_rank 64 -> 700; seed 7 -> 8" in out
    finally:
        cleanup_job_shm(str(tmp_path / "shm"))


def test_a_stale_entry_names_the_dataset_change(dataset, tmp_path):
    base = tmp_path / "cache" / "k1"
    try:
        _load(base, dataset, tmp_path / "shm")
    finally:
        cleanup_job_shm(str(tmp_path / "shm"))
    assert cache_miss_reason(str(base), 0, len(dataset)) is None
    assert "covers 4000 samples, the dataset now has 4001" in cache_miss_reason(str(base), 0, len(dataset) + 1)
    assert cache_miss_reason(str(base), 1, len(dataset)).startswith("no entry for epoch 1 at")
    os.remove(base / "e0" / "offsets.npy")
    assert "incomplete: offsets.npy missing" in cache_miss_reason(str(base), 0, len(dataset))
