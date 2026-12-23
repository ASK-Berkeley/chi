# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MultiToolkitDataset`` uniform store sub-sampling (``data.subsample``).

A store is drawn from a FIXED uniform random subset of ``round(frac * size)`` records while its virtual span
keeps the full ``int(ratio * size)``: mixture proportions, epoch length and the sampler index size are
unchanged and the subset is simply repeated ``1 / frac`` times more. Unlike a ratio < 1 (a biased prefix,
refused), the subset is random -- and it must be the same for every run of a configuration (seeded by
``subsample_seed`` + reader position, not by ``seed``).
"""

from __future__ import annotations

import numpy as np
import pytest
from omegaconf import OmegaConf

from chi.data.index_cache import compute_cache_key
from chi.data.multi_dataset import MultiToolkitDataset
from chi.data.reader_factory import train_subsample_from_config


class _Reader:
    def __init__(self, natoms: list[int] | np.ndarray) -> None:
        self.natoms = np.asarray(natoms, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.natoms)


def _readers() -> list[_Reader]:
    # natoms == record index + 1 so every lookup reveals which record it resolved to.
    return [_Reader(np.arange(1, 1001)), _Reader(np.arange(1, 41))]


def test_identity_when_unset_or_one():
    for sub in (None, 1.0):
        ds = MultiToolkitDataset(_readers(), [0, 1], [1.0, 2.0], subsample=sub)
        assert all(s is None for s in ds._subset)
        assert ds._eff_sizes == ds.real_sizes
        assert len(ds) == 1000 + 80
        assert ds._locate(1005) == (1, 5)


def test_subset_is_uniform_fixed_and_keeps_the_virtual_span():
    ds = MultiToolkitDataset(_readers(), [0, 1], [1.0, 2.0], subsample=0.25, subsample_seed=7)
    assert len(ds) == 1000 + 80  # virtual span unchanged
    assert ds._eff_sizes == [250, 10]
    sub0, sub1 = ds._subset
    assert len(sub0) == 250 and len(np.unique(sub0)) == 250
    assert sub0.max() > 250  # a random subset, not the prefix
    assert sub0.min() >= 0 and sub0.max() < 1000
    # Every virtual index of reader 0 resolves to a subset record and the whole subset is drawn each wrap.
    drawn = {ds._locate(i)[1] for i in range(1000)}
    assert drawn == set(sub0.tolist())
    drawn1 = {ds._locate(i)[1] for i in range(1000, 1080)}
    assert drawn1 == set(sub1.tolist())
    # Fixed across constructions with the same subsample seed, independent of the sampler seed.
    twin = MultiToolkitDataset(_readers(), [0, 1], [1.0, 2.0], subsample=0.25, subsample_seed=7, seed=123)
    assert np.array_equal(twin._subset[0], sub0)
    other = MultiToolkitDataset(_readers(), [0, 1], [1.0, 2.0], subsample=0.25, subsample_seed=8)
    assert not np.array_equal(other._subset[0], sub0)


def test_vectorised_map_and_natoms_agree_with_the_scalar_path():
    ds = MultiToolkitDataset(_readers(), [0, 1], [1.0, 2.0], subsample=0.25, subsample_seed=3)
    idxs = np.arange(len(ds))
    r_many, i_many = ds._locate_many(idxs)
    scalar = [ds._locate(int(i)) for i in idxs]
    assert np.array_equal(r_many, [r for r, _ in scalar])
    assert np.array_equal(i_many, [i for _, i in scalar])
    per_frame = ds.natoms_per_virtual_frame()
    assert np.array_equal(per_frame, ds.get_metadata("natoms", idxs))
    assert per_frame[5] == ds.get_metadata("natoms", 5) == ds._subset[0][5] + 1
    # The tiled span repeats the SUBSET's atom counts (the real natoms of the picked records).
    assert set(per_frame[:1000].tolist()) == set((ds._subset[0] + 1).tolist())


def test_rejects_out_of_range_fractions():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="subsample must be in"):
            MultiToolkitDataset(_readers(), [0, 1], [1.0, 1.0], subsample=bad)


def test_train_subsample_from_config():
    assert train_subsample_from_config(OmegaConf.create({"data": {}})) is None
    assert train_subsample_from_config(OmegaConf.create({"data": {"subsample": {"frac": 1.0}}})) is None
    assert train_subsample_from_config(OmegaConf.create({"data": {"subsample": {"frac": 0.25, "seed": 3}}})) == (
        0.25,
        3,
    )
    assert train_subsample_from_config(OmegaConf.create({"data": {"subsample": {"frac": 0.0625}}})) == (0.0625, 0)
    with pytest.raises(ValueError, match="frac must be in"):
        train_subsample_from_config(OmegaConf.create({"data": {"subsample": {"frac": 0.0}}}))


def _run_cfg(subsample: dict | None) -> OmegaConf:
    data = {
        "dataset_order": ["a", "b"],
        "train": {"sampling": {"type": "explicit"}},
        "val": {"sampling": {"type": "explicit"}},
        "packing": {"max_atoms_per_rank": 20000},
    }
    if subsample is not None:
        data["subsample"] = subsample
    return OmegaConf.create({"data": data, "job": {"seed": 1}})


def test_cache_key_changes_only_when_subsampling_is_active_and_only_for_train():
    base = compute_cache_key(_run_cfg(None), "train")
    assert compute_cache_key(_run_cfg({"frac": 1.0, "seed": 0}), "train") == base  # identity: caches stay valid
    quarter = compute_cache_key(_run_cfg({"frac": 0.25, "seed": 0}), "train")
    assert quarter != base
    assert compute_cache_key(_run_cfg({"frac": 0.25, "seed": 1}), "train") != quarter
    assert compute_cache_key(_run_cfg({"frac": 0.0625, "seed": 0}), "train") != quarter
    # Val / test indices never sub-sample, so their keys do not move.
    assert compute_cache_key(_run_cfg({"frac": 0.25, "seed": 0}), "valid") == compute_cache_key(
        _run_cfg(None), "valid"
    )
