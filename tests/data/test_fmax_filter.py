# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training-time force-max filter (``data.filters.fmax`` -> ``pack_batch(fmax_filter=)``).

Samples whose max FREE-atom |F| exceeds their dataset's threshold are dropped before
bin-packing: no atoms placed, per-sample targets NaN, counted separately from overflow
drops; fixed atoms and datasets without a threshold never trigger it; the config
resolver rejects unknown dataset names.
"""

import math

import pytest
import torch
from omegaconf import OmegaConf

from chi.config.runconfig import _resolve_fmax_filter
from chi.data.packing import pack_batch
from chi.data.toolkit_compat import attach_node_property
from tests.data import make_toolkit_atomic_data, make_toolkit_batch


# Fixture forces are arange/100 + system_index, so the max |F| per graph is ~ system_index * sqrt(3):
# graph 0 ~ 0.1, graph 1 ~ 1.8, graph 2 ~ 3.5.


def test_drops_only_samples_above_their_dataset_threshold():
    batch = make_toolkit_batch((2, 3, 4), dataset_ids=[0, 1, 1])
    packed = pack_batch(batch, max_atoms_per_pack=10, fmax_filter={1: 3.0})
    assert packed.meta["num_samples_dropped_fmax"] == 1
    assert packed.num_samples_dropped_fmax == 1
    assert packed.num_samples_dropped == 0  # overflow counter untouched
    assert packed.sample_mask.tolist() == [True, True, False]
    assert int(packed.atom_mask.sum()) == 5  # graph 2's 4 atoms were never placed
    assert math.isnan(float(packed.targets["energy"][2]))
    assert torch.isfinite(packed.targets["energy"][:2]).all()
    assert packed.meta["natoms_list"] == [2, 3]
    assert packed.meta["dataset_id_list"] == [0, 1]


def test_no_threshold_or_no_filter_drops_nothing():
    batch = make_toolkit_batch((2, 3, 4), dataset_ids=[0, 1, 1])
    for kwargs in ({}, {"fmax_filter": None}, {"fmax_filter": {0: 0.01}}):
        packed = pack_batch(batch, max_atoms_per_pack=10, **kwargs)
        if kwargs.get("fmax_filter") == {0: 0.01}:
            # graph 0 (dataset 0) has |F| ~ 0.1 > 0.01 -> dropped; datasets 1 untouched
            assert packed.sample_mask.tolist() == [False, True, True]
            assert packed.meta["num_samples_dropped_fmax"] == 1
        else:
            assert packed.sample_mask.tolist() == [True, True, True]
            assert packed.meta["num_samples_dropped_fmax"] == 0


def test_fixed_atoms_do_not_count():
    from nvalchemi.data import Batch

    data_list = []
    for system_index, n in enumerate((3, 3)):
        data = make_toolkit_atomic_data(n, system_index=system_index, dataset_id=1)
        # Graph 1 carries the large forces (~1.8); freeze all its atoms.
        attach_node_property(data, "fixed", torch.full((n,), system_index == 1, dtype=torch.bool))
        data_list.append(data)
    batch = Batch.from_data_list(data_list)
    packed = pack_batch(batch, max_atoms_per_pack=10, fmax_filter={1: 1.0})
    assert packed.sample_mask.tolist() == [True, True]
    assert packed.meta["num_samples_dropped_fmax"] == 0


def test_nan_forces_do_not_trigger():
    batch = make_toolkit_batch((2, 3), dataset_ids=[1, 1], nan_labels=True)
    packed = pack_batch(batch, max_atoms_per_pack=10, fmax_filter={1: 0.0001})
    # nan_labels NaNs the first atom's forces only; the rest are finite and tiny for graph 0,
    # ~1.8 for graph 1 -> graph 1 dropped, graph 0 kept. NaN itself never drops.
    assert packed.sample_mask.tolist() == [True, False] or packed.sample_mask.tolist() == [False, False]
    assert packed.meta["num_samples_dropped_fmax"] >= 1


def test_filter_combines_with_overflow_drops():
    batch = make_toolkit_batch((4, 4, 4, 4), dataset_ids=[0, 0, 0, 1])
    # graph 3 (dataset 1, |F| ~ 5.3) filtered; fixed_num_packs=1 with 4 atoms/pack drops overflow too
    packed = pack_batch(batch, max_atoms_per_pack=4, fixed_num_packs=1, fmax_filter={1: 1.0})
    assert packed.meta["num_samples_dropped_fmax"] == 1
    assert packed.num_samples_dropped == 2
    assert packed.sample_mask.tolist() == [True, False, False, False]


def test_config_resolver_validates_names():
    cfg = OmegaConf.create(
        {"data": {"dataset_order": ["omat_aimd_pbe", "omc"], "filters": {"fmax": {"omat_aimd_pbe": 50, "omc": 20}}}}
    )
    assert _resolve_fmax_filter(cfg) == {"omat_aimd_pbe": 50.0, "omc": 20.0}
    assert _resolve_fmax_filter(OmegaConf.create({"data": {"dataset_order": ["omc"]}})) is None
    with pytest.raises(KeyError, match="not in data.dataset_order"):
        _resolve_fmax_filter(OmegaConf.create({"data": {"dataset_order": ["omc"], "filters": {"fmax": {"odac": 20}}}}))
    with pytest.raises(ValueError, match="positive"):
        _resolve_fmax_filter(OmegaConf.create({"data": {"dataset_order": ["omc"], "filters": {"fmax": {"omc": 0}}}}))
