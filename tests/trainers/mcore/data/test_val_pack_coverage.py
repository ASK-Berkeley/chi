# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which validation samples each trainer scores.

mcore packs every val batch into the train-sized fixed pack count (its per-layer CUDA graphs fix the shape), so a
batch whose FFD needs more packs drops the overflow samples -- a few samples on the full val mixture. The toolkit
validates with dynamic packs (drops nothing); its TEST-ONLY ``data.packing.val_fixed_num_packs: train`` reproduces
mcore's drops sample for sample, so a validation can be compared across trainers. Both count the drops
(``val/packing_samples_dropped``). The full mixture check needs ``--chi-data-path`` (the dataset root holding the validation stores).
"""

from __future__ import annotations

import collections

import numpy as np
import pytest

from chi.data.microbatch import MicrobatchStream
from tests.trainers.mcore.data.stream_fixtures import (
    assert_records_equal,
    batch_record,
    make_mcore_stream,
    mcore_stream_module,
    model_fields,
    run_cfg,
    write_store,
)


pytest.importorskip("zarr")

_SIZES = {"ds_a": 17, "ds_b": 11}


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("val_coverage")
    rng = np.random.default_rng(1)
    return {
        name: {"val": write_store(root / f"{name}.zarr", rng.integers(2, 6, size=size).tolist(), seed=10 + i)}
        for i, (name, size) in enumerate(sorted(_SIZES.items()))
    }


@pytest.fixture(scope="module")
def mcore_stream():
    with mcore_stream_module() as module:
        yield module


def _val_pass(stream):
    sampler = stream._build_sampler(0, 0)
    return [batch_record(next(stream)) for _ in range(len(sampler))]


def _toolkit(cfg, config, world, rank):
    return MicrobatchStream(cfg, split="val", num_replicas=world, rank=rank, model_config=config)


@pytest.mark.parametrize("world", [1, 2])
def test_val_fixed_train_packs_drop_the_mcore_samples(stores, mcore_stream, monkeypatch, world):
    packing = {"fixed_num_packs": 2, "val_fixed_num_packs": "train"}
    cfg = run_cfg(stores, split_key="val", augment=False, packing=packing)
    config = model_fields(sorted(_SIZES), fixed_num_packs=2, max_atoms_per_pack=6)
    dropped = 0
    for rank in range(world):
        toolkit = _val_pass(_toolkit(cfg, config, world, rank))
        mcore = _val_pass(
            make_mcore_stream(mcore_stream, monkeypatch, cfg, config, split="valid", world=world, rank=rank)
        )
        assert len(toolkit) == len(mcore)
        for i, (a, b) in enumerate(zip(toolkit, mcore, strict=True)):
            assert_records_equal(a, b, f"world {world} rank {rank} val batch {i}")
        dropped += sum(r["dropped"] for r in toolkit)
    assert dropped > 0, "the fixture must overflow the train-sized pack count"


def test_production_toolkit_val_packs_dynamically(stores):
    cfg = run_cfg(stores, split_key="val", augment=False, packing={"fixed_num_packs": 2})
    config = model_fields(sorted(_SIZES), fixed_num_packs=2, max_atoms_per_pack=6)
    records = _val_pass(_toolkit(cfg, config, 1, 0))
    assert sum(r["dropped"] for r in records) == 0
    assert sum(len(r["sid"]) for r in records) == sum(_SIZES.values())


def test_val_mixture_drops_match(mcore_stream, monkeypatch, request, chi_data_path):
    """Full validation mixture of ``commonchem``: the toolkit under ``train`` packs drops the same sids as mcore."""
    from chi.config.runconfig import make_model_config
    from tests.config import resolve_root

    workers = request.config.getoption("--chi-val-workers")
    cfg = resolve_root(
        "commonchem",
        [
            f"cluster.data_path_full={chi_data_path}",
            f"data.loader.num_workers={workers}",
            "+data.packing.val_fixed_num_packs=train",
        ],
    )
    config = make_model_config(cfg, trainer="mcore")
    toolkit = MicrobatchStream(cfg, split="val", num_replicas=1, rank=0, model_config=config)
    mcore = make_mcore_stream(mcore_stream, monkeypatch, cfg, config, split="valid", world=1, rank=0)

    def tally(stream):
        kept, dropped, total = collections.defaultdict(list), 0, 0
        for _ in range(len(stream._build_sampler(0, 0))):
            batch = next(stream)
            meta = batch.meta
            dropped += int(meta.get("num_samples_dropped", 0))
            total += len(meta["sid"])
            for sid, group in zip(meta["sid"], meta.get("eval_group") or [None] * len(meta["sid"]), strict=True):
                kept[group].append(sid)
        return kept, dropped, total

    tk_kept, tk_dropped, tk_total = tally(toolkit)
    mc_kept, mc_dropped, mc_total = tally(mcore)
    print(f"val pack coverage: toolkit dropped {tk_dropped}/{tk_total}, mcore dropped {mc_dropped}/{mc_total}")
    assert mc_total > 0
    assert (tk_dropped, tk_total) == (mc_dropped, mc_total)
    assert tk_kept == mc_kept
