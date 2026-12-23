# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The toolkit and multi-process trainer train streams serve the same batches.

``MicrobatchStream`` (toolkit) and ``ToolkitMicrobatchIterator`` (mcore) are two hand-kept implementations of one
contract. Over three tiny Zarr stores, rotation on, 2.5 epochs, DP world 1 and 4 and
``num_workers`` 0 and 2, every rank's batches must be bitwise equal: sample ids, ``dataset_id``, pack assignment,
rotated positions and cells, targets. On resume both must serve exactly the uninterrupted stream's batches, rotations
included: each sample's rotation is keyed on (seed, epoch, global index), not on a worker's stream position.
"""

from __future__ import annotations

import numpy as np
import pytest

from chi.data.microbatch import MicrobatchStream
from chi.data.multi_dataset import SAMPLE_UID_SHIFT
from chi.trainers.shared.jsonl import batch_digest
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

_SIZES = {"ds_a": 23, "ds_b": 13, "ds_c": 9}
_WEIGHTS = {"ds_a": 1.0, "ds_b": 2.0, "ds_c": 1.0}


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("stream_parity")
    rng = np.random.default_rng(0)
    return {
        name: {"train": write_store(root / f"{name}.zarr", rng.integers(1, 6, size=size).tolist(), seed=i)}
        for i, (name, size) in enumerate(sorted(_SIZES.items()))
    }


@pytest.fixture(scope="module")
def mcore_stream():
    with mcore_stream_module() as module:
        yield module


def _config():
    return model_fields(sorted(_SIZES), fixed_num_packs=3, max_atoms_per_pack=6)


def _toolkit(cfg, config, world, rank, start=0):
    return MicrobatchStream(
        cfg, split="train", num_replicas=world, rank=rank, start_global_batch=start, model_config=config
    )


def _take(stream, n):
    return [batch_record(next(stream)) for _ in range(n)]


def _rank_lengths(cfg, config, world, epochs):
    probe = _toolkit(cfg, config, world, 0)
    return [len(probe._build_sampler(epoch, 0)) for epoch in range(epochs)]


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("world", [1, 4])
def test_streams_serve_identical_batches(stores, mcore_stream, monkeypatch, world, num_workers):
    cfg = run_cfg(stores, split_key="train", weights=_WEIGHTS, num_workers=num_workers)
    config = _config()
    lengths = _rank_lengths(cfg, config, world, 3)
    n = lengths[0] + lengths[1] + lengths[2] // 2 + 1  # 2.5 epochs
    for rank in range(world):
        toolkit = _take(_toolkit(cfg, config, world, rank), n)
        mcore = _take(
            make_mcore_stream(mcore_stream, monkeypatch, cfg, config, split="train", world=world, rank=rank), n
        )
        for i, (a, b) in enumerate(zip(toolkit, mcore, strict=True)):
            assert_records_equal(a, b, f"world {world} rank {rank} batch {i}")
            # the host sid is (reader << 40) | index; readers follow the entries (sorted names = dataset ids here)
            assert [sid >> SAMPLE_UID_SHIFT for sid in a["sid"]] == a["dataset_id"][: len(a["sid"])]
            assert batch_digest({"sid": a["sid"]}) == batch_digest({"sid": b["sid"]}) is not None


def _resume_points(lengths):
    """Per-rank batches consumed: 0, mid-epoch, after one crossing, after three crossings, and the exact boundary."""
    return {
        "zero": 0,
        "mid_epoch": lengths[0] // 2,
        "one_crossing": lengths[0] + lengths[1] // 2,
        "three_crossings": sum(lengths[:3]) + lengths[3] // 2,
        "boundary": lengths[0],
    }


@pytest.mark.parametrize("point", ["zero", "mid_epoch", "one_crossing", "three_crossings", "boundary"])
@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("world", [1, 4])
def test_resume_lands_on_the_uninterrupted_stream(stores, mcore_stream, monkeypatch, world, num_workers, point):
    cfg = run_cfg(stores, split_key="train", weights=_WEIGHTS, num_workers=num_workers)
    config = _config()
    lengths = _rank_lengths(cfg, config, world, 5)
    consumed = _resume_points(lengths)[point]
    n = 4
    for rank in range(world):
        uninterrupted = _take(_toolkit(cfg, config, world, rank), consumed + n)[consumed:]
        toolkit = _take(_toolkit(cfg, config, world, rank, start=consumed * world), n)
        mcore = _take(
            make_mcore_stream(
                mcore_stream,
                monkeypatch,
                cfg,
                config,
                split="train",
                world=world,
                rank=rank,
                consumed=consumed * world,
            ),
            n,
        )
        where = f"world {world} rank {rank} {point} (+{consumed})"
        assert [r["sid"] for r in toolkit] == [r["sid"] for r in uninterrupted], f"{where}: toolkit resume"
        assert [r["sid"] for r in mcore] == [r["sid"] for r in uninterrupted], (
            f"{where}: the multi-process trainer resume"
        )
        for i, (a, b, u) in enumerate(zip(toolkit, mcore, uninterrupted, strict=True)):
            assert_records_equal(a, b, f"{where} batch {i}")
            assert_records_equal(a, u, f"{where} batch {i} vs the uninterrupted stream")
