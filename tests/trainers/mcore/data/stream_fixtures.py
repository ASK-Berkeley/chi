# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny Zarr stores + run configs for the two-trainer stream tests.

``MicrobatchStream`` (toolkit) and ``ToolkitMicrobatchIterator`` (mcore) are driven over the same stores with
``megatron.training`` stubbed (``mcore_stream_module``) and the multi-process trainer DP state monkeypatched, so both run on CPU in
the uv env. Each store's values are seeded per dataset, so a batch from the wrong reader or index is never equal.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import types

import numpy as np
import torch
from omegaconf import OmegaConf

from chi.data.zarr_layout import (
    ATOM_F32,
    ATOM_F32_COLUMNS,
    ATOM_U8,
    ATOM_U8_COLUMNS,
    ENERGY,
    STORE_FORMAT_VERSION,
    SYSTEM_F32,
    SYSTEM_F32_COLUMNS,
    SYSTEM_F32_WIDTH,
)


def write_store(path, natoms, *, seed):
    """A sealed packed-layout store (the layout ``tests/data/test_zarr_reader.py`` pins) with seeded values."""
    import zarr

    rng = np.random.default_rng(seed)
    num_samples = len(natoms)
    atoms_ptr = np.concatenate([[0], np.cumsum(natoms)]).astype(np.int64)
    total_atoms = int(atoms_ptr[-1])

    root = zarr.open_group(str(path), mode="w")
    meta = root.create_group("meta")
    core = root.create_group("core")
    root.create_group("custom")
    meta.create_array("atoms_ptr", shape=(num_samples + 1,), dtype="int64", chunks=(num_samples + 1,))
    meta["atoms_ptr"][:] = atoms_ptr
    meta.create_array("edges_ptr", shape=(num_samples + 1,), dtype="int64", chunks=(num_samples + 1,), fill_value=0)
    meta.create_array("samples_mask", shape=(num_samples,), dtype="bool", chunks=(num_samples,), fill_value=True)
    meta.create_array("atoms_mask", shape=(total_atoms,), dtype="bool", chunks=(total_atoms,), fill_value=True)
    meta.create_array("edges_mask", shape=(0,), dtype="bool", chunks=(1,), fill_value=True)

    def put(name, data, chunk_rows):
        core.create_array(name, shape=data.shape, dtype=data.dtype.str, chunks=(chunk_rows, data.shape[1]))
        core[name][:] = data

    positions = rng.uniform(0.0, 8.0, size=(total_atoms, 3)).astype(np.float32)
    forces = rng.normal(size=(total_atoms, 3)).astype(np.float32)
    numbers = rng.integers(1, 10, size=total_atoms).astype(np.uint8)
    put(ATOM_F32, np.concatenate([positions, forces], axis=1), 8)
    put(ATOM_U8, np.stack([numbers, np.zeros(total_atoms, dtype=np.uint8)], axis=1), 8)
    system = np.zeros((num_samples, SYSTEM_F32_WIDTH), dtype=np.float32)
    system[:, 0:9] = (np.eye(3, dtype=np.float32) * 9.0).reshape(1, 9)
    system[:, 9:15] = np.nan  # no stress label
    system[:, 15:18] = 1.0
    system[:, 19] = 1.0
    put(SYSTEM_F32, system, 4)
    put(ENERGY, rng.normal(size=(num_samples, 1)), 4)

    root.attrs["num_samples"] = num_samples
    root.attrs["fields"] = {
        "core": {ATOM_F32: "atom", ATOM_U8: "atom", SYSTEM_F32: "system", ENERGY: "system"},
        "custom": {},
    }
    root.attrs["ngnp_columns"] = {
        ATOM_F32: {f: [a, b] for f, a, b in ATOM_F32_COLUMNS},
        ATOM_U8: {f: [a, b] for f, a, b in ATOM_U8_COLUMNS},
        SYSTEM_F32: {f: [a, b] for f, a, b in SYSTEM_F32_COLUMNS},
    }
    root.attrs["ngnp_store_version"] = STORE_FORMAT_VERSION
    root.attrs["ngnp_all_active"] = True
    root.attrs["ngnp_knobs"] = {
        "chunk_bytes": 65536,
        "shard_atoms": 8,
        "shard_samples": 4,
        "codec": "none",
        "level": 0,
    }
    return str(path)


def run_cfg(stores, *, split_key, weights=None, num_workers=0, augment=True, packing=None, seed=0):
    """A run config over ``stores`` ({dataset: {catalog split: src}}) with a ``split_key`` mixture of every dataset."""
    names = sorted(stores)
    weights = weights or {}
    pack = {
        "max_atoms_per_rank": 12,
        "max_atoms_per_pack": 6,
        "min_atoms": 0,
        "max_samples_per_batch": None,
        "fixed_num_packs": 3,
    }
    pack.update(packing or {})
    return OmegaConf.create(
        {
            "data": {
                "dataset_order": names,
                "catalog": {name: {"splits": {s: {"src": src} for s, src in stores[name].items()}} for name in names},
                "packing": pack,
                "loader": {
                    "num_workers": num_workers,
                    "pin_memory": False,
                    "prefetch_factor": 2 if num_workers else None,
                    "persistent_workers": False,
                },
                split_key: {
                    "sampling": {
                        "type": "explicit",
                        "entries": [{"dataset": n, "weight": float(weights.get(n, 1.0))} for n in names],
                    },
                    "augment_rotation": augment,
                },
            },
            "job": {"seed": seed},
            "training": {"schedule": {"full_validation": False}},
        }
    )


def model_fields(names, *, fixed_num_packs, max_atoms_per_pack):
    """Tiny model fields (what ``make_model_config`` returns) whose stacked EF heads cover ``names`` (what the collate reads)."""
    from tests.conftest import _tiny_model_kwargs, make_tiny_stacked_heads

    return _tiny_model_kwargs(
        dataset_list=list(names),
        num_datasets_for_embedding=len(names),
        heads=make_tiny_stacked_heads(dataset_keys=tuple(names)),
        fixed_num_packs=fixed_num_packs,
        max_atoms_per_pack=max_atoms_per_pack,
    )


@contextlib.contextmanager
def mcore_stream_module():
    """``chi.trainers.mcore.stream`` importable without the multi-process trainer: ``megatron.training`` stubbed when absent."""
    stubbed = {}
    try:
        importlib.import_module("megatron.training")
    except ImportError:
        megatron = types.ModuleType("megatron")
        training = types.ModuleType("megatron.training")
        training.get_args = lambda: types.SimpleNamespace()
        training.print_rank_0 = lambda *a, **k: None
        megatron.training = training
        stubbed = {"megatron": megatron, "megatron.training": training}
    saved = {name: sys.modules.get(name) for name in (*stubbed, "chi.trainers.mcore.stream")}
    sys.modules.update(stubbed)
    sys.modules.pop("chi.trainers.mcore.stream", None)
    try:
        yield importlib.import_module("chi.trainers.mcore.stream")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def make_mcore_stream(module, monkeypatch, cfg, config, *, split, world, rank, consumed=0):
    """A ``ToolkitMicrobatchIterator`` at DP ``(world, rank)`` that resumes after ``consumed`` global batches (mbs 1)."""
    monkeypatch.setattr(module, "get_active_run_config", lambda: cfg)
    monkeypatch.setattr(module, "make_model_config", lambda *a, **k: config)
    monkeypatch.setattr(module, "megatron_data_parallel_sampler_kwargs", lambda: {"num_replicas": world, "rank": rank})
    monkeypatch.setattr(
        module, "get_args", lambda: types.SimpleNamespace(consumed_train_samples=consumed, micro_batch_size=1)
    )
    monkeypatch.setattr(module, "print_rank_0", lambda *a, **k: None)
    # _next_from_stream moves each batch to cuda: keep it on the host.
    monkeypatch.setattr(
        module,
        "torch",
        types.SimpleNamespace(device=lambda *a: torch.device("cpu"), cuda=types.SimpleNamespace(current_device=int)),
    )
    return module.ToolkitMicrobatchIterator(split=split)


def batch_record(batch):
    """Everything e1 / e4 compare per batch, as plain host values (sid list, ids, sample ids, tensors)."""
    meta = batch.meta
    return {
        "sid": list(meta.get("sid") or []),
        "dropped": int(meta.get("num_samples_dropped", 0)),
        "dataset_id": batch.dataset_id.tolist(),
        "sample_id": batch.sample_id.tolist(),
        "pos": batch.pos.clone(),
        "cell": batch.cell.clone(),
        "targets": {k: v.clone() for k, v in sorted(batch.targets.items())},
    }


def assert_records_equal(a, b, where):
    for key in ("sid", "dropped", "dataset_id", "sample_id"):
        assert a[key] == b[key], f"{where}: {key} differs"
    for key in ("pos", "cell"):
        assert torch.equal(a[key], b[key]), f"{where}: {key} differs"
    assert a["targets"].keys() == b["targets"].keys(), f"{where}: target keys differ"
    for key in a["targets"]:
        assert torch.equal(a["targets"][key].nan_to_num(7.0), b["targets"][key].nan_to_num(7.0)), (
            f"{where}: target {key} differs"
        )
