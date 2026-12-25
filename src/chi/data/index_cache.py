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

"""Sampler index cache: cache key, per-reader fingerprint, and the meta-only read.

Dependency-light (no numba) so importing stays cheap; the heavy pieces live in
:mod:`chi.data.index_kernels` (``build_index``) and
:mod:`chi.data.shared_index_store` (staging). Holds the pure surface both (and
resume) build on: cache key, freshness fingerprint, ``epoch_dir`` /
``epoch_base_seed``, the ``_SharedBatchIndex`` view, and
``read_cached_num_batches`` (meta-only resume fast path).
"""

from __future__ import annotations

import hashlib
import json
import os
import weakref
from typing import Any

import numpy as np


__all__ = [
    "SharedIndexUnavailable",
    "cache_key_fields",
    "compute_cache_key",
    "dataset_reader_fingerprint",
    "epoch_base_seed",
    "epoch_dir",
    "memoized_reader_fingerprint",
    "read_cached_num_batches",
]

_FLAT_NAME = "flat_index.npy"

_OFFSETS_NAME = "offsets.npy"

_META_NAME = "meta.json"


class SharedIndexUnavailable(Exception):
    """Raised internally when no usable precomputed index exists for an epoch."""


class _SharedBatchIndex:
    """``list[list[int]]``-compatible view over shared ``flat_index`` + ``offsets``.

    ``len`` is the batch count; ``self[b]`` builds batch ``b``'s members on demand,
    never the whole epoch. ``self[start:]`` rebases over the same arrays (only tests
    hit this; production resume skip is arithmetic in ``_iter_rank``). Only
    non-negative int indexing and a trailing-``start`` slice are supported.
    """

    __slots__ = ("flat", "offsets")

    def __init__(self, flat: np.ndarray, offsets: np.ndarray) -> None:
        self.flat = flat
        self.offsets = offsets

    def __len__(self) -> int:
        return max(0, self.offsets.shape[0] - 1)

    def __getitem__(self, b: Any) -> Any:
        if isinstance(b, slice):
            # Trailing ``[start:]`` skip: keep flat, rebase offsets (they're
            # absolute into flat, so the view stays correct).
            return _SharedBatchIndex(self.flat, self.offsets[b.start :])
        return self.flat[self.offsets[b] : self.offsets[b + 1]].tolist()


def compute_cache_key(run_cfg: Any, split: str) -> str:
    """Stable hash of :func:`cache_key_fields`: the name of the cache entry for ``split``."""
    blob = json.dumps(cache_key_fields(run_cfg, split), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def cache_key_fields(run_cfg: Any, split: str) -> dict[str, Any]:
    """Everything that determines the epoch index for ``split`` (hashed by :func:`compute_cache_key`).

    Mixture (datasets + ratios), packing budgets, base seed. On-disk data is NOT
    hashed; instead each build stamps ``meta.json`` with ``num_virtual`` plus the
    per-reader fingerprint, re-checked by ``_cache_entry_ok`` on load so a changed
    dataset triggers a loud fallback rather than a silent stale read.
    """
    key_map = {"train": "train", "valid": "val", "test": "test"}
    cfg_key = key_map.get(split, split)
    mixture = run_cfg.data.get(cfg_key)
    packing = run_cfg.data.packing
    payload = {
        "dataset_order": list(run_cfg.data.dataset_order),
        "sampling": _to_plain(mixture.get("sampling")) if mixture is not None else None,
        "max_atoms_per_rank": int(packing.max_atoms_per_rank),
        "max_atoms_per_pack": _opt_int(packing.get("max_atoms_per_pack")),
        "min_atoms": int(packing.get("min_atoms", 0) or 0),
        "max_samples_per_batch": _opt_int(packing.get("max_samples_per_batch")),
        "seed": int(run_cfg.job.seed),
        "split": cfg_key,
    }
    if cfg_key == "train":
        # data.subsample (train-only uniform store sub-sampling) changes which records a
        # virtual index resolves to and therefore the per-frame natoms the index packs on;
        # the identity leaves the key untouched so existing caches stay valid.
        from .reader_factory import train_subsample_from_config

        subsample = train_subsample_from_config(run_cfg)
        if subsample is not None:
            payload["subsample"] = {"frac": subsample[0], "seed": subsample[1]}
    return payload


def dataset_reader_fingerprint(dataset: Any) -> dict[str, Any]:
    """Cheap per-reader identity for the staleness check (no per-sample data scan).

    ``reader_real_sizes`` (per-reader frame counts) plus ``reader_total_atoms``
    (Σ natoms per reader, catching frame changes that don't alter length).
    ``build_index`` stamps both into ``meta.json``; ``_cache_entry_ok`` compares them.
    Datasets without the ``MultiToolkitDataset`` surfaces contribute nothing.
    """
    fingerprint: dict[str, Any] = {}
    sizes = getattr(dataset, "real_sizes", None)
    if sizes is not None:
        fingerprint["reader_real_sizes"] = [int(size) for size in sizes]
    total_atoms = getattr(dataset, "total_atoms_per_reader", None)
    if callable(total_atoms):
        fingerprint["reader_total_atoms"] = [int(atoms) for atoms in total_atoms()]
    return fingerprint


# Process-level memo for dataset_reader_fingerprint, weakly keyed by dataset: the
# total-atoms digest sums billions of int64 at scale and the multi-process trainer rebuilds the sampler
# every epoch, so an instance-level memo would rerun those sums per epoch.
_FINGERPRINT_MEMO: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def memoized_reader_fingerprint(dataset: Any) -> dict[str, Any]:
    """:func:`dataset_reader_fingerprint`, computed at most once per process per dataset.

    Consumers must stay lazy (call only where the fingerprint is consumed — rank 0's
    staging path); the memo only removes repeat computations across sampler rebuilds.
    Datasets without weak-ref support fall back to an uncached compute.
    """
    try:
        cached = _FINGERPRINT_MEMO.get(dataset)
    except TypeError:  # not weak-referenceable
        return dataset_reader_fingerprint(dataset)
    if cached is None:
        cached = dataset_reader_fingerprint(dataset)
        _FINGERPRINT_MEMO[dataset] = cached
    return cached


def epoch_dir(cache_dir: str, epoch: int) -> str:
    """Per-epoch subdir of a keyed cache dir."""
    return os.path.join(cache_dir, f"e{int(epoch)}")


def epoch_base_seed(job_seed: int, epoch: int) -> int:
    """Per-epoch base seed, matching ``_build_sampler`` (``job.seed + epoch*1009``).

    The sampler adds ``self.epoch`` in its shuffle, so precompute and train-time
    auto-build must both feed this as ``build_index(seed=..., epoch=epoch)`` to
    reproduce the identical permutation.
    """
    return int(job_seed) + int(epoch) * 1009


def read_cached_num_batches(cache_dir: str, epoch: int, *, fingerprint_source: Any = None) -> int | None:
    """Global-batch count for a precomputed epoch, read from ``meta.json`` alone.

    Resume needs each candidate epoch's count; getting it via ``len(sampler)`` would
    stage that epoch's whole ~50 GB index into ``/dev/shm``, and staging a second
    candidate purges the first's ``.ready`` marker out from under ranks still polling
    it, deadlocking them. The count rides in ``meta.json`` (written last), so read it
    directly. Returns ``None`` when not precomputed (caller falls back to a per-rank,
    collective-free build). Errors other than a missing file are logged loudly.

    ``fingerprint_source`` (a dataset or zero-arg callable) enables the staleness
    check: without it a stale meta hands its old count to fast-path ranks while a
    probe-path rank rebuilds a DIFFERENT count — diverged resume offsets. Weaker than
    ``_cache_entry_ok`` (no ``num_virtual`` re-verify), so a legacy fingerprint-less
    meta over a resized dataset can still slip through. On mismatch the count is
    rejected loudly (``None``); the shared meta makes every rank reject identically.
    """
    meta_path = os.path.join(epoch_dir(cache_dir, epoch), _META_NAME)
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        n = int(meta.get("num_batches", -1))
    except FileNotFoundError:
        return None  # epoch simply not precomputed: the expected, quiet miss
    except (OSError, ValueError, json.JSONDecodeError, TypeError) as exc:
        print(
            f"[chi sampler index] failed reading {meta_path} ({exc!r}); treating "
            f"epoch {epoch} as not precomputed ON THIS RANK. If other ranks read it "
            f"fine, this rank falls back to the (collective-free) count probe.",
            flush=True,
        )
        return None
    if n < 0:
        return None
    if fingerprint_source is not None:
        expected = (
            fingerprint_source() if callable(fingerprint_source) else memoized_reader_fingerprint(fingerprint_source)
        )
        if expected and not _fingerprint_matches(meta, expected, meta_path):
            print(
                f"[chi sampler index] {meta_path} is STALE against the live dataset "
                f"(reader fingerprint mismatch); rejecting its num_batches for epoch "
                f"{epoch} and falling back to the count probe. The meta file is "
                f"shared, so every rank rejects it identically — the probe then "
                f"fails fast or rebuilds the SAME fresh count for everyone.",
                flush=True,
            )
            return None
    return n


def _fingerprint_matches(meta: dict[str, Any], reader_fingerprint: dict[str, Any] | None, meta_path: str) -> bool:
    """Compare ``meta``'s stored per-reader freshness fields against the live fingerprint.

    Shared by ``_cache_entry_ok`` and ``read_cached_num_batches`` for identical
    staleness semantics: a mismatching OR malformed value is STALE (``False``);
    legacy metas missing a field are ACCEPTED with a warning.
    """
    legacy_missing: list[str] = []
    for key, expected in (reader_fingerprint or {}).items():
        stored = meta.get(key)
        if stored is None:
            legacy_missing.append(key)
            continue
        try:
            matches = [int(v) for v in stored] == [int(v) for v in expected]
        except (TypeError, ValueError):
            # Malformed stored value -> STALE (not a crash): return False so the
            # self-healing rebuild runs (like _cache_entry_ok's corrupt-JSON branch).
            print(
                f"[chi sampler index] {meta_path} holds a "
                f"malformed value for {key!r} ({stored!r}); treating the entry "
                f"as stale and rebuilding.",
                flush=True,
            )
            return False
        if not matches:
            return False
    if legacy_missing:
        print(
            f"[chi sampler index] {meta_path} predates the per-reader "
            f"freshness field(s) {sorted(legacy_missing)}; accepting the entry on the weaker "
            f"num_virtual-only check. Rebuild the index to "
            f"upgrade its meta.",
            flush=True,
        )
    return True


def _local_topology() -> tuple[int, int]:
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1)
    return local_rank, local_world


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _to_plain(value: Any) -> Any:
    """OmegaConf -> plain python (sorted-stable JSON for hashing)."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except ImportError:
        pass
    return value
