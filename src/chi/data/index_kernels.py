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

"""njit bucketing + first-fit packing kernels behind ``build_index``.

Isolated so numba/llvmlite is imported ONLY when an epoch index is actually built
(offline precompute or train-time cache miss); the sibling read/staging modules
stay numba-free. ``build_index`` is the only public entry.
"""

from __future__ import annotations

import time
from typing import Any

import numba as nb
import numpy as np

from .index_cache import _local_topology, dataset_reader_fingerprint


__all__ = ["build_index"]

# Chunk size for the bulk natoms gather: the vectorized metadata path allocates
# several index-length temporaries (~6*8*N bytes for all N at once), so chunk it;
# the int64 output stays the only N-sized array.
_NATOMS_GATHER_CHUNK = 1 << 26  # 67M


def _phase(label: str, t0: float) -> None:
    """Print a build-phase duration on LOCAL_RANK 0 (precompute + cache-miss build)."""
    local_rank, _ = _local_topology()
    if local_rank == 0:
        print(f"[chi sampler index]   {label}: {time.monotonic() - t0:.1f}s", flush=True)


@nb.njit(inline="always")
def _splitmix64(x):  # pragma: no cover - njit
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@nb.njit(parallel=True)
def _assign_buckets_jit(n, seed, num_buckets, buckets):  # pragma: no cover - njit
    s = np.uint64(seed)
    p = np.uint64(num_buckets)
    for i in nb.prange(n):
        buckets[i] = _splitmix64(s ^ _splitmix64(np.uint64(i))) % p


@nb.njit
def _counts_to_offsets_jit(buckets, num_buckets):  # pragma: no cover - njit
    offsets = np.zeros(num_buckets + 1, dtype=np.int64)
    for i in range(buckets.shape[0]):
        offsets[buckets[i] + 1] += 1
    for b in range(num_buckets):
        offsets[b + 1] += offsets[b]
    return offsets


@nb.njit
def _scatter_jit(buckets, offsets, out):  # pragma: no cover - njit
    cursor = offsets[:-1].copy()
    for i in range(buckets.shape[0]):
        b = buckets[i]
        out[cursor[b]] = i
        cursor[b] += 1


@nb.njit(parallel=True)
def _shuffle_buckets_jit(out, offsets, seed, num_buckets):  # pragma: no cover - njit
    s = np.uint64(seed)
    for b in nb.prange(num_buckets):
        lo = offsets[b]
        hi = offsets[b + 1]
        bseed = s ^ _splitmix64(np.uint64(b))
        for k in range(hi - lo - 1, 0, -1):
            r = _splitmix64(bseed ^ np.uint64(k))
            j = lo + np.int64(r % np.uint64(k + 1))
            kk = lo + k
            tmp = out[kk]
            out[kk] = out[j]
            out[j] = tmp


@nb.njit
def _scatter_payload_jit(buckets, offsets, payload, order_out, pay_out):  # pragma: no cover - njit
    cursor = offsets[:-1].copy()
    for i in range(buckets.shape[0]):
        b = buckets[i]
        p = cursor[b]
        order_out[p] = i
        pay_out[p] = payload[i]  # payload read sequentially in i -> no random gather
        cursor[b] += 1


@nb.njit(parallel=True)
def _shuffle_buckets_payload_jit(order_out, pay_out, offsets, seed, num_buckets):  # pragma: no cover - njit
    s = np.uint64(seed)
    for b in nb.prange(num_buckets):
        lo = offsets[b]
        hi = offsets[b + 1]
        bseed = s ^ _splitmix64(np.uint64(b))
        for k in range(hi - lo - 1, 0, -1):
            r = _splitmix64(bseed ^ np.uint64(k))
            j = lo + np.int64(r % np.uint64(k + 1))
            kk = lo + k
            o = order_out[kk]
            order_out[kk] = order_out[j]
            order_out[j] = o
            pv = pay_out[kk]
            pay_out[kk] = pay_out[j]
            pay_out[j] = pv


# num_buckets fixed, not scaled with n: the scatter keeps one write cursor per
# bucket, so a large count thrashes cache (65536 at 7B was far slower than 8192).
# 8192 keeps cursors cache-resident; per-bucket Fisher-Yates handles the rest.
_SHUFFLE_BUCKETS = 8192


def _parallel_permutation(n: int, seed: int) -> np.ndarray:
    """Uniform, deterministic permutation of ``range(n)`` via a parallel bucket shuffle."""
    if n <= 1:
        return np.arange(max(0, n), dtype=np.int64)
    buckets = np.empty(n, dtype=np.uint16)
    _assign_buckets_jit(n, np.uint64(seed), _SHUFFLE_BUCKETS, buckets)
    offsets = _counts_to_offsets_jit(buckets, _SHUFFLE_BUCKETS)
    out = np.empty(n, dtype=np.int64)
    _scatter_jit(buckets, offsets, out)
    del buckets
    _shuffle_buckets_jit(out, offsets, np.uint64(seed) ^ np.uint64(0xD1B54A32D192ED03), _SHUFFLE_BUCKETS)
    return out


def _shuffle_index_and_payload(payload: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bucket-shuffle ``range(len(payload))`` and ``payload`` by the same permutation.

    Returns ``(order, payload_shuffled)`` with ``payload_shuffled[k] == payload[order[k]]``,
    computed without randomly indexing ``payload`` (read sequentially in the scatter,
    so the natoms gather is bandwidth-bound, not a 7B random read). dtype preserved.
    """
    n = int(payload.shape[0])
    if n <= 1:
        return np.arange(max(0, n), dtype=np.int64), payload.copy()
    buckets = np.empty(n, dtype=np.uint16)
    _assign_buckets_jit(n, np.uint64(seed), _SHUFFLE_BUCKETS, buckets)
    offsets = _counts_to_offsets_jit(buckets, _SHUFFLE_BUCKETS)
    order = np.empty(n, dtype=np.int64)
    pay_out = np.empty(n, dtype=payload.dtype)
    _scatter_payload_jit(buckets, offsets, payload, order, pay_out)
    del buckets
    _shuffle_buckets_payload_jit(
        order, pay_out, offsets, np.uint64(seed) ^ np.uint64(0xD1B54A32D192ED03), _SHUFFLE_BUCKETS
    )
    return order, pay_out


def build_index(
    dataset: Any,
    *,
    max_atoms_per_rank: int,
    max_atoms_per_pack: int | None,
    min_atoms: int,
    max_num_samples_per_batch: int,
    shuffle: bool,
    seed: int,
    epoch: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build the global ``(flat_index, offsets, meta)`` epoch index without
    materializing ``list[list[int]]``.

    Same atom-budget first-fit packing / size filter / ``min_atoms`` drop as
    ``ToolkitBatchSampler._prepare_batches`` (test-verified on a fixed order). The
    shuffle is a parallel bucket permutation seeded by ``seed + epoch`` —
    deterministic, but a different permutation than ``_prepare_batches``'s
    ``torch.randperm`` (fine: the cache is self-consistent, only seed-determinism matters).
    """
    n = len(dataset)
    pack = int(max_atoms_per_pack or max_atoms_per_rank)
    cap = int(max_num_samples_per_batch)
    budget = int(max_atoms_per_rank)
    min_atoms = int(min_atoms)

    seed_eff = int(seed) + int(epoch)
    if hasattr(dataset, "natoms_per_virtual_frame"):
        # Fused path: build natoms in virtual order and carry it through the shuffle
        # scatter so it comes out already permuted (no 7B random gather).
        t = time.monotonic()
        natoms_seq = dataset.natoms_per_virtual_frame()
        _phase("natoms_seq", t)
        if shuffle:
            t = time.monotonic()
            order, natoms = _shuffle_index_and_payload(natoms_seq, seed_eff)
            del natoms_seq
            _phase(f"shuffle+gather({n:,})", t)
        else:
            order = np.arange(n, dtype=np.int64)
            natoms = natoms_seq
    else:
        # Generic datasets: permute indices, then gather natoms by index.
        if shuffle:
            t = time.monotonic()
            order = _parallel_permutation(n, seed_eff)
            _phase(f"shuffle({n:,})", t)
        else:
            order = np.arange(n, dtype=np.int64)
        t = time.monotonic()
        natoms = _gather_natoms(dataset, order)
        _phase("gather natoms", t)

    t = time.monotonic()
    positive = natoms > 0
    oversize = positive & (natoms > pack)
    samples_filtered = int(np.count_nonzero(oversize))
    keep = positive & ~oversize
    del positive, oversize

    # Free each N-sized array as soon as it is consumed (tens of GB each at scale).
    idx_dtype = np.int32 if n <= np.iinfo(np.int32).max else np.int64
    kept_order = order[keep].astype(idx_dtype, copy=False)
    del order
    kept_natoms = natoms[keep]
    del natoms, keep
    _phase("filter", t)

    t = time.monotonic()
    flat_index, offsets, samples_capped = _greedy_offsets(
        kept_order, kept_natoms, budget=budget, cap=cap, min_atoms=min_atoms
    )
    _phase("pack (numba)", t)
    meta = {
        "num_virtual": int(n),
        "num_kept": int(kept_natoms.shape[0]),
        "num_batches": int(offsets.shape[0] - 1),
        "samples_filtered": samples_filtered,
        "samples_capped": int(samples_capped),
        "max_atoms_per_rank": budget,
        "max_atoms_per_pack": pack,
        "min_atoms": min_atoms,
        "max_samples_per_batch": cap,
        "shuffle": bool(shuffle),
        "seed": int(seed),
        "epoch": int(epoch),
        "flat_dtype": np.dtype(idx_dtype).name,
    }
    # Per-reader freshness fields checked by _cache_entry_ok on load.
    meta.update(dataset_reader_fingerprint(dataset))
    return flat_index, offsets, meta


@nb.njit
def _count_bounds_jit(natoms, budget, cap, min_atoms):  # pragma: no cover - njit
    """Pass 1: count kept batches + cap-closures.

    Identical greedy to ``ToolkitBatchSampler._prepare_batches``: cap checked before
    budget; ``min_atoms`` drops a batch but the next still starts at the current sample.
    """
    n = natoms.shape[0]
    num_batches = 0
    samples_capped = 0
    cur_count = 0
    cur_sum = 0
    for i in range(n):
        atoms = natoms[i]
        cap_hit = cur_count >= cap
        budget_hit = cur_count > 0 and cur_sum + atoms > budget
        if cap_hit or budget_hit:
            if cap_hit:
                samples_capped += 1
            if cur_sum >= min_atoms:
                num_batches += 1
            cur_count = 1
            cur_sum = atoms
        else:
            cur_count += 1
            cur_sum += atoms
    if cur_count > 0 and cur_sum >= min_atoms:
        num_batches += 1
    return num_batches, samples_capped


@nb.njit
def _fill_bounds_jit(natoms, budget, cap, min_atoms, starts, stops):  # pragma: no cover - njit
    """Pass 2: fill the preallocated ``[start, stop)`` bounds (kept batches)."""
    n = natoms.shape[0]
    k = 0
    cur_start = 0
    cur_count = 0
    cur_sum = 0
    for i in range(n):
        atoms = natoms[i]
        cap_hit = cur_count >= cap
        budget_hit = cur_count > 0 and cur_sum + atoms > budget
        if cap_hit or budget_hit:
            if cur_sum >= min_atoms:
                starts[k] = cur_start
                stops[k] = i
                k += 1
            cur_start = i
            cur_count = 1
            cur_sum = atoms
        else:
            cur_count += 1
            cur_sum += atoms
    if cur_count > 0 and cur_sum >= min_atoms:
        starts[k] = cur_start
        stops[k] = n


def _greedy_offsets(
    kept_order: np.ndarray,
    kept_natoms: np.ndarray,
    *,
    budget: int,
    cap: int,
    min_atoms: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """First-fit atom-budget packing of ``kept_natoms`` -> (flat_index, offsets).

    Two Numba-jitted passes (count batches, then fill bounds). Batches are contiguous
    runs of ``kept_order``; with ``min_atoms == 0`` ``flat_index is kept_order`` and
    ``offsets`` are the run boundaries. When ``min_atoms`` drops a batch the kept runs
    are compacted so ``offsets`` stays CSR-clean.
    """
    m = int(kept_natoms.shape[0])
    if m == 0:
        return kept_order, np.zeros(1, dtype=np.int64), 0

    natoms = np.ascontiguousarray(kept_natoms, dtype=np.int64)
    budget, cap, min_atoms = int(budget), int(cap), int(min_atoms)
    num_batches, samples_capped = _count_bounds_jit(natoms, budget, cap, min_atoms)
    starts = np.empty(int(num_batches), dtype=np.int64)
    stops = np.empty(int(num_batches), dtype=np.int64)
    _fill_bounds_jit(natoms, budget, cap, min_atoms, starts, stops)

    lengths = stops - starts
    offsets = np.empty(starts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, dtype=np.int64, out=offsets[1:])

    contiguous = (
        starts.shape[0] > 0 and starts[0] == 0 and stops[-1] == m and bool(np.array_equal(starts[1:], stops[:-1]))
    )
    if contiguous or starts.shape[0] == 0:
        return kept_order, (offsets if starts.shape[0] else np.zeros(1, dtype=np.int64)), int(samples_capped)

    # min_atoms dropped some batches -> gaps in kept_order; compact to CSR.
    flat = np.empty(int(offsets[-1]), dtype=kept_order.dtype)
    for i in range(starts.shape[0]):
        flat[offsets[i] : offsets[i + 1]] = kept_order[starts[i] : stops[i]]
    return flat, offsets, int(samples_capped)


def _gather_natoms(dataset: Any, order: np.ndarray) -> np.ndarray:
    """Per-sample atom counts aligned with ``order`` (int64), gathered in chunks.

    Each chunk is one bulk ``get_metadata("natoms", chunk)`` call (``batch_sampler.natoms_metadata``, the only
    accessor); a dataset without it raises.
    """
    from .batch_sampler import natoms_metadata

    n = int(order.shape[0])
    out = np.empty(n, dtype=np.int64)
    for start in range(0, n, _NATOMS_GATHER_CHUNK):
        stop = min(start + _NATOMS_GATHER_CHUNK, n)
        out[start:stop] = natoms_metadata(dataset, order[start:stop])
    return out
