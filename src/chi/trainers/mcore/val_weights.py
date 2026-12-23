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

"""Per-dataset train-distribution weights for the train-comparable val loss.

``train/loss`` is a per-sample mean, so a dataset's share is its per-sample fraction:
``mixture_ratio[d] * num_samples[d]`` normalised (the "sample" weight); plus the atom
variant ``mixture_ratio[d] * total_atoms[d]`` normalised. Both from reader metadata
(no per-sample scan).

Cached as a ``dataset_weights.json`` sidecar next to the train sampler index. If
missing or stale (dataset set / sizes changed), recompute and (rank 0) write it. The
in-memory value is always authoritative.
"""

from __future__ import annotations

import json
import os
from typing import Any

from chi.data.multi_dataset import compute_sampling_ratios


_SIDECAR = "dataset_weights.json"


def compute_train_dataset_weights(run_cfg: Any, train_dataset: Any) -> dict[int, dict[str, float]]:
    """``{dataset_id: {name, num_samples, total_atoms, w_sample, w_atom}}``.

    From the train mixture and built ``MultiToolkitDataset`` (readers in mixture-entry
    order).
    """
    mixture = run_cfg.data.get("train")
    sampling = mixture.get("sampling") if mixture is not None else None
    if sampling is None:
        raise ValueError("data.train.sampling is required to compute val weights.")
    names = [str(e["dataset"]) for e in (sampling.get("entries") or [])]
    real_sizes = list(train_dataset.real_sizes)
    dataset_ids = list(train_dataset.dataset_ids)
    total_atoms = train_dataset.total_atoms_per_reader()
    if not (len(names) == len(real_sizes) == len(dataset_ids) == len(total_atoms)):
        raise ValueError(
            "train mixture entry / reader count mismatch computing val weights: "
            f"names={len(names)} sizes={len(real_sizes)} ids={len(dataset_ids)} atoms={len(total_atoms)}."
        )
    ratios = compute_sampling_ratios(real_sizes, names, sampling)
    sample_raw = [ratio * size for ratio, size in zip(ratios, real_sizes)]
    atom_raw = [ratio * atoms for ratio, atoms in zip(ratios, total_atoms)]
    sample_total = sum(sample_raw) or 1.0
    atom_total = sum(atom_raw) or 1.0
    return {
        int(did): {
            "name": names[j],
            "num_samples": int(real_sizes[j]),
            "total_atoms": int(total_atoms[j]),
            "w_sample": sample_raw[j] / sample_total,
            "w_atom": atom_raw[j] / atom_total,
        }
        for j, did in enumerate(dataset_ids)
    }


def _train_cache_dir(run_cfg: Any) -> str | None:
    base = run_cfg.data.packing.get("index_cache_dir")
    if not base:
        return None
    from chi.data.index_cache import compute_cache_key

    return os.path.join(str(base), compute_cache_key(run_cfg, "train"))


def _is_writer_rank() -> bool:
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _sidecar_matches(payload: dict[str, Any], weights: dict[int, dict[str, float]]) -> bool:
    """Sidecar reusable iff the dataset-id set and per-dataset sample counts match
    (catches dataset add/remove or size changes ``cache_key`` -- which hashes only the
    sampling/packing config -- misses)."""
    if set(payload) != {str(did) for did in weights}:
        return False
    for did, rec in weights.items():
        cached = payload.get(str(did))
        if cached is None or int(cached.get("num_samples", -1)) != rec["num_samples"]:
            return False
    return True


def load_or_compute_train_weights(run_cfg: Any, train_dataset: Any) -> dict[int, dict[str, float]]:
    """Train per-dataset weights, computing + caching a sidecar as needed.

    Always computes from ``train_dataset`` (cheap: metadata only), so correct even
    without a cache. When ``index_cache_dir`` is configured and the sidecar is absent
    or stale, rank 0 writes it (atomic temp + rename).
    """
    weights = compute_train_dataset_weights(run_cfg, train_dataset)
    cache_dir = _train_cache_dir(run_cfg)
    if cache_dir is None:
        return weights
    sidecar = os.path.join(cache_dir, _SIDECAR)
    try:
        if os.path.exists(sidecar):
            with open(sidecar) as fh:
                payload = json.load(fh)
            if _sidecar_matches(payload, weights):
                return weights
        if _is_writer_rank():
            os.makedirs(cache_dir, exist_ok=True)
            tmp = f"{sidecar}.tmp.{os.getpid()}"
            with open(tmp, "w") as fh:
                json.dump({str(did): rec for did, rec in weights.items()}, fh, sort_keys=True, indent=2)
            os.replace(tmp, sidecar)
    except Exception:  # noqa: BLE001, S110
        # Best-effort persistence (in-memory weights authoritative). Broad catch so a
        # corrupt/racing sidecar can't raise and desync set_train_weights across ranks.
        pass
    return weights
