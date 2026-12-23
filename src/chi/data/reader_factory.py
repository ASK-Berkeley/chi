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

"""Reader construction for catalog ``src`` paths.

Both trainers build their readers from ``data.catalog.<name>.splits.<split>.src`` through :func:`make_reader`. The
datapath is Zarr-only: every ``cluster.data_path_full`` points at a Zarr store tree.
"""

from __future__ import annotations

import os
from typing import Any


__all__ = ["is_zarr_src", "make_reader"]


def is_zarr_src(src: str) -> bool:
    """True when ``src`` points at a Zarr store (a ``*.zarr`` path or a dir holding ``zarr.json``)."""
    # A `*` shard-union glob was an Arrow-only feature; no Zarr store is named by one.
    if "*" in src:
        return False
    return src.rstrip("/").endswith(".zarr") or os.path.exists(os.path.join(src, "zarr.json"))


def train_subsample_from_config(run_cfg: Any) -> tuple[float, int] | None:
    """The ``data.subsample`` knob ``{frac, seed}`` (TRAIN stores only) as ``(frac, seed)``.

    ``None`` when unset or at the identity ``frac >= 1`` -- so plain runs keep their sampler
    index cache key and build no subsets. ``frac < 1`` makes ``MultiToolkitDataset`` draw every
    train store from a fixed uniform random subset of that fraction of its records at the
    UNCHANGED virtual span (a data-repetition study).
    """
    try:
        block = run_cfg.data.get("subsample")
    except Exception:  # noqa: BLE001 - plain dicts / partial configs
        block = None
    if block is None:
        return None
    get = block.get if hasattr(block, "get") else lambda k, d=None: getattr(block, k, d)
    frac = float(get("frac", 1.0) if get("frac", 1.0) is not None else 1.0)
    if frac >= 1.0:
        return None
    if frac <= 0.0:
        raise ValueError(f"data.subsample.frac must be in (0, 1]; got {frac}")
    return frac, int(get("seed", 0) or 0)


def make_reader(
    src: str,
    *,
    limit: int | None = None,
    regularize_cell: bool = True,
    canonical_cell: bool = False,
    d3_correction: str = "keep",
    direct_threads: int | None = None,
    direct_max_fds: int | None = None,
):
    """Build the :class:`~chi.data.zarr_reader.ZarrReader` backing ``src``; any other ``src`` raises.

    ``canonical_cell`` Niggli-reduces fully periodic cells at read time (the
    ``data.canonical_cell`` knob; see ``reader_common.canonicalize_cell``).
    ``d3_correction="subtract"`` (catalog ``splits.<split>.d3_correction``) removes
    the store's D3-correction side arrays so a PBE+D3 store serves plain PBE.
    ``direct_threads`` / ``direct_max_fds``: the direct reader's IO pool size and open-shard cap (:func:`direct_read_options`).
    """
    if not is_zarr_src(src):
        raise ValueError(
            f"{src!r} is not a Zarr store (no *.zarr suffix, no zarr.json). The datapath reads the Zarr release only; "
            "point cluster.data_path_full (or the catalog src) at it. The training stores are not public yet."
        )
    from .zarr_reader import ZarrReader

    return ZarrReader(
        src,
        limit=limit,
        regularize_cell=regularize_cell,
        canonical_cell=canonical_cell,
        d3_correction=d3_correction,
        direct_threads=direct_threads,
        direct_max_fds=direct_max_fds,
    )


def direct_read_options(run_cfg: Any) -> dict[str, int | None]:
    """``make_reader`` keywords from ``data.loader.zarr_threads`` / ``data.loader.zarr_max_open_files`` (absent: the reader's defaults)."""
    loader = (run_cfg.get("data") or {}).get("loader") or {}
    return {"direct_threads": loader.get("zarr_threads"), "direct_max_fds": loader.get("zarr_max_open_files")}
