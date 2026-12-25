# SPDX-License-Identifier: Apache-2.0
"""Write Chi Zarr stores: the one writer every converter script shares.

:func:`write_store` takes a list of per-structure dicts and writes a sealed Zarr v3 store in the layout of ``docs/data/format.md``
(packed ``atom_f32`` / ``atom_u8`` / ``system_f32`` / ``energy``, CSR ``meta/atoms_ptr``, row-sharded ``bytes`` + ``blosc`` zstd).
Column spans and constants come from :mod:`chi.data.zarr_layout`; the group attribute :data:`~chi.data.zarr_layout.STORE_VERSION_ATTR`
is written last, which seals the store (the reader rejects a store without it).

Each structure is a dict with

* ``numbers`` (n,) integer atomic numbers; ``positions`` (n, 3) A; ``forces`` (n, 3) eV/A;
* ``cell`` (3, 3) or (9,) A, row-major lattice vectors; ``pbc`` (3,) bool;
* ``stress`` (6,) eV/A^3, Voigt order ``xx yy zz yz xz xy``, the sign convention of the format (``NaN`` where the label is absent);
* ``charge`` and ``spin`` (spin multiplicity, ``1`` closed shell; ``0`` is the missing-data sentinel);
* ``energy`` total energy in eV (kept in float64);
* optional ``fixed`` (n,) bool, atoms held fixed (default all False).
"""

from __future__ import annotations

import math

import numpy as np

from .zarr_layout import (
    ALL_ACTIVE_ATTR,
    ATOM_F32,
    ATOM_F32_COLUMNS,
    ATOM_U8,
    ATOM_U8_COLUMNS,
    COLUMNS_ATTR,
    ENERGY,
    KNOBS_ATTR,
    STORE_FORMAT_VERSION,
    STORE_VERSION_ATTR,
    SYSTEM_F32,
    SYSTEM_F32_COLUMNS,
    SYSTEM_F32_WIDTH,
)


__all__ = ["CHUNK_BYTES", "CODEC_LEVEL", "SHARD_MAX_ROWS", "pack", "write_store"]

CHUNK_BYTES = 262144  # target bytes per chunk
SHARD_MAX_ROWS = 4194304
CODEC_LEVEL = 7


def _chunk_rows(width: int, itemsize: int) -> int:
    """Rows per inner chunk: the largest power of two within ``CHUNK_BYTES``."""
    return 1 << int(math.floor(math.log2(max(1, CHUNK_BYTES // (width * itemsize)))))


def _fixed(s: dict) -> np.ndarray:
    n = len(s["numbers"])
    return np.asarray(s.get("fixed", np.zeros(n, dtype=bool)), dtype=np.uint8).reshape(n)


def pack(structures: list[dict]) -> dict[str, np.ndarray]:
    """The four packed arrays and ``atoms_ptr`` of a list of structures."""
    n = len(structures)
    natoms = np.fromiter((len(s["numbers"]) for s in structures), dtype=np.int64, count=n)
    atoms_ptr = np.concatenate([[0], np.cumsum(natoms)]).astype(np.int64)
    atom_f32 = np.concatenate([np.concatenate([s["positions"], s["forces"]], axis=1) for s in structures]).astype(
        np.float32
    )
    atom_u8 = np.concatenate([np.stack([s["numbers"], _fixed(s)], axis=1) for s in structures]).astype(np.uint8)
    system = np.zeros((n, SYSTEM_F32_WIDTH), dtype=np.float32)
    for name, a, b in SYSTEM_F32_COLUMNS:
        vals = np.stack([np.asarray(s[name], dtype=np.float32).reshape(b - a) for s in structures])
        system[:, a:b] = vals
    energy = np.asarray([[s["energy"]] for s in structures], dtype=np.float64)
    return {"atoms_ptr": atoms_ptr, ATOM_F32: atom_f32, ATOM_U8: atom_u8, SYSTEM_F32: system, ENERGY: energy}


def write_store(path: str, structures: list[dict]) -> None:
    """Write ``structures`` as a sealed Chi Zarr v3 store at ``path`` (layout: ``docs/data/format.md``)."""
    import zarr
    from zarr.codecs import BloscCodec

    arrays = pack(structures)
    n = len(structures)

    root = zarr.open_group(path, mode="w")
    meta = root.create_group("meta")
    core = root.create_group("core")
    meta.create_array("atoms_ptr", shape=(n + 1,), dtype="int64", chunks=(n + 1,))
    meta["atoms_ptr"][:] = arrays["atoms_ptr"]

    compressors = (BloscCodec(cname="zstd", clevel=CODEC_LEVEL, shuffle="shuffle"),)
    for name in (ATOM_F32, ATOM_U8, SYSTEM_F32, ENERGY):
        data = arrays[name]
        rows, width = data.shape
        chunk = _chunk_rows(width, data.dtype.itemsize)
        shard = min(SHARD_MAX_ROWS, max(1, math.ceil(rows / chunk)) * chunk)
        core.create_array(
            name,
            shape=data.shape,
            dtype=data.dtype.str,
            chunks=(chunk, width),
            shards=(shard, width),
            compressors=compressors,
        )
        core[name][:] = data

    root.attrs["num_samples"] = n
    root.attrs["fields"] = {
        "core": {ATOM_F32: "atom", ATOM_U8: "atom", SYSTEM_F32: "system", ENERGY: "system"},
        "custom": {},
    }
    root.attrs[ALL_ACTIVE_ATTR] = True
    root.attrs[COLUMNS_ATTR] = {
        ATOM_F32: {f: [a, b] for f, a, b in ATOM_F32_COLUMNS},
        ATOM_U8: {f: [a, b] for f, a, b in ATOM_U8_COLUMNS},
        SYSTEM_F32: {f: [a, b] for f, a, b in SYSTEM_F32_COLUMNS},
        ENERGY: {"energy": [0, 1]},
    }
    root.attrs[KNOBS_ATTR] = {
        "chunk_bytes": CHUNK_BYTES,
        "shard_atoms": SHARD_MAX_ROWS,
        "codec": "blosc-zstd",
        "level": CODEC_LEVEL,
        "shuffle": "shuffle",
    }
    root.attrs[STORE_VERSION_ATTR] = STORE_FORMAT_VERSION  # seal last
