# SPDX-License-Identifier: Apache-2.0
"""Convert ASE-LMDB databases (``.aselmdb``) into a Chi Zarr store.

``.aselmdb`` is the container the OMol25, OMat24, OC20 / OC22 / OC25 and related releases ship their frames in. One file is an LMDB
environment whose keys are the row ids ``b"1" ... b"<nextid - 1>"``, plus the reserved keys ``nextid``, ``deleted_ids`` and
``metadata``; every value is a zlib-compressed ASE JSON row. Rows are read in file order, ids ascending, deleted ids skipped.

THIS SCRIPT APPLIES NO DATASET-SPECIFIC STEPS. There is no dispersion-correction removal, no force or energy filter, no reference
energy handling, no spin or charge repair beyond the defaults below, no de-duplication and no re-splitting: the store holds the rows
of the files given, in order, with the values they carry.

Conventions (what the public files hold is what Chi expects, so values pass through unchanged apart from dtype):

* energy: eV, float64 (the row key ``energy``);
* forces: eV/A, float32 (``forces``); positions and cell: A, float32;
* stress: eV/A^3 in the ASE sign convention (tension positive, ``stress = (1/V) dE/d(strain)``), Voigt order ``xx yy zz yz xz xy``,
  float32; a (3, 3) stress is converted to Voigt. Rows without a ``stress`` become the NaN sentinel the loss ignores. (A source
  that holds a VASP-style pressure tensor in kBar needs ``-1/1602.1766208``; the public ASE-LMDB releases do not.)
* charge: the integer total charge, read from the row's ``data`` dict (``atoms.info``), default 0; spin: the multiplicity ``2S + 1``
  from the same place, default 1 (closed shell; 0 is the missing-data sentinel and is refused);
* ``fixed``: atoms named by an ASE ``FixAtoms`` constraint (``--fixed-from tags`` marks atoms whose ``tags`` are 0 instead, the
  OC20-family convention for the frozen subsurface); ``pbc`` and ``cell`` from the row.

Dependency. Plain ``ase.db`` cannot open ``.aselmdb`` by itself: ``ase.db.connect`` loads the backend from the separate
``ase-db-backends`` package (which also pulls in database drivers), and that backend needs ``lmdb``. This script reads the files
directly with the ``lmdb`` package plus ``ase`` (already a Chi dependency, for ``ase.io.jsonio``), so the only extra install is::

    pip install lmdb

Usage::

    python scripts/convert_aselmdb.py --src data0000.aselmdb [more.aselmdb | a_directory ...] --out <store> [--workers 8]
        [--start N] [--limit N] [--energy-key energy] [--forces-key forces] [--stress-key stress]
        [--charge-key charge] [--spin-key spin] [--fixed-from constraints|tags]

``--start`` / ``--limit`` select a slice of the concatenated rows (a smoke run). The whole selection is held in memory before it is
written, so convert very large releases file by file (one store per file or per group of files). Run it on a compute node.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
import zlib

import numpy as np


sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from chi.data.zarr_writer import write_store  # noqa: E402


CHUNK_ROWS = 2000
_ENVS: dict[str, object] = {}


def _lmdb():
    try:
        import lmdb
    except ImportError:
        raise SystemExit("convert_aselmdb: reading .aselmdb needs the lmdb package: pip install lmdb") from None
    return lmdb


def _open(path: str):
    env = _ENVS.get(path)
    if env is None:
        env = _ENVS[path] = _lmdb().open(path, subdir=False, readonly=True, lock=False, readahead=False)
    return env


def _decode(raw: bytes):
    from ase.io.jsonio import decode

    return decode(zlib.decompress(raw).decode("utf-8"))


def list_files(sources: list[str]) -> list[str]:
    """The ``.aselmdb`` files of ``sources`` (files, or directories searched non-recursively), sorted within a directory."""
    out: list[str] = []
    for s in sources:
        if os.path.isdir(s):
            found = sorted(os.path.join(s, f) for f in os.listdir(s) if f.endswith(".aselmdb"))
            if not found:
                raise SystemExit(f"convert_aselmdb: no .aselmdb file in {s}")
            out.extend(found)
        elif os.path.isfile(s):
            out.append(s)
        else:
            raise SystemExit(f"convert_aselmdb: {s} does not exist")
    return out


def row_ids(path: str) -> list[int]:
    """Live row ids of a file in file order: ``1 .. nextid - 1`` minus ``deleted_ids``."""
    with _open(path).begin() as txn:
        nxt = txn.get(b"nextid")
        deleted = txn.get(b"deleted_ids")
    nextid = _decode(nxt) if nxt else 1
    gone = set(_decode(deleted)) if deleted else set()
    return [i for i in range(1, int(nextid)) if i not in gone]


def _scalar(row: dict, key: str, default):
    for src in (row.get("data") or {}, row.get("key_value_pairs") or {}, row):
        if key in src and src[key] is not None:
            return src[key]
    return default


def _voigt(stress) -> np.ndarray:
    s = np.asarray(stress, dtype=np.float64)
    if s.shape == (6,):
        return s
    if s.shape == (3, 3):
        return np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
    raise ValueError(f"stress has shape {s.shape}, expected (6,) or (3, 3)")


def _fixed(row: dict, n: int, mode: str) -> np.ndarray:
    fixed = np.zeros(n, dtype=bool)
    if mode == "tags":
        tags = row.get("tags")
        if tags is None:
            raise ValueError("--fixed-from tags, but the row has no tags")
        return np.asarray(tags) == 0
    for c in row.get("constraints") or []:
        d = c if isinstance(c, dict) else c.todict()
        if d.get("name") == "FixAtoms":
            kw = d.get("kwargs", {})
            if "indices" in kw:
                fixed[np.asarray(kw["indices"], dtype=int)] = True
            elif "mask" in kw:
                fixed |= np.asarray(kw["mask"], dtype=bool)
    return fixed


def parse_row(row: dict, opts: dict) -> dict:
    """One decoded ASE row -> the structure dict :func:`chi.data.zarr_writer.write_store` takes."""
    numbers = np.asarray(row["numbers"], dtype=np.uint8)
    n = len(numbers)
    if n == 0:
        raise ValueError("row has no atoms")
    for k in (opts["energy_key"], opts["forces_key"]):
        if row.get(k) is None:
            raise ValueError(f"row has no {k!r}")
    stress = row.get(opts["stress_key"])
    spin = int(_scalar(row, opts["spin_key"], 1))
    if spin < 1:
        raise ValueError(f"spin must be a multiplicity >= 1 (closed shell = 1), got {spin}")
    forces = np.asarray(row[opts["forces_key"]], dtype=np.float32).reshape(n, 3)
    return {
        "numbers": numbers,
        "positions": np.asarray(row["positions"], dtype=np.float32).reshape(n, 3),
        "forces": forces,
        "cell": np.asarray(row["cell"], dtype=np.float32).reshape(9),
        "pbc": np.asarray(row.get("pbc", [False] * 3), dtype=bool).reshape(3),
        "stress": np.full(6, np.nan, dtype=np.float32) if stress is None else _voigt(stress).astype(np.float32),
        "charge": float(round(float(_scalar(row, opts["charge_key"], 0)))),
        "spin": float(spin),
        "energy": float(row[opts["energy_key"]]),
        "fixed": _fixed(row, n, opts["fixed_from"]),
    }


def _work(task: tuple[str, list[int], dict]) -> list[dict]:
    path, ids, opts = task
    out = []
    with _open(path).begin() as txn:
        for i in ids:
            raw = txn.get(str(i).encode("ascii"))
            if raw is None:
                raise KeyError(f"{path}: id {i} missing")
            try:
                out.append(parse_row(_decode(raw), opts))
            except (ValueError, KeyError) as e:
                raise ValueError(f"{path} id {i}: {e}") from e
    return out


def convert(
    sources: list[str], out: str, *, start: int = 0, limit: int | None = None, workers: int = 1, opts: dict
) -> tuple[int, int]:
    t0 = time.time()
    files = list_files(sources)
    tasks: list[tuple[str, list[int], dict]] = []
    seen = 0
    for f in files:
        ids = row_ids(f)
        lo = max(0, start - seen)
        hi = len(ids) if limit is None else min(len(ids), start + limit - seen)
        seen += len(ids)
        ids = ids[lo:hi] if hi > lo else []
        tasks.extend((f, ids[k : k + CHUNK_ROWS], opts) for k in range(0, len(ids), CHUNK_ROWS))
    structures: list[dict] = []
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for part in pool.imap(_work, tasks, chunksize=1):
                structures.extend(part)
    else:
        for t in tasks:
            structures.extend(_work(t))
    if not structures:
        raise SystemExit("convert_aselmdb: the selection holds no rows")
    t1 = time.time()
    write_store(out, structures)
    atoms = sum(len(s["numbers"]) for s in structures)
    print(
        f"{out}: {len(structures)} structures, {atoms} atoms from {len(files)} file(s) "
        f"(read {t1 - t0:.0f}s, write {time.time() - t1:.0f}s)",
        flush=True,
    )
    return len(structures), atoms


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", nargs="+", required=True, help=".aselmdb files and / or directories holding them")
    ap.add_argument("--out", required=True, help="output store path")
    ap.add_argument("--workers", type=int, default=1, help="reader processes")
    ap.add_argument("--start", type=int, default=0, help="first row of the concatenated input to convert")
    ap.add_argument("--limit", type=int, default=None, help="convert at most N rows")
    ap.add_argument("--energy-key", default="energy")
    ap.add_argument("--forces-key", default="forces")
    ap.add_argument("--stress-key", default="stress")
    ap.add_argument("--charge-key", default="charge", help="looked up in the row's data dict, then key_value_pairs")
    ap.add_argument("--spin-key", default="spin", help="same places; the spin multiplicity")
    ap.add_argument("--fixed-from", choices=("constraints", "tags"), default="constraints")
    a = ap.parse_args(argv)
    opts = {
        "energy_key": a.energy_key,
        "forces_key": a.forces_key,
        "stress_key": a.stress_key,
        "charge_key": a.charge_key,
        "spin_key": a.spin_key,
        "fixed_from": a.fixed_from,
    }
    convert(a.src, a.out, start=a.start, limit=a.limit, workers=a.workers, opts=opts)


if __name__ == "__main__":
    main()
