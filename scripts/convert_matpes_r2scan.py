# SPDX-License-Identifier: Apache-2.0
"""Convert the public MatPES 2025.2 r2SCAN release (train / valid / test) into Chi Zarr stores.

Source (anonymous download, no account needed). Hugging Face dataset ``materialyze/matpes``, git tag ``v2025.2`` (``main`` holds
a newer release, 2025.3, which is Parquet and has different splits; do not use it for this script)::

    https://huggingface.co/datasets/materialyze/matpes/resolve/v2025.2/MatPES-R2SCAN-2025.2-train.jsonl   (347,889 records)
    https://huggingface.co/datasets/materialyze/matpes/resolve/v2025.2/MatPES-R2SCAN-2025.2-valid.jsonl   ( 19,327 records)
    https://huggingface.co/datasets/materialyze/matpes/resolve/v2025.2/MatPES-R2SCAN-2025.2-test.jsonl    ( 19,328 records)

The release is the one described at https://matpes.ai (code: https://github.com/materialsvirtuallab/matpes), BSD-3-Clause. Each line
is one JSON record holding the serialized pymatgen ``structure``, ``energy`` (eV), ``forces`` (eV/A) and ``stress`` (kBar, already
in Chi's Voigt order ``xx yy zz yz xz xy``, and with the opposite sign of a stress in eV/A^3: VASP reports the pressure-like
tensor). Splits are the release's own; nothing is re-split or filtered.

Conventions, as the stores trained on were built (checked field by field against them):

* energy: eV, float64, copied unchanged;
* forces / positions / cell: float32 (eV/A, A, A), copied unchanged;
* stress: ``-stress_kBar / 1602.1766208`` -> eV/A^3, Voigt ``xx yy zz yz xz xy``, float32;
* ``pbc`` from the structure lattice (all True), ``charge`` = the structure's total charge rounded to an integer (0), ``spin`` = 1
  (closed-shell multiplicity; the release carries no spin channel and 0 is the missing-data sentinel), ``fixed`` all False.

The store is written by :func:`chi.data.zarr_writer.write_store` (layout: ``docs/data/format.md``), which seals it last.

Usage::

    python scripts/convert_matpes_r2scan.py --train MatPES-R2SCAN-2025.2-train.jsonl \\
        --valid MatPES-R2SCAN-2025.2-valid.jsonl --test MatPES-R2SCAN-2025.2-test.jsonl --out-dir <out> [--workers 8]

writes ``<out>/matpes_{train,valid,test}_r2scan_2025_2``. Any subset of the three split flags may be given; ``--limit N`` converts
only the first N records of each file (a smoke run). A full train split takes a few minutes and about 3 GiB of RAM: run it on a
compute node, not a login node.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np


sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from chi.data.zarr_writer import write_store  # noqa: E402


SPLITS = ("train", "valid", "test")
KBAR_PER_EV_A3 = 1602.1766208  # 1 eV/A^3 in kBar

SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og"
).split()
Z_OF = {s: i + 1 for i, s in enumerate(SYMBOLS)}


def parse_record(line: str) -> dict:
    """One JSONL line -> the arrays of one structure, in the units of the store."""
    rec = json.loads(line)
    st = rec["structure"]
    sites = st["sites"]
    lat = st["lattice"]
    n = len(sites)
    if n == 0:
        raise ValueError(f"record {rec.get('matpes_id')} has no sites")
    stress = np.asarray(rec["stress"], dtype=np.float64)
    if stress.shape != (6,):
        raise ValueError(f"record {rec.get('matpes_id')}: stress has shape {stress.shape}, expected (6,)")
    forces = np.asarray(rec["forces"], dtype=np.float32).reshape(n, 3)
    return {
        "numbers": np.asarray([Z_OF[s["species"][0]["element"]] for s in sites], dtype=np.uint8),
        "positions": np.asarray([s["xyz"] for s in sites], dtype=np.float32),
        "forces": forces,
        "cell": np.asarray(lat["matrix"], dtype=np.float32).reshape(9),
        "stress": (-stress / KBAR_PER_EV_A3).astype(np.float32),
        "pbc": np.asarray(lat.get("pbc", [True, True, True]), dtype=np.float32),
        "charge": float(round(float(st.get("charge", 0.0) or 0.0))),
        "spin": 1.0,
        "energy": float(rec["energy"]),
    }


def _parse_chunk(lines: list[str]) -> list[dict]:
    return [parse_record(x) for x in lines]


def _line_chunks(path: str, limit: int | None, size: int = 512):
    buf: list[str] = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            if line.strip():
                buf.append(line)
            if len(buf) >= size:
                yield buf
                buf = []
    if buf:
        yield buf


def read_jsonl(path: str, *, limit: int | None = None, workers: int = 1) -> list[dict]:
    """Parse a MatPES JSONL file into per-structure dicts, in file order."""
    out: list[dict] = []
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for part in pool.imap(_parse_chunk, _line_chunks(path, limit), chunksize=1):
                out.extend(part)
    else:
        for chunk in _line_chunks(path, limit):
            out.extend(_parse_chunk(chunk))
    return out


def convert(jsonl: str, out: str, *, limit: int | None = None, workers: int = 1) -> tuple[int, int]:
    t0 = time.time()
    structures = read_jsonl(jsonl, limit=limit, workers=workers)
    t1 = time.time()
    write_store(out, structures)
    print(
        f"{out}: {len(structures)} structures, {sum(len(s['numbers']) for s in structures)} atoms "
        f"(parse {t1 - t0:.0f}s, write {time.time() - t1:.0f}s)",
        flush=True,
    )
    return len(structures), sum(len(s["numbers"]) for s in structures)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for s in SPLITS:
        ap.add_argument(f"--{s}", help=f"MatPES-R2SCAN-2025.2-{s}.jsonl")
    ap.add_argument("--out-dir", required=True, help="writes <out-dir>/matpes_<split>_r2scan_2025_2")
    ap.add_argument("--workers", type=int, default=1, help="JSON parsing processes")
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N records of each file")
    a = ap.parse_args(argv)
    chosen = [(s, getattr(a, s)) for s in SPLITS if getattr(a, s)]
    if not chosen:
        ap.error("give at least one of --train / --valid / --test")
    os.makedirs(a.out_dir, exist_ok=True)
    for split, src in chosen:
        convert(src, os.path.join(a.out_dir, f"matpes_{split}_r2scan_2025_2"), limit=a.limit, workers=a.workers)


if __name__ == "__main__":
    main()
