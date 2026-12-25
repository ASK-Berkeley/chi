# SPDX-License-Identifier: Apache-2.0
"""convert_aselmdb on a tiny ``.aselmdb`` written here (skipped without the optional ``lmdb`` package)."""

from __future__ import annotations

import importlib.util
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch


zarr = pytest.importorskip("zarr")
lmdb = pytest.importorskip(
    "lmdb", reason="the converter reads .aselmdb through the optional lmdb package (pip install lmdb)"
)

from ase.io.jsonio import encode  # noqa: E402

from chi.data.reader_factory import make_reader  # noqa: E402


REPO = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location("convert_aselmdb", REPO / "scripts" / "convert_aselmdb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(i, rng):
    n = 2 + i % 3
    row = {
        "numbers": np.arange(1, n + 1),
        "positions": rng.normal(size=(n, 3)),
        "cell": np.eye(3) * (5.0 + i),
        "pbc": np.array([True, True, i % 2 == 0]),
        "energy": -1234.5678901234567 - i,
        "forces": rng.normal(size=(n, 3)),
        "data": {"charge": i - 1, "spin": i + 1},
    }
    if i != 1:  # row 1 has no stress label
        row["stress"] = rng.normal(size=6) * 0.01
    if i == 2:
        row["constraints"] = [{"name": "FixAtoms", "kwargs": {"indices": [0]}}]
    return row


def _write_db(path, rows, deleted=()):
    env = lmdb.open(str(path), subdir=False, map_size=2**26)
    with env.begin(write=True) as txn:
        for i, row in enumerate(rows, start=1):
            txn.put(str(i).encode(), zlib.compress(encode(row).encode()))
        txn.put(b"nextid", zlib.compress(encode(len(rows) + 1).encode()))
        if deleted:
            txn.put(b"deleted_ids", zlib.compress(encode(list(deleted)).encode()))
    env.close()


@pytest.fixture
def dbs(tmp_path):
    rng = np.random.default_rng(3)
    rows = [_row(i, rng) for i in range(5)]
    d = tmp_path / "raw"
    d.mkdir()
    _write_db(d / "a.aselmdb", rows[:3])
    _write_db(d / "b.aselmdb", rows[3:] + [_row(9, rng)], deleted=[3])  # file b: ids 1, 2 live, id 3 deleted
    return d, rows


def _convert(mod, src, out, **kw):
    argv = ["--src", *map(str, src), "--out", str(out)]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    mod.main(argv)
    return make_reader(str(out))


def test_directory_converts_every_field(tmp_path, dbs):
    d, rows = dbs
    reader = _convert(_load_script(), [d], tmp_path / "s", workers=2)
    assert len(reader) == 5  # 3 + 2 live rows
    for i, row in enumerate(rows):
        s = reader._load_sample(i)
        n = len(row["numbers"])
        np.testing.assert_array_equal(s["atomic_numbers"].numpy(), row["numbers"])
        np.testing.assert_array_equal(s["positions"].numpy(), row["positions"].astype(np.float32))
        np.testing.assert_array_equal(s["forces"].numpy(), row["forces"].astype(np.float32))
        expect_cell = row["cell"].astype(np.float32)
        for ax in np.flatnonzero(~row["pbc"]):  # the reader gives a non-periodic axis a 300 A basis vector
            expect_cell[ax] = 300.0 * np.eye(3, dtype=np.float32)[ax]
        np.testing.assert_array_equal(s["cell"].numpy().reshape(3, 3), expect_cell)
        np.testing.assert_array_equal(s["pbc"].numpy().astype(bool).reshape(3), row["pbc"])
        assert s["energy_bits"].view(torch.float64).item() == row["energy"]  # fp64 energy, bit for bit
        assert float(s["charge"]) == row["data"]["charge"] and float(s["spin"]) == row["data"]["spin"]
        fixed = np.zeros(n, dtype=bool)
        fixed[0] = i == 2
        np.testing.assert_array_equal(s["fixed"].numpy().astype(bool), fixed)
        got = s["stress"].numpy().reshape(3, 3)
        if "stress" not in row:
            assert np.isnan(got).all()  # NaN sentinel
        else:
            xx, yy, zz, yz, xz, xy = row["stress"].astype(np.float32)
            np.testing.assert_array_equal(got, np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float32))


def test_start_limit_and_single_file(tmp_path, dbs):
    d, _ = dbs
    mod = _load_script()
    reader = _convert(mod, [d / "a.aselmdb", d / "b.aselmdb"], tmp_path / "s", start=2, limit=2)
    assert len(reader) == 2
    assert list(reader.natoms) == [4, 2 + 3 % 3]  # row 2 of a (n=4) then row 0 of b


def test_missing_lmdb_is_one_line(monkeypatch, tmp_path):
    mod = _load_script()
    monkeypatch.setitem(sys.modules, "lmdb", None)  # import lmdb -> ImportError
    with pytest.raises(SystemExit, match="pip install lmdb"):
        mod._lmdb()
