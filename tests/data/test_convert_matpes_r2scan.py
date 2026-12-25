# SPDX-License-Identifier: Apache-2.0
"""``scripts/convert_matpes_r2scan.py``: a tiny file in the public MatPES JSONL format -> a store ``make_reader`` reads back.

Pins the unit / sign / Voigt conventions of the stress (kBar in the release, eV/A^3 in the store), the closed-shell spin
multiplicity, the charge, the dtypes and the sealing attribute.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


zarr = pytest.importorskip("zarr")

from chi.data.reader_factory import make_reader  # noqa: E402
from chi.data.zarr_layout import STORE_FORMAT_VERSION, STORE_VERSION_ATTR  # noqa: E402


REPO = Path(__file__).resolve().parents[2]
KBAR = 1602.1766208

CELLS = [np.diag([4.0, 5.0, 6.0]), np.array([[3.0, 0.0, 0.0], [0.5, 4.0, 0.0], [-0.25, 1.0, 5.0]]), np.eye(3) * 7.0]
SYMS = [["Ta", "Sb", "Sb"], ["Fe", "O"], ["Li", "Li", "Cl", "H"]]
STRESS = [[-25.5, 6.6, 28.4, -5.2, 17.3, 7.4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
ENERGIES = [-123.29800007, -9876.54321012345, -4.5]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "convert_matpes_r2scan", REPO / "scripts" / "convert_matpes_r2scan.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _record(i, rng):
    n = len(SYMS[i])
    pos = rng.uniform(0.0, 3.0, size=(n, 3))
    return {
        "matpes_id": f"matpes-test_{i}",
        "structure": {
            "@class": "Structure",
            "charge": 0.0,
            "lattice": {"matrix": CELLS[i].tolist(), "pbc": [True, True, True]},
            "sites": [{"species": [{"element": s, "occu": 1}], "xyz": pos[k].tolist()} for k, s in enumerate(SYMS[i])],
        },
        "energy": ENERGIES[i],
        "forces": rng.normal(size=(n, 3)).tolist(),
        "stress": STRESS[i],
    }


@pytest.fixture
def jsonl(tmp_path):
    rng = np.random.default_rng(0)
    recs = [_record(i, rng) for i in range(3)]
    path = tmp_path / "MatPES-R2SCAN-2025.2-valid.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(path), recs


def test_store_reads_back_with_expected_values(tmp_path, jsonl):
    path, recs = jsonl
    mod = _load_script()
    out = tmp_path / "out"
    mod.main(["--valid", path, "--out-dir", str(out)])
    store = out / "matpes_valid_r2scan_2025_2"

    root = zarr.open_group(str(store), mode="r")
    assert root.attrs[STORE_VERSION_ATTR] == STORE_FORMAT_VERSION
    assert root["core"]["atom_f32"].dtype == np.float32
    assert root["core"]["atom_u8"].dtype == np.uint8
    assert root["core"]["energy"].dtype == np.float64

    reader = make_reader(str(store))
    assert len(reader) == 3
    assert list(reader.natoms) == [3, 2, 4]
    for i, rec in enumerate(recs):
        s = reader._load_sample(i)
        n = len(SYMS[i])
        np.testing.assert_array_equal(
            s["atomic_numbers"].numpy(),
            [{"Ta": 73, "Sb": 51, "Fe": 26, "O": 8, "Li": 3, "Cl": 17, "H": 1}[x] for x in SYMS[i]],
        )
        np.testing.assert_array_equal(
            s["positions"].numpy(), np.asarray([x["xyz"] for x in rec["structure"]["sites"]], dtype=np.float32)
        )
        np.testing.assert_array_equal(s["forces"].numpy(), np.asarray(rec["forces"], dtype=np.float32))
        np.testing.assert_allclose(s["cell"].numpy().reshape(3, 3), CELLS[i], atol=1e-6)
        # kBar (release) -> eV/A^3 (store): opposite sign, Voigt order unchanged.
        # The reader returns the 3x3 tensor; Voigt order xx yy zz yz xz xy.
        xx, yy, zz, yz, xz, xy = (-np.asarray(STRESS[i]) / KBAR).tolist()
        expect = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        np.testing.assert_allclose(s["stress"].numpy().reshape(3, 3), expect, rtol=1e-6, atol=1e-12)
        assert s["energy_bits"].view(torch.float64).item() == ENERGIES[i]  # fp64 energy, bit for bit
        assert s["pbc"].numpy().all()
        assert float(s["charge"]) == 0.0
        assert float(s["spin"]) == 1.0
        assert not s["fixed"].numpy().any()
        assert s["positions"].shape == (n, 3)


def test_limit_and_split_names(tmp_path, jsonl):
    path, _ = jsonl
    mod = _load_script()
    mod.main(["--train", path, "--test", path, "--out-dir", str(tmp_path / "o"), "--limit", "2"])
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == [
        "matpes_test_r2scan_2025_2",
        "matpes_train_r2scan_2025_2",
    ]
    assert len(make_reader(str(tmp_path / "o" / "matpes_train_r2scan_2025_2"))) == 2
