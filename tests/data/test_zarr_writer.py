# SPDX-License-Identifier: Apache-2.0
"""write_store -> make_reader round trip on every field."""

from __future__ import annotations

import numpy as np
import pytest
import torch


zarr = pytest.importorskip("zarr")

from chi.data.reader_factory import make_reader  # noqa: E402
from chi.data.zarr_layout import STORE_FORMAT_VERSION, STORE_VERSION_ATTR  # noqa: E402
from chi.data.zarr_writer import write_store  # noqa: E402


ENERGIES = [-123.29800007, -9876.54321012345, 1.0e-9]


def _structures():
    rng = np.random.default_rng(1)
    out = []
    for i, n in enumerate((3, 1, 5)):
        out.append(
            {
                "numbers": rng.integers(1, 90, size=n).astype(np.uint8),
                "positions": rng.normal(size=(n, 3)).astype(np.float32),
                "forces": rng.normal(size=(n, 3)).astype(np.float32),
                "cell": (np.eye(3) * (4.0 + i)).astype(np.float32),
                "pbc": np.array([True, i != 1, False]),
                # structure 1 has no stress label: the NaN sentinel
                "stress": np.full(6, np.nan) if i == 1 else rng.normal(size=6) * 0.01,
                "charge": float(i - 1),
                "spin": float(i + 1),
                "energy": ENERGIES[i],
                **({"fixed": np.array([True, False, True, False, False])} if i == 2 else {}),
            }
        )
    return out


def test_round_trip_every_field(tmp_path):
    structs = _structures()
    path = str(tmp_path / "store")
    write_store(path, structs)
    assert zarr.open_group(path, mode="r").attrs[STORE_VERSION_ATTR] == STORE_FORMAT_VERSION

    reader = make_reader(path)
    assert len(reader) == 3
    assert list(reader.natoms) == [3, 1, 5]
    for i, st in enumerate(structs):
        s = reader._load_sample(i)
        np.testing.assert_array_equal(s["atomic_numbers"].numpy(), st["numbers"])
        np.testing.assert_array_equal(s["positions"].numpy(), st["positions"])
        np.testing.assert_array_equal(s["forces"].numpy(), st["forces"])
        expect_cell = st["cell"].copy()
        for ax in np.flatnonzero(~st["pbc"]):  # the reader gives a non-periodic axis a 300 A basis vector
            expect_cell[ax] = 300.0 * np.eye(3)[ax]
        np.testing.assert_array_equal(s["cell"].numpy().reshape(3, 3), expect_cell)
        np.testing.assert_array_equal(s["pbc"].numpy().astype(bool).reshape(3), st["pbc"])
        assert float(s["charge"]) == st["charge"]
        assert float(s["spin"]) == st["spin"]
        assert s["energy_bits"].view(torch.float64).item() == st["energy"]  # fp64, bit for bit
        fixed = st.get("fixed", np.zeros(len(st["numbers"]), dtype=bool))
        np.testing.assert_array_equal(s["fixed"].numpy().astype(bool), fixed)
        v = st["stress"]
        got = s["stress"].numpy().reshape(3, 3)
        if np.isnan(v).all():
            assert np.isnan(got).all()  # NaN sentinel survives
        else:
            xx, yy, zz, yz, xz, xy = v.astype(np.float32)
            np.testing.assert_array_equal(got, np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float32))
