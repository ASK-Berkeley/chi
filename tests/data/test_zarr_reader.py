# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ZarrReader contract: the canonical field dict (the converter's Arrow reference reader emits the same), plus
store guards.

The store is built here rather than by the converter so this
also pins the on-disk layout the reader depends on (CSR ``atoms_ptr``, uint8 Z,
Voigt-6 stress, ``fixed`` under ``custom/``).
"""

import numpy as np
import pytest
import torch

from chi.data.zarr_layout import ALL_ACTIVE_ATTR, COLUMNS_ATTR, KNOBS_ATTR, STORE_VERSION_ATTR


zarr = pytest.importorskip("zarr")

from chi.data.zarr_layout import (  # noqa: E402
    ATOM_F32,
    ATOM_F32_COLUMNS,
    ATOM_U8,
    ATOM_U8_COLUMNS,
    ENERGY,
    STORE_FORMAT_VERSION,
    SYSTEM_F32,
    SYSTEM_F32_COLUMNS,
    SYSTEM_F32_WIDTH,
)
from chi.data.zarr_reader import ZarrReader  # noqa: E402


NATOMS = [3, 2, 4]
POSITIONS = np.arange(9 * 3, dtype=np.float32).reshape(9, 3) * 0.5
FORCES = -POSITIONS
NUMBERS = np.array([1, 6, 8, 26, 1, 2, 3, 4, 92], dtype=np.uint8)
FIXED = np.array([0, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
# Needs more significant digits than fp32's ~7, so the smuggle is actually load-bearing.
BIG_ENERGY = -123456.789012345


def build_store(path, *, version=STORE_FORMAT_VERSION, all_active=True, cells=None, stress=None, columns=True):
    """Write a store in the packed layout the reader expects.

    Built here rather than by the converter so this pins the on-disk contract:
    four packed arrays with fixed column spans (see chi.data.zarr_layout).
    """
    num_samples = len(NATOMS)
    atoms_ptr = np.concatenate([[0], np.cumsum(NATOMS)]).astype(np.int64)
    total_atoms = int(atoms_ptr[-1])

    root = zarr.open_group(str(path), mode="w")
    meta = root.create_group("meta")
    core = root.create_group("core")
    root.create_group("custom")

    meta.create_array("atoms_ptr", shape=(num_samples + 1,), dtype="int64", chunks=(num_samples + 1,))
    meta["atoms_ptr"][:] = atoms_ptr
    meta.create_array("edges_ptr", shape=(num_samples + 1,), dtype="int64", chunks=(num_samples + 1,), fill_value=0)
    meta.create_array("samples_mask", shape=(num_samples,), dtype="bool", chunks=(num_samples,), fill_value=True)
    meta.create_array("atoms_mask", shape=(total_atoms,), dtype="bool", chunks=(total_atoms,), fill_value=True)
    meta.create_array("edges_mask", shape=(0,), dtype="bool", chunks=(1,), fill_value=True)

    def put(name, data, chunk_rows):
        core.create_array(name, shape=data.shape, dtype=data.dtype.str, chunks=(chunk_rows, data.shape[1]))
        core[name][:] = data

    atom_f32 = np.concatenate([POSITIONS, FORCES], axis=1)
    atom_u8 = np.stack([NUMBERS, FIXED.astype(np.uint8)], axis=1)
    put(ATOM_F32, atom_f32, 4)
    put(ATOM_U8, atom_u8, 4)

    if cells is None:
        cells = np.stack([np.eye(3, dtype=np.float32) * (5.0 + i) for i in range(num_samples)])
    if stress is None:
        stress = np.stack(
            [
                np.array([1, 2, 3, 4, 5, 6], dtype=np.float32),
                np.full(6, np.nan, dtype=np.float32),
                np.zeros(6, dtype=np.float32),
            ]
        )
    system = np.zeros((num_samples, SYSTEM_F32_WIDTH), dtype=np.float32)
    system[:, 0:9] = cells.reshape(num_samples, 9)
    system[:, 9:15] = stress
    system[:, 15:18] = 1.0  # pbc
    system[:, 18] = [0.0, -1.0, 2.0]  # charge
    system[:, 19] = [1.0, 2.0, 1.0]  # spin
    put(SYSTEM_F32, system, 2)
    put(ENERGY, np.array([[-1.5], [2.25], [BIG_ENERGY]], dtype=np.float64), 2)

    root.attrs["num_samples"] = num_samples
    root.attrs["fields"] = {
        "core": {ATOM_F32: "atom", ATOM_U8: "atom", SYSTEM_F32: "system", ENERGY: "system"},
        "custom": {},
    }
    if columns:
        root.attrs[COLUMNS_ATTR] = {
            ATOM_F32: {f: [a, b] for f, a, b in ATOM_F32_COLUMNS},
            ATOM_U8: {f: [a, b] for f, a, b in ATOM_U8_COLUMNS},
            SYSTEM_F32: {f: [a, b] for f, a, b in SYSTEM_F32_COLUMNS},
        }
    # Written last by the converter's seal step; `version=None` models an unsealed
    # store (a conversion that was interrupted before publishing).
    if version is not None:
        root.attrs[STORE_VERSION_ATTR] = version
    root.attrs[ALL_ACTIVE_ATTR] = all_active
    root.attrs[KNOBS_ATTR] = {
        "chunk_bytes": 65536,
        "shard_atoms": 4,
        "shard_samples": 2,
        "codec": "none",
        "level": 0,
    }
    return str(path)


@pytest.fixture
def store(tmp_path):
    return build_store(tmp_path / "split.zarr")


def test_len_and_natoms(store):
    reader = ZarrReader(store)
    assert len(reader) == 3
    assert np.array_equal(reader.natoms, np.array(NATOMS))
    assert reader.natoms_at(1) == 2
    assert np.array_equal(reader.natoms_at([0, 2]), np.array([3, 4]))
    # `get_metadata` keeps the toolkit base-class contract: (num_atoms, num_edges).
    assert reader.get_metadata(1) == (2, 0)


def test_sample_fields_and_dtypes(store):
    sample = ZarrReader(store)._load_sample(1)
    assert set(sample) == {
        "positions",
        "atomic_numbers",
        "cell",
        "pbc",
        "charge",
        "spin",
        "energy",
        "energy_bits",
        "forces",
        "stress",
        "fixed",
    }
    assert sample["positions"].shape == (2, 3) and sample["positions"].dtype is torch.float32
    # uint8 on disk, long in the canonical dict (embedding index).
    assert sample["atomic_numbers"].dtype is torch.long
    assert torch.equal(sample["atomic_numbers"], torch.tensor([26, 1]))
    assert sample["cell"].shape == (1, 3, 3) and sample["pbc"].shape == (1, 3)
    assert sample["charge"].shape == (1, 1) and sample["spin"].shape == (1, 1)
    assert torch.equal(sample["positions"], torch.from_numpy(POSITIONS[3:5]))
    assert torch.equal(sample["forces"], torch.from_numpy(FORCES[3:5]))
    assert torch.equal(sample["fixed"], torch.tensor([False, False]))


def test_energy_bits_carry_fp64(store):
    # fp32 `energy` quantizes an extensive ~1e5 eV total; the int64 smuggle must not.
    sample = ZarrReader(store)._load_sample(2)
    assert sample["energy"].dtype is torch.float32
    assert sample["energy_bits"].dtype is torch.long
    assert sample["energy_bits"].view(torch.float64).item() == BIG_ENERGY
    assert sample["energy"].item() != BIG_ENERGY


def test_stress_voigt6_expands_to_symmetric_3x3(store):
    reader = ZarrReader(store)
    s = reader._load_sample(0)["stress"]
    assert s.shape == (1, 3, 3)
    assert torch.allclose(s[0], s[0].T)
    assert s[0, 0, 0] == 1.0 and s[0, 1, 1] == 2.0 and s[0, 2, 2] == 3.0
    assert s[0, 1, 2] == 4.0 and s[0, 0, 2] == 5.0 and s[0, 0, 1] == 6.0
    # Missing stress stays the NaN sentinel the EFS head's isfinite mask drops.
    assert torch.isnan(reader._load_sample(1)["stress"]).all()
    assert not torch.isnan(reader._load_sample(2)["stress"]).any()


def test_singular_cell_is_regularized(tmp_path):
    cells = np.zeros((3, 3, 3), dtype=np.float32)
    path = build_store(tmp_path / "molecule.zarr", cells=cells)
    sample = ZarrReader(path)._load_sample(0)
    assert not sample["pbc"].any()
    assert torch.equal(sample["cell"][0], torch.eye(3) * 300.0)
    raw = ZarrReader(path, regularize_cell=False)._load_sample(0)
    assert torch.equal(raw["cell"][0], torch.zeros(3, 3))


def test_limit_truncates(store):
    reader = ZarrReader(store, limit=2)
    assert len(reader) == 2
    assert len(reader.natoms) == 2
    with pytest.raises(IndexError):
        reader._load_sample(2)


def test_negative_index(store):
    reader = ZarrReader(store)
    assert torch.equal(reader._load_sample(-1)["positions"], reader._load_sample(2)["positions"])


def test_rejects_unknown_store_version(tmp_path):
    path = build_store(tmp_path / "old.zarr", version=STORE_FORMAT_VERSION + 1)
    with pytest.raises(ValueError, match=STORE_VERSION_ATTR):
        ZarrReader(path)


def test_rejects_soft_deleted_store(tmp_path):
    path = build_store(tmp_path / "deleted.zarr", all_active=False)
    with pytest.raises(ValueError, match="soft-deleted"):
        ZarrReader(path)


def test_missing_store_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ZarrReader(str(tmp_path / "nope.zarr"))


@pytest.mark.parametrize("indices", [[0, 1, 2], [2, 0, 1], [1, 1, 0], [2], [-1, 0]])
def test_load_many_matches_load_sample(store, indices):
    # The batch path sorts into physical order to touch each chunk once, so the
    # inverse permutation is the thing most likely to be wrong: results must come
    # back in the REQUESTED order, including duplicates and negatives.
    reader = ZarrReader(store)
    batched = reader._load_many_samples(indices)
    assert len(batched) == len(indices)
    for got, index in zip(batched, indices, strict=True):
        want = reader._load_sample(index)
        assert set(got) == set(want)
        for key in want:
            assert got[key].dtype == want[key].dtype, key
            assert torch.equal(
                torch.nan_to_num(got[key].float(), nan=0.0), torch.nan_to_num(want[key].float(), nan=0.0)
            ), key


def test_load_many_empty(store):
    assert ZarrReader(store)._load_many_samples([]) == []


def test_load_many_respects_limit(store):
    with pytest.raises(IndexError):
        ZarrReader(store, limit=2)._load_many_samples([0, 2])


def test_unsealed_store_is_rejected(tmp_path):
    # Zarr serves unwritten chunks as the fill value, so a store whose conversion
    # was interrupted would otherwise read as zeros. The version attr is the seal.
    path = build_store(tmp_path / "unsealed.zarr", version=None)
    with pytest.raises(ValueError, match="unsealed"):
        ZarrReader(path)


def test_stale_column_map_is_rejected(tmp_path):
    path = build_store(tmp_path / "drift.zarr")
    root = zarr.open_group(path, mode="r+")
    cols = dict(root.attrs[COLUMNS_ATTR])
    cols[ATOM_F32] = {"positions": [0, 3], "forces": [3, 6], "velocities": [6, 9]}
    root.attrs[COLUMNS_ATTR] = cols
    with pytest.raises(ValueError, match="column map"):
        ZarrReader(path)


def test_field_levels_describe_emitted_fields(store):
    # Not the packed arrays: consumers classify the canonical dict.
    levels = ZarrReader(store).field_levels
    assert levels["positions"] == "atom"
    assert levels["fixed"] == "atom"
    assert levels["energy_bits"] == "system"
    assert levels["cell"] == "system"
    assert ATOM_F32 not in levels
    assert set(levels) == set(ZarrReader(store)._load_sample(0))


# --------------------------------------------------------------------------- D3 correction
from chi.data.reader_factory import make_reader  # noqa: E402
from chi.data.zarr_layout import (  # noqa: E402
    D3_CORRECTION_ATOM_F32,
    D3_CORRECTION_ATOM_F32_COLUMNS,
    D3_CORRECTION_ATTR,
    D3_CORRECTION_SYSTEM_F64,
    D3_CORRECTION_SYSTEM_F64_COLUMNS,
)


D3_FORCES = (np.arange(9 * 3, dtype=np.float32).reshape(9, 3) * 0.125 - 1.0).astype(np.float32)
D3_ENERGY = np.array([-0.5, -1.0, -2.0])  # exact in fp64 so the bit-smuggle comparison is exact
D3_STRESS = np.tile(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), (3, 1))


def add_d3_correction(path, *, complete=True, columns=True):
    """Write the two optional side arrays + attribute the way d3_correction.py field-* does."""
    root = zarr.open_group(path, mode="r+")
    core = root["core"]
    core.create_array(D3_CORRECTION_ATOM_F32, shape=D3_FORCES.shape, dtype="float32", chunks=(4, 3))
    core[D3_CORRECTION_ATOM_F32][:] = D3_FORCES
    sysd3 = np.concatenate([D3_ENERGY[:, None], D3_STRESS], axis=1)
    core.create_array(D3_CORRECTION_SYSTEM_F64, shape=sysd3.shape, dtype="float64", chunks=(2, 7))
    core[D3_CORRECTION_SYSTEM_F64][:] = sysd3
    attr = {"complete": complete, "spec": {"xc": "pbe", "damping": "zero"}}
    if columns:
        attr["columns"] = {
            D3_CORRECTION_ATOM_F32: {f: [a, b] for f, a, b in D3_CORRECTION_ATOM_F32_COLUMNS},
            D3_CORRECTION_SYSTEM_F64: {f: [a, b] for f, a, b in D3_CORRECTION_SYSTEM_F64_COLUMNS},
        }
    root.attrs[D3_CORRECTION_ATTR] = attr
    return path


def test_d3_correction_keep_is_default_and_ignores_side_arrays(store):
    add_d3_correction(store)
    reader = ZarrReader(store)
    assert reader.d3_correction == "keep" and reader._a_d3_atom is None
    s = reader._load_sample(2)
    assert torch.equal(s["forces"], torch.from_numpy(FORCES[5:9]))
    assert s["energy_bits"].view(torch.float64).item() == BIG_ENERGY


def test_d3_correction_subtract_uses_the_fill_arithmetic(store):
    add_d3_correction(store)
    reader = ZarrReader(store, d3_correction="subtract")
    s = reader._load_sample(2)
    # fp32 forces: through fp64 and back, exactly as d3_correction.py fill writes *_pbe stores
    want_f = (FORCES[5:9].astype(np.float64) - D3_FORCES[5:9].astype(np.float64)).astype(np.float32)
    assert torch.equal(s["forces"], torch.from_numpy(want_f))
    # energy stays fp64 end to end
    assert s["energy_bits"].view(torch.float64).item() == BIG_ENERGY - D3_ENERGY[2]
    assert s["energy"].dtype is torch.float32
    # stress: Voigt-6 minus the correction, NaN sentinel preserved
    s0 = reader._load_sample(0)["stress"][0]
    want_s = (np.array([1, 2, 3, 4, 5, 6], dtype=np.float64) - D3_STRESS[0]).astype(np.float32)
    assert s0[0, 0] == want_s[0] and s0[1, 1] == want_s[1] and s0[2, 2] == want_s[2]
    assert s0[1, 2] == want_s[3] and s0[0, 2] == want_s[4] and s0[0, 1] == want_s[5]
    assert torch.isnan(reader._load_sample(1)["stress"]).all()
    # untouched fields are identical to the keep-read
    keep = ZarrReader(store)._load_sample(2)
    for k in ("positions", "atomic_numbers", "fixed", "cell", "pbc", "charge", "spin"):
        assert torch.equal(s[k], keep[k]), k
    # batched path == single-sample path
    many = reader._load_many_samples([2, 0, 1])
    for i, sample in zip([2, 0, 1], many, strict=True):
        single = reader._load_sample(i)
        for k in sample:
            if k == "stress":
                assert torch.equal(torch.isnan(sample[k]), torch.isnan(single[k]))
            else:
                assert torch.equal(sample[k], single[k]), k


def test_d3_correction_subtract_requires_complete_arrays(store):
    with pytest.raises(ValueError, match="no complete"):
        ZarrReader(store, d3_correction="subtract")  # no side arrays at all
    add_d3_correction(store, complete=False)
    with pytest.raises(ValueError, match="no complete"):
        ZarrReader(store, d3_correction="subtract")
    with pytest.raises(ValueError, match="must be one of"):
        ZarrReader(store, d3_correction="strip")


def test_d3_correction_column_map_is_checked(tmp_path):
    path = build_store(tmp_path / "split.zarr")
    add_d3_correction(path, columns=False)
    with pytest.raises(ValueError, match="column map"):
        ZarrReader(path, d3_correction="subtract")


def test_make_reader_forwards_d3_correction(store):
    add_d3_correction(store)
    reader = make_reader(store, d3_correction="subtract")
    assert isinstance(reader, ZarrReader) and reader.d3_correction == "subtract"
    assert reader._load_sample(2)["energy_bits"].view(torch.float64).item() == BIG_ENERGY - D3_ENERGY[2]
