# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DirectArray / ZarrReader's direct reads are bit-identical to zarr's own reads.

The stores are written with zarr itself (sharding + blosc, the release's codec
stack) so the test pins the shard-index and chunk layout the direct path decodes.
"""

import numpy as np
import pytest
import torch

from chi.data.zarr_layout import ALL_ACTIVE_ATTR, COLUMNS_ATTR, STORE_VERSION_ATTR


zarr = pytest.importorskip("zarr")
pytest.importorskip("numcodecs")

from chi.data.zarr_direct import DirectArray  # noqa: E402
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


BLOSC = {"cname": "zstd", "clevel": 5, "shuffle": "shuffle"}


def _compressors():
    from zarr.codecs import BloscCodec

    return (BloscCodec(**BLOSC),)


def _write_sharded(path, data, *, chunk_rows, shard_rows, sharded=True):
    kwargs = {"chunks": (chunk_rows, data.shape[1])}
    if sharded:
        kwargs["shards"] = (shard_rows, data.shape[1])
    arr = zarr.create_array(
        store=str(path), shape=data.shape, dtype=data.dtype.str, compressors=_compressors(), **kwargs
    )
    arr[:] = data
    return arr


@pytest.mark.parametrize(
    ("dtype", "width", "rows", "chunk_rows", "shard_rows"),
    [
        ("<f4", 6, 1000, 8, 64),  # many shards, partial last shard + partial last chunk
        ("|u1", 2, 1000, 16, 64),
        ("<f8", 1, 333, 32, 64),
        ("<f4", 20, 50, 8, 4096),  # one shard wider than the array (small stores)
    ],
)
def test_take_rows_matches_oindex(tmp_path, dtype, width, rows, chunk_rows, shard_rows):
    rng = np.random.default_rng(0)
    dt = np.dtype(dtype)
    if dt.kind == "u":
        data = rng.integers(0, 255, size=(rows, width), dtype=dt)
    else:
        data = rng.standard_normal((rows, width)).astype(dt)
        data[3, 0] = np.nan  # NaN must round-trip bit-exactly
    arr = _write_sharded(tmp_path / "a.zarr", data, chunk_rows=chunk_rows, shard_rows=shard_rows)
    direct = DirectArray(str(tmp_path / "a.zarr"))
    assert direct.supported, direct.reason
    assert direct.shape == (rows, width)
    for n in (1, 5, 200):
        idx = rng.integers(0, rows, size=n)
        idx = np.concatenate([idx, idx[:2], [0, rows - 1]])  # duplicates, unsorted, both edges
        got = direct.take_rows(idx)
        want = arr.oindex[idx]
        assert got.dtype == want.dtype and got.shape == want.shape
        assert np.array_equal(got.view(np.uint8), want.view(np.uint8))
    assert direct.take_rows(np.empty(0, dtype=np.int64)).shape == (0, width)
    with pytest.raises(IndexError):
        direct.take_rows(np.array([rows]))
    # Single-threaded path gives the same bytes.
    single = DirectArray(str(tmp_path / "a.zarr"), threads=1)
    idx = rng.integers(0, rows, size=64)
    assert np.array_equal(single.take_rows(idx).view(np.uint8), arr.oindex[idx].view(np.uint8))
    direct.close()
    single.close()


def test_unsupported_layouts_fall_back(tmp_path):
    data = np.arange(40, dtype=np.float32).reshape(10, 4)
    _write_sharded(tmp_path / "plain.zarr", data, chunk_rows=4, shard_rows=8, sharded=False)
    assert not DirectArray(str(tmp_path / "plain.zarr")).supported
    assert not DirectArray(str(tmp_path / "missing.zarr")).supported
    one_d = zarr.create_array(
        store=str(tmp_path / "one_d.zarr"), shape=(10,), dtype="int64", chunks=(5,), shards=(10,)
    )
    one_d[:] = np.arange(10)
    assert not DirectArray(str(tmp_path / "one_d.zarr")).supported


NATOMS = [3, 2, 4, 1, 7, 5, 2, 9]


def _build_packed_store(path, *, sharded):
    """Packed Chi store (see chi.data.zarr_layout) with sharded+blosc core arrays."""
    rng = np.random.default_rng(1)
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

    def put(name, data, chunk_rows, shard_rows):
        kwargs = {"chunks": (chunk_rows, data.shape[1]), "compressors": _compressors()}
        if sharded:
            kwargs["shards"] = (shard_rows, data.shape[1])
        core.create_array(name, shape=data.shape, dtype=data.dtype.str, **kwargs)
        core[name][:] = data

    atom_f32 = rng.standard_normal((total_atoms, 6)).astype(np.float32)
    atom_u8 = np.stack(
        [rng.integers(1, 100, size=total_atoms, dtype=np.uint8), rng.integers(0, 2, size=total_atoms, dtype=np.uint8)],
        axis=1,
    )
    put(ATOM_F32, atom_f32, 4, 8)
    put(ATOM_U8, atom_u8, 8, 16)
    system = rng.standard_normal((num_samples, SYSTEM_F32_WIDTH)).astype(np.float32)
    system[:, 0:9] = np.stack([np.eye(3, dtype=np.float32).reshape(9) * (5.0 + i) for i in range(num_samples)])
    system[1, 9:15] = np.nan  # a sample without stress
    system[:, 15:18] = 1.0
    put(SYSTEM_F32, system, 2, 4)
    put(ENERGY, (rng.standard_normal((num_samples, 1)) * 1e4).astype(np.float64), 2, 4)
    root.attrs["num_samples"] = num_samples
    root.attrs["fields"] = {
        "core": {ATOM_F32: "atom", ATOM_U8: "atom", SYSTEM_F32: "system", ENERGY: "system"},
        "custom": {},
    }
    root.attrs[COLUMNS_ATTR] = {
        ATOM_F32: {f: [a, b] for f, a, b in ATOM_F32_COLUMNS},
        ATOM_U8: {f: [a, b] for f, a, b in ATOM_U8_COLUMNS},
        SYSTEM_F32: {f: [a, b] for f, a, b in SYSTEM_F32_COLUMNS},
    }
    root.attrs[STORE_VERSION_ATTR] = STORE_FORMAT_VERSION
    root.attrs[ALL_ACTIVE_ATTR] = True
    return str(path)


def _assert_same_samples(a, b):
    assert len(a) == len(b)
    for sa, sb in zip(a, b, strict=True):
        assert set(sa) == set(sb)
        for k in sa:
            ta, tb = sa[k], sb[k]
            assert ta.dtype == tb.dtype and ta.shape == tb.shape, k
            assert torch.equal(
                ta.view(torch.uint8) if ta.dtype.is_floating_point else ta,
                tb.view(torch.uint8) if tb.dtype.is_floating_point else tb,
            ), k


def _zarr_path_reader(store) -> ZarrReader:
    """A reader whose batch reads go through zarr's ``oindex`` (the reference the direct reads must equal)."""
    reader = ZarrReader(store)
    reader._direct = None
    return reader


def test_reader_direct_matches_zarr_path(tmp_path):
    store = _build_packed_store(tmp_path / "packed.zarr", sharded=True)
    ref = _zarr_path_reader(store)
    direct = ZarrReader(store)
    assert ref._direct is None and direct._direct is not None
    idx = [7, 0, 3, 3, 5, 1, 6, 2, 4]
    _assert_same_samples(ref._load_many_samples(idx), direct._load_many_samples(idx))
    # Single-sample path is untouched but must agree too.
    _assert_same_samples([ref._load_sample(5)], [direct._load_sample(5)])
    assert len(direct._load_many_samples([])) == 0


def test_reader_direct_falls_back_on_unsharded_store(tmp_path, caplog):
    store = _build_packed_store(tmp_path / "plain.zarr", sharded=False)
    with caplog.at_level("WARNING"):
        reader = ZarrReader(store)
    assert reader._direct is None
    assert "direct reads unavailable" in caplog.text
    ref = _zarr_path_reader(store)
    _assert_same_samples(ref._load_many_samples([2, 0, 5]), reader._load_many_samples([2, 0, 5]))


def test_direct_reads_are_the_only_path(tmp_path):
    # no knob, no env: the direct reads serve every store DirectArray supports.
    store = _build_packed_store(tmp_path / "packed.zarr", sharded=True)
    assert ZarrReader(store)._direct is not None

    from chi.data.reader_factory import make_reader

    assert make_reader(store)._direct is not None


def test_pool_is_shared_and_bounded(tmp_path):
    """Many arrays in one process must not each own a thread pool (segment 588560 crash)."""
    import threading

    from chi.data import zarr_direct

    data = np.arange(2000 * 6, dtype=np.float32).reshape(2000, 6)
    paths = []
    for i in range(12):
        path = tmp_path / f"a{i}.zarr"
        _write_sharded(path, data, chunk_rows=8, shard_rows=64)
        paths.append(str(path))
    before = threading.active_count()
    arrays = [DirectArray(p, threads=4) for p in paths]
    rows = np.arange(0, 2000, 3)
    for a in arrays:
        assert np.array_equal(a.take_rows(rows), data[rows])
    assert threading.active_count() <= before + 4
    assert all(a._executor() is zarr_direct._POOL for a in arrays)
    for a in arrays:
        a.close()
