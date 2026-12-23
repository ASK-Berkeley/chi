# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reader construction: the datapath is Zarr-only.

``make_reader`` builds a ``ZarrReader`` for a Zarr store (a ``*.zarr`` path or a dir holding ``zarr.json``: the
release keeps the old Arrow dir names) and raises a clear error for anything else.
"""

import pytest

from chi.data.reader_factory import is_zarr_src


def test_zarr_suffix_is_zarr(tmp_path):
    assert is_zarr_src(str(tmp_path / "split.zarr"))
    assert is_zarr_src(str(tmp_path / "split.zarr") + "/")


def test_zarr_json_marks_a_suffixless_store(tmp_path):
    # The converted release keeps the source dir names, so detection has to work
    # off the store marker rather than the path.
    store = tmp_path / "oc22_train_pbe"
    store.mkdir()
    assert not is_zarr_src(str(store))
    (store / "zarr.json").write_text("{}")
    assert is_zarr_src(str(store))


def test_arrow_dir_is_not_zarr(tmp_path):
    split = tmp_path / "oc22_train_pbe"
    split.mkdir()
    (split / "state.json").write_text("{}")
    assert not is_zarr_src(str(split))


def test_glob_is_not_zarr(tmp_path):
    # `*` shard-union globs were an Arrow-only feature; no Zarr store is named by one.
    assert not is_zarr_src(str(tmp_path / "shards_*"))
    assert not is_zarr_src(str(tmp_path / "shards_*.zarr"))


def test_make_reader_dispatches_to_zarr(tmp_path):
    pytest.importorskip("zarr")
    from chi.data.reader_factory import make_reader
    from chi.data.zarr_reader import ZarrReader

    from .test_zarr_reader import build_store

    reader = make_reader(build_store(tmp_path / "split.zarr"))
    assert isinstance(reader, ZarrReader)
    assert len(reader) == 3


def test_make_reader_rejects_a_non_zarr_src(tmp_path):
    from chi.data.reader_factory import make_reader

    split = tmp_path / "oc22_train_pbe"
    split.mkdir()
    (split / "state.json").write_text("{}")  # an Arrow split dir
    for src in (str(split), str(tmp_path / "shards_*"), str(tmp_path / "missing")):
        with pytest.raises(ValueError, match="not a Zarr store"):
            make_reader(src)
