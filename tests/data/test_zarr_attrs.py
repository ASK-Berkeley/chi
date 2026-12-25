# SPDX-License-Identifier: Apache-2.0
"""Store attributes: bare and prefixed names are both read; conflicts and missing attributes are refused."""

from __future__ import annotations

import numpy as np
import pytest


zarr = pytest.importorskip("zarr")

from chi.data.reader_factory import make_reader  # noqa: E402
from chi.data.zarr_layout import resolve_attr  # noqa: E402
from chi.data.zarr_writer import write_store  # noqa: E402


def _structures():
    rng = np.random.default_rng(2)
    return [
        {
            "numbers": np.array([1, 8], dtype=np.uint8),
            "positions": rng.normal(size=(2, 3)).astype(np.float32),
            "forces": rng.normal(size=(2, 3)).astype(np.float32),
            "cell": np.eye(3, dtype=np.float32) * 5,
            "pbc": np.array([True, True, True]),
            "stress": np.zeros(6, dtype=np.float32),
            "charge": 0.0,
            "spin": 1.0,
            "energy": -1.5,
        }
        for _ in range(3)
    ]


def _rename(path, fn, *, keep=False):
    """Rewrite the root attributes: every ``store_version`` / ``columns`` / ``all_active`` / ``knobs`` key becomes ``fn(key)``."""
    root = zarr.open_group(path, mode="r+")
    for key in ("store_version", "columns", "all_active", "knobs"):
        val = root.attrs[key]
        root.attrs[fn(key)] = val
        if not keep:
            del root.attrs[key]


def _store(tmp_path):
    path = str(tmp_path / "store")
    write_store(path, _structures())
    return path


def test_resolve_attr_patterns():
    attrs = {"a_store_version": 3, "xstore_version": 9, "my_store_version_x": 9}
    assert resolve_attr(attrs, "store_version") == 3  # one word prefix; the other keys do not match
    assert resolve_attr({}, "knobs", None) is None


def test_writer_emits_bare_names(tmp_path):
    attrs = dict(zarr.open_group(_store(tmp_path), mode="r").attrs)
    assert {"store_version", "columns", "all_active", "knobs"} <= set(attrs)


def test_prefixed_store_opens(tmp_path):
    path = _store(tmp_path)
    _rename(path, lambda k: "legacy_" + k)  # any one-word prefix is accepted
    assert len(make_reader(path)) == 3


def test_both_present_and_equal_opens(tmp_path):
    path = _store(tmp_path)
    _rename(path, lambda k: "legacy_" + k, keep=True)
    assert len(make_reader(path)) == 3


def test_both_present_and_different_is_refused(tmp_path):
    path = _store(tmp_path)
    _rename(path, lambda k: "legacy_" + k, keep=True)
    zarr.open_group(path, mode="r+").attrs["legacy_all_active"] = False
    with pytest.raises(
        ValueError, match=r"conflicting.*'all_active'.*'legacy_all_active'|conflicting.*'legacy_all_active'"
    ):
        make_reader(path)


@pytest.mark.parametrize("missing", ["store_version", "all_active"])
def test_missing_attribute_is_refused_naming_the_bare_name(tmp_path, missing):
    path = _store(tmp_path)
    del zarr.open_group(path, mode="r+").attrs[missing]
    with pytest.raises(ValueError, match=f"'{missing}'"):
        make_reader(path)
