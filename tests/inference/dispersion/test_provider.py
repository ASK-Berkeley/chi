# SPDX-License-Identifier: Apache-2.0
"""The option's surface: the preset -> key table, key resolution and the lazy provider import. No implementation is needed."""

from __future__ import annotations

import pytest

import chi.inference.dispersion as disp


def test_table_and_keys():
    assert disp.PRESET_KEYS == ("d3-pbe-zero", "d3-pbe-bj", "d3-rpbe-zero", "d4rev")
    assert disp.ADDBACK_BY_PRESET == {
        "omc": "d3-pbe-zero",
        "odac": "d3-pbe-bj",
        "oc25": "d3-rpbe-zero",
        "omol_nodisp": "d4rev",
    }
    assert set(disp.ADDBACK_BY_PRESET.values()) <= set(disp.PRESET_KEYS)


def test_resolve():
    assert disp.resolve_dispersion("omc", "none") is None
    assert disp.resolve_dispersion("omc", "auto") == "d3-pbe-zero"
    assert disp.resolve_dispersion("omat", "auto") is None
    assert disp.resolve_dispersion(None, "auto") is None
    assert disp.resolve_dispersion("omat", "d4rev") == "d4rev"
    for bad in ("d3", "omc", "AUTO", ""):
        with pytest.raises(ValueError, match="unknown dispersion"):
            disp.resolve_dispersion("omc", bad)


def test_no_backend_is_the_typed_error():
    assert disp.register_backend(None) is None
    with pytest.raises(disp.DispersionUnavailable, match="not available in this release"):
        disp.load_backend()


def test_a_registered_backend_is_used_and_cleared():
    class B:
        def add_back(self, *a, **k):
            return None

    b = B()
    try:
        assert disp.register_backend(b) is None
        assert disp.load_backend() is b
    finally:
        assert disp.register_backend(None) is b
    with pytest.raises(disp.DispersionUnavailable):
        disp.load_backend()


def test_a_backend_needs_add_back():
    with pytest.raises(TypeError, match="add_back"):
        disp.register_backend(object())
