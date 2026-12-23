# SPDX-License-Identifier: Apache-2.0
"""``ChiPotential(dispersion=...)``: the option, its key resolution per call, the out-of-place add and the lazy backend. CPU only: the model is a
stub and the predictor a recorder; the dispersion routes are replaced by a recorder backend (the routes themselves: ``tests/inference/dispersion``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("nvalchemi_models")

import chi.inference.dispersion as disp  # noqa: E402
from chi.inference.potential import ChiPotential  # noqa: E402


class StubModel:
    def __init__(self, preset):
        self.served_preset = preset
        self.spec = SimpleNamespace(outputs=frozenset({"energy", "forces", "stress"}))

    def eval(self):
        return self


def mapping(n=3, b=2):
    return {
        "atomic_numbers": torch.tensor([6, 1, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 3], dtype=torch.int32),
        "positions": torch.rand(n, 3),
        "cell": torch.eye(3).repeat(b, 1, 1) * 8.0,
        "pbc": torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.bool),
        "charge": torch.tensor([0, -1], dtype=torch.int32),
    }


def base_outputs():
    return {
        "energy": torch.tensor([[-1.0], [-2.0]], dtype=torch.float64),
        "forces": torch.full((3, 3), 0.5, dtype=torch.float32),
        "stress": torch.full((2, 3, 3), 0.25, dtype=torch.float32),
    }


class RecorderBackend:
    calls: list = []
    fail: Exception | None = None

    def __init__(self, *a, **k):
        pass

    def add_back(self, key, numbers, positions, cell, pbc, charge, *, batch_idx=None):
        if RecorderBackend.fail is not None:
            raise RecorderBackend.fail
        RecorderBackend.calls.append({"key": key, "charge": charge, "batch_idx": batch_idx, "pbc": pbc})
        return (
            torch.tensor([1.0, 2.0], dtype=torch.float64),
            torch.full((3, 3), 0.125, dtype=torch.float64),
            torch.full((2, 3, 3), 0.5, dtype=torch.float64),
        )


@pytest.fixture(autouse=True)
def recorder(monkeypatch):
    RecorderBackend.calls = []
    RecorderBackend.fail = None
    monkeypatch.setattr(disp, "load_backend", lambda: RecorderBackend())
    return RecorderBackend


def potential(preset="omc", dispersion="none"):
    pot = ChiPotential(StubModel(preset), optimized=False, dispersion=dispersion)
    ref = base_outputs()
    pot._predictors[frozenset({"energy", "forces", "stress"})] = lambda m: dict(ref)
    pot._predictors[frozenset({"energy", "forces"})] = lambda m: {k: ref[k] for k in ("energy", "forces")}
    return pot, ref


def test_none_is_bitwise_and_never_touches_the_backend(recorder):
    pot, ref = potential(dispersion="none")
    out = pot.predict(mapping(), ("energy", "forces", "stress"))
    for k in ref:
        assert torch.equal(out[k], ref[k]) and out[k].dtype == ref[k].dtype
    assert recorder.calls == [] and pot._addback is None


def test_explicit_key_adds_out_of_place_in_the_output_dtypes(recorder):
    pot, ref = potential(preset="something_else", dispersion="d3-pbe-bj")
    before = {k: v.clone() for k, v in ref.items()}
    out = pot.predict(mapping(), ("energy", "forces", "stress"))
    assert recorder.calls[0]["key"] == "d3-pbe-bj"
    torch.testing.assert_close(out["energy"], before["energy"] + torch.tensor([[1.0], [2.0]], dtype=torch.float64))
    torch.testing.assert_close(out["forces"], before["forces"] + 0.125)
    torch.testing.assert_close(out["stress"], before["stress"] + 0.5)
    assert (out["energy"].dtype, out["forces"].dtype, out["stress"].dtype) == (
        torch.float64,
        torch.float32,
        torch.float32,
    )
    assert all(torch.equal(ref[k], before[k]) for k in ref)  # the predictor's buffers are untouched


def test_charge_and_batch_layout_reach_the_backend(recorder):
    pot, _ = potential(preset="omol_nodisp", dispersion="auto")
    m = mapping()
    pot.predict(m, ("energy", "forces"))
    c = recorder.calls[0]
    assert (
        c["key"] == "d4rev" and torch.equal(c["charge"], m["charge"]) and torch.equal(c["batch_idx"], m["batch_idx"])
    )


def test_stress_only_when_requested(recorder):
    pot, _ = potential(dispersion="d3-pbe-zero")
    out = pot.predict(mapping(), ("energy", "forces"))
    assert "stress" not in out


@pytest.mark.parametrize(
    ("preset", "key"),
    [("omc", "d3-pbe-zero"), ("odac", "d3-pbe-bj"), ("oc25", "d3-rpbe-zero"), ("omol_nodisp", "d4rev")],
)
def test_auto_routes_the_right_key(recorder, preset, key):
    pot, _ = potential(preset=preset, dispersion="auto")
    pot.predict(mapping())
    assert [c["key"] for c in recorder.calls] == [key]


def test_auto_without_an_entry_adds_nothing(recorder):
    pot, ref = potential(preset="omat", dispersion="auto")
    out = pot.predict(mapping(), ("energy", "forces", "stress"))
    assert recorder.calls == [] and all(torch.equal(out[k], ref[k]) for k in ref)
    pot.model.served_preset = None
    pot.predict(mapping())
    assert recorder.calls == []


def test_auto_follows_select_preset(recorder):
    pot, _ = potential(preset="omc", dispersion="auto")
    pot.predict(mapping())
    pot.model.served_preset = "odac"  # what ChiModel.select_preset does to the served name
    pot.predict(mapping())
    pot.model.served_preset = "omat"
    pot.predict(mapping())
    assert [c["key"] for c in recorder.calls] == ["d3-pbe-zero", "d3-pbe-bj"]


def test_unknown_value_raises_at_construction():
    for bad in ("d3", "omc", "AUTO", ""):
        with pytest.raises(ValueError, match="unknown dispersion"):
            ChiPotential(StubModel("omc"), optimized=False, dispersion=bad)


def test_unavailable_raises_at_the_first_active_call_not_at_construction(monkeypatch):
    monkeypatch.undo()  # the real loader: nothing registered
    pot, ref = potential(dispersion="auto")  # construction is fine
    with pytest.raises(disp.DispersionUnavailable, match="not available in this release"):
        pot.predict(mapping())
    pot2, ref2 = potential(dispersion="none")  # the default never reaches it
    assert torch.equal(pot2.predict(mapping(), ("energy", "forces"))["energy"], ref2["energy"])
    pot3, ref3 = potential(preset="omat", dispersion="auto")  # a preset without an add-back never loads the provider
    assert torch.equal(pot3.predict(mapping(), ("energy", "forces"))["energy"], ref3["energy"])
