# SPDX-License-Identifier: Apache-2.0
"""``training.distill.teacher_preset`` reaches the teacher load, and a multi-preset teacher file without a default preset and
without the key raises :class:`TeacherPresetError` at the load (naming the key and the file's presets), not at the first label
call."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from chi.distill import distill
from chi.distill.distill import TeacherPresetError, load_teacher


PRESETS = ["oc20", "omat-pbe", "omol"]


@pytest.fixture
def fake_load(monkeypatch):
    """ChiPotential.from_checkpoint and the toolkit wrapper replaced; the potential serves the requested preset (``None`` stays
    ``None``: a file without a default) unless ``default`` names one."""
    import nvalchemi_models.models.chi._presets as presets

    import chi.inference.potential as potential
    import chi.inference.toolkit as toolkit

    calls: list[dict] = []
    state = {"default": None}

    def from_checkpoint(path, **kw):
        calls.append(dict(kw, path=path))
        served = kw.get("preset") or state["default"]
        return SimpleNamespace(model=SimpleNamespace(served_preset=served, config={"presets": PRESETS}))

    class Wrapper:
        def __init__(self, pot, **kwargs):  # kwargs: the run's dataset names (test_teacher_dataset_ids covers them)
            self.potential = pot

        def parameters(self):
            return iter(())

        def eval(self):
            return self

    monkeypatch.setattr(potential.ChiPotential, "from_checkpoint", staticmethod(from_checkpoint))
    monkeypatch.setattr(toolkit, "ChiToolkitModel", Wrapper)
    monkeypatch.setattr(presets, "preset_names", lambda config: list(config["presets"]))
    return calls, state


def test_no_preset_on_a_multi_preset_file_raises_at_the_load(fake_load):
    with pytest.raises(TeacherPresetError, match="training.distill.teacher_preset") as e:
        load_teacher("teacher.safetensors", device="cpu", high_precision=True)
    assert all(name in str(e.value) for name in PRESETS)
    assert isinstance(e.value, ValueError)


def test_the_preset_is_passed_to_the_load(fake_load):
    calls, _ = fake_load
    teacher = load_teacher("teacher.safetensors", device="cpu", high_precision=True, preset="omat-pbe")
    assert calls[-1]["preset"] == "omat-pbe"
    assert teacher.potential.model.served_preset == "omat-pbe"


def test_a_file_with_a_default_preset_needs_none(fake_load):
    _, state = fake_load
    state["default"] = "omol"
    assert load_teacher("teacher.safetensors", device="cpu").potential.model.served_preset == "omol"


def test_the_toolkit_trainer_passes_training_distill_teacher_preset():
    main = Path(distill.__file__).resolve().parents[1] / "trainers" / "toolkit" / "main.py"
    calls = [
        node
        for node in ast.walk(ast.parse(main.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "load_teacher"
    ]
    assert len(calls) == 1
    preset = [kw.value for kw in calls[0].keywords if kw.arg == "preset"]
    assert preset and ast.unparse(preset[0]) == "distill_cfg.get('teacher_preset')"
