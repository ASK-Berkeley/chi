# SPDX-License-Identifier: Apache-2.0
"""Distillation phase 1 -> phase 2 round trip with two students (CPU): direct student natives (+ their hidden-matching projections)
-> ``scripts/distill_phase2_convert.py`` -> a multi-student gradient run's warm start (``chi.trainers.toolkit.main.warm_start``).

What is pinned: every student's gradient twin carries the direct student's backbone and head body and the ENERGY column of its
direct head (so its energy before any phase-2 step is the phase-1 energy); each student's projection arrives unchanged in its
phase-2 train module instead of a fresh one; and the students are not swapped (each has its own size and weights)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import safetensors.torch as st
import torch
from nvalchemi_models.models.chi import ChiModel

from chi.distill.distill import PROJ_FILE, attach_projection
from chi.trainers.toolkit.main import warm_start
from tests.finetune._tiny import tiny_config, tiny_network, tiny_train_model


REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve the module of their class
    spec.loader.exec_module(mod)
    return mod


convert_tool = _load("distill_phase2_convert")
graft_tool = _load("graft_direct_to_gradient")

TEACHER_HIDDEN = 48
STUDENTS = {
    "small": {"hidden_size": 32, "intermediate_size": 64},
    "mid": {"hidden_size": 64, "intermediate_size": 128},
}


def _direct_heads(ds: str) -> dict:
    norm = {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.5, "std": 2.0}}}
    slot = {
        "energy_task": "e",
        "forces_task": "f",
        "datasets": [ds],
        "energy_normalizer": norm,
        "forces_normalizer": norm,
    }
    return {"ef_stack": {"kind": "stacked_direct_energy_force", "slots": [slot]}}


def _phase1(tmp_path: Path) -> tuple[Path, dict[str, ChiModel], dict[str, torch.Tensor]]:
    """Two trained-looking direct students, each as ``<p1>/<name>/model.safetensors`` + ``distill_proj.safetensors``, and
    ``<p1>/students.json`` (the layout of the phase-1 export)."""
    p1 = tmp_path / "p1"
    models, projs = {}, {}
    for i, (name, shape) in enumerate(STUDENTS.items()):
        cfg = tiny_config(_direct_heads("ds"), ["ds"], **shape)
        net = tiny_network(cfg, seed=10 + i, direct_forces=True)
        with torch.no_grad():  # every head output column distinct, so a wrong column would show
            net.heads["ef_stack"].head.down_W.normal_(0.0, 0.3)
            net.heads["ef_stack"].head.down_b.normal_(0.0, 0.3)
        model = ChiModel(cfg, device="cpu")
        model.potential.load_state_dict(net.state_dict())
        (p1 / name).mkdir(parents=True)
        model.save_checkpoint(p1 / name / "model.safetensors")
        proj = torch.randn(TEACHER_HIDDEN, shape["hidden_size"], generator=torch.Generator().manual_seed(20 + i))
        st.save_file({"distill_proj.weight": proj}, str(p1 / name / PROJ_FILE))
        models[name] = ChiModel.from_checkpoint(str(p1 / name / "model.safetensors"), device="cpu")
        projs[name] = proj
    (p1 / "students.json").write_text(json.dumps({n: f"{n}/model.safetensors" for n in STUDENTS}))
    return p1, models, projs


def test_two_students_round_trip_phase1_convert_phase2_warm_start(tmp_path):
    p1, direct, projs = _phase1(tmp_path)
    p2 = tmp_path / "p2"
    done = convert_tool.convert_all(convert_tool.read_students(str(p1)), str(p2), verify=True)
    assert [c.name for c in done] == ["mid", "small"]
    for c in done:
        assert c.distill_proj is not None and c.verify and not any("FAIL" in line for line in c.verify), c.verify
    assert json.loads((p2 / "students.json").read_text()) == {n: f"{n}/model.safetensors" for n in ("mid", "small")}

    # the phase-2 run: one gradient train module per student (fresh init, fresh projection), warm-started from <p2>
    students = {}
    for i, name in enumerate(STUDENTS):
        twin = ChiModel.from_checkpoint(str(p2 / name / "model.safetensors"), device="cpu").config
        assert twin.heads["ef_stack"]["kind"] == "stacked_gradient_energy_force"
        students[name] = attach_projection(tiny_train_model(twin, seed=30 + i), TEACHER_HIDDEN)
        assert not torch.equal(students[name].distill_proj.weight, projs[name])
    composite = SimpleNamespace(students=students)
    loaded = warm_start(composite, str(p2), multi_student=True, distill=True)
    assert sorted((n, p) for n, _src, p in loaded) == [("mid", True), ("small", True)]

    for name, tm in students.items():
        gradient = ChiModel.from_checkpoint(str(p2 / name / "model.safetensors"), device="cpu")
        for k, v in gradient.potential.state_dict().items():
            assert torch.equal(tm.potential.state_dict()[k], v), (name, k)
        assert torch.equal(tm.distill_proj.weight, projs[name]), name
        # the energy at phase-2 step 0 is the phase-1 student's
        batch = graft_tool.synthetic_batch(gradient.config, "cpu")
        served = ChiModel(gradient.config, device="cpu")
        served.potential.load_state_dict(tm.potential.state_dict())
        e_1, e_2 = graft_tool.energies(direct[name], batch), graft_tool.energies(served, batch)
        assert torch.allclose(e_1["e"], e_2["e"], rtol=1e-5, atol=0.0), name
    # not swapped: the two students' twins are their own sizes
    assert students["small"].config.hidden_size == 32 and students["mid"].config.hidden_size == 64


def test_a_student_without_a_projection_converts_and_warm_starts_fresh(tmp_path):
    p1, _direct, _projs = _phase1(tmp_path)
    (p1 / "small" / PROJ_FILE).unlink()
    p2 = tmp_path / "p2"
    done = {c.name: c for c in convert_tool.convert_all(convert_tool.read_students(str(p1)), str(p2))}
    assert done["small"].distill_proj is None and done["mid"].distill_proj is not None
    twin = ChiModel.from_checkpoint(str(p2 / "small" / "model.safetensors"), device="cpu").config
    tm = attach_projection(tiny_train_model(twin, seed=3), TEACHER_HIDDEN)
    fresh = tm.distill_proj.weight.detach().clone()
    loaded = warm_start(tm, str(p2 / "small" / "model.safetensors"), multi_student=False, distill=True)
    assert loaded == [(None, str(p2 / "small" / "model.safetensors"), False)]
    assert torch.equal(tm.distill_proj.weight, fresh)


def test_the_cli_exports_a_phase1_toolkit_checkpoint_then_converts_it(tmp_path, monkeypatch):
    """``--ckpt``: a two-student toolkit save (the trainer's multi-student ``state.pt`` layout) -> ``chi.export.checkpoint`` -> the gradient twins,
    each with its projection's EMA shadow, ready for a phase-2 warm start."""
    from tests.export.test_export_checkpoint import _run

    _ckpt, state = _run(tmp_path / "run")
    rec, hidden = state["chi_config"], int(state["chi_config"]["hidden_size"])
    w = {
        n: torch.randn(TEACHER_HIDDEN, hidden, generator=torch.Generator().manual_seed(i)) for i, n in enumerate("ab")
    }
    shadow = list(state["ema_shadow"])
    multi = {
        "model": {n: {k: v.clone() for k, v in state["model"].items()} for n in "ab"},
        "chi_config": {"a": rec, "b": rec},
        "loss_state": {f"students.{n}.distill_proj.weight": w[n] for n in "ab"},
        "ema_shadow": [*shadow, w["a"] + 1, *shadow, w["b"] + 2],
    }
    d = tmp_path / "phase1" / "iter_0000003"
    d.mkdir(parents=True)
    torch.save(multi, d / "state.pt")
    p2 = tmp_path / "p2"
    monkeypatch.setattr(sys, "argv", ["distill_phase2_convert.py", "--out", str(p2), "--ckpt", str(d), "--verify"])
    assert convert_tool.main() == 0
    assert json.loads((p2 / "students.json").read_text()) == {n: f"{n}/model.safetensors" for n in "ab"}
    for n, off in (("a", 1), ("b", 2)):
        twin = ChiModel.from_checkpoint(str(p2 / n / "model.safetensors"), device="cpu")
        assert all(h["kind"].startswith("stacked_gradient") for h in twin.config.heads.values())
        tm = attach_projection(tiny_train_model(twin.config, seed=5), TEACHER_HIDDEN)
        ((_, _, loaded),) = warm_start(tm, str(p2 / n / "model.safetensors"), multi_student=False, distill=True)
        assert loaded and torch.equal(tm.distill_proj.weight, w[n] + off), n
        direct = ChiModel.from_checkpoint(str(p2 / "phase1_direct" / n / "model.safetensors"), device="cpu")
        batch = graft_tool.synthetic_batch(twin.config, "cpu")
        e_1, e_2 = graft_tool.energies(direct, batch), graft_tool.energies(twin, batch)
        assert e_1.keys() == e_2.keys() and all(torch.allclose(e_1[t], e_2[t], rtol=1e-5, atol=0.0) for t in e_1), n
