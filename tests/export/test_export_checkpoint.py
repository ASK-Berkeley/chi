# SPDX-License-Identifier: Apache-2.0
"""``chi.export.checkpoint``: a toolkit-trainer checkpoint -> a native Chi checkpoint (the EMA shadow by default), the shared core
(``overlay_ema`` / ``write_native``) and its refusals (CPU, a tiny real Chi network trained through the real strategy)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from nvalchemi_models.models.chi import ChiConfig, ChiModel

from chi.export.checkpoint import (
    ExportWeightsError,
    _build_network,
    _trainable,
    checkpoint_networks,
    export_toolkit_checkpoint,
    overlay_ema,
    write_native,
)
from chi.trainers.toolkit.hooks.build import build_hooks
from chi.trainers.toolkit.losses import build_stacked_loss_fn
from chi.trainers.toolkit.model_build import split_model_config
from tests.conftest import _tiny_model_kwargs, make_tiny_stacked_heads
from tests.trainers.toolkit._strategy_tiny import assemble, run_config, tiny_batch, tiny_model


STEPS = 3
ROOT = Path(__file__).resolve().parents[2]


def _run(tmp_path, *, ema_decay: float | None = 0.5):
    """A 3-step toolkit run of the tiny direct-heads model that saves its last step through the trainer's checkpoint hook."""
    model = tiny_model()
    cfg = run_config(tmp_path / "ckpt", steps=STEPS, save_interval=STEPS, ema_decay=ema_decay)
    # the checkpoint / serving object of the same construction, as chi.trainers.toolkit.model_build builds it
    construction, _, _ = split_model_config(_tiny_model_kwargs(heads=make_tiny_stacked_heads()))
    chi_model = ChiModel(ChiConfig(**construction), device="cpu")
    hooks = build_hooks(cfg, model, chi_model, loss_fn=build_stacked_loss_fn(model), device="cpu")
    assemble(model, cfg, hooks=hooks).run([tiny_batch()] * STEPS)
    state = torch.load(tmp_path / "ckpt" / f"iter_{STEPS:07d}" / "state.pt", map_location="cpu", weights_only=True)
    return tmp_path / "ckpt", state


@pytest.fixture(scope="module")
def ema_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("ema_run"))


def test_the_raw_export_is_the_checkpoint_network_bitwise(ema_run, tmp_path):
    ckpt, state = ema_run
    (e,) = export_toolkit_checkpoint(ckpt, tmp_path / "raw.safetensors", weights="raw")
    got = ChiModel.from_checkpoint(e.path, device="cpu").potential.state_dict()
    assert e.weights == "raw" and e.distill_proj is None and e.tensors == len(got)
    assert set(state["model"]) <= set(got)
    assert all(torch.equal(got[k], v) for k, v in state["model"].items())


def test_the_ema_export_carries_the_shadow_on_the_trainable_parameters(ema_run, tmp_path):
    ckpt, state = ema_run
    (e,) = export_toolkit_checkpoint(ckpt / f"iter_{STEPS:07d}", tmp_path / "ema.safetensors")  # an iter dir works too
    assert e.weights == "ema"
    model = ChiModel.from_checkpoint(e.path, device="cpu")
    net = _build_network(model.config.model_dump())
    net.load_state_dict(model.potential.state_dict(), strict=True)
    params, shadow = _trainable(net), state["ema_shadow"]
    assert len(params) == len(shadow) and all(
        torch.equal(p, s.to(p.dtype)) for p, s in zip(params, shadow, strict=True)
    )
    raw = state["model"]
    moved = [n for n, p in net.named_parameters() if p.requires_grad and not torch.equal(p, raw[n])]
    assert moved  # decay 0.5 over 3 steps: the shadow is not the last weights, so this checks the overlay, not a copy


def test_the_cli_verifies_the_file_against_the_checkpoint(ema_run, tmp_path, capsys):
    ckpt, _ = ema_run
    spec = importlib.util.spec_from_file_location("export_checkpoint", ROOT / "scripts" / "export_checkpoint.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main(["--ckpt", str(ckpt), "--out", str(tmp_path / "v.safetensors"), "--verify"]) == 0
    out = capsys.readouterr().out
    assert "weights ema (the EMA shadow)" in out and "VERIFY" in out and ": ok" in out


def test_ema_is_refused_without_a_shadow_and_raw_still_exports(tmp_path):
    ckpt, _ = _run(tmp_path, ema_decay=None)
    with pytest.raises(ExportWeightsError, match="no EMA shadow"):
        export_toolkit_checkpoint(ckpt, tmp_path / "x.safetensors")
    assert export_toolkit_checkpoint(ckpt, tmp_path / "x.safetensors", weights="raw")
    with pytest.raises(ExportWeightsError, match="one of"):
        export_toolkit_checkpoint(ckpt, tmp_path / "x.safetensors", weights="last")


def test_an_adapter_only_checkpoint_and_a_missing_state_are_refused(ema_run, tmp_path):
    _, state = ema_run
    d = tmp_path / "iter_0000001"
    d.mkdir()
    torch.save({**state, "adapter_only": {"lora": {}}}, d / "state.pt")
    with pytest.raises(ValueError, match="adapter-only"):
        export_toolkit_checkpoint(d, tmp_path / "a.safetensors")
    with pytest.raises(FileNotFoundError, match="state.pt"):
        export_toolkit_checkpoint(tmp_path / "nowhere", tmp_path / "a.safetensors")


def test_overlay_ema_refuses_a_count_or_shape_mismatch():
    p = [torch.zeros(2, 3), torch.zeros(4)]
    with pytest.raises(RuntimeError, match="holds 1 tensors, the module 2"):
        overlay_ema(p, [torch.ones(2, 3)])
    with pytest.raises(RuntimeError, match=r"shadow\[1\] shape \(5,\)"):
        overlay_ema(p, [torch.ones(2, 3), torch.ones(5)])
    assert overlay_ema(p, [torch.ones(2, 3), torch.full((4,), 2.0)]) == 2 and float(p[1][0]) == 2.0


def test_write_native_refuses_a_state_that_does_not_fit_the_construction(ema_run, tmp_path):
    _, state = ema_run
    bad = dict(state["model"])
    bad.pop(next(iter(bad)))
    with pytest.raises(RuntimeError, match="Missing key"):
        write_native(state["chi_config"], bad, tmp_path / "b.safetensors", weights="raw")


def test_a_two_student_checkpoint_exports_one_file_per_student_with_its_projection(ema_run, tmp_path):
    # the multi-student layout of a distillation save: {student: network} under "model", per-student records, the projections
    # under students.<name>.distill_proj.*, and ONE shadow over the composite (each student's network, then its projection)
    _, state = ema_run
    rec = state["chi_config"]
    w_a, w_b = torch.randn(7, 3), torch.randn(7, 3)
    base_shadow = list(state["ema_shadow"])
    multi = {
        "model": {"a": dict(state["model"]), "b": {k: v.clone() for k, v in state["model"].items()}},
        "chi_config": {"a": rec, "b": rec},
        "loss_state": {"students.a.distill_proj.weight": w_a, "students.b.distill_proj.weight": w_b},
        "ema_shadow": [*base_shadow, w_a + 1, *[s + 2 for s in base_shadow], w_b + 3],
    }
    d = tmp_path / "multi" / "iter_0000001"
    d.mkdir(parents=True)
    torch.save(multi, d / "state.pt")
    out = tmp_path / "students"
    exports = export_toolkit_checkpoint(d, out)
    assert [Path(e.path).parent.name for e in exports] == ["a", "b"]
    assert json.loads((out / "students.json").read_text()) == {"a": "a/model.safetensors", "b": "b/model.safetensors"}
    import safetensors.torch as st

    assert torch.equal(st.load_file(exports[0].distill_proj)["weight"], w_a + 1)  # the projection's shadow
    assert torch.equal(st.load_file(exports[1].distill_proj)["weight"], w_b + 3)
    nets = checkpoint_networks(multi, "ema")
    b_params = _trainable(nets["b"][1])
    assert all(torch.equal(p, (s + 2).to(p.dtype)) for p, s in zip(b_params, base_shadow, strict=True))
    got_b = ChiModel.from_checkpoint(exports[1].path, device="cpu").potential.state_dict()
    assert all(torch.equal(got_b[k], v) for k, v in nets["b"][1].state_dict().items())
