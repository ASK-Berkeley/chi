# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests of the hook-list assembly (plain-dict run configs, tiny stand-in models; no process group, no GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi")

from chi.trainers.toolkit.hooks import (  # noqa: E402
    CheckpointHook,
    ChiDDPHook,
    ConsoleLogHook,
    EMAUpdateHook,
    FirstStepGradCheckHook,
    GradAccumulationHook,
    GradClipHook,
    GradLossSpikeSkipHook,
    JsonlStepHook,
    LocalShardEMAHook,
    ValLogHook,
    WallTimeSaveHook,
    build_hooks,
    uses_gradient_accumulation,
)
from chi.trainers.toolkit.hooks.nonfinite_hook import NonFinitePredictionHook  # noqa: E402


def _cfg(**training):
    from omegaconf import OmegaConf

    training["checkpoint"] = {"save": "ckpt", **training.get("checkpoint", {})}
    return OmegaConf.create({"training": training, "job": {"run_name": "t"}, "cluster": {}})


class _Model(torch.nn.Linear):
    """A stand-in train model: a config and one stacked head slot with an energy task."""

    def __init__(self) -> None:
        super().__init__(2, 2)
        self.config = SimpleNamespace(precision_policy="fp32", to_dict=lambda: {"name": "tiny"})
        self.heads = {"h": SimpleNamespace(slot_specs=[SimpleNamespace(energy_task="energy")])}


def _build(cfg, chi_model=None, **kwargs):
    model = _Model()
    return build_hooks(cfg, model, model if chi_model is None else chi_model, **kwargs)


def _types(hooks) -> list[type]:
    return [type(h) for h in hooks]


_SPIKE = {
    "enabled": True,
    "window": 4,
    "factor": 3.0,
    "skip_steps": 2,
    "max_consecutive": 3,
    "loss_factor": None,
    "loss_window": None,
    "loss_skip_steps": None,
    "force_skip_at": [],
}


def test_signature_matches_the_trainer_call():
    import inspect

    sig = inspect.signature(build_hooks)
    assert list(sig.parameters)[:3] == ["run_cfg", "train_model", "chi_model"]
    assert {n for n, p in sig.parameters.items() if p.kind is p.KEYWORD_ONLY} == {
        "loss_fn",
        "val_metrics",
        "train_metrics",
        "eval_diag",
        "device",
    }


def test_minimal_config_has_guard_and_console_only():
    hooks = _build(_cfg())
    assert _types(hooks) == [FirstStepGradCheckHook, NonFinitePredictionHook, ConsoleLogHook]
    # the non-finite guard is built with the spike skipper off too, at the skipper's max_consecutive default
    assert hooks[1].max_consecutive == 10


def test_full_order(tmp_path, monkeypatch):
    # world size 2 comes from the process group helpers
    monkeypatch.setattr("chi.trainers.toolkit.hooks.build.get_world_size", lambda: 2)
    cfg = _cfg(
        batch={"num_microbatches": 2},
        optimizer={"clip_grad": 1.0},
        hooks={"grad_spike_skip": _SPIKE, "ema": {"enabled": True, "decay": 0.99}},
        logging={"jsonl": str(tmp_path / "steps.jsonl")},
        checkpoint={"save": str(tmp_path / "ckpt"), "save_interval": 10, "save_before_wall_s": 60},
    )
    hooks = _build(cfg)
    assert _types(hooks) == [
        GradAccumulationHook,
        FirstStepGradCheckHook,
        GradClipHook,
        GradLossSpikeSkipHook,
        LocalShardEMAHook,
        EMAUpdateHook,
        ChiDDPHook,
        NonFinitePredictionHook,
        ConsoleLogHook,
        JsonlStepHook,
        CheckpointHook,
        WallTimeSaveHook,
    ]
    ckpt = next(h for h in hooks if isinstance(h, CheckpointHook))
    assert str(ckpt.save_dir) == str(tmp_path / "ckpt")
    assert next(h for h in hooks if isinstance(h, JsonlStepHook)).task_names == ("energy",)
    assert ckpt.ema_hook is next(h for h in hooks if isinstance(h, LocalShardEMAHook))
    assert next(h for h in hooks if isinstance(h, WallTimeSaveHook)).checkpoint_hook is ckpt


def test_ema_needs_decay():
    with pytest.raises(ValueError, match="decay"):
        _build(_cfg(hooks={"ema": {"enabled": True}}))


def test_wall_save_needs_interval():
    with pytest.raises(ValueError, match="save_interval"):
        _build(_cfg(checkpoint={"save_before_wall_s": 60}))


def test_ddp_bucket_cap_is_forwarded(monkeypatch):
    monkeypatch.setattr("chi.trainers.toolkit.hooks.build.get_world_size", lambda: 2)
    hooks = _build(_cfg(toolkit={"ddp_bucket_cap_mb": 100}))
    assert next(h for h in hooks if isinstance(h, ChiDDPHook)).bucket_cap_mb == 100


def test_val_log_only_without_wandb(tmp_path):
    cfg = _cfg(logging={"val_log": {"enabled": True, "patience": 3}}, checkpoint={"save": str(tmp_path)})
    hooks = _build(cfg, val_metrics=object())
    assert any(isinstance(h, ValLogHook) and h.patience == 3 for h in hooks)
    assert not any(isinstance(h, ValLogHook) for h in _build(cfg))  # no accumulator: nothing to log


def test_uses_gradient_accumulation():
    assert uses_gradient_accumulation(_cfg(batch={"num_microbatches": 4}))
    assert not uses_gradient_accumulation(_cfg(batch={"num_microbatches": 1}))
    assert not uses_gradient_accumulation(_cfg())


def test_spike_skipper_is_built_from_the_config():
    hooks = _build(_cfg(hooks={"grad_spike_skip": _SPIKE}), device="cpu")
    skipper = next(h for h in hooks if isinstance(h, GradLossSpikeSkipHook)).skipper
    assert type(skipper).__name__ == "DeviceGradSpikeSkipper"


def test_dict_chi_model_reaches_the_checkpoint_hook():
    students = {
        "a": SimpleNamespace(config=SimpleNamespace(to_dict=lambda: {"n": "a"})),
        "b": SimpleNamespace(config=SimpleNamespace(to_dict=lambda: {"n": "b"})),
    }
    hooks = _build(_cfg(checkpoint={"save_interval": 5}), chi_model=students)
    ckpt = next(h for h in hooks if isinstance(h, CheckpointHook))
    assert ckpt.chi_model is students and set(ckpt.chi_config) == {"a", "b"}


def test_zero1_slices_default_and_switch():
    on = next(h for h in _build(_cfg(checkpoint={"save_interval": 5})) if isinstance(h, CheckpointHook))
    off = next(
        h
        for h in _build(_cfg(checkpoint={"save_interval": 5, "zero1_slices": False}))
        if isinstance(h, CheckpointHook)
    )
    assert on.zero1_slices and not off.zero1_slices


def test_compile_cache_is_staged_and_registered(monkeypatch, tmp_path):
    from chi.trainers.toolkit.hooks import CompileCacheHook

    seen = {}

    def fake_stage(root, payload, *, local_rank, job_id):
        seen.update(root=root, local_rank=local_rank, job_id=job_id)
        return str(tmp_path / "key")

    monkeypatch.setattr("chi.trainers.toolkit.hooks.build.stage_compile_cache", fake_stage)
    hooks = _build(_cfg(toolkit={"compile_cache_dir": str(tmp_path)}))
    hook = next(h for h in hooks if isinstance(h, CompileCacheHook))
    assert hook.key_dir == str(tmp_path / "key") and hook.publisher
    assert seen["root"] == str(tmp_path) and seen["local_rank"] == 0 and seen["job_id"]
    assert hook.payload["model"] == {"name": "tiny"}
    assert not any(isinstance(h, CompileCacheHook) for h in _build(_cfg()))


def test_adapter_record_comes_from_the_finetune_settings(monkeypatch):
    import sys
    import types

    mod = types.ModuleType("chi.finetune.finetune")
    mod.FinetuneSettings = SimpleNamespace(from_cfg=lambda cfg: "settings")
    mod.adapter_checkpoint_info = lambda settings: {"base_checkpoint": "x", "settings": settings}
    monkeypatch.setitem(sys.modules, "chi.finetune.finetune", mod)
    cfg = _cfg(checkpoint={"save_interval": 5}, finetune={"enabled": True, "save_mode": "adapter"})
    ckpt = next(h for h in _build(cfg) if isinstance(h, CheckpointHook))
    assert ckpt.adapter_only == {"base_checkpoint": "x", "settings": "settings"}
    cfg = _cfg(checkpoint={"save_interval": 5}, finetune={"enabled": True, "save_mode": "full"})
    assert next(h for h in _build(cfg) if isinstance(h, CheckpointHook)).adapter_only is None
