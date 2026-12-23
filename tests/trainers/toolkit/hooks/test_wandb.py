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

"""``WandbHook`` with a fake ``wandb`` module: lazy run creation, window sums, the spike-skip count, the cutoff / envelope
scalars of a model whose network sits under ``potential.``, the deferred finish and the validation keys. CPU-only."""

from __future__ import annotations

import importlib.machinery
import math
import types
from types import SimpleNamespace

import pytest
import torch
from nvalchemi.training import TrainingStage

from chi.trainers.shared.jsonl import JsonlSink, read_jsonl
from chi.trainers.toolkit.hooks.wandb import WandbHook, reduced_means


class _FakeRun:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.logged: list[tuple[dict, int]] = []
        self.finished = False

    def log(self, metrics, step):
        self.logged.append((dict(metrics), step))

    def finish(self):
        self.finished = True


@pytest.fixture
def fake_wandb(monkeypatch):
    mod = types.ModuleType("wandb")
    mod.__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    mod.runs = []

    def init(**kwargs):
        run = _FakeRun(kwargs)
        mod.runs.append(run)
        return run

    mod.init = init
    monkeypatch.setitem(__import__("sys").modules, "wandb", mod)
    return mod


def _loss_fn(tasks=("energy", "forces")):
    comps = [SimpleNamespace(task=t) for t in tasks]
    return SimpleNamespace(components=comps, weight_factors=lambda: [f"Loss_{i}" for i in range(len(comps))])


def _hook(**kw):
    kw.setdefault("loss_fn", _loss_fn())
    kw.setdefault("log_interval", 2)
    return WandbHook(**kw)


def _ctx(step, batch=None, **kw):
    base = {
        "step_count": step,
        "batch": batch,
        "loss": None,
        "losses": None,
        "models": None,
        "optimizers": [],
        "validation": None,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def _batch(*, atoms, slots, samples, dropped):
    atom_mask = torch.zeros(1, slots, dtype=torch.bool)
    atom_mask[0, :atoms] = True
    return SimpleNamespace(
        atom_mask=atom_mask, sample_mask=torch.ones(samples, dtype=torch.bool), meta={"num_samples_dropped": dropped}
    )


def test_missing_package_fails_at_construction(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "wandb", None)  # an import of it raises
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="wandb"):
        _hook()


def test_run_is_lazy_and_init_kwargs_drop_empty_entries(fake_wandb, tmp_path):
    hook = _hook(project="p", run_name="r", save_dir=str(tmp_path / "new" / "dir"), config={"a": 1})
    assert fake_wandb.runs == []  # the constructor is side-effect free
    hook._on_batch(_ctx(2, _batch(atoms=1, slots=2, samples=1, dropped=0)))
    (run,) = fake_wandb.runs
    assert run.kwargs == {"project": "p", "name": "r", "dir": str(tmp_path / "new" / "dir"), "config": {"a": 1}}
    assert (tmp_path / "new" / "dir").is_dir()
    assert run.logged[0][1] == 2 and run.logged[0][0]["train/step"] == 2


def test_window_sums_reset_and_same_step_does_not_relog(fake_wandb):
    hook = _hook()
    run_logs = lambda: fake_wandb.runs[0].logged  # noqa: E731
    hook._on_batch(_ctx(1, _batch(atoms=3, slots=4, samples=2, dropped=1)))
    assert fake_wandb.runs == []  # off the log cadence
    hook._on_batch(_ctx(2, _batch(atoms=2, slots=4, samples=1, dropped=2)))
    metrics, step = run_logs()[-1]
    assert step == 2 and metrics["train/num_atoms_on_rank"] == 5.0 and metrics["train/num_samples_on_rank"] == 3.0
    assert metrics["train/packing_samples_dropped"] == 3.0 and metrics["train/packing_efficiency"] == pytest.approx(
        5 / 8
    )
    hook._on_batch(_ctx(2, _batch(atoms=4, slots=4, samples=1, dropped=1)))  # same step: accumulates, no log
    assert len(run_logs()) == 1
    hook._on_batch(_ctx(4, _batch(atoms=1, slots=4, samples=1, dropped=0)))
    metrics, step = run_logs()[-1]
    assert step == 4 and metrics["train/num_atoms_on_rank"] == 5.0 and metrics["train/packing_samples_dropped"] == 1.0


def test_nonfinite_drops_reach_the_log(fake_wandb):
    hook = _hook()
    for step, n in ((1, 2), (2, 1)):
        b = _batch(atoms=2, slots=4, samples=1, dropped=0)
        b.meta["num_samples_dropped_nonfinite"] = n
        hook._on_batch(_ctx(step, b))
    metrics, _ = fake_wandb.runs[0].logged[-1]
    assert metrics["train/packing_samples_dropped_nonfinite"] == 3.0
    assert metrics["train/packing_samples_dropped"] == 0.0


def test_nonzero_rank_drains_but_does_not_log(fake_wandb):
    hook = _hook(rank=1)
    hook._on_batch(_ctx(2, _batch(atoms=3, slots=4, samples=2, dropped=1)))
    assert fake_wandb.runs == [] and hook._atoms_since_log == 0  # the window was reset


def test_spike_skips_are_a_per_window_count(fake_wandb):
    spike = SimpleNamespace(skipped_total=0)
    hook = _hook(spike_hook=spike)
    spike.skipped_total = 3
    hook._on_batch(_ctx(2, _batch(atoms=1, slots=2, samples=1, dropped=0)))
    spike.skipped_total = 4
    hook._on_batch(_ctx(4, _batch(atoms=1, slots=2, samples=1, dropped=0)))
    logged = fake_wandb.runs[0].logged
    assert [m["train/grad_spike_skipped"] for m, _ in logged] == [3.0, 1.0]


def test_per_task_loss_keys(fake_wandb):
    hook = _hook(loss_fn=_loss_fn(("energy", "stu/forces")))
    ctx = _ctx(
        2,
        _batch(atoms=1, slots=2, samples=1, dropped=0),
        loss=torch.tensor(1.5),
        losses={"per_component_unweighted": {"a": torch.tensor(0.25), "b": torch.tensor(0.5)}},
    )
    hook._on_batch(ctx)
    metrics = fake_wandb.runs[0].logged[0][0]
    assert metrics["train/loss"] == 1.5 and metrics["train/loss_energy"] == 0.25
    assert metrics["train/stu/loss_forces"] == 0.5


class _Envelope(torch.nn.Module):
    min_value = 0.5
    max_value = 4.0

    def __init__(self, raw_alpha, raw_beta):
        super().__init__()
        self.raw_alpha_cutoff = torch.nn.Parameter(torch.tensor([raw_alpha]))
        self.raw_beta_cutoff = torch.nn.Parameter(torch.tensor([raw_beta]))


class _Layer(torch.nn.Module):
    def __init__(self, cutoff, raw_alpha, raw_beta):
        super().__init__()
        self.attn = torch.nn.Module()
        self.attn.cutoff = torch.nn.Parameter(torch.tensor(cutoff))
        self.envelope = _Envelope(raw_alpha, raw_beta)


class _Potential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Layer(6.0, 0.0, 10.0), _Layer(5.0, -20.0, 0.0)])
        self.model.embed_cutoff = torch.nn.Parameter(torch.zeros(3))  # not a scalar: skipped


class _TrainModel(torch.nn.Module):
    """The training wrapper: the network under ``potential`` (parameter names carry the ``potential.`` prefix)."""

    def __init__(self):
        super().__init__()
        self.potential = _Potential()
        self.group_losses = torch.nn.Linear(1, 1)


def test_cutoff_and_envelope_values_with_the_potential_prefix(fake_wandb):
    model = _TrainModel()
    assert any(n.startswith("potential.model.layers.0.") for n, _ in model.named_parameters())
    hook = _hook(cutoff_log_interval=2)
    by_group = hook._cutoff_values(_ctx(2, models={"main": model}))
    assert by_group["cutoff"] == {0: pytest.approx(6.0), 1: pytest.approx(5.0)}
    # alpha / beta are softplus of the raw value, clamped to the owner's [min_value, max_value]
    assert by_group["envelope_alpha"][0] == pytest.approx(math.log(2.0))  # softplus(0) = 0.693, inside the range
    assert by_group["envelope_alpha"][1] == 0.5  # softplus(-20) ~ 0 -> clamped up to min_value
    assert by_group["envelope_beta"][0] == 4.0  # softplus(10) ~ 10 -> clamped down to max_value
    assert by_group["envelope_beta"][1] == pytest.approx(math.log(2.0))
    flat = WandbHook._cutoff_metrics(by_group)
    assert flat["cutoff/layer_0"] == pytest.approx(6.0) and flat["envelope_beta/layer_0"] == 4.0
    # a training-wrapper dict from a distillation run holds the trained model under "student"
    assert hook._cutoff_values(_ctx(2, models={"student": model, "teacher": object()}))["cutoff"][1] == 5.0
    assert hook._cutoff_values(_ctx(2, models=None)) == {}


def test_cutoff_figure_goes_through_the_callback_and_the_run(fake_wandb):
    calls = []

    def figure(writer, step, cutoffs, alphas, betas, embedding_cutoff):
        calls.append((step, cutoffs, alphas, betas, embedding_cutoff))
        writer.log({"cutoffs_by_layer": "img"}, step)

    hook = _hook(cutoff_log_interval=2, cutoff_figure_fn=figure)
    hook._on_batch(_ctx(2, _batch(atoms=1, slots=2, samples=1, dropped=0), models={"main": _TrainModel()}))
    assert calls and [i for i, _ in calls[0][1]] == [0, 1] and calls[0][4] == 0.0
    assert any("cutoffs_by_layer" in m for m, _ in fake_wandb.runs[0].logged)


def test_finish_is_deferred_past_the_final_validation(fake_wandb):
    hook = _hook()
    hook._log({"x": 1.0}, 1)
    (run,) = fake_wandb.runs
    ctx = _ctx(10, workflow=SimpleNamespace(validation_config=object()), validation={"total_loss": 2.0})
    hook(ctx, TrainingStage.AFTER_TRAINING)
    assert not run.finished  # the toolkit's final validation pass is still to come
    hook(ctx, TrainingStage.AFTER_VALIDATION)
    assert run.finished
    hook._log({"y": 1.0}, 11)  # a no-op once finished
    assert len(fake_wandb.runs) == 1 and all("y" not in m for m, _ in run.logged)


def test_finish_at_once_without_validation_and_fanout_is_finished_too(fake_wandb):
    fan = SimpleNamespace(logged=[], finished=False)
    fan.log = lambda m, s: fan.logged.append((m, s))
    fan.finish = lambda: setattr(fan, "finished", True)
    hook = _hook(run_fanout=fan)
    hook._log({"x": 1.0}, 3)
    assert fan.logged == [({"x": 1.0}, 3)]
    hook(_ctx(3, workflow=SimpleNamespace(validation_config=None)), TrainingStage.AFTER_TRAINING)
    assert fake_wandb.runs[0].finished and fan.finished


def test_validation_keys_and_the_jsonl_mirror(fake_wandb, tmp_path):
    class _Acc:
        model = torch.nn.Linear(1, 1)

        def drain(self):
            return {"energy_mae": torch.tensor([4.0, 2.0]), "empty": torch.tensor([0.0, 0.0])}

        def drain_dropped(self):
            return 0

    sink = JsonlSink(str(tmp_path / "m.jsonl"), rank=0)
    hook = _hook(val_metrics=_Acc())
    summary = {"total_loss": 1.25, "per_component_unweighted": {"Loss_0": 0.5, "Loss_1": float("nan"), "other": 9.0}}
    hook(_ctx(7, validation=summary), TrainingStage.AFTER_VALIDATION)
    sink.close()
    metrics = fake_wandb.runs[0].logged[0][0]
    assert metrics == {
        "val/energy_mae": 2.0,
        "val/packing_samples_dropped": 0.0,
        "val/loss": 1.25,
        "val/energy": 0.5,
    }
    (row,) = read_jsonl(str(tmp_path / "m.jsonl"))
    assert row["kind"] == "val" and row["step"] == 7 and row["metrics"]["val/loss"] == 1.25


def test_reduced_means_single_process():
    assert reduced_means({}) == {}
    out = reduced_means({"a": torch.tensor([6.0, 3.0]), "b": torch.tensor([1.0, 0.0])})
    assert out == {"a": 2.0}
