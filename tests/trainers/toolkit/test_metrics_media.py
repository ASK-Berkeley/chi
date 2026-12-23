# SPDX-License-Identifier: Apache-2.0
"""Shared media / metrics wiring of the wandb hook, with no wandb involved.

Pins the drain contract of the shared ``EvalDiagnostics`` accumulator (the gather is a collective, so every rank runs
it; only rank 0 renders), the per-layer cutoff figure lists the hook hands to its figure callback (ordered by layer
index, the displacement-embedding value split out), the heads guard of ``EvalDiagnostics`` on both model layouts, the
detach / clear contract of ``TrainMetricsRecorder`` and the flush of the train metrics at the log cadence.

Not repeated here, covered elsewhere: the figure itself (``test_cutoff_figure_groups.py``), the padding-duplicate skip of
the eval-diagnostics recorder (``test_eval_diag_padding_skip.py``), the cutoff / envelope scalars read off a model and the
figure callback reaching the run (``hooks/test_wandb.py``), the metric packing (``test_features_metrics*.py``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import chi.trainers.toolkit.metrics as metrics_mod
from chi.trainers.logging.eval_diagnostics import EvalDiagnostics
from chi.trainers.logging.keys import CUTOFF_GROUP, ENVELOPE_ALPHA_GROUP, ENVELOPE_BETA_GROUP
from chi.trainers.toolkit.hooks.wandb import WandbHook
from chi.trainers.toolkit.metrics import TrainMetricsRecorder


@pytest.fixture(autouse=True)
def _wandb_importable(monkeypatch):
    """The hook checks at construction that the package is installed; nothing here talks to it."""
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())


def _loss_fn_stub():
    return SimpleNamespace(components=[], weight_factors=lambda: [])


class _StubDiag:
    def __init__(self) -> None:
        self.gather_calls: list[dict] = []
        self.log_calls: list[tuple] = []

    def gather(self, *, group=None, dist_ok=False):
        self.gather_calls.append({"dist_ok": dist_ok})
        return {"lot": {"col": None}}

    def log(self, merged, writer, iteration):
        self.log_calls.append((merged, writer, iteration))


def _hook(rank: int = 0, **kwargs) -> WandbHook:
    return WandbHook(loss_fn=_loss_fn_stub(), rank=rank, **kwargs)


def test_eval_diag_gathers_on_every_rank_but_renders_rank0_only():
    ctx = SimpleNamespace(step_count=500, validation=None)

    diag = _StubDiag()
    _hook(0, eval_diag=diag)._on_validation(ctx)
    assert len(diag.gather_calls) == 1  # the collective ran
    assert len(diag.log_calls) == 1
    merged, writer, iteration = diag.log_calls[0]
    assert merged == {"lot": {"col": None}}
    assert iteration == 500
    assert hasattr(writer, "log")  # duck-typed media writer

    diag = _StubDiag()
    _hook(1, eval_diag=diag)._on_validation(ctx)
    assert len(diag.gather_calls) == 1  # the collective still runs off rank 0
    assert diag.log_calls == []  # but nothing renders


def test_cutoff_figure_lists_ordered_by_layer():
    captured: dict = {}

    def fake_figure(writer, step, cutoff_list, alpha_list, beta_list, disp_cutoff):
        captured.update(step=step, cutoff=cutoff_list, alpha=alpha_list, beta=beta_list, disp=disp_cutoff)

    hook = _hook(cutoff_figure_fn=fake_figure)
    by_group = {
        CUTOFF_GROUP: {2: 6.2, 0: 6.0, 1: 6.1, None: 5.5},  # None = the displacement embedding
        ENVELOPE_ALPHA_GROUP: {1: 0.9, 0: 0.8},
        ENVELOPE_BETA_GROUP: {0: 0.5, 1: 0.6},
    }
    hook._log_cutoff_figure(by_group, 40)
    assert captured["step"] == 40
    assert captured["cutoff"] == [(0, 6.0), (1, 6.1), (2, 6.2)]
    assert captured["alpha"] == [(0, 0.8), (1, 0.9)]
    assert captured["beta"] == [(0, 0.5), (1, 0.6)]
    assert captured["disp"] == 5.5

    # The scalar keys flatten from the same values.
    metrics = WandbHook._cutoff_metrics(by_group)
    assert metrics["cutoff/layer_0"] == 6.0
    assert metrics["cutoff/disp_embedding"] == 5.5


def test_cutoff_figure_is_skipped_without_layers_or_callback():
    calls: list = []
    hook = _hook(cutoff_figure_fn=lambda *a: calls.append(a))
    hook._log_cutoff_figure({CUTOFF_GROUP: {None: 5.5}}, 1)  # only the embedding value: no per-layer series
    assert calls == []
    _hook(cutoff_figure_fn=None)._log_cutoff_figure({CUTOFF_GROUP: {0: 6.0}}, 1)  # figure off: no error


class _Probed(Exception):
    """Sentinel: ``_record`` got past the heads guard to the denormalization."""


def _probe(*args, **kwargs):
    raise _Probed


def test_eval_diag_resolves_heads_on_both_model_layouts():
    """Heads live on ``.model.heads`` for a wrapper whose ``.model`` is the network, but on ``.heads`` when ``.model``
    is the bare backbone: the guard must not silently no-op on the second layout."""
    diag = EvalDiagnostics()

    wrapped = SimpleNamespace(model=SimpleNamespace(heads={"g": object()}), denormalize_predictions=_probe)
    direct = SimpleNamespace(model=SimpleNamespace(), heads={"g": object()}, denormalize_predictions=_probe)
    for shaped in (wrapped, direct):
        with pytest.raises(_Probed):
            diag._record(shaped, {}, None)

    headless = SimpleNamespace(model=SimpleNamespace(), denormalize_predictions=_probe)
    diag._record(headless, {}, None)  # no heads anywhere: a silent no-op


def test_train_metrics_recorder_detaches_and_clears(monkeypatch):
    rec = TrainMetricsRecorder(object())
    leaf = torch.ones(2, requires_grad=True)
    rec.capture(
        {"task": {"energy": leaf * 2.0}, "loss": {"t": leaf.sum()}, "node_reps": leaf * 3.0},
        batch="B",
    )
    captured, batch = rec._last
    assert batch == "B"
    assert captured["task"]["energy"].requires_grad is False  # the graph is released
    assert captured["loss"]["t"].requires_grad is False
    assert "node_reps" not in captured  # the large backbone activation is dropped

    seen = {}

    def fake_collect(model, predictions, batch, **kwargs):
        seen.update(predictions=predictions, batch=batch, kwargs=kwargs)
        return {"omol/g0_energy_mae": torch.tensor([4.0, 2.0])}

    monkeypatch.setattr(metrics_mod, "collect_metric_tensors", fake_collect)
    out = rec.collect()
    assert set(out) == {"omol/g0_energy_mae"}
    assert seen["batch"] == "B"
    assert seen["kwargs"] == {"allow_per_split": False}  # the per-dataset branch is forced
    assert rec._last is None  # a capture never outlives the flush
    assert rec.collect() == {}  # nothing captured: empty, no compute


def test_hook_flushes_train_metrics_at_log_cadence(monkeypatch):
    class _StubRecorder:
        def __init__(self) -> None:
            self.collect_calls = 0

        def collect(self):
            self.collect_calls += 1
            return {
                "g0_energy_per_atom_mae": torch.tensor([1.0, 10.0]),
                "omol/g0_forces_mae": torch.tensor([6.0, 2.0]),
                "opoly/g0_forces_mae": torch.tensor([0.0, 0.0]),  # a dataset absent from the batch
            }

    recorder = _StubRecorder()
    hook = _hook(log_interval=10, train_metrics=recorder)
    logged: list[tuple[dict, int]] = []
    monkeypatch.setattr(hook, "_log", lambda metrics, step: logged.append((metrics, step)))

    def ctx(step):
        return SimpleNamespace(
            step_count=step, batch=None, loss=None, losses=None, models=None, optimizers=[], validation=None
        )

    hook._on_batch(ctx(7))  # off cadence: no flush
    assert recorder.collect_calls == 0 and logged == []

    hook._on_batch(ctx(10))
    assert recorder.collect_calls == 1
    metrics, step = logged[-1]
    assert step == 10
    # total / numel under the train/ prefix; a key with numel 0 is dropped.
    assert metrics["train/g0_energy_per_atom_mae"] == 0.1
    assert metrics["train/omol/g0_forces_mae"] == 3.0
    assert "train/opoly/g0_forces_mae" not in metrics
