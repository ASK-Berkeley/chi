# SPDX-License-Identifier: Apache-2.0
"""The training loop's non-finite prediction guard: the per-task counts the train forward takes before the loss's ``nan_to_num``,
their device-side accumulation, the log, and the stop after ``max_consecutive`` consecutive batches (CPU, torch path)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from chi.trainers.toolkit import nonfinite
from chi.trainers.toolkit.hooks.nonfinite_hook import NonFinitePredictionHook
from chi.trainers.toolkit.nonfinite import NONFINITE_KEY
from chi.trainers.toolkit.stacked_loss import BatchedLoss
from chi.trainers.toolkit.training_fn import chi_training_fn
from tests.finetune._tiny import gradient_heads, slot, synthetic_batch, tiny_config, tiny_train_model


def _batch():
    return synthetic_batch(
        0, "ds", targets={"t_energy": torch.tensor([-1.0, -2.0]), "t_forces": torch.zeros(1, 16, 3)}
    )


def _model():
    return tiny_train_model(tiny_config(gradient_heads([slot("t", "ds")]), ["ds"]), seed=0)


def test_the_count_is_supervised_entries_only_and_any_component():
    pred = torch.tensor([[[0.0, 1.0, 2.0], [float("nan"), 0.0, 0.0], [0.0, float("inf"), 0.0], [float("nan")] * 3]])
    mask = torch.tensor([[True, True, True, False]])  # the last entry is not supervised: its NaN is not counted
    assert BatchedLoss.nonfinite_count(pred, mask).tolist() == [2]
    e = torch.tensor([[1.0, float("nan")], [float("nan"), 2.0]])
    assert BatchedLoss.nonfinite_count(e, torch.tensor([[True, True], [False, True]])).tolist() == [1, 0]


def test_the_train_forward_counts_zero_on_a_clean_batch_and_counts_a_nan_prediction():
    model = _model()
    clean = model(_batch(), mode="train")[NONFINITE_KEY]
    assert sorted(clean) == ["t_energy", "t_forces"] and all(int(v) == 0 for v in clean.values())
    with torch.no_grad():  # a NaN weight: every prediction of the slot is NaN, and the loss zeroes it
        next(p for n, p in model.named_parameters() if n.endswith("weight") and "heads" not in n).fill_(float("nan"))
    out = model(_batch(), mode="train")
    counts = out[NONFINITE_KEY]
    assert int(counts["t_energy"]) == 2 and int(counts["t_forces"]) == 9, counts  # 2 samples, 4 + 5 supervised atoms
    assert all(float(v) == 0.0 for v in out["loss"].values()), out[
        "loss"
    ]  # the hole the guard closes: a silent zero loss


def test_the_training_fn_hands_the_counts_to_the_guard():
    counts = {"e": torch.tensor(3)}

    class FakeModel:
        def __call__(self, batch, mode="inference"):
            return {"loss": {"e": torch.tensor(0.0)}, NONFINITE_KEY: counts}

    nonfinite.take()
    chi_training_fn(FakeModel(), SimpleNamespace(cell=torch.eye(3).unsqueeze(0)))
    assert nonfinite.take() == counts and nonfinite.take() is None  # taken once


def _ctx(batch_count: int, step: int | None = None):
    return SimpleNamespace(batch_count=batch_count, step_count=batch_count if step is None else step)


def _feed(hook, per_batch: list[dict[str, float]], start: int = 1):
    for i, counts in enumerate(per_batch, start=start):
        nonfinite.record({NONFINITE_KEY: {k: torch.tensor(v, dtype=torch.int64) for k, v in counts.items()}})
        hook(_ctx(i), None)


def test_a_nan_is_logged_and_the_run_stops_after_max_consecutive(caplog):
    hook = NonFinitePredictionHook(max_consecutive=3, log_interval=2)
    with caplog.at_level(logging.WARNING, logger="chi.trainers.toolkit.hooks.nonfinite_hook"):
        _feed(hook, [{"a": 0, "b": 0}, {"a": 1, "b": 0}])  # log at batch 2: one bad batch, run 1
    assert (
        "non-finite predictions on supervised entries in the last 2 batches" in caplog.text and "'a': 1" in caplog.text
    )
    _feed(hook, [{"a": 0, "b": 2}], start=3)  # run 2 (carried across the drain), no log at batch 3
    with pytest.raises(RuntimeError, match="non-finite predictions on supervised entries in 3 consecutive batches"):
        _feed(hook, [{"a": 0, "b": 5}], start=4)  # run 3 = max_consecutive, read at the log boundary (batch 4)


def test_a_clean_batch_breaks_the_run():
    hook = NonFinitePredictionHook(max_consecutive=2, log_interval=1)
    _feed(hook, [{"a": 1}, {"a": 0}, {"a": 1}, {"a": 0}])  # never two in a row: no stop


class _HostReads:
    """Counts host reads of tensor values (tolist / item / bool / int / float): the per-step sync a guard must not add."""

    NAMES = ("tolist", "item", "__bool__", "__int__", "__float__")

    def __init__(self, monkeypatch):
        self.n = 0
        for name in self.NAMES:
            orig = getattr(torch.Tensor, name)

            def wrapped(t, *a, _orig=orig, **k):
                self.n += 1
                return _orig(t, *a, **k)

            monkeypatch.setattr(torch.Tensor, name, wrapped)


def test_a_clean_run_reports_zero_and_reads_the_host_only_at_the_log_interval(monkeypatch, caplog):
    hook = NonFinitePredictionHook(max_consecutive=2, log_interval=5)
    counts = [{"a": 0, "b": 0}] * 4
    reads = _HostReads(monkeypatch)
    _feed(hook, counts)  # batches 1-4: not a log step
    assert reads.n == 0  # no host read of any tensor between log steps
    with caplog.at_level(logging.WARNING, logger="chi.trainers.toolkit.hooks.nonfinite_hook"):
        _feed(hook, [{"a": 0, "b": 0}], start=5)  # the log step: one read (tolist), nothing logged, no stop
    assert reads.n == 1 and "non-finite" not in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_clean_run_adds_no_cuda_sync_between_log_steps():
    hook = NonFinitePredictionHook(max_consecutive=2, log_interval=100)
    dev = torch.device("cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        for i in range(1, 10):
            nonfinite.record({NONFINITE_KEY: {"a": torch.zeros((), dtype=torch.int64, device=dev)}})
            hook(_ctx(i), None)
    finally:
        torch.cuda.set_sync_debug_mode("default")
