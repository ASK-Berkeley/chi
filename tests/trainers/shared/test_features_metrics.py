# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``collect_default_metric_tensors`` / task-list cache (chi.trainers.shared.features)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

import chi.config.runconfig as runconfig
import chi.trainers.shared.features as features
from chi.trainers.shared.features import (
    _metric_tasks_from_supervision,
    collect_default_metric_tensors,
)
from chi.trainers.toolkit.metrics_core import Metrics


def _make_run_cfg(*, enabled: bool = True, names: list[str] | None = None):
    return OmegaConf.create(
        {
            "training": {
                "hooks": {
                    "metrics": {
                        "enabled": enabled,
                        "names": names if names is not None else ["mae", "rmse"],
                        "dataset_name": None,
                    }
                }
            },
            "supervision": {
                "groups": [
                    {
                        "name": "g0",
                        "datasets": ["ds_a"],
                        "outputs": {
                            "energy": {
                                "task": "g0_energy",
                                "property": "energy",
                                "level": "system",
                                "metrics": ["mae"],
                            },
                            "forces": {
                                "task": "g0_forces",
                                "property": "forces",
                                "level": "atom",
                                # empty -> falls back to hooks.metrics.names
                                "metrics": [],
                            },
                        },
                    }
                ]
            },
        }
    )


@pytest.fixture
def active_cfg():
    cfg = _make_run_cfg()
    old = runconfig._ACTIVE_RUN_CONFIG
    old_cache = features._TASK_CACHE
    runconfig.set_active_run_config(cfg)
    features._TASK_CACHE = None
    yield cfg
    runconfig._ACTIVE_RUN_CONFIG = old
    features._TASK_CACHE = old_cache


class _FakeModel(torch.nn.Module):
    """Returns fixed ``Metrics`` per task; counts ``compute_metrics`` calls."""

    def __init__(self, per_task: dict[str, dict[str, Metrics]]) -> None:
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.per_task = per_task
        self.calls = 0

    def compute_metrics(self, task: Any, predictions: Any, batch: Any, dataset_name: Any = None) -> dict[str, Metrics]:
        self.calls += 1
        return self.per_task[task.name]


def test_task_list_is_cached_per_config_and_names(active_cfg):
    tasks = _metric_tasks_from_supervision(["mae", "rmse"])
    assert [t.name for t in tasks] == ["g0_energy", "g0_forces"]
    assert tasks[0].metrics == ["mae"]  # per-output YAML wins
    assert tasks[1].metrics == ["mae", "rmse"]  # fallback to hook names
    # Same config + names -> the cached list object, no re-derivation.
    assert _metric_tasks_from_supervision(["mae", "rmse"]) is tasks
    # Different fallback names -> rebuilt.
    assert _metric_tasks_from_supervision(["mae"]) is not tasks
    # Swapping the active config invalidates the cache.
    runconfig.set_active_run_config(_make_run_cfg())
    assert _metric_tasks_from_supervision(["mae", "rmse"]) is not tasks


def test_collect_packs_total_numel_pairs(active_cfg):
    model = _FakeModel(
        {
            "g0_energy": {"mae": Metrics(metric=1.5, total=3.0, numel=2)},
            "g0_forces": {
                "mae": Metrics(metric=2.0, total=8.0, numel=4),
                "rmse": Metrics(metric=0.5, total=2.0, numel=4),
            },
        }
    )
    predictions = {"g0_energy": object(), "g0_forces": object()}
    out = collect_default_metric_tensors(model, predictions, batch=None)
    assert set(out) == {"g0_energy_mae", "g0_forces_mae", "g0_forces_rmse"}
    for value in out.values():
        assert value.dtype == torch.float32 and value.shape == (2,)
    assert out["g0_energy_mae"].tolist() == [3.0, 2.0]
    assert out["g0_forces_mae"].tolist() == [8.0, 4.0]
    assert out["g0_forces_rmse"].tolist() == [2.0, 4.0]
    # Values are views into one packed buffer; summing (the consumer
    # contract) must not alias across keys.
    summed = out["g0_energy_mae"] + out["g0_forces_mae"]
    assert summed.tolist() == [11.0, 6.0]
    assert out["g0_energy_mae"].tolist() == [3.0, 2.0]


def test_collect_skips_tasks_without_predictions(active_cfg):
    model = _FakeModel({"g0_energy": {"mae": Metrics(metric=1.0, total=1.0, numel=1)}})
    out = collect_default_metric_tensors(model, {"g0_energy": object()}, batch=None)
    assert set(out) == {"g0_energy_mae"}
    assert model.calls == 1
    assert collect_default_metric_tensors(model, {}, batch=None) == {}


def test_collect_disabled_or_no_names_returns_empty(active_cfg):
    model = _FakeModel({})
    active_cfg.training.hooks.metrics.enabled = False
    assert collect_default_metric_tensors(model, {"x": object()}, batch=None) == {}
    active_cfg.training.hooks.metrics.enabled = True
    active_cfg.training.hooks.metrics.names = ["  "]
    assert collect_default_metric_tensors(model, {"x": object()}, batch=None) == {}


def test_collect_installs_fresh_denorm_cache_per_pass(active_cfg):
    """Each collect pass is one batch: the per-batch denorm memo sidecar is
    installed FRESH so a reused predictions dict can never carry a stale
    entry across batches."""
    model = _FakeModel({"g0_energy": {"mae": Metrics(metric=1.0, total=1.0, numel=1)}})
    predictions = {"g0_energy": object(), "__denorm_cache__": {"stale": object()}}
    collect_default_metric_tensors(model, predictions, batch=None)
    assert predictions["__denorm_cache__"] == {}


def _make_real_task_cfg():
    """Run config whose supervision matches the tiny stacked model's tasks."""
    return OmegaConf.create(
        {
            "training": {
                "hooks": {
                    "metrics": {
                        "enabled": True,
                        "names": ["mae"],
                        "dataset_name": None,
                    }
                }
            },
            "supervision": {
                "groups": [
                    {
                        "name": "g0",
                        "datasets": ["omol"],
                        "outputs": {
                            "energy": {
                                "task": "energy",
                                "property": "energy",
                                "level": "system",
                                "metrics": ["mae"],
                            },
                            "forces": {
                                "task": "forces",
                                "property": "forces",
                                "level": "atom",
                                "metrics": ["mae"],
                            },
                        },
                    }
                ]
            },
        }
    )


def test_collect_denormalizes_once_per_group_on_the_real_path(active_cfg, monkeypatch):
    """End-to-end through a real model: the aggregate + per-dataset metric
    grid (4 ``model.compute_metrics`` calls here) runs the group-wide
    ``denormalize`` exactly once per batch, with results unchanged."""
    from tests.conftest import (
        make_synthetic_atomicdata,
        make_tiny_stacked_heads,
        make_tiny_train_model,
        pack_synthetic_samples,
    )

    runconfig.set_active_run_config(_make_real_task_cfg())
    features._TASK_CACHE = None

    model = make_tiny_train_model(
        heads=make_tiny_stacked_heads(dataset_keys=("omol",)),
        dataset_list=["omol"],
        num_datasets_for_embedding=1,
    )
    samples = [make_synthetic_atomicdata(n, seed=i) for i, n in enumerate((3, 4, 2))]
    batch = pack_synthetic_samples(samples, dataset_name="omol")
    predictions = model(batch)

    StackedHeadGroup = type(model.potential.heads["ef_stack"])  # the network's own head-group class
    calls = {"n": 0}
    orig = StackedHeadGroup.denormalize

    def counting(self, stacked, b):
        calls["n"] += 1
        return orig(self, stacked, b)

    monkeypatch.setattr(StackedHeadGroup, "denormalize", counting)

    out = collect_default_metric_tensors(model, predictions, batch)
    assert set(out) == {
        "energy_mae",
        "omol/energy_mae",
        "forces_mae",
        "omol/forces_mae",
    }
    assert calls["n"] == 1

    # A second pass (new batch in production; same tensors here) recomputes
    # into a fresh memo and reproduces the same values.
    first = {k: v.tolist() for k, v in out.items()}
    out2 = collect_default_metric_tensors(model, predictions, batch)
    assert calls["n"] == 2
    assert {k: v.tolist() for k, v in out2.items()} == first
