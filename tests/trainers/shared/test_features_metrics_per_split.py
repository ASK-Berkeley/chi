# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-split metric keying in ``collect_default_metric_tensors`` + DP symmetry.

With ``metrics.per_split`` on AND a batch carrying the ``eval_group`` sidecar,
metrics key by ``{dataset}_{split}/{task}_{metric}`` over the config-derived
eval-group grid (``task_eval_groups``), so every rank emits the same key set
regardless of its batch's eval_groups. Off, the aggregate ``{task}_{metric}``
keys are byte-identical to before.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

import chi.config.runconfig as runconfig
import chi.trainers.shared.features as features
from chi.trainers.shared.features import collect_default_metric_tensors, task_eval_groups
from chi.trainers.toolkit.metrics_core import Metrics


def _make_run_cfg(*, per_split: bool, val_entries: list[dict], datasets: list[str]):
    return OmegaConf.create(
        {
            "data": {
                "val": {"sampling": {"type": "explicit", "entries": val_entries}},
            },
            "training": {
                "hooks": {
                    "metrics": {
                        "enabled": True,
                        "names": ["mae"],
                        "dataset_name": None,
                        "per_split": per_split,
                    }
                }
            },
            "supervision": {
                "groups": [
                    {
                        "name": "g0",
                        "datasets": datasets,
                        "outputs": {
                            "energy": {
                                "task": "g0_energy",
                                "property": "energy",
                                "level": "system",
                                "metrics": ["mae"],
                            },
                        },
                    }
                ]
            },
        }
    )


def _activate(cfg):
    """Install ``cfg`` as the active config and reset the feature caches."""
    runconfig.set_active_run_config(cfg)
    features._TASK_CACHE = None
    features._EVAL_GROUP_CACHE = None


@pytest.fixture
def restore_active_config():
    old = runconfig._ACTIVE_RUN_CONFIG
    old_task_cache = features._TASK_CACHE
    old_eval_cache = features._EVAL_GROUP_CACHE
    yield
    runconfig._ACTIVE_RUN_CONFIG = old
    features._TASK_CACHE = old_task_cache
    features._EVAL_GROUP_CACHE = old_eval_cache


class _FakeBatch:
    """Carries only the ``eval_group`` sidecar the per-split branch reads."""

    def __init__(self, eval_group: list[str] | None) -> None:
        self.eval_group = eval_group


class _PerGroupModel(torch.nn.Module):
    """Returns per-eval_group ``Metrics``; absent groups return numel==0
    (mirroring ``compute_metrics``' empty-output early return)."""

    def __init__(self, per_group: dict[str, dict[str, Metrics]]) -> None:
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.per_group = per_group
        self.seen_eval_groups: list[str] = []

    def compute_metrics(
        self,
        task: Any,
        predictions: Any,
        batch: Any,
        dataset_name: Any = None,
        eval_group: Any = None,
    ) -> dict[str, Metrics]:
        self.seen_eval_groups.append(eval_group)
        return self.per_group.get(eval_group, {"mae": Metrics()})


# Two val splits of one base dataset; the comma label is "{dataset}_{split}".
_VAL_ENTRIES = [
    {"dataset": "omol", "split": "val_biomolecules"},
    {"dataset": "omol", "split": "val_metal_complexes"},
]
_LABEL_A = "omol_val_biomolecules"
_LABEL_B = "omol_val_metal_complexes"


def test_per_split_keys_use_legacy_comma_format(restore_active_config):
    cfg = _make_run_cfg(per_split=True, val_entries=_VAL_ENTRIES, datasets=["omol"])
    _activate(cfg)

    # The config-derived grid is both splits, regardless of the batch.
    tasks = features._metric_tasks_from_supervision(["mae"])
    assert task_eval_groups(tasks[0]) == [_LABEL_A, _LABEL_B]

    model = _PerGroupModel(
        {
            _LABEL_A: {"mae": Metrics(metric=1.5, total=3.0, numel=2)},
            _LABEL_B: {"mae": Metrics(metric=2.0, total=8.0, numel=4)},
        }
    )
    predictions = {"g0_energy": object()}
    batch = _FakeBatch(eval_group=[_LABEL_A, _LABEL_B])

    out = collect_default_metric_tensors(model, predictions, batch)

    # multi-process-trainer-parity per-dataset key shape: "{label}/{task}_{metric}" (label = eval group).
    assert set(out) == {
        f"{_LABEL_A}/g0_energy_mae",
        f"{_LABEL_B}/g0_energy_mae",
    }
    assert out[f"{_LABEL_A}/g0_energy_mae"].tolist() == [3.0, 2.0]
    assert out[f"{_LABEL_B}/g0_energy_mae"].tolist() == [8.0, 4.0]
    # The eval-group set queried is the config grid, not derived from the batch.
    assert model.seen_eval_groups == [_LABEL_A, _LABEL_B]


def test_no_eval_group_falls_back_to_aggregate_keys(restore_active_config):
    """per_split on but the batch lacks ``eval_group`` (multi-process trainer reuses the stream
    but never sets per_split, and old batches have no label) -> aggregate keys,
    one ``dataset_name``-config compute_metrics call (no eval_group kwarg)."""
    cfg = _make_run_cfg(per_split=True, val_entries=_VAL_ENTRIES, datasets=["omol"])
    _activate(cfg)

    model = _PerGroupModel({None: {"mae": Metrics(metric=1.0, total=2.0, numel=2)}})
    predictions = {"g0_energy": object()}
    batch = _FakeBatch(eval_group=None)

    out = collect_default_metric_tensors(model, predictions, batch)

    assert set(out) == {"g0_energy_mae"}
    assert out["g0_energy_mae"].tolist() == [2.0, 2.0]
    # The aggregate branch never passes an eval_group.
    assert model.seen_eval_groups == [None]


def test_per_split_disabled_uses_aggregate_keys(restore_active_config):
    """per_split off (the default / mcore) -> aggregate keys even with a batch
    that carries eval_group. Byte-identical to the legacy path."""
    cfg = _make_run_cfg(per_split=False, val_entries=_VAL_ENTRIES, datasets=["omol"])
    _activate(cfg)

    model = _PerGroupModel({None: {"mae": Metrics(metric=1.0, total=5.0, numel=5)}})
    predictions = {"g0_energy": object()}
    batch = _FakeBatch(eval_group=[_LABEL_A])

    out = collect_default_metric_tensors(model, predictions, batch)

    assert set(out) == {"g0_energy_mae"}
    assert model.seen_eval_groups == [None]


def test_per_split_key_grid_is_config_derived_and_dp_symmetric(restore_active_config):
    """A batch missing one eval_group still yields the FULL key grid (zeros for
    the absent group), so two ranks all-reduce identical key sets."""
    cfg = _make_run_cfg(per_split=True, val_entries=_VAL_ENTRIES, datasets=["omol"])
    _activate(cfg)

    # This rank's batch only contains split A; split B contributes (0, 0).
    model = _PerGroupModel(
        {
            _LABEL_A: {"mae": Metrics(metric=1.5, total=3.0, numel=2)},
            _LABEL_B: {"mae": Metrics()},  # numel 0 -> absent on this rank
        }
    )
    predictions = {"g0_energy": object()}
    batch = _FakeBatch(eval_group=[_LABEL_A])

    out = collect_default_metric_tensors(model, predictions, batch)

    # Full grid present on every rank regardless of the batch contents.
    assert set(out) == {
        f"{_LABEL_A}/g0_energy_mae",
        f"{_LABEL_B}/g0_energy_mae",
    }
    # The absent group is a (0, 0) entry — it survives the SUM all-reduce and
    # drops only at numel == 0 downstream.
    assert out[f"{_LABEL_B}/g0_energy_mae"].tolist() == [0.0, 0.0]
    assert out[f"{_LABEL_A}/g0_energy_mae"].tolist() == [3.0, 2.0]


def test_task_eval_groups_filters_to_task_datasets(restore_active_config):
    """``task_eval_groups`` returns only the eval-groups whose base dataset is in
    the task's datasets (a multi-dataset val mixture)."""
    val_entries = [
        {"dataset": "omol", "split": "val_biomolecules"},
        {"dataset": "opoly", "split": "val"},
    ]
    cfg = _make_run_cfg(per_split=True, val_entries=val_entries, datasets=["omol"])
    _activate(cfg)

    tasks = features._metric_tasks_from_supervision(["mae"])
    # Only omol's eval-group, not opoly's (opoly isn't in g0.datasets).
    assert task_eval_groups(tasks[0]) == ["omol_val_biomolecules"]


def test_apply_per_sample_filter_pads_label_mask_to_sample_dim():
    """The per-sample label mask must align to the PADDED sample dimension.

    ``eval_group`` / ``dataset_name`` cover only real samples, but ``base`` and
    ``sample_id`` index the padded dim. Regression for the size mismatch (label
    len != padded sample_mask len) that crashed per-split validation on real
    padded batches.
    """
    from types import SimpleNamespace

    from chi.trainers.toolkit.metrics_core import _apply_per_sample_filter

    n_real, n_padded = 3, 8  # pack_batch pads 3 real samples out to 8 slots
    labels = ["a_val", "a_bio", "b_val"]  # one per REAL sample only
    batch = SimpleNamespace(
        sample_mask=torch.tensor([True] * n_real + [False] * (n_padded - n_real)),
        sample_id=torch.arange(n_padded),  # atom-level index space
    )

    # system-level: base over the padded dim; output aligns and selects "a_val"
    sys_task = SimpleNamespace(level="system", name="g0_energy")
    base = torch.ones(n_padded, dtype=torch.bool)
    mask = _apply_per_sample_filter(batch, sys_task, base, labels, "a_val")
    assert mask.shape == (n_padded,)
    assert mask.tolist() == [True, False, False, False, False, False, False, False]

    # atom-level: indexed through sample_id, still padded-safe
    atom_task = SimpleNamespace(level="atom", name="g0_forces")
    abase = torch.ones(n_padded, dtype=torch.bool)
    amask = _apply_per_sample_filter(batch, atom_task, abase, labels, "a_bio")
    assert amask.tolist() == [False, True, False, False, False, False, False, False]


def test_allow_per_split_false_forces_per_dataset_branch(restore_active_config):
    """Train batches carry train-split eval_group labels outside the val grid;
    the train-metrics recorder passes ``allow_per_split=False`` so the
    collector emits the aggregate + per-dataset (multi-process trainer train) keys instead of
    an empty per-split grid."""
    from types import SimpleNamespace

    cfg = _make_run_cfg(per_split=True, val_entries=_VAL_ENTRIES, datasets=["omol"])
    _activate(cfg)
    model = _PerGroupModel({None: {"mae": Metrics(metric=1.0, total=2.0, numel=2)}})
    predictions = {"g0_energy": object()}
    batch = SimpleNamespace(eval_group=["omol_train", "omol_train"], dataset_name=["omol", "omol"])

    out = collect_default_metric_tensors(model, predictions, batch, allow_per_split=False)
    assert "g0_energy_mae" in out  # aggregate
    assert "omol/g0_energy_mae" in out  # per-dataset (multi-process trainer train key shape)
    assert not any("omol_train" in k for k in out)  # no per-split leakage
