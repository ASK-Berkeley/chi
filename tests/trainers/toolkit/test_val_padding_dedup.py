# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Full-validation wrap-padding dedup: sampler flags -> accumulators skip.

The val sampler (``drop_last=False``) pads every rank to ``ceil(num_global/W)``
batches by repeating the epoch's FIRST batches, double-counting up to ``W-1``.
``_PaddingMarkedLoader`` flags ``meta["is_padding_duplicate"]`` on the repeats
and the validation-metrics accumulator excludes them — while every rank keeps an
EQUAL batch count and the duplicate still contributes its KEY grid (the
drain-side all-reduce needs DP-identical key sets).
"""

from __future__ import annotations

import math

import torch

import chi.trainers.toolkit.metrics as metrics_mod
from chi.data.batch_sampler import ToolkitBatchSampler
from chi.data.microbatch import _PaddingMarkedLoader
from chi.trainers.toolkit.metrics import ValidationMetricsAccumulator


class _MetadataOnlyDataset:
    def __init__(self, natoms):
        self.natoms = list(natoms)

    def __len__(self):
        return len(self.natoms)

    def get_metadata(self, attr, idx):
        assert attr == "natoms"
        return [self.natoms[i] for i in idx]


class _FakeBatch:
    """Minimal batch: identity + the Python-only ``meta`` sidecar."""

    def __init__(self, indices):
        self.indices = list(indices)
        self.meta = {}


def _rank_sampler(num_batches, *, rank, world, **kwargs):
    sampler = ToolkitBatchSampler(
        _MetadataOnlyDataset([2] * num_batches),
        max_atoms_per_rank=2,
        max_atoms_per_pack=2,
        num_replicas=world,
        rank=rank,
        shuffle=False,
        **kwargs,
    )
    sampler.set_epoch_and_start_iteration(0, 0)
    return sampler


def test_marking_loader_flags_wrap_duplicates_world2():
    """World=2 projection over an odd batch count: exactly one duplicate,
    flagged on the padded rank; unflagged batches cover the epoch once."""
    num_batches, world = 5, 2
    per_rank = math.ceil(num_batches / world)
    unflagged, flagged = [], []
    for rank in range(world):
        sampler = _rank_sampler(num_batches, rank=rank, world=world)
        batches = [_FakeBatch(indices) for indices in sampler]
        marked = list(_PaddingMarkedLoader(batches, sampler))
        assert len(marked) == per_rank  # equal per-rank counts preserved
        for batch in marked:
            (flagged if batch.meta.get("is_padding_duplicate") else unflagged).append(batch)
    assert len(flagged) == 1  # W - (num_batches % W) = 1 wrap duplicate
    assert sorted(idx for b in unflagged for idx in b.indices) == list(range(num_batches))
    # The duplicate repeats the epoch's FIRST batch (the old double-count bias).
    assert flagged[0].indices == [0]


def test_marking_loader_no_flags_when_counts_divide():
    world = 2
    for rank in range(world):
        sampler = _rank_sampler(6, rank=rank, world=world)
        batches = [_FakeBatch(indices) for indices in sampler]
        marked = list(_PaddingMarkedLoader(batches, sampler))
        assert not any(b.meta.get("is_padding_duplicate") for b in marked)


def test_marking_loader_reiterates_fresh():
    # The toolkit's ValidationConfig requires a re-iterable; each pass must
    # flag the same positions.
    sampler = _rank_sampler(5, rank=1, world=2)
    batches = [_FakeBatch(indices) for indices in sampler]
    loader = _PaddingMarkedLoader(batches, sampler)
    assert len(loader) == len(batches)
    first = [b.meta.get("is_padding_duplicate", False) for b in loader]
    second = [b.meta.get("is_padding_duplicate", False) for b in loader]
    assert first == second == [False, False, True]


# ---------------------------------------------------------------------------
# ValidationMetricsAccumulator
# ---------------------------------------------------------------------------


def test_val_metrics_accumulator_excludes_padding_duplicates(monkeypatch):
    monkeypatch.setattr(
        metrics_mod,
        "collect_default_metric_tensors",
        lambda model, predictions, batch, **kw: {"t_mae": torch.tensor([3.0, 2.0])},
    )
    acc = ValidationMetricsAccumulator(model=object())
    real, dup = _FakeBatch([0]), _FakeBatch([0])
    dup.meta["is_padding_duplicate"] = True
    acc(batch=real, predictions=None)
    acc(batch=dup, predictions=None)
    sums = acc.drain()
    # The duplicate contributed nothing: totals reflect the real batch only.
    assert sums["t_mae"].tolist() == [3.0, 2.0]


def test_val_metrics_accumulator_keeps_key_grid_on_all_padding_rank(monkeypatch):
    """A rank whose whole pass is padding still registers every key (zeros) —
    the drain-side stacked all-reduce needs DP-identical key sets."""
    monkeypatch.setattr(
        metrics_mod,
        "collect_default_metric_tensors",
        lambda model, predictions, batch, **kw: {"t_mae": torch.tensor([3.0, 2.0])},
    )
    acc = ValidationMetricsAccumulator(model=object())
    dup = _FakeBatch([0])
    dup.meta["is_padding_duplicate"] = True
    acc(batch=dup, predictions=None)
    sums = acc.drain()
    assert set(sums) == {"t_mae"}
    assert sums["t_mae"].tolist() == [0.0, 0.0]


def test_val_metrics_accumulator_counts_dropped_samples_once(monkeypatch):
    """``val/packing_samples_dropped``: the collate's overflow drops, wrap duplicates not double-counted."""
    monkeypatch.setattr(
        metrics_mod,
        "collect_default_metric_tensors",
        lambda model, predictions, batch, **kw: {"t_mae": torch.tensor([3.0, 2.0])},
    )
    acc = ValidationMetricsAccumulator(model=object())
    real, dup, clean = _FakeBatch([0]), _FakeBatch([0]), _FakeBatch([1])
    real.meta["num_samples_dropped"] = 3
    dup.meta.update(num_samples_dropped=3, is_padding_duplicate=True)
    for batch in (real, dup, clean):
        acc(batch=batch, predictions=None)
    assert acc.drain_dropped() == 3
    assert acc.drain_dropped() == 0
