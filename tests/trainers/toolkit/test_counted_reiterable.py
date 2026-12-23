# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CountedReiterable``: the eval-only pass logs the frames / atoms it scored (padded batch slots, ``natoms == 0``, are not frames) and re-iterates."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from chi.trainers.toolkit.stream import CountedReiterable


def _batch(*natoms):
    return SimpleNamespace(natoms=torch.tensor(natoms))


def test_counts_frames_and_atoms_per_pass_and_ignores_padding(caplog):
    loader = [_batch(3, 5, 0), _batch(2, 0, 0)]
    cr = CountedReiterable(loader, tag="eval-only")
    assert len(cr) == 2
    with caplog.at_level(logging.INFO, logger="chi.trainers.toolkit.stream"):
        assert len(list(cr)) == 2 and len(list(cr)) == 2  # re-iterable
    lines = [r.getMessage() for r in caplog.records if "val pass" in r.getMessage()]
    assert lines == ["val pass [rank 0] eval-only: frames=3 atoms=10"] * 2


def test_a_batch_without_natoms_does_not_break_the_pass(caplog):
    cr = CountedReiterable([SimpleNamespace()])
    with caplog.at_level(logging.INFO, logger="chi.trainers.toolkit.stream"):
        assert len(list(cr)) == 1
    assert any("frames=0 atoms=0" in r.getMessage() for r in caplog.records)
