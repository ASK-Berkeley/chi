# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merged gradient + loss spike skipper (chi.trainers.mcore.training_features)."""

from __future__ import annotations

import pytest

from chi.trainers.shared.features import GradientSpikeSkipper


def _fill_grad(skipper: GradientSpikeSkipper, value: float, n: int, *, loss: float | None = None) -> None:
    for _ in range(n):
        skipped, _ = skipper.check(value, loss, step=10_000)
        assert not skipped


def test_grad_spike_skips_then_kills_after_max_consecutive():
    skipper = GradientSpikeSkipper(window=3, factor=2.0, skip_steps=0, max_consecutive=3)
    _fill_grad(skipper, 1.0, 3)
    # avg ~= 1.0; 10 > 1*2 -> spike (consecutive 1, 2), 3rd consecutive -> kill.
    skipped, msg = skipper.check(10.0, None, step=10_000)
    assert skipped and "gradient spike" in msg
    skipped, _ = skipper.check(10.0, None, step=10_000)
    assert skipped
    with pytest.raises(RuntimeError, match="consecutive spikes"):
        skipper.check(10.0, None, step=10_000)


def test_non_spike_resets_consecutive_streak():
    skipper = GradientSpikeSkipper(window=3, factor=2.0, skip_steps=0, max_consecutive=2)
    _fill_grad(skipper, 1.0, 3)
    assert skipper.check(10.0, None, step=10_000)[0]  # consecutive 1
    # A normal step resets the streak so the next spike does not immediately kill.
    assert not skipper.check(1.0, None, step=10_000)[0]
    assert skipper.consecutive == 0
    assert skipper.check(10.0, None, step=10_000)[0]  # consecutive 1 again, no raise


def test_loss_arm_skips_independently_of_grad():
    # factor huge => grad arm never fires; loss arm fires on loss > avg*loss_factor.
    skipper = GradientSpikeSkipper(
        window=100,
        factor=1.0e9,
        skip_steps=0,
        max_consecutive=5,
        loss_factor=2.0,
        loss_window=3,
        loss_skip_steps=0,
    )
    _fill_grad(skipper, 1.0, 3, loss=1.0)
    skipped, msg = skipper.check(1.0, 10.0, step=10_000)
    assert skipped and "loss spike" in msg


def test_loss_arm_disabled_ignores_loss():
    skipper = GradientSpikeSkipper(window=3, factor=2.0, skip_steps=0, max_consecutive=10)
    _fill_grad(skipper, 1.0, 3, loss=1.0)
    skipped, _ = skipper.check(1.0, 1.0e9, step=10_000)  # huge loss, but loss arm off
    assert not skipped


def test_non_finite_grad_always_skips():
    skipper = GradientSpikeSkipper(window=3, factor=2.0, skip_steps=0, max_consecutive=10)
    skipped, msg = skipper.check(float("inf"), None, step=0)
    assert skipped and "non-finite" in msg
    skipped, msg = skipper.check(float("nan"), None, step=0)
    assert skipped


def test_non_finite_loss_treated_as_spike():
    skipper = GradientSpikeSkipper(
        window=100, factor=1.0e9, skip_steps=0, max_consecutive=10, loss_factor=4.0, loss_window=2, loss_skip_steps=0
    )
    _fill_grad(skipper, 1.0, 2, loss=1.0)
    skipped, msg = skipper.check(1.0, float("inf"), step=0)
    assert skipped and "non-finite" in msg


def test_warmup_suppresses_grad_spike_until_skip_steps():
    skipper = GradientSpikeSkipper(window=3, factor=2.0, skip_steps=100, max_consecutive=5)
    # Even a huge grad norm before skip_steps is recorded, not skipped.
    for _ in range(5):
        assert not skipper.check(1.0, None, step=10)[0]
    assert not skipper.check(100.0, None, step=10)[0]  # step < skip_steps -> no spike


def test_rejects_nonpositive_loss_factor():
    with pytest.raises(ValueError, match="loss_factor"):
        GradientSpikeSkipper(window=3, factor=2.0, skip_steps=0, max_consecutive=5, loss_factor=0.0)
