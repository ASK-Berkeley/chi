# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeviceGradSpikeSkipper decides exactly like GradientSpikeSkipper's gradient arm."""

from __future__ import annotations

import math

import pytest
import torch

from chi.trainers.shared.features import DeviceGradSpikeSkipper, GradientSpikeSkipper


def _run_both(
    norms: list[float],
    *,
    window: int,
    factor: float,
    skip_steps: int,
    max_consecutive: int,
    losses: list[float | None] | None = None,
    loss_factor: float | None = None,
    loss_window: int | None = None,
    loss_skip_steps: int | None = None,
    force_skip_at: tuple[int, ...] = (),
):
    kw = {
        "force_skip_at": force_skip_at,
        "window": window,
        "factor": factor,
        "skip_steps": skip_steps,
        "max_consecutive": max_consecutive,
        "loss_factor": loss_factor,
        "loss_window": loss_window,
        "loss_skip_steps": loss_skip_steps,
    }
    host = GradientSpikeSkipper(**kw)
    dev = DeviceGradSpikeSkipper(device="cpu", **kw)
    host_skips: list[bool] = []
    dev_skips: list[bool] = []
    killed_at = None
    for step, value in enumerate(norms):
        loss = losses[step] if losses is not None else None
        try:
            skipped, _ = host.check(value, loss, step)
        except RuntimeError:
            killed_at = step
            break
        host_skips.append(skipped)
        loss_t = None if loss is None else torch.tensor([loss], dtype=torch.float32)
        flag = dev.check(torch.tensor([value], dtype=torch.float32), loss_t, step)
        dev_skips.append(bool(flag.item() > 0.5))
        # The device kill is read one step late by the trainer; the counter itself must agree.
        assert int(dev.consecutive.item()) == host.consecutive
    return host, dev, host_skips, dev_skips, killed_at


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_sequence_with_spikes_and_nans(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    base = (torch.rand(400, generator=g) * 0.5 + 0.75).tolist()
    # inject spikes and a non-finite value after the warm-up
    for i in (120, 121, 250, 333):
        base[i] *= 50.0
    base[300] = math.nan
    base[301] = math.inf
    host, dev, host_skips, dev_skips, killed_at = _run_both(
        base, window=20, factor=5.0, skip_steps=50, max_consecutive=100
    )
    assert killed_at is None
    assert dev_skips == host_skips
    assert sum(dev_skips) >= 6
    # Histories hold the same last-``window`` clean values (device ring vs host list).
    hist = dev.history.tolist()
    idx = int(dev.write_idx.item())
    ring_in_order = hist[idx:] + hist[:idx]
    assert torch.allclose(torch.tensor(ring_in_order), torch.tensor(host.grad_history), atol=1e-6)


def test_warmup_and_window_gate_match() -> None:
    # Huge values before skip_steps / before the window fills are NOT skips (and, as in the
    # host skipper, they enter the history); a huge value once armed and full is.
    norms = [1.0] * 3 + [100.0] + [1.0] * 4 + [100.0] + [1.0] * 20 + [100.0]
    _, _, host_skips, dev_skips, killed_at = _run_both(norms, window=10, factor=3.0, skip_steps=8, max_consecutive=5)
    assert killed_at is None
    assert dev_skips == host_skips
    assert host_skips[3] is False  # before skip_steps
    assert host_skips[8] is False  # step >= skip_steps but only 8 values held (< window)
    assert host_skips[-1] is True


def test_consecutive_counter_reaches_kill_threshold() -> None:
    norms = [1.0] * 12 + [100.0] * 4
    host, dev, host_skips, dev_skips, killed_at = _run_both(
        norms, window=10, factor=3.0, skip_steps=0, max_consecutive=3
    )
    # host raised on its 3rd consecutive spike (step 14); the device counter is at 3 there too
    assert killed_at == 14
    assert dev_skips == host_skips
    flag = dev.check(torch.tensor([100.0]), None, 14)
    assert flag.item() == 1.0
    assert int(dev.consecutive.item()) == 3 >= dev.max_consecutive


def test_state_dict_roundtrip() -> None:
    dev = DeviceGradSpikeSkipper(window=4, factor=2.0, skip_steps=0, max_consecutive=3, device="cpu")
    for v in (1.0, 1.1, 0.9, 1.05, 1.0, 1.2):
        dev.check(torch.tensor([v]), None, 0)
    other = DeviceGradSpikeSkipper(window=4, factor=2.0, skip_steps=0, max_consecutive=3, device="cpu")
    other.load_state_dict(dev.state_dict())
    assert torch.equal(other.history, dev.history)
    assert int(other.count.item()) == 4 and int(other.write_idx.item()) == int(dev.write_idx.item())


@pytest.mark.parametrize("seed", [3, 4])
def test_loss_arm_parity(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    n = 300
    norms = (torch.rand(n, generator=g) * 0.5 + 0.75).tolist()
    losses: list[float | None] = (torch.rand(n, generator=g) * 0.2 + 2.0).tolist()
    # loss spikes, a loss NaN, a grad spike, and steps with no loss recorded
    for i in (90, 91, 200):
        losses[i] *= 30.0
    losses[150] = math.nan
    norms[220] *= 40.0
    losses[240] = None
    losses[241] = None
    host, dev, host_skips, dev_skips, killed_at = _run_both(
        norms,
        window=20,
        factor=5.0,
        skip_steps=30,
        max_consecutive=100,
        losses=losses,
        loss_factor=4.0,
        loss_window=15,
        loss_skip_steps=40,
    )
    assert killed_at is None
    assert dev_skips == host_skips
    assert sum(dev_skips) >= 5
    hist = dev.loss_history.tolist()
    idx = int(dev.loss_write_idx.item())
    ring_in_order = hist[idx:] + hist[:idx]
    assert torch.allclose(torch.tensor(ring_in_order), torch.tensor(host.loss_history), atol=1e-5)


@pytest.mark.parametrize("seed", [0, 1])
def test_forced_skips_are_identical_on_both(seed: int) -> None:
    """``force_skip_at``: a listed step is a skip on both skippers whatever its norm, the forced value never
    enters the history, and the streak counts it -- the deterministic injection the parity A/Bs use."""
    g = torch.Generator().manual_seed(seed)
    norms = (torch.rand(60, generator=g) * 0.5 + 0.75).tolist()
    forced = (12, 13, 40)
    host, dev, host_skips, dev_skips, killed_at = _run_both(
        norms, window=8, factor=10.0, skip_steps=0, max_consecutive=5, force_skip_at=forced
    )
    assert killed_at is None and host_skips == dev_skips
    assert [i for i, x in enumerate(host_skips) if x] == list(forced)
    assert sorted(dev.history.tolist()) == pytest.approx(sorted(host.grad_history))


def test_forced_skips_count_toward_max_consecutive() -> None:
    norms = [1.0] * 10
    *_, killed_at = _run_both(norms, window=2, factor=10.0, skip_steps=0, max_consecutive=3, force_skip_at=(4, 5, 6))
    assert killed_at == 6
