# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the Megatron interval-loss snapshot and key construction."""

from __future__ import annotations

import torch

from chi.trainers.mcore.mcore_logging import McoreLogger, _build_interval_loss_dict


def test_window_includes_current_and_does_not_mutate_accumulator() -> None:
    totals = {
        "advanced iterations": 2,
        "skipped iterations": 0,
        "nan iterations": 0,
        "energy": torch.tensor(6.0),
        "forces": torch.tensor(2.0),
        # Megatron's raw total is microbatch-averaged; it is intentionally not
        # equal to the sum of objective components.
        "loss": torch.tensor(2.0),
    }
    current = {
        "energy": torch.tensor(6.0),
        "forces": torch.tensor(4.0),
        "loss": torch.tensor(1.0),
    }

    window = _build_interval_loss_dict(current, totals, skipped_iter=0)
    assert window is not None
    assert set(window) == {"energy", "forces", "loss"}
    assert float(window["energy"]) == 4.0
    assert float(window["forces"]) == 2.0
    assert float(window["loss"]) == 1.0
    # The snapshot is independent and the source is unchanged for Megatron.
    window["energy"].add_(10.0)
    assert float(totals["energy"]) == 6.0
    assert float(current["energy"]) == 6.0


def test_skipped_current_is_excluded_from_numerator_and_denominator() -> None:
    totals = {
        "advanced iterations": 2,
        "energy": torch.tensor(6.0),
        "forces": torch.tensor(2.0),
        "loss": torch.tensor(2.0),
    }
    skipped = {
        "energy": torch.tensor(1_000.0),
        "forces": torch.tensor(1_000.0),
        "loss": torch.tensor(1_000.0),
    }
    window = _build_interval_loss_dict(skipped, totals, skipped_iter=1)
    assert window is not None
    assert float(window["energy"]) == 3.0
    assert float(window["forces"]) == 1.0
    assert float(window["loss"]) == 1.0


def test_empty_all_skipped_window_is_omitted() -> None:
    assert _build_interval_loss_dict({"loss": torch.tensor(float("nan"))}, {}, skipped_iter=1) is None


def test_interval_total_is_component_sum_not_megatron_raw_loss() -> None:
    logger = McoreLogger()
    interval = {
        "energy": torch.tensor(4.0),
        "forces": torch.tensor(2.0),
        # Simulate GA=4: raw loss is the per-microbatch mean and must not become
        # the cross-run objective scalar.
        "loss": torch.tensor(1.5),
    }
    out = logger._dp_average_losses(interval, base_key="train/loss_interval")
    assert out == {
        "train/loss_interval_energy": 4.0,
        "train/loss_interval_forces": 2.0,
        "train/loss_interval": 6.0,
    }
    # Default namespace remains byte-for-byte compatible with the existing key
    # family; introducing the interval metric must not rename train/loss.
    assert logger._dp_average_losses(interval) == {
        "train/loss_energy": 4.0,
        "train/loss_forces": 2.0,
        "train/loss": 6.0,
    }


def main() -> None:
    test_window_includes_current_and_does_not_mutate_accumulator()
    test_skipped_current_is_excluded_from_numerator_and_denominator()
    test_empty_all_skipped_window_is_omitted()
    test_interval_total_is_component_sum_not_megatron_raw_loss()
    print("OK: interval-loss snapshot/reset/skip/GA-invariant total.")


if __name__ == "__main__":
    main()
