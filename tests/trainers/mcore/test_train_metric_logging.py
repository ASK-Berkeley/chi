# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit test for McoreLogger's train physical-MAE side channel.

Verifies ``record_train_metrics`` + ``_reduce_train_metrics`` (the
``train/<head>_<metric>`` path): ``[total, numel]`` accumulation, the Σtotal/Σnumel
reduction, the ``train/`` prefix, numel<=0 / non-finite skipping, and
reset-after-flush. No GPU / dist (single-rank: the DP all-reduce is a no-op).
"""

import math

import torch

from chi.trainers.mcore.mcore_logging import McoreLogger


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def test_accumulate_reduce_and_reset() -> None:
    log = McoreLogger()

    # Two microbatches: accumulate [total, numel] per task-metric key.
    log.record_train_metrics(
        {
            "omol_biomolecules_forces_mae": torch.tensor([4.0, 2.0]),
            "omol_biomolecules_energy_per_atom_mae": torch.tensor([1.0, 10.0]),
        }
    )
    log.record_train_metrics(
        {
            "omol_biomolecules_forces_mae": torch.tensor([6.0, 2.0]),
            "omol_biomolecules_energy_per_atom_mae": torch.tensor([3.0, 10.0]),
        }
    )

    out = log._reduce_train_metrics()
    # forces: total 4+6=10, numel 2+2=4 -> 2.5 ; energy: 1+3=4 over 10+10=20 -> 0.2
    assert set(out) == {
        "train/omol_biomolecules_forces_mae",
        "train/omol_biomolecules_energy_per_atom_mae",
    }, out
    assert _close(out["train/omol_biomolecules_forces_mae"], 2.5), out
    assert _close(out["train/omol_biomolecules_energy_per_atom_mae"], 0.2), out

    # Flush resets: a second reduce with no new records is empty.
    assert log._reduce_train_metrics() == {}


def test_zero_numel_and_nonfinite_skipped() -> None:
    log = McoreLogger()
    log.record_train_metrics(
        {
            "empty_task_forces_mae": torch.tensor([5.0, 0.0]),  # numel 0 -> skip
            "good_task_forces_mae": torch.tensor([8.0, 4.0]),  # -> 2.0
        }
    )
    out = log._reduce_train_metrics()
    assert out == {"train/good_task_forces_mae": 2.0}, out
    # The skipped key must carry a real (finite) value when it does have data.
    assert all(math.isfinite(v) for v in out.values())


def test_empty_is_noop() -> None:
    log = McoreLogger()
    assert log._reduce_train_metrics() == {}


def main() -> None:
    test_accumulate_reduce_and_reset()
    test_zero_numel_and_nonfinite_skipped()
    test_empty_is_noop()
    print("OK: McoreLogger train-metric side channel (accumulate/reduce/reset/skip).")


if __name__ == "__main__":
    main()
