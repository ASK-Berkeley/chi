# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit test for the train-comparable weighted val loss.

``compute_train_dataset_weights`` yields w_sample ∝ weight·num_samples and
w_atom ∝ weight·total_atoms, each normalised. No GPU / model; ``val_weights`` never
touches megatron, so this runs outside the container too.
"""

from __future__ import annotations

from types import SimpleNamespace

from chi.trainers.mcore.val_weights import compute_train_dataset_weights


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


class _FakeTrainDataset:
    def __init__(self, real_sizes, dataset_ids, total_atoms):
        self.real_sizes = real_sizes
        self.dataset_ids = dataset_ids
        self._total_atoms = total_atoms

    def total_atoms_per_reader(self):
        return list(self._total_atoms)


def test_weights_sample_and_atom() -> None:
    run_cfg = SimpleNamespace(
        data={
            "train": {
                "sampling": {
                    "type": "explicit",
                    "entries": [
                        {"dataset": "a", "weight": 2.0},
                        {"dataset": "b", "weight": 3.0},
                    ],
                }
            }
        }
    )
    ds = _FakeTrainDataset(real_sizes=[10, 20], dataset_ids=[5, 2], total_atoms=[100, 400])
    w = compute_train_dataset_weights(run_cfg, ds)

    # sample: 2*10=20, 3*20=60 -> [0.25, 0.75]; atom: 2*100=200, 3*400=1200 -> [1/7, 6/7].
    assert _close(w[5]["w_sample"], 0.25) and _close(w[2]["w_sample"], 0.75), w
    assert _close(w[5]["w_atom"], 200 / 1400) and _close(w[2]["w_atom"], 1200 / 1400), w
    assert w[5]["num_samples"] == 10 and w[2]["total_atoms"] == 400
    assert _close(w[5]["w_sample"] + w[2]["w_sample"], 1.0)
    assert _close(w[5]["w_atom"] + w[2]["w_atom"], 1.0)


def main() -> None:
    test_weights_sample_and_atom()
    print("OK: train dataset weights.")


if __name__ == "__main__":
    main()
