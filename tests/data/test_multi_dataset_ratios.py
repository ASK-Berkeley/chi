# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MultiToolkitDataset`` sampling ratios are EXPANSION ratios over a modulo map.

A ratio >= 1 wraps the store (every record drawn, the store repeated ``ratio`` times per
virtual epoch); a ratio < 1 would draw only the store's FIRST ``int(ratio * size)`` records
-- a biased prefix on stores written grouped by system (OMat24: weight 0.4083
on the AIMD store drew ~8-atom cells only). The dataset must refuse it.
"""

from __future__ import annotations

import numpy as np
import pytest

from chi.data.multi_dataset import MultiToolkitDataset


class _Reader:
    def __init__(self, natoms: list[int]) -> None:
        self.natoms = np.asarray(natoms, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.natoms)


def test_ratio_below_one_is_rejected_as_a_prefix_truncation():
    readers = [_Reader([2, 3, 4, 50, 60]), _Reader([5] * 4)]
    with pytest.raises(ValueError, match="TRUNCATES a store to a prefix"):
        MultiToolkitDataset(readers, [0, 1], [0.4, 1.0])


def test_ratios_at_or_above_one_wrap_every_record():
    readers = [_Reader([2, 3, 4, 50, 60]), _Reader([5] * 4)]
    ds = MultiToolkitDataset(readers, [0, 1], [1.0, 2.5])
    assert len(ds) == 5 + 10
    seen = {(ds._locate(i)) for i in range(len(ds))}
    assert {r for r, _ in seen} == {0, 1}
    assert {j for r, j in seen if r == 0} == set(range(5))  # whole first store, once
    assert {j for r, j in seen if r == 1} == set(range(4))  # whole second store, wrapped
    natoms = ds.natoms_per_virtual_frame()
    assert natoms[:5].tolist() == [2, 3, 4, 50, 60] and natoms.size == 15
