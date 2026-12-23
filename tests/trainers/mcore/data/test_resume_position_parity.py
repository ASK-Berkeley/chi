# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both trainers' resume resolvers land at the same data position.

The toolkit walks rank-PADDED epochs (``data.microbatch.resolve_padded_epoch_offset``); the multi-process trainer walks the unpadded
counts from an epoch-0 estimate (``trainers.mcore.resume_utils.resolve_epoch_offset``). The sampler starts each rank
at ``offset // W``, so the two agree when they give the same epoch and per-rank offset. Checked on the example per-epoch counts in ``COUNTS`` for W in {8, 32} and three iteration counts
(consumed = k x 1856 packs = k x 32 global sampler-batches of 58 packs), against the uninterrupted stream: each rank
serves ceil(count / W) batches per epoch.
"""

from __future__ import annotations

import math

import pytest

from chi.data.microbatch import resolve_padded_epoch_offset
from chi.trainers.mcore.resume_utils import resolve_epoch_offset


# Example per-epoch global batch counts (arbitrary large inputs to the position arithmetic).
COUNTS = {0: 34_595_203, 1: 34_595_195, 2: 34_595_199}
GLOBAL_PER_ITER = 1856 // 58  # global sampler-batches per optimizer step


def _uninterrupted(per_rank_consumed: int, world: int) -> tuple[int, int]:
    epoch = 0
    while per_rank_consumed >= math.ceil(COUNTS[epoch] / world):
        per_rank_consumed -= math.ceil(COUNTS[epoch] / world)
        epoch += 1
    return epoch, per_rank_consumed


@pytest.mark.parametrize("world", [8, 32])
@pytest.mark.parametrize("iteration", [1_100_000, 1_900_000, 2_000_000])
def test_both_resolvers_resume_at_the_uninterrupted_position(world, iteration):
    total = iteration * GLOBAL_PER_ITER
    tk_epoch, tk_offset = resolve_padded_epoch_offset(total, COUNTS.__getitem__, world)
    mc_epoch, mc_offset = resolve_epoch_offset(total, COUNTS.__getitem__)
    want = _uninterrupted(total // world, world)
    assert (tk_epoch, tk_offset // world) == want
    assert (mc_epoch, mc_offset // world) == want


def test_design_reference_points():
    """Reference positions for the example counts, at W=32 and W=8."""
    total = 1_900_000 * GLOBAL_PER_ITER
    for world, per_rank in ((32, 818_899), (8, 3_275_599)):
        epoch, offset = resolve_padded_epoch_offset(total, COUNTS.__getitem__, world)
        assert (epoch, offset // world) == (1, per_rank)


def test_padded_tail_resumes_at_the_next_epoch():
    counts = {0: 10, 1: 10}
    # epoch 0 serves ceil(10 / 4) * 4 = 12 global batches; 10 and 11 are wrap duplicates
    assert resolve_padded_epoch_offset(10, counts.__getitem__, 4) == (1, 0)
    assert resolve_padded_epoch_offset(12, counts.__getitem__, 4) == (1, 0)
    assert resolve_padded_epoch_offset(13, counts.__getitem__, 4) == (1, 1)
