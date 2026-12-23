# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resume helpers for the Megatron train data stream.

Resume skips the consumed global sampler-batches. ``ToolkitBatchSampler`` skips only
*within one epoch*, so the consumed count is mapped to an ``(epoch, in-epoch
offset)`` pair here.
"""

from collections.abc import Callable


def resolve_epoch_offset(
    total_global_batches: int,
    count_fn: Callable[[int], int],
    max_iters: int = 1_000_000,
) -> tuple[int, int]:
    """Map total consumed global sampler-batches -> ``(epoch, offset_within_epoch)``.

    The atom-budget packing count varies slightly per epoch (shuffle-dependent), so
    rather than an exact map, estimate the epoch from the epoch-0 count and walk
    forward correcting with each epoch's actual ``count_fn(epoch)`` (~2-4 calls).

    Data position is thus accurate only to within per-epoch count drift (negligible
    for shuffled training; model/optimizer/iteration/LR resume exactly regardless).
    Returns ``(0, 0)`` for a fresh start or degenerate empty epoch.
    """
    total = int(total_global_batches)
    if total <= 0:
        return 0, 0
    n0 = int(count_fn(0))
    if n0 <= 0:
        return 0, 0
    epoch = total // n0
    offset = total % n0
    for _ in range(int(max_iters)):
        n_e = int(count_fn(epoch))
        if n_e <= 0 or offset < n_e:
            return epoch, max(0, offset)
        offset -= n_e
        epoch += 1
    return epoch, 0


__all__ = ["resolve_epoch_offset"]
