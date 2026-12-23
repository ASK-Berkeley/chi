# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit test for resolve_epoch_offset (multi-epoch train-data resume mapping)."""

from chi.trainers.mcore.resume_utils import resolve_epoch_offset


def const(n):
    return lambda _e: n


def test_fresh_start():
    assert resolve_epoch_offset(0, const(100)) == (0, 0)
    assert resolve_epoch_offset(-5, const(100)) == (0, 0)
    assert resolve_epoch_offset(500, const(0)) == (0, 0)  # degenerate empty epoch


def test_constant_counts_exact():
    assert resolve_epoch_offset(99, const(100)) == (0, 99)  # within first epoch
    assert resolve_epoch_offset(100, const(100)) == (1, 0)  # exact boundary
    assert resolve_epoch_offset(250, const(100)) == (2, 50)
    assert resolve_epoch_offset(200, const(100)) == (2, 0)


def test_offset_always_in_epoch():
    # Per-epoch counts drift (decreasing here): result must be a valid in-epoch index.
    counts = [100 - (e % 30) for e in range(100000)]  # 100,99,...,71,100,99,...

    def cf(e):
        return counts[e]

    for total in (50, 150, 301, 1000, 5000, 50000):
        ep, off = resolve_epoch_offset(total, cf)
        assert 0 <= off < cf(ep), (total, ep, off, cf(ep))


def test_forward_correction_small_later_epochs():
    # Epoch 0 is huge, later epochs tiny -> the n0-based estimate over-shoots and
    # must walk forward to a valid in-epoch offset.
    def cf(e):
        return 1000 if e == 0 else 10

    ep, off = resolve_epoch_offset(1050, cf)  # 1000 (ep0) + 5*10 -> epoch 6, offset 0
    assert 0 <= off < cf(ep)
    assert ep == 6 and off == 0


def test_realistic_deep_resume():
    # ~52181 batches/epoch (small per-epoch noise), 2.56M consumed (~49 epochs) —
    # a deep resume of a long run. Must return a valid position
    # within ~1 epoch of the true cumulative.
    base = 52181

    def cf(e):
        return base + (e % 7) - 3  # +-3 jitter

    total = 2_560_000
    ep, off = resolve_epoch_offset(total, cf)
    assert 0 <= off < cf(ep)
    assert 45 <= ep <= 52, ep  # ~49
    cumulative = sum(cf(e) for e in range(ep)) + off
    assert abs(cumulative - total) < 2 * base, (cumulative, total)  # within ~1 epoch


def main():
    test_fresh_start()
    test_constant_counts_exact()
    test_offset_always_in_epoch()
    test_forward_correction_small_later_epochs()
    test_realistic_deep_resume()
    print("OK: resolve_epoch_offset (fresh / exact / in-epoch / forward-correct / deep).")


if __name__ == "__main__":
    main()
