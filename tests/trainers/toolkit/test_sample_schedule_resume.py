# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The toolkit's sample-based LR schedule follows the run's CONSUMED SAMPLES (the multi-process trainer's ``num_steps``), so a resume
at another world size (another global batch) lands at the multi-process trainer's LR. The multi-process-trainer-code oracle of the
same resume is ``tests/trainers/mcore/test_lr_oracle_parity.py::test_resume_at_another_world_size_matches_mcore``
(multi-process trainer leg); this CPU test pins the clock and the schedule value against the scheduler formula (``megatron_lr`` in samples).
"""

from __future__ import annotations

import pytest

from chi.trainers.shared.param_groups import (
    DECAY,
    ENVELOPE,
    NO_DECAY,
    MegatronLR,
    envelope_schedule_from_cfg,
    megatron_lr,
)
from chi.trainers.toolkit.optim import SampleClock, build_lr_lambdas, is_sample_based, resolve_iteration_schedule
from tests.config import resolve_root


PRETRAIN_LR_1P9M = 1.3046684719446683e-05  # the multi-process trainer's decay-group LR at a late step of the schedule


def test_clock():
    c = SampleClock(464)
    assert c(10) == 4640
    c.anchor(1_900_000, 1_900_000 * 1856)
    assert c(1_900_000) == 3_526_400_000 and c(1_900_001) == 3_526_400_464
    assert c.step_at(3_526_400_000 + 464 * 3) == 1_900_003
    assert c.step_at(3_526_400_000 + 1) == 1_900_001  # a partial global batch still runs
    with pytest.raises(ValueError):
        SampleClock(0)


def _lambdas(world: int, anchor=None):
    run_cfg = resolve_root("commonchem", ["data.packing.max_atoms_per_rank=19950"], world_size=world)
    t = run_cfg.training
    assert is_sample_based(t)
    train_iters, opt_cfg = resolve_iteration_schedule(t)
    clock = SampleClock(int(t.batch.global_batch_size))
    if anchor is not None:
        clock.anchor(*anchor)
    env = envelope_schedule_from_cfg(t.hooks.get("lr_warmup_envelope"), base_lr=float(opt_cfg.lr))
    fns = build_lr_lambdas(opt_cfg, train_iters, [DECAY, NO_DECAY, ENVELOPE], envelope=env, clock=clock)
    return t, float(opt_cfg.lr), fns


def test_one_node_resume_of_the_pretraining_schedule_lands_at_mcore_lr():
    k = 1_900_000
    _, lr, fns = _lambdas(8, anchor=(k, k * 1856))
    assert lr * fns[0](k) == pytest.approx(PRETRAIN_LR_1P9M, rel=1e-12)
    assert lr * fns[1](k) == pytest.approx(PRETRAIN_LR_1P9M, rel=1e-12)  # the no-decay group: same factor
    # unanchored, the same config would sit at k x 464 samples: the bug this fixes
    _, _, stale = _lambdas(8)
    assert lr * stale[0](k) > 10 * PRETRAIN_LR_1P9M


def test_fresh_full_world_schedule_is_the_scheduler_in_samples():
    """At the run's own global batch the clock is ``step x GBS``: the multi-process trainer's formula at ``num_steps = samples``."""
    t, lr, fns = _lambdas(32)
    sched = MegatronLR(
        init_lr=0.0,
        warmup_iters=int(t.optimizer.lr_warmup_samples),
        decay_iters=int(t.optimizer.lr_decay_samples),
        decay_style=str(t.optimizer.lr_decay_style),
    )
    for step in (0, 1, 9_999, 10_000, 1_100_000, 1_900_000):
        want = megatron_lr(step * 1856, lr, float(t.optimizer.min_lr), sched)
        assert lr * fns[0](step) == pytest.approx(want, rel=1e-15, abs=0.0)
    assert lr * fns[0](1_900_000) == pytest.approx(PRETRAIN_LR_1P9M, rel=1e-12)
