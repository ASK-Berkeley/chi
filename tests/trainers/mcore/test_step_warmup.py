# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit test for the step-keyed (batch-invariant) geometry-envelope LR hook.

Covers ``apply_step_warmup`` (the per-step lr overwrite of the ``_chi_envelope`` group): ramp + clamp, no-op when
the envelope schedule is off, the backbone group left to Megatron's scheduler, and -- the whole point -- that the
applied lr keys on the optimizer-step index alone, so it survives a batch-size-changing resume. There is no backbone step hook: Megatron's scheduler owns the backbone lr.

No GPU / dist; the manager is built via ``__new__`` to skip __init__'s deps.
"""

from types import SimpleNamespace

from chi.trainers.mcore.training_features import TrainingFeatureManager, _wrap_scheduler_step
from chi.trainers.shared.param_groups import step_lr_factor, step_warmup_factor


PEAK = 1.0e-2
BACKBONE_LR = 3.0e-4  # whatever Megatron's scheduler wrote; the hook must leave it alone
W_ENV = 10_000


def _manager(env_warmup_iters: int | None = W_ENV, step: int = 0) -> TrainingFeatureManager:
    """A TrainingFeatureManager with only the attrs apply_step_warmup reads.

    Every attr here MUST mirror an ``__init__`` default: because the manager is built via ``__new__``, anything
    ``apply_step_warmup`` grows a read for and this fixture lacks becomes an ``AttributeError`` in every test below
    rather than a targeted failure. ``env_warmup_iters=None`` turns the envelope schedule off.
    """
    mgr = TrainingFeatureManager.__new__(TrainingFeatureManager)
    mgr._env_enabled = env_warmup_iters is not None
    mgr._env_warmup_iters = env_warmup_iters or 0
    mgr._env_decay_start_iters = None
    mgr._env_decay_end_iters = None
    mgr._env_decay_style = "cosine"
    mgr._env_min_lr_ratio = 1.0
    mgr._env_start_iter = 0
    mgr.optimizer = SimpleNamespace(
        param_groups=[
            {"lr": BACKBONE_LR, "max_lr": PEAK},
            {"lr": PEAK, "max_lr": PEAK, "_chi_envelope": True},
        ]
    )
    mgr.args = SimpleNamespace(curr_iteration=step, iteration=step)
    return mgr


class _ConstantScheduler:
    """Megatron-shaped stand-in: step() writes each group's peak into it."""

    def __init__(self, optimizer: SimpleNamespace) -> None:
        self.optimizer = optimizer
        self.steps = 0

    def step(self, increment: int = 0) -> None:
        self.steps += 1
        for group in self.optimizer.param_groups:
            group["lr"] = group["max_lr"]


def test_envelope_ramps_and_backbone_is_left_to_megatron() -> None:
    mgr = _manager()
    mgr.apply_step_warmup(0)
    backbone, envelope = mgr.optimizer.param_groups
    assert envelope["lr"] == PEAK * (1.0 / W_ENV)
    assert backbone["lr"] == BACKBONE_LR
    mgr.apply_step_warmup(W_ENV // 2 - 1)
    assert envelope["lr"] == PEAK * 0.5
    assert backbone["lr"] == BACKBONE_LR


def test_after_warmup_the_envelope_peak_is_untouched() -> None:
    mgr = _manager()
    envelope = mgr.optimizer.param_groups[1]
    mgr.apply_step_warmup(W_ENV)
    assert envelope["lr"] == PEAK
    mgr.apply_step_warmup(W_ENV + 9999)
    assert envelope["lr"] == PEAK


def test_disabled_is_noop() -> None:
    mgr = _manager(env_warmup_iters=None)
    mgr.apply_step_warmup(0)
    mgr.apply_step_warmup(123)
    assert [g["lr"] for g in mgr.optimizer.param_groups] == [BACKBONE_LR, PEAK]


def test_is_batch_invariant() -> None:
    # The lr at a given step is keyed on the step index alone, not the global batch: two "stages" with different
    # batch sizes resolve to the SAME lr at the same step.
    step = 4_321
    stage1, stage3 = _manager(), _manager()
    stage1.apply_step_warmup(step)
    stage3.apply_step_warmup(step)
    assert stage1.optimizer.param_groups[1]["lr"] == stage3.optimizer.param_groups[1]["lr"]
    assert stage1.optimizer.param_groups[1]["lr"] == PEAK * step_warmup_factor(step, W_ENV)


def test_reads_peak_from_max_lr_not_current_lr() -> None:
    # Idempotent across re-applies: reading the peak from max_lr (not the live, already-ramped lr) means calling
    # twice at the same step yields the same result.
    mgr = _manager()
    mgr.apply_step_warmup(100)
    first = mgr.optimizer.param_groups[1]["lr"]
    mgr.apply_step_warmup(100)
    assert mgr.optimizer.param_groups[1]["lr"] == first


def test_scheduler_wrap_ramped_lr_persists() -> None:
    # Megatron's scheduler.step writes the group peak AFTER optimizer.step -- without the wrap the ramped envelope lr
    # is overwritten. The wrap re-applies the factor after every scheduler step, so the ramped value persists.
    step = 1_600
    mgr = _manager(step=step)
    sched = _ConstantScheduler(mgr.optimizer)
    _wrap_scheduler_step(sched, mgr)
    sched.step(increment=256)
    assert mgr.optimizer.param_groups[1]["lr"] == PEAK * step_warmup_factor(step, W_ENV)
    assert mgr.optimizer.param_groups[0]["lr"] == PEAK  # the scheduler's own write, untouched by the hook
    assert sched.steps == 1  # original step still ran


def test_scheduler_wrap_post_warmup_keeps_peak() -> None:
    mgr = _manager(step=W_ENV + 500)
    sched = _ConstantScheduler(mgr.optimizer)
    _wrap_scheduler_step(sched, mgr)
    sched.step(increment=256)
    assert mgr.optimizer.param_groups[1]["lr"] == PEAK


def test_scheduler_wrap_is_idempotent() -> None:
    # Wrapping twice must not stack (each wrap would re-run the original step).
    mgr = _manager(step=100)
    sched = _ConstantScheduler(mgr.optimizer)
    _wrap_scheduler_step(sched, mgr)
    first_wrapped = sched.step
    _wrap_scheduler_step(sched, mgr)
    assert sched.step is first_wrapped
    sched.step()
    assert sched.steps == 1


def test_start_iter_shifts_the_warmup_origin_only():
    """A mid-run restart re-warms from ``start_iter``: the ramp is keyed on ``step - start_iter`` while the decay
    window stays in absolute steps."""
    kw = {
        "warmup_iters": 10,
        "decay_start_iters": 110,
        "decay_end_iters": 210,
        "min_lr_ratio": 0.01,
        "decay_style": "linear",
    }
    # Before the origin the ramp sits at its first value; at the origin it starts over.
    assert step_lr_factor(50, start_iter=100, **kw) == step_lr_factor(0, start_iter=0, **kw)
    assert step_lr_factor(100, start_iter=100, **kw) == step_warmup_factor(0, 10)
    assert step_lr_factor(109, start_iter=100, **kw) == 1.0
    # Decay is absolute: half way through the window -> half way to the floor.
    assert abs(step_lr_factor(160, start_iter=100, **kw) - (0.01 + 0.99 * 0.5)) < 1e-12
    assert step_lr_factor(500, start_iter=100, **kw) == 0.01
