# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The toolkit's per-group LR equals the multi-process trainer's own code at every step.

The oracle is the multi-process trainer's code, not a formula: the multi-process trainer's ``OptimizerParamScheduler`` built by the multi-process trainer's
``get_optimizer_param_scheduler`` from the multi-process trainer's own argument parser over ``to_megatron_argv(run_cfg)``, plus
``TrainingFeatureManager`` (built by its ``__init__`` from the same run config) driving a stub optimizer with
the multi-process trainer's three groups, called in the multi-process trainer's order: ``apply_step_warmup(i)`` before the optimizer step
(``_wrap_optimizer_step``) -- the LR the step uses is read here -- then the scheduler step wrapped by the real
``_wrap_scheduler_step`` (``apply_step_warmup(i)`` again after the multi-process trainer's write). The toolkit side is
``build_lr_lambdas`` over ``resolve_iteration_schedule`` and ``envelope_schedule_from_cfg``, as ``main()`` builds
it. Compared: every group at every step 0..12,000 of the short and full schedules (peak-step fall-through at 999 /
1000 and 9,999 / 10,000 included), two stress schedules where the fall-through takes the scheduler's own value
(backbone warm-up shorter than the envelope's; a stable envelope window), and an override resume at
9,999, 10,000, 1.1M, 1.9M, 1.954M and 2M steps. Bound: rel <= 1e-12.

Needs the multi-process trainer stack; skipped elsewhere.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


pytest.importorskip("megatron.training")

from hydra import compose, initialize_config_dir  # noqa: E402

from chi.config.runconfig import build_resolved_config, clear_active_run_config, set_active_run_config  # noqa: E402
from chi.trainers.shared.param_groups import DECAY, ENVELOPE, NO_DECAY, envelope_schedule_from_cfg  # noqa: E402
from chi.trainers.toolkit.optim import (  # noqa: E402
    SampleClock,
    build_lr_lambdas,
    is_sample_based,
    resolve_iteration_schedule,
)


CONFIG_DIR = (Path(__file__).resolve().parents[3] / "configs" / "chi").as_posix()
ROOT = "commonchem"
WORLD = 32  # 58 packs/rank x 32 = the global batch of 1856
REL = 1e-12
# the LR arms only: the step hooks that do not touch the LR are off (and the always-on async step boundary is
# stubbed, _Oracle) so the manager builds on a stub optimizer
QUIET = [
    "training.hooks.ema.enabled=false",
    "training.hooks.grad_spike_skip.enabled=false",
    "training.logging.wandb.enabled=false",
    "++training.hooks.envelope_init.from=null",
]
GBS = 1856
D2 = [  #: backbone warm-up 1,000 iterations, envelope warm-up 1,000 then cosine 1,000 -> 10,000
    f"training.optimizer.lr_warmup_samples={1000 * GBS}",
    "training.hooks.lr_warmup_envelope.warmup_iters=1000",
    "training.hooks.lr_warmup_envelope.decay_start_iters=1000",
    "training.hooks.lr_warmup_envelope.decay_end_iters=10000",
]
SHORT_BACKBONE = [  # backbone peak at 600 inside the envelope warm-up: the fall-through value is the scheduler's
    f"training.optimizer.lr_warmup_samples={600 * GBS}",
    "training.hooks.lr_warmup_envelope.warmup_iters=1000",
    "training.hooks.lr_warmup_envelope.decay_start_iters=1000",
    "training.hooks.lr_warmup_envelope.decay_end_iters=10000",
]
STABLE_WINDOW = [  # envelope at peak 499..800 (allowed by the hook's validation): the scheduler's curve, scaled
    f"training.optimizer.lr_warmup_samples={2000 * GBS}",
    "training.hooks.lr_warmup_envelope.warmup_iters=500",
    "training.hooks.lr_warmup_envelope.decay_start_iters=800",
    "training.hooks.lr_warmup_envelope.decay_end_iters=5000",
]


def _run_cfg(overrides: list[str], *, world: int = WORLD):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=ROOT, overrides=QUIET + overrides)
    run_cfg = build_resolved_config(cfg, world_size=world)
    assert int(run_cfg.training.batch.global_batch_size) == GBS * world // WORLD
    return run_cfg


def _megatron_args(run_cfg, *, override: bool):
    from megatron.training.arguments import parse_args

    from chi.trainers.mcore.configs import to_megatron_argv, without_run_io

    argv = [sys.argv[0], *without_run_io(to_megatron_argv(run_cfg))]
    with mock.patch.object(sys, "argv", argv):
        args = parse_args(ignore_unknown_args=True)
    # validate_args' weight-decay defaults (arguments.py, ``weight_decay_incr_style == 'constant'``)
    assert args.weight_decay_incr_style == "constant"
    args.start_weight_decay = args.end_weight_decay = args.weight_decay
    args.override_opt_param_scheduler = override
    args.use_checkpoint_opt_param_scheduler = False
    return args


class _Oracle:
    """The multi-process trainer's LR machinery on a stub optimizer: the multi-process trainer's scheduler + the Chi step hook, the multi-process trainer's call order."""

    def __init__(self, run_cfg, *, override: bool = False):
        from megatron.training import training as mtraining

        from chi.trainers.mcore.training_features import TrainingFeatureManager, _wrap_scheduler_step

        self.args = _megatron_args(run_cfg, override=override)
        env = run_cfg.training.hooks.lr_warmup_envelope
        has_decay = bool(env.get("decay_start_iters") or env.get("decay_end_iters"))
        env_peak = float(env.peak_lr)
        env_floor = env_peak * (float(env.min_lr_ratio) if has_decay else 1.0)
        lr, min_lr = float(self.args.lr), float(self.args.min_lr)
        # the multi-process trainer's groups for the layout: decay, envelope (its ParamGroupOverride), no-decay
        self.groups = [
            {"params": [], "wd_mult": 1.0, "max_lr": lr, "min_lr": min_lr, "default_config": True},
            {"params": [], "wd_mult": 0.0, "max_lr": env_peak, "min_lr": env_floor, "default_config": False},
            {"params": [], "wd_mult": 0.0, "max_lr": lr, "min_lr": min_lr, "default_config": True},
        ]
        self.optimizer = SimpleNamespace(param_groups=self.groups)
        with mock.patch.object(mtraining, "get_args", return_value=self.args):
            self.sched = mtraining.get_optimizer_param_scheduler(self.optimizer)
        self.mgr_args = SimpleNamespace(
            iteration=0, curr_iteration=0, lr=lr, load=None, log_interval=20, log_params_norm=False
        )
        set_active_run_config(run_cfg)
        try:
            with mock.patch("chi.trainers.mcore.training_features.AsyncStepBoundary", lambda *a, **k: None):
                self.mgr = TrainingFeatureManager(SimpleNamespace(), self.optimizer, self.sched, self.mgr_args)
        finally:
            clear_active_run_config()
        assert self.groups[1].get("_chi_envelope") and not self.groups[0].get("_chi_envelope")
        _wrap_scheduler_step(self.sched, self.mgr)

    def step_lrs(self, i: int) -> list[float]:
        """The LR of [decay, envelope, no-decay] that optimizer step ``i`` uses; then advances like the multi-process trainer."""
        self.mgr_args.curr_iteration = i
        self.mgr.apply_step_warmup(i)  # _wrap_optimizer_step, before the update
        lrs = [float(g["lr"]) for g in self.groups]
        self.sched.step(increment=int(self.args.global_batch_size))  # + _wrap_scheduler_step's re-apply
        return lrs

    def resume_lrs(self, k: int, run_cfg, *, num_steps: int | None = None) -> list[float]:
        """An override resume at iteration ``k`` (checkpoint ``num_steps``, default ``k * GBS``), then step ``k``'s
        LR. A checkpoint of another world size passes its own ``num_steps`` (the consumed samples)."""
        from chi.trainers.mcore.training_features import TrainingFeatureManager

        steps = k * int(self.args.global_batch_size) if num_steps is None else int(num_steps)
        saved = dict(self.sched.state_dict(), num_steps=steps)
        self.mgr_args.iteration = k
        self.mgr_args.load = "/a/ckpt"
        del self.mgr_args.curr_iteration  # not set before the train loop
        self.sched.num_steps = 0
        self.sched.load_state_dict(saved)
        set_active_run_config(run_cfg)
        try:
            TrainingFeatureManager.maybe_override_param_group_lr(self.mgr)
        finally:
            clear_active_run_config()
        return self.step_lrs(k)


def _toolkit_lrs(run_cfg, *, anchor: tuple[int, int] | None = None):
    """``main()``'s schedule: [decay, no-decay, envelope] LambdaLR factors x their base LRs. ``anchor``: the resume's
    ``(step_count, consumed samples)`` (``main()`` anchors the sample clock there)."""
    t = run_cfg.training
    train_iters, opt_cfg = resolve_iteration_schedule(t)
    env = envelope_schedule_from_cfg(t.hooks.get("lr_warmup_envelope"), base_lr=float(opt_cfg.lr))
    clock = SampleClock(int(t.batch.global_batch_size)) if is_sample_based(t) else None
    if anchor is not None:
        clock.anchor(*anchor)
    fns = build_lr_lambdas(opt_cfg, train_iters, [DECAY, NO_DECAY, ENVELOPE], envelope=env, clock=clock)
    bases = [float(opt_cfg.lr), float(opt_cfg.lr), env.peak_lr]

    def lrs(step: int) -> list[float]:
        decay, no_decay, envelope = (b * f(step) for b, f in zip(bases, fns, strict=True))
        return [decay, envelope, no_decay]  # the multi-process trainer's group order

    return lrs


def _assert_close(step, got, want):
    for name, a, b in zip(("decay", "envelope", "no_decay"), got, want, strict=True):
        assert abs(a - b) <= REL * max(abs(b), 1e-30), (step, name, a, b)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param([], id="production"),
        pytest.param(D2, id="d2"),
        pytest.param(SHORT_BACKBONE, id="short_backbone"),
        pytest.param(STABLE_WINDOW, id="stable_window"),
    ],
)
def test_every_step_matches_mcore(overrides):
    run_cfg = _run_cfg(overrides)
    oracle, toolkit = _Oracle(run_cfg), _toolkit_lrs(run_cfg)
    fall_through = 0
    for step in range(12_001):
        want = oracle.step_lrs(step)
        _assert_close(step, toolkit(step), want)
        fall_through += _hook_silent(oracle, step)
    assert fall_through >= 2  # the peak-step fall-through was exercised


def _hook_silent(oracle, step):
    from chi.trainers.mcore.training_features import _step_lr_schedule
    from chi.trainers.shared.param_groups import group_lr_factor

    return group_lr_factor(step, ENVELOPE, _step_lr_schedule(oracle.mgr)) is None


def test_fall_through_values():
    """At 9,999 the envelope trains at 9.999e-4 (the previous step's write), at 10,000 at the scheduler's 1e-3."""
    run_cfg = _run_cfg([])
    toolkit = _toolkit_lrs(run_cfg)
    assert toolkit(9_999)[1] == pytest.approx(9.999e-4, rel=1e-12)
    assert toolkit(10_000)[1] == pytest.approx(1.0e-3, rel=1e-12)
    assert toolkit(10_001)[1] < 1.0e-3


@pytest.mark.parametrize("k", [9_999, 10_000, 1_100_000, 1_900_000, 1_954_000, 2_000_000])
def test_override_resume_matches_mcore(k):
    run_cfg = _run_cfg(["training.hooks.resume.override_opt_param_scheduler=true"])
    oracle, toolkit = _Oracle(run_cfg, override=True), _toolkit_lrs(run_cfg)
    _assert_close(k, toolkit(k), oracle.resume_lrs(k, run_cfg))
    for step in range(k + 1, k + 5):
        _assert_close(step, toolkit(step), oracle.step_lrs(step))


@pytest.mark.parametrize("k", [1_100_000, 1_900_000, 2_000_000])
def test_resume_at_another_world_size_matches_mcore(k):
    """A checkpoint (global batch 1856, ``num_steps = k x 1856``) resumed at 1 node (W=8, global batch 464): both
    trainers continue the sample-based curve from the consumed samples -- at a late step the decay groups at 1.30e-5, not
    the iteration-scaled 4.4e-4 of ``k x 464`` samples."""
    world = 8
    run_cfg = _run_cfg(["training.hooks.resume.override_opt_param_scheduler=true"], world=world)
    samples = k * GBS
    oracle = _Oracle(run_cfg, override=True)
    toolkit = _toolkit_lrs(run_cfg, anchor=(k, samples))
    _assert_close(k, toolkit(k), oracle.resume_lrs(k, run_cfg, num_steps=samples))
    for step in range(k + 1, k + 5):
        _assert_close(step, toolkit(step), oracle.step_lrs(step))
    if k == 1_900_000:
        assert toolkit(k)[0] == pytest.approx(
            1.3046684719446683e-05, rel=1e-12
        )  # the converter's multi-process trainer read
