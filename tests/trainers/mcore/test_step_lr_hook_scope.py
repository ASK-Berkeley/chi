# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``apply_step_warmup`` touches only the envelope param group.

With ``hooks.lr_warmup_envelope`` on, Megatron's own scheduler (sample-based warmup + cosine from
the optimizer block) owns the backbone lr; the hook may rewrite the envelope group only. It must not write ``max_lr * 1.0``
into every backbone group on a step where the envelope factor is below 1, which would pin the
backbone at its peak for the whole run. (There is no backbone step hook.)
"""

from types import SimpleNamespace

from chi.trainers.mcore.training_features import TrainingFeatureManager


def _manager(*, env=True, env_warmup=10, env_decay=(10, 50), groups=None):
    opt = SimpleNamespace(param_groups=groups)
    return SimpleNamespace(
        optimizer=opt,
        _env_enabled=env,
        _env_warmup_iters=env_warmup,
        _env_decay_start_iters=env_decay[0] if env_decay else None,
        _env_decay_end_iters=env_decay[1] if env_decay else None,
        _env_min_lr_ratio=0.001,
        _env_decay_style="cosine",
        _env_start_iter=0,
    )


def _groups():
    return [
        {"lr": 2.5e-4, "max_lr": 1e-3, "min_lr": 1e-5},  # backbone, mid-warmup value from Megatron
        {"lr": 2.5e-4, "max_lr": 1e-3, "min_lr": 1e-5, "wd_mult": 0.0},  # backbone no-decay group
        {"lr": 1e-2, "max_lr": 1e-2, "min_lr": 1e-5, "_chi_envelope": True},
    ]


def test_envelope_only_hook_leaves_the_backbone_to_megatron():
    groups = _groups()
    m = _manager(groups=groups)
    TrainingFeatureManager.apply_step_warmup(m, 5)  # envelope mid-warmup: (5 + 1) / 10
    assert groups[0]["lr"] == 2.5e-4 and groups[1]["lr"] == 2.5e-4
    assert abs(groups[2]["lr"] - 1e-2 * 0.6) < 1e-12
    TrainingFeatureManager.apply_step_warmup(m, 50)  # envelope at its floor
    assert groups[0]["lr"] == 2.5e-4
    assert abs(groups[2]["lr"] - 1e-2 * 0.001) < 1e-12


def test_no_hook_active_is_a_noop():
    groups = _groups()
    m = _manager(env=False, groups=groups)
    TrainingFeatureManager.apply_step_warmup(m, 3)
    assert [g["lr"] for g in groups] == [2.5e-4, 2.5e-4, 1e-2]


def test_resume_lr_override_leaves_the_envelope_group_alone():
    """A babysit cut / top-up relaunch (override_opt_param_scheduler) rewrites the backbone
    groups' max_lr / min_lr from the scheduler and re-steps, but the envelope group keeps its own."""
    from omegaconf import OmegaConf

    from chi.config.runconfig import clear_active_run_config, set_active_run_config

    groups = _groups()
    stepped = []
    sched = SimpleNamespace(max_lr=8e-4, min_lr=1e-5, step=lambda n: stepped.append(n))
    m = SimpleNamespace(
        args=SimpleNamespace(load="/some/ckpt"),
        optimizer=SimpleNamespace(param_groups=groups),
        opt_param_scheduler=sched,
    )
    set_active_run_config(
        OmegaConf.create({"training": {"hooks": {"resume": {"override_opt_param_scheduler": True}}}})
    )
    try:
        TrainingFeatureManager.maybe_override_param_group_lr(m)
    finally:
        clear_active_run_config()
    assert groups[0]["max_lr"] == 8e-4 and groups[1]["max_lr"] == 8e-4
    assert groups[0]["min_lr"] == 1e-5
    assert groups[2]["max_lr"] == 1e-2 and groups[2]["min_lr"] == 1e-5  # envelope untouched
    assert stepped == [0]
