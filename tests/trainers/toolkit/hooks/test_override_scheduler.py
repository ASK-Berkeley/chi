# SPDX-License-Identifier: Apache-2.0
"""override_opt_param_scheduler: the rebuilt schedule reports the restored LR before its first step (CPU)."""

from __future__ import annotations

import pytest


pytest.importorskip("nvalchemi")

from tests.trainers.toolkit.hooks.test_checkpoint_hook import _fresh, _resume, _saved_run  # noqa: E402


def test_override_restore_sets_last_lr_to_the_group_lr(tmp_path):
    _saved_run(tmp_path, steps=3)
    _, opt, sched, chi_model, ema, ctx = _fresh()
    ctx.step_count = 3
    _resume(tmp_path, ctx, chi_model, ema, weight_decay=0.1, override_opt_param_scheduler=True)
    # the first resumed step, before any scheduler.step(): the scheduler's last LR is the LR the optimizer applies
    group_lr = [g["lr"] for g in opt.param_groups]
    assert sched.last_epoch == 3
    assert sched.get_last_lr() == group_lr
    assert group_lr == [b * fn(3) for b, fn in zip(sched.base_lrs, sched.lr_lambdas, strict=True)]
