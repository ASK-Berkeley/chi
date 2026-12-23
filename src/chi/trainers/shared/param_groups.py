# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optimizer parameter groups and their LR curves, as ONE definition both trainers use (torch-free).

Parameter names are matched as the train module sees them: the network is ``train_model.potential``, so a name is
``potential.<network name>`` (``potential.model.layers.0.self_attn.envelope.cutoff``, ``potential.heads.<head>.down_W``). Every
name-matching helper here and in :mod:`chi.trainers.shared.wd_policy` goes through :func:`strip_potential_prefix`, so it accepts the
prefixed and the bare network name alike.

The multi-process trainer gives the geometry-envelope parameters (``*.cutoff``, ``*.raw_alpha_cutoff``,
``*.raw_beta_cutoff``) their own optimizer group under ``training.hooks.lr_warmup_envelope`` and drives
its LR from a step-keyed hook (``TrainingFeatureManager.apply_step_warmup``). The multi-process trainer's
``OptimParamScheduler`` drives every other group. The toolkit reproduces both with one ``LambdaLR``
factor per group. The pieces both sides need live here:

* the envelope globs and the two step-keyed curve functions, moved from ``training_features``;
* ``group_lr_factor``: the factor the multi-process trainer's step hook writes into a group at a step, or ``None`` when it
  writes nothing. The ``None`` case includes the multi-process trainer's PEAK-STEP FALL-THROUGH: when the backbone and envelope
  factors are both ``>= 1`` the hook returns early, and the group keeps the value written before;
* ``megatron_lr``: the multi-process trainer's ``OptimParamScheduler.get_lr`` in optimizer-step units;
* ``scheduled_group_lr``: the LR a group actually trains with at a step, fall-through resolved. The
  toolkit's ``LambdaLR`` factors are this divided by the group's base LR.

The fall-through, concretely. The multi-process trainer applies the hook twice per iteration: before the optimizer step
(``_wrap_optimizer_step``) and after the multi-process trainer's scheduler step (``_wrap_scheduler_step``), both keyed on the
same ``curr_iteration``. When the hook writes nothing at step ``i``, the group trains with what the end of
step ``i - 1`` left: the hook's own write at ``i - 1`` if it wrote one, otherwise the multi-process trainer's scheduler value
for ``num_steps = i`` iterations (at the group's own ``max_lr`` / ``min_lr``). In the pre-training schedule that touches steps
9,999 and 10,000 of the envelope group.

Sample-based schedules of the multi-process trainer map onto optimizer steps exactly when the global batch divides every sample
knob (``chi.trainers.toolkit.optim.resolve_iteration_schedule``): ``num_steps / warmup_steps`` is then the
same real number in both units, so ``megatron_lr`` returns the same double.
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass
from typing import Any


__all__ = [
    "BACKBONE",
    "DECAY",
    "ENVELOPE",
    "ENVELOPE_PARAM_GLOBS",
    "GROUP_KEY",
    "NO_DECAY",
    "POTENTIAL_PREFIX",
    "EnvelopeSchedule",
    "MegatronLR",
    "StepCurve",
    "StepLRSchedule",
    "envelope_schedule_from_cfg",
    "group_lr_factor",
    "is_envelope_param",
    "is_head_param",
    "megatron_lr",
    "scheduled_group_lr",
    "step_lr_factor",
    "step_warmup_factor",
    "strip_potential_prefix",
]

# Geometry-envelope params (learnable cutoff `l`, alpha, beta), matched by name suffix so they
# can be pulled into their own optimizer param group and driven by an independent LR schedule
# (hooks.lr_warmup_envelope). The globs feed a multi-process trainer ParamKey (fnmatch) in the multi-process trainer and the
# toolkit's group builder on network names; the suffixes mirror ``ChiTrainModel.no_weight_decay()``.
ENVELOPE_PARAM_GLOBS = ("*.cutoff", "*.raw_alpha_cutoff", "*.raw_beta_cutoff")

# The two LR curves of ``group_lr_factor``.
BACKBONE = "backbone"
ENVELOPE = "envelope"

# The toolkit's group kinds, recorded in each param group under ``GROUP_KEY`` so a checkpoint's
# optimizer state describes its own layout (``hooks.checkpoint`` migrates by it).
DECAY = "decay"
NO_DECAY = "no_decay"
GROUP_KEY = "chi_group"

# The train module registers the network under this attribute name (``ChiTrainModel.potential``).
POTENTIAL_PREFIX = "potential."


def strip_potential_prefix(name: str) -> str:
    """``name`` without a leading ``potential.`` (the network inside the train module); a bare network name is unchanged."""
    return name.removeprefix(POTENTIAL_PREFIX)


def is_head_param(name: str) -> bool:
    """True for a parameter of the head stacks (``heads.<head>.*``), prefixed or bare."""
    return strip_potential_prefix(name).startswith("heads.")


def is_envelope_param(name: str) -> bool:
    """True for a parameter name the envelope globs select (either trainer's naming)."""
    name = strip_potential_prefix(name)
    return any(fnmatch.fnmatch(name, glob) for glob in ENVELOPE_PARAM_GLOBS)


def step_warmup_factor(step: int, warmup_iters: int) -> float:
    """Linear warmup multiplier in [0, 1], keyed on the optimizer-step index.

    ``step`` is the 0-based ``curr_iteration``; factor reaches 1.0 at
    ``step == warmup_iters - 1``. Batch-invariant (same step -> same factor), so warmup
    survives a batch-size-changing resume. ``warmup_iters <= 0`` is a no-op.
    """
    if warmup_iters <= 0:
        return 1.0
    return min(1.0, (step + 1) / warmup_iters)


def step_lr_factor(
    step: int,
    warmup_iters: int,
    decay_start_iters: int | None,
    decay_end_iters: int | None,
    min_lr_ratio: float,
    decay_style: str,
    start_iter: int = 0,
) -> float:
    """Step-keyed LR multiplier: linear warmup -> stable (1.0) -> decay to ``min_lr_ratio``.

    Composes the batch-invariant warmup with an optional post-stable decay from peak to
    ``min_lr_ratio`` between ``decay_start_iters`` and ``decay_end_iters``, then holds
    that floor. ``cosine`` is ``0.5*(1+cos)``, ``linear`` a straight ramp. No decay
    window -> just the warmup ramp. ``start_iter`` shifts the WARMUP origin (a restart
    that re-warms at iteration N passes N; steps before it get the ramp's first value);
    the decay window stays in absolute steps.
    """
    warm = step_warmup_factor(max(step - int(start_iter or 0), 0), warmup_iters)
    if warm < 1.0 or not decay_start_iters or not decay_end_iters or step < decay_start_iters:
        return warm
    if step >= decay_end_iters:
        return min_lr_ratio
    progress = (step - decay_start_iters) / max(1, decay_end_iters - decay_start_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress)) if decay_style == "cosine" else (1.0 - progress)
    return min_lr_ratio + (1.0 - min_lr_ratio) * coeff


@dataclass(frozen=True)
class StepCurve:
    """One step-keyed LR curve: ``hooks.lr_warmup`` (backbone) or ``hooks.lr_warmup_envelope``."""

    warmup_iters: int = 0
    decay_start_iters: int | None = None
    decay_end_iters: int | None = None
    min_lr_ratio: float = 1.0
    decay_style: str = "cosine"
    start_iter: int = 0

    def factor(self, step: int) -> float:
        return step_lr_factor(
            step,
            self.warmup_iters or 0,
            self.decay_start_iters,
            self.decay_end_iters,
            self.min_lr_ratio,
            self.decay_style,
            start_iter=self.start_iter,
        )


@dataclass(frozen=True)
class StepLRSchedule:
    """The step hook's two curves; ``None`` = that curve is off."""

    backbone: StepCurve | None = None
    envelope: StepCurve | None = None


def group_lr_factor(step: int, group: str, schedule: StepLRSchedule) -> float | None:
    """The factor of the group's peak (``max_lr``) that the multi-process trainer's step hook writes at ``step``.

    ``group`` is ``BACKBONE`` (every group but the envelope one) or ``ENVELOPE``. ``None`` means the
    hook writes nothing and the group keeps its previous LR:

    * no curve is on at all;
    * a backbone group while only the envelope curve is on (the multi-process trainer's scheduler owns it);
    * EVERY group when the backbone factor (1.0 when its curve is off) and the envelope factor are both
      ``>= 1``: the hook's early return, the peak-step fall-through.

    ``TrainingFeatureManager.apply_step_warmup`` writes ``max_lr * factor`` for every non-``None`` result.
    """
    if group not in (BACKBONE, ENVELOPE):
        raise ValueError(f"group_lr_factor: group must be {BACKBONE!r} or {ENVELOPE!r}; got {group!r}")
    backbone, envelope = schedule.backbone, schedule.envelope
    if backbone is None and envelope is None:
        return None
    factor = backbone.factor(step) if backbone is not None else 1.0
    factor_env = envelope.factor(step) if envelope is not None else None
    if factor >= 1.0 and (factor_env is None or factor_env >= 1.0):
        return None
    if group == ENVELOPE and factor_env is not None:
        return factor_env
    if backbone is None:
        return None
    return factor


@dataclass(frozen=True)
class MegatronLR:
    """The multi-process trainer's ``OptimParamScheduler`` in optimizer-step units (one step = one global batch).

    ``warmup_iters`` / ``decay_iters`` are ``lr_warmup_steps / GBS`` / ``lr_decay_steps / GBS``; ``init_lr``
    is ``--lr-warmup-init`` (the scheduler's, shared by every group). Styles: constant, linear, cosine.
    """

    init_lr: float = 0.0
    warmup_iters: int = 0
    decay_iters: int = 1
    decay_style: str = "constant"

    def lr(self, step: int, max_lr: float, min_lr: float) -> float:
        return megatron_lr(step, max_lr, min_lr, self)


def megatron_lr(step: int, max_lr: float, min_lr: float, sched: MegatronLR) -> float:
    """``OptimParamScheduler.get_lr`` (the reference scheduler) at
    ``num_steps = step``, for a group with ``max_lr`` / ``min_lr``. Same branches, same expressions."""
    if sched.warmup_iters > 0 and step <= sched.warmup_iters:
        return sched.init_lr + ((max_lr - sched.init_lr) * float(step) / float(sched.warmup_iters))
    if sched.decay_style == "constant":
        return max_lr
    if step > sched.decay_iters:
        return min_lr
    num_steps_ = step - sched.warmup_iters
    decay_steps_ = sched.decay_iters - sched.warmup_iters
    decay_ratio = float(num_steps_) / float(decay_steps_)
    delta_lr = max_lr - min_lr
    if sched.decay_style == "linear":
        coeff = 1.0 - decay_ratio
    elif sched.decay_style == "cosine":
        coeff = 0.5 * (math.cos(math.pi * decay_ratio) + 1.0)
    else:
        raise ValueError(f"megatron_lr: unsupported decay style {sched.decay_style!r}")
    return min_lr + coeff * delta_lr


def scheduled_group_lr(
    step: int,
    group: str,
    *,
    max_lr: float,
    min_lr: float,
    megatron: MegatronLR,
    schedule: StepLRSchedule,
    num_steps: int | None = None,
) -> float:
    """The LR a group trains with at optimizer step ``step`` in the multi-process trainer (no skipped steps).

    The hook's write when ``group_lr_factor`` gives one; otherwise the fall-through value: what the end of
    step ``step - 1`` left in the group (the hook's write at ``step - 1``, else the multi-process trainer's scheduler value at
    ``num_steps``, default ``step``: pass the consumed samples when ``megatron`` is in sample units), and at step 0
    the scheduler's construction value. ``max_lr`` / ``min_lr`` are the group's own (``ParamGroupOverride`` for the
    envelope group).
    """
    factor = group_lr_factor(step, group, schedule)
    if factor is not None:
        return max_lr * factor
    if step > 0:
        prev = group_lr_factor(step - 1, group, schedule)
        if prev is not None:
            return max_lr * prev
    return megatron_lr(step if num_steps is None else num_steps, max_lr, min_lr, megatron)


@dataclass(frozen=True)
class EnvelopeSchedule:
    """``training.hooks.lr_warmup_envelope`` resolved: the curve plus the group's ``max_lr`` / ``min_lr``."""

    curve: StepCurve
    peak_lr: float
    min_lr: float


def envelope_schedule_from_cfg(env_cfg: Any, *, base_lr: float) -> EnvelopeSchedule | None:
    """Parse ``training.hooks.lr_warmup_envelope`` exactly as the multi-process trainer does.

    Mirrors ``TrainingFeatureManager.__init__`` (the curve and its validation) and the
    ``ParamGroupOverride`` it injects (``max_lr = peak``, ``min_lr = peak * min_lr_ratio`` when a decay
    window is set, else ``peak``). ``peak_lr`` defaults to ``base_lr`` (``optimizer.lr``). ``None`` when the
    hook is off (null / empty).
    """
    if not env_cfg:
        return None
    get = env_cfg.get
    peak = get("peak_lr")
    peak_lr = float(peak) if peak is not None else float(base_lr)
    warmup_iters = int(get("warmup_iters") or 0)
    start_iter = int(get("start_iter") or 0)
    if start_iter < 0:
        raise ValueError(f"hooks.lr_warmup_envelope.start_iter must be >= 0; got {start_iter}.")
    if warmup_iters < 0:
        raise ValueError(f"hooks.lr_warmup_envelope.warmup_iters must be >= 0; got {warmup_iters}.")
    ds, de = get("decay_start_iters"), get("decay_end_iters")
    if not (ds or de):
        return EnvelopeSchedule(StepCurve(warmup_iters=warmup_iters, start_iter=start_iter), peak_lr, peak_lr)
    decay_start, decay_end = int(ds or 0), int(de or 0)
    style = str(get("decay_style", "cosine")).lower()
    min_ratio = float(get("min_lr_ratio", 0.0))
    if not (0 <= decay_start < decay_end):
        raise ValueError(
            "hooks.lr_warmup_envelope requires 0 <= decay_start_iters < decay_end_iters "
            f"(got {decay_start}, {decay_end})."
        )
    if decay_start < warmup_iters + start_iter:
        raise ValueError(
            f"lr_warmup_envelope.decay_start_iters ({decay_start}) must be "
            f">= start_iter + warmup_iters ({start_iter} + {warmup_iters}); decay begins after warmup."
        )
    if not (0.0 <= min_ratio <= 1.0):
        raise ValueError(f"hooks.lr_warmup_envelope.min_lr_ratio must be in [0, 1]; got {min_ratio}.")
    if style not in ("cosine", "linear"):
        raise ValueError(f"hooks.lr_warmup_envelope.decay_style must be cosine|linear; got {style!r}.")
    curve = StepCurve(
        warmup_iters=warmup_iters,
        decay_start_iters=decay_start,
        decay_end_iters=decay_end,
        min_lr_ratio=min_ratio,
        decay_style=style,
        start_iter=start_iter,
    )
    return EnvelopeSchedule(curve, peak_lr, peak_lr * min_ratio)
