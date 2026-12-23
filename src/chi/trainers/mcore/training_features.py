# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training glue for Megatron-hosted runs.

Adds local-shard EMA, gradient-spike skipping, and atomistic metric reporting.
The training knobs live on the active resolved run config; Megatron ``args`` is only
consulted for native fields (``args.load/save/iteration/curr_iteration``).
"""

from __future__ import annotations

import dataclasses
import fnmatch
import os
import re
import shutil
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import chain
from typing import Any

import torch

from chi.config.runconfig import get_active_run_config
from chi.trainers.mcore.async_step import AsyncStepBoundary, install_capturable_fused_adam
from chi.trainers.mcore.mcore_logging import (
    McoreLogger,
    _data_parallel_group,
    _dist_ok,
    iter_networks,
    network_attention_layers,
)
from chi.trainers.mcore.profiling import cpu_section
from chi.trainers.shared.ema import LocalShardEMA
from chi.trainers.shared.envelope_init import (
    EnvelopeTargets,
    apply_envelope_init,
    apply_envelope_state,
    envelope_init_load,
    read_envelope_init,
)
from chi.trainers.shared.features import collect_default_metric_tensors  # noqa: F401  (re-export)
from chi.trainers.shared.param_groups import (
    BACKBONE,
    ENVELOPE,
    ENVELOPE_PARAM_GLOBS,
    StepCurve,
    StepLRSchedule,
    group_lr_factor,
)


def _mcore_envelope_targets(model: Any) -> EnvelopeTargets:
    """The envelope modules of Megatron's model container: every network's decoder layers (with their layer index) and its
    embedding. Reuses the cutoff-logging traversal so the two can't drift."""
    layers: list[tuple[int, Any]] = []
    embeddings: list[Any] = []
    for network in iter_networks(model):
        layers.extend(network_attention_layers(network))
        embeddings.append(network.model.embed_tokens)
    return EnvelopeTargets(layers=layers, embeddings=embeddings)


def _apply_envelope_state(model: Any, load: dict[str, torch.Tensor]) -> int:
    """``envelope_init.apply_envelope_state`` on Megatron's model container."""
    return apply_envelope_state(_mcore_envelope_targets(model), load)


def _iter_model_chunks(model: Any) -> Iterable[torch.nn.Module]:
    chunks = model if isinstance(model, (list, tuple)) else [model]
    yield from chunks


def _iter_trainable_params(model: Any) -> Iterable[torch.nn.Parameter]:
    for chunk in _iter_model_chunks(model):
        for param in chunk.parameters():
            if param.requires_grad and torch.is_floating_point(param):
                yield param


class ParamsNotGatheredError(RuntimeError):
    """The param buffer is not provably all-gathered, so the EMA must not read it."""


class _ParamGatherWatch:
    """Collective-free proof that ``param.data`` holds fully all-gathered values.

    The EMA averages the FULL params, but under Megatron's distributed optimizer
    (ZeRO-1) ``optimizer.step()`` refreshes only this rank's shard of the flat param
    buffer -- everything outside it stays one step stale until the next all-gather.
    Forcing that all-gather synchronously right after the step
    (``chunk.start_param_sync(force_sync=True)``) would run on the compute stream
    and serialise with the next batch's H2D copy.

    Reading the params BEFORE the step avoids the need entirely: this iteration's
    forward pre-hooks have already all-gathered every bucket, so the buffer holds the
    complete, rank-identical step-(N-1) weights. This class is the guard that the
    "already all-gathered" premise actually held, so a broken premise raises instead
    of silently averaging stale shards.

    The state it reads is all Megatron's; we only add a per-bucket-group stamp:

    * ``_ParamAndGradBucketGroup.start_param_sync`` dispatches one bucket group's
      all-gather, exactly once per group per iteration (the forward pre-hook's
      ``finish_param_sync`` dispatches the group it is about to wait on and chains
      the next one). We wrap it per instance to set ``_chi_gathered``.
    * ``param_gather_handle`` is cleared once that all-gather has been waited on, so
      ``param_gather_handle is None`` means "not in flight".
    * ``param_gather_dispatched`` is NOT usable as the freshness signal: Megatron
      resets it to False inside ``finish_grad_sync`` (end of backward, i.e. before
      every optimizer step), so at the point the EMA runs it is always False.

    Check = every bucket group gathered since the last optimizer step AND has no
    outstanding handle. Pure Python attribute reads: no collective, no host sync, no
    device sync -- which is the whole point.
    """

    def __init__(self, model: Any, require_replicated: bool) -> None:
        self.bucket_groups: list[Any] = []
        self.require_replicated = require_replicated
        for chunk in _iter_model_chunks(model):
            ddp_config = getattr(chunk, "ddp_config", None)
            if ddp_config is None:
                # Not a Megatron DDP wrapper (bare module, e.g. a single-process smoke):
                # params are plain tensors that nothing shards.
                continue
            if getattr(ddp_config, "use_megatron_fsdp", False):
                # Megatron-FSDP keeps params sharded per rank between forwards, so each rank's
                # EMA shadow would cover only its own shard and the rank-0 sidecar would drop
                # the rest.
                if require_replicated:
                    raise ParamsNotGatheredError(
                        "The EMA needs replicated params (one shared rank-0 sidecar); "
                        "Megatron-FSDP keeps them sharded per rank. Run native DP / ZeRO-1."
                    )
                continue
            if not (
                getattr(ddp_config, "use_distributed_optimizer", False)
                or getattr(ddp_config, "overlap_param_gather", False)
            ):
                # Replicated DDP: no param sharding, every rank always holds full params.
                continue
            groups = list(getattr(chunk, "bucket_groups", None) or []) + list(
                getattr(chunk, "expert_parallel_bucket_groups", None) or []
            )
            if not groups:
                raise ParamsNotGatheredError(
                    "EMA cannot verify that params are all-gathered: the distributed optimizer is "
                    f"enabled but model chunk {type(chunk).__name__} exposes no param-gather bucket "
                    "groups. Refusing to average a possibly-stale param buffer."
                )
            self.bucket_groups.extend(groups)
        for bucket_group in self.bucket_groups:
            _stamp_bucket_group_gathers(bucket_group)

    def note_params_updated(self) -> None:
        """Mark the param buffer shard-fresh-only; the optimizer is about to write it.

        Called just BEFORE ``optimizer.step()`` rather than after, so that the
        ``overlap_param_gather_with_optimizer_step`` path -- which dispatches the next
        all-gather from inside ``step_with_ready_grads``, after the param update --
        re-stamps the groups it gathers instead of having the stamp cleared behind it.
        """
        for bucket_group in self.bucket_groups:
            bucket_group._chi_gathered = False

    def assert_gathered(self) -> None:
        """Raise unless every bucket group's params are gathered and quiescent."""
        for bucket_group in self.bucket_groups:
            if not getattr(bucket_group, "_chi_gathered", False):
                raise ParamsNotGatheredError(
                    "EMA read the params before the optimizer step, but a param-and-grad bucket "
                    "group has not all-gathered since the last step: its share of the param buffer "
                    "is fresh only inside this rank's optimizer shard. Averaging it would silently "
                    "diverge the per-rank EMA shadows."
                )
            if getattr(bucket_group, "param_gather_handle", None) is not None:
                raise ParamsNotGatheredError(
                    "EMA read the params before the optimizer step, but a param all-gather is "
                    "still in flight (param_gather_handle is not None): the param buffer is "
                    "partially written. Refusing to average it."
                )


def _stamp_bucket_group_gathers(bucket_group: Any) -> None:
    """Wrap one bucket group's ``start_param_sync`` so completed gathers are observable.

    Per-instance wrapper (shadows the bound method), installed once. Called exactly
    once per bucket group per iteration (about 23 Python frames and attribute stores per iteration).
    """
    if getattr(bucket_group, "_chi_gather_stamped", False):
        return
    original_start_param_sync = bucket_group.start_param_sync

    def stamped_start_param_sync(*args: Any, **kwargs: Any) -> Any:
        result = original_start_param_sync(*args, **kwargs)
        bucket_group._chi_gathered = True
        return result

    bucket_group.start_param_sync = stamped_start_param_sync
    bucket_group._chi_gather_stamped = True
    # Params are complete before the first step (init / checkpoint load populate the
    # buffer on every rank), so start in the gathered state.
    bucket_group._chi_gathered = True


# Last geometry-envelope LR actually written by ``apply_step_warmup``, published
# for logging. A module-level cell rather than plumbing the manager into the
# logger: the two sit on opposite sides of Megatron's callback boundary, and this
# is one scalar written once per optimizer step.
#
# Worth publishing at all because Megatron's own ``learning rate:`` report reads
# the FIRST param group only, i.e. the backbone. The envelope group runs a
# completely independent curve (its own peak/warmup/decay), so without this its
# LR is invisible in both wandb and stdout — and a geometry LR that is
# destabilising training looks exactly like one that is not.
_LAST_ENVELOPE_LR: float | None = None


def get_last_envelope_lr() -> float | None:
    """The geometry-envelope param group's current LR (None when the schedule is off)."""
    return _LAST_ENVELOPE_LR


# Most recent microbatch handed to forward_step, kept so a spike kill can dump the
# batch that produced it. One reference, replaced every step -- it delays freeing a
# single microbatch by one step and nothing more. No collective, no device sync, so
# unlike the removed per-step grad-norm probe this costs nothing in steady state.
_LAST_BATCH: Any = None


def set_last_batch(batch: Any) -> None:
    """Publish the current microbatch for spike diagnostics (called from forward_step)."""
    global _LAST_BATCH
    _LAST_BATCH = batch


def _param_grad_norms(model: Any) -> dict[str, float]:
    """Per-parameter grad norms, keyed by qualified name.

    Read from ``main_grad`` (Megatron's accumulation buffer) falling back to ``grad``.

    CAVEAT, and it matters for how you read the dump: under the distributed
    optimizer the grad buffer is reduce-scattered IN PLACE, so on any given rank only
    the slice belonging to that rank's optimizer shard holds the fully DP-reduced
    gradient -- the rest holds that rank's unreduced local sum. These numbers are
    therefore a PER-RANK view, not the global gradient. That is fine for the question
    this dump exists to answer ("which part of the model is blowing up"), because the
    local and reduced gradients differ only by batch noise and the pattern across
    modules is what's diagnostic. Every rank writes its own file so the views can be
    compared. For an exact figure use the group-level norms, which are all-reduced.
    """
    names = _param_names_by_identity(model)
    out: dict[str, float] = {}
    for chunk in _iter_model_chunks(model):
        inner = chunk
        seen: set[int] = set()
        while hasattr(inner, "module") and id(inner) not in seen:
            seen.add(id(inner))
            inner = inner.module
        for param in inner.parameters():
            grad = getattr(param, "main_grad", None)
            if grad is None:
                grad = getattr(param, "grad", None)
            if grad is None:
                continue
            out[names.get(id(param), f"<unnamed:{id(param)}>")] = float(grad.detach().float().norm().item())
    return out


# Geometry-envelope params (learnable cutoff `l`, alpha, beta): their own optimizer param group under
# hooks.lr_warmup_envelope. Single-sourced in chi.trainers.shared.param_groups (the toolkit builds the
# same group from the same globs).
_ENVELOPE_PARAM_GLOBS = ENVELOPE_PARAM_GLOBS

# name -> (excluded_from_wd, ndim, numel) for every parameter Megatron consulted the
# wd_policy predicate about (filled by install_megatron_training_features, read by
# _log_weight_decay_groups). Empty when the policy is Megatron's default.
_WD_DECISIONS: dict[str, tuple[bool, int, int]] = {}


class TrainingFeatureManager:
    def __init__(self, model: Any, optimizer: Any, opt_param_scheduler: Any, args: Any) -> None:
        self.model = model
        self.optimizer = optimizer
        self.opt_param_scheduler = opt_param_scheduler
        self.args = args
        run_cfg = get_active_run_config()
        ckpt_cfg = run_cfg.training.get("checkpoint")
        keep = ckpt_cfg.get("keep_last_n") if ckpt_cfg is not None else None
        self._keep_last_n = int(keep) if keep is not None else None
        # Permanent ladder on top of the rolling window (checkpoint.keep_every_n_iters).
        every = ckpt_cfg.get("keep_every_n_iters") if ckpt_cfg is not None else None
        self._keep_every_n_iters = int(every) if every else None
        hooks = run_cfg.training.hooks
        gss = hooks.grad_spike_skip
        # The async step boundary (always on): the grad clip and the spike skip are
        # decided on the device (see chi.trainers.mcore.async_step), so the host never waits
        # for the backward. The spike rule is DeviceGradSpikeSkipper's, inside AsyncStepBoundary.
        _validate_async_step_boundary(run_cfg)
        self.async_boundary: AsyncStepBoundary | None = None
        if optimizer is not None:
            self.async_boundary = AsyncStepBoundary(
                optimizer,
                spike_cfg=gss if gss.enabled else None,
                print_fn=_print_rank_0,
            )
        # Loss-spike side channel: a device tensor (not a float) so accumulation never
        # syncs the hot path; reduced to the global mean on the device once per step
        # (AsyncStepBoundary.global_mean_loss).
        self._loss_sum: torch.Tensor | None = None
        self._loss_count = 0
        # WandB logger (created unconditionally; gated by writer presence).
        log_cfg = run_cfg.training.get("logging")
        self.logger = McoreLogger(
            log_packing_efficiency=bool(log_cfg.get("log_packing_efficiency", True)) if log_cfg is not None else True,
            cutoff_log_interval=int(log_cfg.get("cutoff_log_interval", 0) or 0) if log_cfg is not None else 0,
            eval_diagnostics=bool(log_cfg.get("eval_diagnostics", True)) if log_cfg is not None else True,
            eval_diagnostics_bins=int(log_cfg.get("eval_diagnostics_bins", 8) or 8) if log_cfg is not None else 8,
        )
        # EMA: pure DP (TP=PP=CP=1, no expert parallelism) replicates the model, so every rank's
        # shadow is identical -- rank 0 writes the one shared sidecar (1/world of the I/O) and every rank
        # reads it back.
        ema_on = bool(hooks.ema.enabled)
        if ema_on:
            par = run_cfg.training.parallel
            mp = (
                int(par.get("tensor_model_parallel_size", 1) or 1)
                * int(par.get("pipeline_model_parallel_size", 1) or 1)
                * int(par.get("context_parallel_size", 1) or 1)
                * int(par.get("expert_model_parallel_size", 1) or 1)
            )
            if mp != 1:
                raise ValueError(
                    "the EMA requires TP=PP=CP=EP=1 (replicated params, so every rank's EMA shadow "
                    f"is identical and rank 0 writes the shared sidecar); got model-parallel size {mp}."
                )
            if hooks.ema.decay is None:
                raise ValueError(
                    "training.hooks.ema.enabled=true requires training.hooks.ema.decay to be set (got null)."
                )
            self.ema = LocalShardEMA(list(_iter_trainable_params(model)), hooks.ema.decay)
        else:
            self.ema = None
        # Guard for the pre-step EMA read (see _ParamGatherWatch). Built once; raises at
        # setup for topologies whose params provably are not replicated.
        self._param_gather_watch = _ParamGatherWatch(model, True) if self.ema is not None else None
        # The optimizer step the EMA is about to average is the PREVIOUS one's output, so
        # the "don't average a skipped step" rule keys on the previous step's outcome.
        # True at construction: the first update after a resume must fire.
        self._last_step_successful = True

        # Independent LR schedule for the geometry-envelope params -- opt-in via
        # hooks.lr_warmup_envelope. Those params get their own optimizer group at
        # construction (config_overrides ParamKey glob) so this schedule warms
        # up / decays / freezes the geometry decoupled from the backbone. Peak = peak_lr
        # (defaults optimizer.lr); min_lr_ratio=0 is allowed (freeze after decay_end).
        env_cfg = hooks.get("lr_warmup_envelope") if hooks is not None else None
        self._env_enabled = bool(env_cfg)
        self._env_warmup_iters = 0
        self._env_decay_start_iters: int | None = None
        self._env_decay_end_iters: int | None = None
        self._env_decay_style = "cosine"
        self._env_min_lr_ratio = 1.0
        self._env_start_iter = 0
        self._env_peak_lr: float | None = None
        if self._env_enabled:
            peak = env_cfg.get("peak_lr")
            self._env_peak_lr = float(peak) if peak is not None else float(getattr(args, "lr", 0.0) or 0.0)
            self._env_warmup_iters = int(env_cfg.get("warmup_iters") or 0)
            self._env_start_iter = int(env_cfg.get("start_iter") or 0)
            if self._env_start_iter < 0:
                raise ValueError(f"hooks.lr_warmup_envelope.start_iter must be >= 0; got {self._env_start_iter}.")
            if self._env_warmup_iters < 0:
                raise ValueError(f"hooks.lr_warmup_envelope.warmup_iters must be >= 0; got {self._env_warmup_iters}.")
            ds = env_cfg.get("decay_start_iters")
            de = env_cfg.get("decay_end_iters")
            if ds or de:
                self._env_decay_start_iters = int(ds or 0)
                self._env_decay_end_iters = int(de or 0)
                self._env_decay_style = str(env_cfg.get("decay_style", "cosine")).lower()
                self._env_min_lr_ratio = float(env_cfg.get("min_lr_ratio", 0.0))
                if not (0 <= self._env_decay_start_iters < self._env_decay_end_iters):
                    raise ValueError(
                        "hooks.lr_warmup_envelope requires 0 <= decay_start_iters < decay_end_iters "
                        f"(got {self._env_decay_start_iters}, {self._env_decay_end_iters})."
                    )
                if self._env_decay_start_iters < self._env_warmup_iters + self._env_start_iter:
                    raise ValueError(
                        f"lr_warmup_envelope.decay_start_iters ({self._env_decay_start_iters}) must be "
                        f">= start_iter + warmup_iters ({self._env_start_iter} + {self._env_warmup_iters}); "
                        "decay begins after warmup."
                    )
                if not (0.0 <= self._env_min_lr_ratio <= 1.0):
                    raise ValueError(
                        f"hooks.lr_warmup_envelope.min_lr_ratio must be in [0, 1]; got {self._env_min_lr_ratio}."
                    )
                if self._env_decay_style not in ("cosine", "linear"):
                    raise ValueError(
                        f"hooks.lr_warmup_envelope.decay_style must be cosine|linear; got {self._env_decay_style!r}."
                    )
            self._tag_envelope_param_group()

        # Log-step gate for Megatron's params-norm / num-zeros probes (see
        # apply_log_step_gate). Baselines are captured ONCE here, from argv, so the gate
        # can only ever turn a probe OFF on a non-log step -- never on.
        self._log_gate_targets = self._collect_log_gate_targets()
        self._log_gate_first_step = True

    def _collect_log_gate_targets(self) -> list[tuple[Any, str, bool]]:
        """Every live object+attr pair that decides whether a logging probe runs.

        ``log_num_zeros_in_grad`` is read off the OptimizerConfig inside
        ``optimizer.step()`` (``MegatronOptimizer.step`` in ``core/optimizer/optimizer.py``) *and* off
        Megatron ``args`` in ``train_step`` (``training/training.py``, the
        model-parallel reduce); ``log_params_norm`` is read off ``args`` in the train
        loop (``training/training.py``). ``ChainedOptimizer`` re-exposes its first
        sub-optimizer's config, and the sub-optimizers only assert config *equality*, so
        collect every distinct object rather than assuming one is shared.

        Each entry carries that object's OWN argv-derived baseline, so a run that never
        asked for a probe (wandb off -> ``to_megatron_argv`` emits no flag) keeps it off
        on every step.
        """
        targets: list[tuple[Any, str, bool]] = []
        seen: set[tuple[int, str]] = set()

        def add(obj: Any, attr: str) -> None:
            if obj is None or not hasattr(obj, attr):
                return
            key = (id(obj), attr)
            if key in seen:
                return
            seen.add(key)
            targets.append((obj, attr, bool(getattr(obj, attr))))

        add(self.args, "log_params_norm")
        add(self.args, "log_num_zeros_in_grad")
        if self.optimizer is not None:
            for opt in [self.optimizer, *(getattr(self.optimizer, "chained_optimizers", None) or [])]:
                add(getattr(opt, "config", None), "log_num_zeros_in_grad")
        return targets

    def apply_log_step_gate(self, step: int) -> bool:
        """Compute Megatron's params-norm / num-zeros probes only on steps that report them.

        Both are UNCONDITIONAL per-step work today: ``calc_params_l2_norm`` is an fp32
        ``multi_tensor_l2norm`` over all parameters and ``count_zeros`` a full zero
        count, each ending in an all-reduce ON THE COMPUTE STREAM plus a host ``.item()``.
        Neither value is accumulated over the interval: both are instantaneous samples handed
        straight to ``training_log``, which drops them unless the step is a log step
        (``McoreLogger.on_training_log`` returns early; Megatron's own stdout line
        and its tensorboard block are both interval-gated too). So gating the COMPUTE to
        the same steps is reporting-neutral -- the number logged is bit-identical.

        Cadence is ``log_interval`` (20), not ``eval_interval``: that keeps both series
        at full resolution and still skips 19 of every 20 steps.

        OFF-BY-ONE, and it is load-bearing: Megatron increments ``iteration`` AFTER
        ``train_step`` returns and passes the incremented value to ``training_log``
        (in ``train``: the ``iteration += 1`` before the ``training_log`` call), while ``args.curr_iteration`` --
        the counter available inside ``optimizer.step()`` -- is still the PRE-increment
        value. The consumers therefore fire when ``curr_iteration + 1`` is a multiple of
        ``log_interval``. Gating on ``curr_iteration`` itself would compute both probes
        on exactly the steps that never report them, silently emptying both series.

        Returns whether this is a reporting step (for logging/tests).
        """
        if not self._log_gate_targets:
            return True
        interval = int(getattr(self.args, "log_interval", 0) or 0)
        # is_first_iteration: Megatron prints the stdout log line for the first step of a
        # segment regardless of the interval, so keep the probes on for it too.
        want = interval <= 0 or ((step + 1) % interval == 0) or self._log_gate_first_step
        self._log_gate_first_step = False
        for obj, attr, baseline in self._log_gate_targets:
            setattr(obj, attr, baseline and want)
        return want

    def _tag_envelope_param_group(self) -> None:
        """Mark the optimizer param group holding the geometry-envelope params.

        The group is created at optimizer construction by the injected config_overrides
        (a ParamKey glob over the envelope suffixes setting max_lr/min_lr). Megatron
        flags any group whose override touches the LR schedule with
        ``default_config=False``; the standard overrides only touch weight decay, so the
        envelope group is the unique non-default one (holds for the config tree).
        Tag it so apply_step_warmup drives it with the envelope schedule. Inert if none
        is found (e.g. all envelope params are fixed buffers).
        """
        if self.optimizer is None:
            return
        tagged = 0
        for pg in self.optimizer.param_groups:
            if not pg.get("default_config", True):
                pg["_chi_envelope"] = True
                tagged += 1
        if tagged == 0:
            # RESUME: Megatron's optimizer load matches saved param groups to the live
            # ones by (wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr) ONLY. The
            # envelope group shares that key with the backbone's no-decay group, so the
            # saved dicts collide and both live groups receive the same saved hyper-
            # parameters: ``default_config`` and the envelope ``max_lr`` are lost (and the
            # colliding backbone group may inherit the envelope peak). A resumed
            # segment would therefore log "INERT" and train the cutoffs at the backbone LR.
            tagged = self._tag_envelope_groups_by_params()
        if tagged == 0:
            _print_rank_0(
                "lr_warmup_envelope: no dedicated envelope param group found "
                "(config_overrides not applied, or all envelope params are fixed buffers); "
                "envelope schedule is INERT."
            )
            self._env_enabled = False
            return
        self._restore_envelope_group_lrs()
        _print_rank_0(f"lr_warmup_envelope: tagged {tagged} envelope param group(s).")

    def _envelope_params(self) -> set[int]:
        """``id()`` of every model parameter the envelope globs select."""
        ids: set[int] = set()
        for chunk in _iter_model_chunks(self.model):
            for name, param in chunk.named_parameters():
                if any(fnmatch.fnmatch(name, glob) for glob in _ENVELOPE_PARAM_GLOBS):
                    ids.add(id(param))
        return ids

    def _tag_envelope_groups_by_params(self) -> int:
        """Tag the optimizer group(s) holding the envelope parameters; returns the count."""
        return self._tag_groups_by_param_ids(self._envelope_params(), "_chi_envelope", "lr_warmup_envelope")

    def _tag_groups_by_param_ids(self, env_ids: set[int], tag: str, label: str) -> int:
        """Tag the optimizer group(s) holding the given model parameters; returns the count.

        Distributed (ZeRO-1) optimizers hold anonymous flat shards, but keep
        ``model_param_group_index_map`` (model param -> (group index, order)); plain
        optimizers hold the model params themselves. ``ChainedOptimizer`` aggregates both.
        """
        subs = list(getattr(self.optimizer, "chained_optimizers", None) or [self.optimizer])
        diag: list[str] = [f"params={len(env_ids)} optimizer={type(self.optimizer).__name__} subs={len(subs)}"]
        if not env_ids:
            _print_rank_0(f"{label}: group tag by params: " + " ".join(diag))
            return 0
        tagged = 0
        for si, sub in enumerate(subs):
            groups = list(sub.param_groups)
            index_map = getattr(sub, "model_param_group_index_map", None)
            # The Megatron distributed optimizer keys its map by the MODEL param; the inner
            # torch optimizer may also be reachable (``sub.optimizer``) with shard params.
            hit: set[int] = set()
            matched = 0
            if index_map:
                for param, (gi, _order) in index_map.items():
                    if id(param) in env_ids:
                        hit.add(int(gi))
                        matched += 1
            for gi, pg in enumerate(groups):
                if any(id(p) in env_ids for p in pg.get("params", ())):
                    hit.add(gi)
                    matched += 1
            # ZeRO-1: ``model_param_group_index_map`` and the shard ``params`` hold only THIS rank's
            # shards, and the envelope scalars land on one or two of the DP ranks (rank 0 may own none
            # and declare the schedule INERT while the owning ranks tag it silently). The group
            # layout is identical on every rank, so reduce the hit set over the world.
            local = torch.zeros(len(groups), dtype=torch.int32)
            for gi in hit:
                if gi < len(groups):
                    local[gi] = 1
            if _dist_ok():
                dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
                shared = local.to(dev) if dev is not None else local.clone()
                torch.distributed.all_reduce(shared, op=torch.distributed.ReduceOp.MAX)
                hit = {int(i) for i in torch.nonzero(shared.cpu(), as_tuple=False).flatten().tolist()}
            sizes = [sum(int(p.numel()) for p in pg.get("params", ()) if hasattr(p, "numel")) for pg in groups]
            diag.append(
                f"sub{si}={type(sub).__name__} groups={len(groups)} index_map={len(index_map) if index_map else 0} "
                f"matched_local={matched} hits_world={sorted(hit)} group_numel_local={sizes}"
            )
            for gi in sorted(hit):
                if gi < len(groups) and not groups[gi].get(tag):
                    groups[gi][tag] = True
                    groups[gi]["default_config"] = False
                    tagged += 1
        _print_rank_0(f"{label}: group tag by params: " + " | ".join(diag))
        return tagged

    def _restore_envelope_group_lrs(self) -> None:
        """Pin the envelope group's ``max_lr`` / ``min_lr`` to the configured geometry peak and
        floor, and undo the resume collision on the other groups (a backbone group that
        inherited the envelope peak goes back to the scheduler's ``max_lr`` / ``min_lr``)."""
        peak = self._env_peak_lr
        if peak is None or self.optimizer is None:
            return
        floor = peak * float(self._env_min_lr_ratio if self._env_decay_end_iters else 1.0)
        sched = self.opt_param_scheduler
        sched_max = getattr(sched, "max_lr", None)
        sched_min = getattr(sched, "min_lr", None)
        fixed_env = fixed_other = 0
        for pg in self.optimizer.param_groups:
            if pg.get("_chi_envelope"):
                if pg.get("max_lr") != peak or pg.get("min_lr") != floor:
                    fixed_env += 1
                pg["max_lr"] = peak
                pg["min_lr"] = floor
            elif sched_max is not None and "max_lr" in pg and pg["max_lr"] != sched_max:
                pg["max_lr"] = sched_max
                if sched_min is not None:
                    pg["min_lr"] = sched_min
                fixed_other += 1
        if fixed_env or fixed_other:
            _print_rank_0(
                f"lr_warmup_envelope: restored envelope group max_lr={peak:.3g} min_lr={floor:.3g} "
                f"({fixed_env} group(s) corrected) and reset {fixed_other} backbone group(s) that had "
                "inherited it through the resume param-group collision."
            )

    @property
    def enabled(self) -> bool:
        return self.ema is not None or self.async_boundary is not None

    def note_loss(self, loss_value: torch.Tensor) -> None:
        """Accumulate a per-microbatch loss tensor for the loss-spike arm.

        Stays on-device (no host sync); a non-finite microbatch propagates so the spike
        check still reacts after the per-step reduce.
        """
        # clone: Megatron divides the loss_func output IN PLACE by num_microbatches right after
        # (schedules.forward_step_calc_loss); an fp64 total would otherwise reach here as an alias of that tensor
        # (``.to(float64)`` / ``detach`` share storage) and be noted divided.
        loss = loss_value.detach().to(torch.float64).reshape(()).clone()
        self._loss_sum = loss if self._loss_sum is None else self._loss_sum + loss
        self._loss_count += 1

    def consume_step_loss(self) -> tuple[torch.Tensor, int] | None:
        """Local ``(loss_sum, count)`` since the last step, then reset. ``None`` if none."""
        if self._loss_count == 0:
            return None
        result = (self._loss_sum, self._loss_count)
        self._loss_sum = None
        self._loss_count = 0
        return result

    def ema_update_pre_step(self) -> None:
        """Advance the shadow from the CURRENT, pre-step params.

        Called from ``_wrap_optimizer_step`` BEFORE ``original_step``. At that point
        this iteration's forward pre-hooks have already all-gathered every bucket, so
        ``param.data`` is the complete, rank-identical step-(N-1) weight set -- exactly
        what a post-step ``start_param_sync(force_sync=True)`` would buy, for
        free. ``_ParamGatherWatch.assert_gathered`` proves the premise (cheap, no
        collectives) rather than assuming it.

        Consequence: the shadow is ONE STEP LAGGED versus a post-step update. Same
        decay, same fixed point, ``num_updates`` offset by one. On the changeover step
        the params of the last pre-change step get averaged a second time (an extra
        ``1 - decay`` pull toward a vector already in the shadow); immaterial at
        decay=0.999.

        Skip semantics are preserved by keying on the PREVIOUS step's outcome: the
        params being averaged are that step's output, so a rejected (spike-skipped)
        step contributes no update, one update per successful step.
        """
        if self.ema is None:
            return
        if not self._last_step_successful:
            # Previous step was skipped: params are byte-identical to the ones already
            # averaged, and a skipped step does not update the shadow.
            return
        if self._param_gather_watch is not None:
            self._param_gather_watch.assert_gathered()
        self.ema.update()

    def note_params_updated(self) -> None:
        """Called immediately before ``optimizer.step()`` writes this rank's shard."""
        if self._param_gather_watch is not None:
            self._param_gather_watch.note_params_updated()

    def note_step_outcome(self, update_successful: bool) -> None:
        """Latch whether the step that just ran actually updated the params."""
        self._last_step_successful = bool(update_successful)

    def _verify_ema_replicated(self) -> None:
        """Log the cross-rank spread of the EMA shadow (two scalar reductions).

        The shadows must be identical across DP ranks (one shared sidecar); gathers a
        (sum, sum-of-squares) fingerprint per rank and reports the max spread so a
        divergence shows in the logs. Diagnostic, not a gate.
        """
        if not (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1):
            return
        with torch.no_grad():
            dev = self.ema.shadow[0].device if self.ema.shadow else torch.device("cpu")
            fp = torch.zeros(2, dtype=torch.float64, device=dev)
            for t in self.ema.shadow:
                tf = t.double()
                fp[0] += tf.sum()
                fp[1] += (tf * tf).sum()
            world = torch.distributed.get_world_size()
            buf = [torch.zeros_like(fp) for _ in range(world)]
            torch.distributed.all_gather(buf, fp)
            stacked = torch.stack(buf)
            spread = (stacked.max(dim=0).values - stacked.min(dim=0).values).abs().max().item()
            scale = stacked.abs().max().item() or 1.0
            rel = spread / scale
            verdict = "OK replicated" if rel < 1e-9 else "WARN shadows DIVERGED across ranks"
            _print_rank_0(f"EMA consistency: abs_spread={spread:.3e} rel={rel:.2e} [{verdict}]")

    def maybe_load_ema(self) -> None:
        if self.ema is None or not getattr(self.args, "load", None):
            return
        # Every rank loads the one shared sidecar (the replicated per-param schema).
        path = _ema_shared_path(self.args.load, self.args.iteration)
        if not os.path.exists(path):
            _print_rank_0(f"EMA sidecar not found at {path}; initializing from model params.")
            return
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)  # tensors and numbers only
        except Exception as exc:
            # A truncated/unreadable sidecar (e.g. SIGTERM mid-write) must not crash-loop
            # resume: treat like a missing file and reinit from model params. Only EMA
            # continuity is lost (the model/optim checkpoint is separate); it
            # re-accumulates under the decay.
            _print_rank_0(
                f"EMA sidecar at {path} is unreadable ({exc}); reinitializing EMA from current model params."
            )
            return
        try:
            self.ema.load_state_dict(state)
        except RuntimeError as exc:
            # A sidecar of another model layout misaligns the shadow: reinit rather than crash.
            _print_rank_0(f"EMA sidecar mismatch ({exc}); reinitializing EMA from current model params.")
            return
        _print_rank_0(f"loaded EMA sidecar for iteration {self.args.iteration} (updates={self.ema.num_updates})")

    def maybe_prune_checkpoints(self) -> None:
        """Drop all but the newest ``checkpoint.keep_last_n`` training checkpoints.

        Rank 0 only: 32 ranks racing to ``rmtree`` the same tree would half-delete
        it. EMA sidecars are out of scope by construction -- see
        ``chi.trainers.shared.checkpoint_retention``.
        """
        if self._keep_last_n is None:
            return
        save_dir = getattr(self.args, "save", None)
        if not save_dir or (torch.distributed.is_initialized() and torch.distributed.get_rank() != 0):
            return
        from chi.trainers.shared.checkpoint_retention import prune_old_checkpoints

        prune_old_checkpoints(save_dir, self._keep_last_n, keep_every=self._keep_every_n_iters, log=_print_rank_0)

    def maybe_save_ema(self, iteration: int) -> None:
        if self.ema is None or not getattr(self.args, "save", None):
            return
        # All ranks run the consistency check (a collective) first; then only rank 0
        # writes the shared sidecar -- shadows are identical (every rank averaged the
        # same all-gathered pre-step params), so rank 0 stands in for all.
        self._verify_ema_replicated()
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if rank != 0:
            return
        state = self.ema.state_dict()
        path = _ema_shared_path(self.args.save, iteration)
        # Atomic save: write to .tmp then os.replace (atomic on the same filesystem) so
        # a SIGTERM mid-write can only truncate the .tmp; resume sees the previous
        # complete file or nothing (reinit), never a corrupt zip. The makedirs sits
        # INSIDE the best-effort block: a filesystem that goes read-only under ``ema/``
        # would otherwise raise EROFS at the directory creation and kill the run at its first save.
        tmp = f"{path}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(state, tmp)
            os.replace(tmp, path)
        except Exception as exc:
            # A transient filesystem I/O error must not crash training: the sidecar is
            # best-effort and the model/optim checkpoint saves separately. Warn, drop the
            # partial temp, continue -- the next boundary retries and resume
            # reinit-from-params covers a missing sidecar. Purely local write (no
            # collective), so skipping on a subset of ranks can't deadlock.
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            print(
                f"WARNING: EMA sidecar save failed at {path} ({exc}); skipping this "
                "EMA checkpoint and continuing training.",
                flush=True,
            )

    def apply_step_warmup(self, step: int) -> None:
        """Overwrite the envelope group's per-step lr with its step-keyed curve (no-op unless enabled).

        Fires once per optimizer step. Reads the peak from the group's ``max_lr`` (so it
        composes with the resume-discount/override paths) and sets ``lr = max_lr * factor``,
        keyed on the optimizer-iteration counter, so the curve spans exactly its iterations
        however the batch ramps.

        The per-group factor is ``chi.trainers.shared.param_groups.group_lr_factor``, the
        same pure function the toolkit's envelope schedule is built from. It is
        ``None`` (write nothing) for every backbone group: those keep the lr that Megatron's own
        scheduler (warmup, decay) wrote before this call.
        """
        schedule = _step_lr_schedule(self)
        if schedule.envelope is None or self.optimizer is None:
            return
        # Publish the envelope LR even on the steps the hook writes nothing: at peak the
        # value is still the live one and the log would otherwise go stale for exactly the
        # steps where the geometry moves fastest.
        factor_env = schedule.envelope.factor(step)
        global _LAST_ENVELOPE_LR
        for param_group in self.optimizer.param_groups:
            if param_group.get("_chi_envelope"):
                peak_env = param_group.get("max_lr", param_group.get("lr"))
                if peak_env is not None:
                    _LAST_ENVELOPE_LR = float(peak_env) * float(factor_env)
                break
        for param_group in self.optimizer.param_groups:
            is_env = bool(param_group.get("_chi_envelope"))
            factor = group_lr_factor(step, ENVELOPE if is_env else BACKBONE, schedule)
            if factor is None:
                continue
            peak = param_group.get("max_lr", param_group.get("lr"))
            if peak is None:
                continue
            param_group["lr"] = peak * factor

    def maybe_apply_lr_resume_discount(self) -> None:
        factor = float(get_active_run_config().training.hooks.resume.lr_discount_factor)
        if factor == 1.0 or not getattr(self.args, "load", None):
            return
        if self.optimizer is None or self.opt_param_scheduler is None:
            return
        for attr in ("init_lr", "max_lr", "min_lr"):
            if hasattr(self.opt_param_scheduler, attr):
                setattr(self.opt_param_scheduler, attr, getattr(self.opt_param_scheduler, attr) * factor)
        for param_group in self.optimizer.param_groups:
            for key in ("lr", "max_lr", "min_lr"):
                if key in param_group:
                    param_group[key] *= factor
        self.opt_param_scheduler.step(0)
        _print_rank_0(f"applied LR resume discount factor: {factor}")

    def maybe_override_param_group_lr(self) -> None:
        """Make ``--override-opt_param-scheduler`` actually change the applied lr.

        ``get_lr`` prefers the per-group ``max_lr``/``min_lr`` that resume restores over
        the scheduler's own, so the override (scheduler attrs only) has no effect. Copy
        the scheduler's args-derived values onto the groups and re-step. No-op without
        ``--load`` or override off.
        """
        if not getattr(self.args, "load", None):
            return
        if not bool(get_active_run_config().training.hooks.resume.get("override_opt_param_scheduler", False)):
            return
        sched = self.opt_param_scheduler
        if sched is None or self.optimizer is None:
            return
        max_lr = getattr(sched, "max_lr", None)
        min_lr = getattr(sched, "min_lr", None)
        changed = 0
        for param_group in self.optimizer.param_groups:
            if param_group.get("_chi_envelope"):
                # The geometry-envelope group has its own peak / floor (hooks.lr_warmup_envelope,
                # injected at construction and restored by resume). The override is the
                # BACKBONE's lr: copying it here would drop the envelope peak to the
                # backbone value on every relaunch with an overridden lr.
                continue
            if max_lr is not None and "max_lr" in param_group:
                param_group["max_lr"] = max_lr
                changed += 1
            if min_lr is not None and "min_lr" in param_group:
                param_group["min_lr"] = min_lr
        sched.step(0)  # propagate corrected max_lr/min_lr to param_group['lr']
        _print_rank_0(
            f"override-opt_param-scheduler: reset {changed} param-group max_lr/min_lr "
            f"(max_lr={max_lr}, min_lr={min_lr}) so the override changes the applied lr"
        )

    def maybe_apply_envelope_init(self) -> None:
        """From-scratch geometry-envelope init from a JSON of converged per-layer values.

        Opt-in via ``hooks.envelope_init.from`` (a JSON of a run's per-layer cutoff /
        alpha / beta exported from a prior run). Applies ONLY at iteration 0 so the geometry
        starts at a good operating point instead of the scalar init; on resume the trained
        checkpoint values take over and this is a no-op. Reuses the resume-repair's
        per-layer stacking (``_mcore_envelope_targets``) so the ``layer_number`` mapping
        stays consistent. Cutoff is written directly (stored raw == physical within
        [1, 30]); alpha / beta must be pre-inverted (``raw = inverse_softplus(physical)``)
        by whoever writes the JSON.
        """
        cfg = get_active_run_config().training.hooks.get("envelope_init")
        src = cfg.get("from") if cfg else None
        if not src:
            return
        iteration = int(getattr(self.args, "iteration", 0) or 0)
        # `force_on_resume` (default off) also applies the JSON on a RESUME, overwriting the
        # checkpoint's trained envelope. Needed to fine-tune with a deliberately changed geometry: the
        # envelope tensors are persistent (they are in the torch_dist checkpoint as
        # `model.embedding.disp_envelope.*`), so a config-only change to
        # `model.embedding_manual_cutoff` is silently overwritten on resume and the run
        # would train with the ORIGINAL geometry while appearing to use the new one.
        force_on_resume = bool(cfg.get("force_on_resume", False))
        if iteration != 0 and not force_on_resume:
            return  # only initialize a fresh run; resume keeps the trained values
        try:
            spec = read_envelope_init(src)
        except Exception as exc:
            _print_rank_0(f"envelope_init: could not read {src} ({exc!r}); skipped.")
            return
        _, n = envelope_init_load(spec)
        if n == 0:
            _print_rank_0(f"envelope_init: no cutoff entries in {src}; skipped.")
            return
        hgs, egs = spec.get("head_groups") or {}, spec.get("embed_groups") or {}
        applied = apply_envelope_init(spec, _mcore_envelope_targets(self.model))
        if applied:
            optimizers = getattr(self.optimizer, "chained_optimizers", [self.optimizer])
            for opt in optimizers:
                if hasattr(opt, "_copy_model_params_to_main_params"):
                    opt._copy_model_params_to_main_params()
        _print_rank_0(
            f"envelope_init: applied {applied} envelope tensors from {src} "
            f"({n}-layer cutoff/alpha/beta + disp"
            f"{' + head_groups' if hgs else ''}{' + embed_groups' if egs else ''}; "
            f"{'FORCED on resume @ iter ' + str(iteration) if iteration != 0 else 'from-scratch init @ iter 0'})."
        )

    @contextmanager
    def maybe_ema_eval(self) -> Iterator[None]:
        disable_eval = get_active_run_config().training.hooks.ema.disable_eval
        if self.ema is None or disable_eval:
            yield
            return
        with self.ema.average_parameters():
            yield


def install_megatron_training_features() -> None:
    """Patch Megatron setup/checkpoint helpers for the training features."""

    import megatron.training.training as training

    if getattr(training.setup_model_and_optimizer, "_chi_training_features_patch", False):
        return

    # Envelope LR schedule: when hooks.lr_warmup_envelope is set, inject a config_override
    # so the geometry-envelope params get their own optimizer param group.
    # setup_model_and_optimizer calls get_megatron_optimizer_config(args) internally; wrap
    # it to add our ParamKey -> ParamGroupOverride (separate max_lr/min_lr => own group).
    # The step hook then drives that group with the envelope curve. Group construction (not
    # a post-hoc split) so the ZeRO-1 distributed optimizer buckets it correctly and the
    # group set is rank-aligned (DCP-safe).
    _run_cfg = get_active_run_config()
    env_hook = _run_cfg.training.hooks.get("lr_warmup_envelope")
    # Weight-decay policy (training.optimizer.wd_policy): which norms / embeddings / biases
    # are decayed. Default == Megatron's classic rule, so the hook below is inert unless set.
    from chi.trainers.shared.wd_policy import WDPolicy, wd_excluded

    _opt_cfg = _run_cfg.training.get("optimizer")
    wd_policy = WDPolicy.from_cfg(_opt_cfg.get("wd_policy") if _opt_cfg is not None else None)
    if (env_hook or not wd_policy.is_default) and not getattr(
        training.get_megatron_optimizer_config, "_chi_training_features_patch", False
    ):
        from megatron.core.optimizer.optimizer_config import ParamKey
        from megatron.core.optimizer_param_scheduler import ParamGroupOverride

        _original_get_opt_cfg = training.get_megatron_optimizer_config

        def wrapped_get_megatron_optimizer_config(mg_args: Any) -> Any:
            config, overrides = _original_get_opt_cfg(mg_args)
            overrides = dict(overrides) if overrides else {}
            if not wd_policy.is_default:
                # Megatron raises on CONFLICTING overrides for one param, so the standard
                # "1-D or bias -> wd_mult 0" key must be REPLACED (not supplemented) by a
                # predicate that encodes the policy. Its ParamGroupOverride is exactly
                # {wd_mult: 0.0}; anything else (decoupled LR etc.) is kept.
                from megatron.core.optimizer.optimizer_config import ParamWithNamePredicate

                dropped = [k for k, v in overrides.items() if dict(v) == {"wd_mult": 0.0}]
                for k in dropped:
                    overrides.pop(k)

                def _policy_fn(param: Any, name: str) -> bool:
                    excluded = wd_excluded(name, param.dim(), wd_policy)
                    # Recorded for _log_weight_decay_groups: the predicate is the ONE place
                    # where Megatron's per-parameter decision is visible by name (the
                    # distributed optimizer's param groups hold anonymous flat shards).
                    _WD_DECISIONS[name] = (bool(excluded), int(param.dim()), int(param.numel()))
                    return excluded

                _WD_DECISIONS.clear()
                pred = ParamWithNamePredicate(name="wd_policy", fn=_policy_fn)
                overrides[ParamKey(with_name_predicate=pred)] = ParamGroupOverride(wd_mult=0.0)
                _print_rank_0(
                    f"wd_policy: norms={wd_policy.norms} embeddings={wd_policy.embeddings} "
                    f"biases={wd_policy.biases} (replaced {len(dropped)} standard no-decay key(s))."
                )
            if env_hook:
                peak = env_hook.get("peak_lr")
                env_peak = float(peak) if peak is not None else float(config.lr)
                has_decay = bool(env_hook.get("decay_start_iters") or env_hook.get("decay_end_iters"))
                env_min_ratio = float(env_hook.get("min_lr_ratio", 0.0)) if has_decay else 1.0
                overrides[ParamKey(name=_ENVELOPE_PARAM_GLOBS)] = ParamGroupOverride(
                    max_lr=env_peak,
                    min_lr=env_peak * env_min_ratio,
                )
                _print_rank_0(
                    f"lr_warmup_envelope: envelope param group max_lr={env_peak:.3g} "
                    f"min_lr={env_peak * env_min_ratio:.3g} (warmup/decay curve owned by the step hook)."
                )
            return config, overrides

        setattr(wrapped_get_megatron_optimizer_config, "_chi_training_features_patch", True)
        training.get_megatron_optimizer_config = wrapped_get_megatron_optimizer_config

    # The async step boundary (always on): must precede setup_model_and_optimizer -- the factory
    # instantiates the class it finds bound to megatron.core.optimizer.Adam.
    install_capturable_fused_adam()
    _print_rank_0("async step boundary: TE FusedAdam(capturable=True) installed for the optimizer build.")

    original_setup = training.setup_model_and_optimizer
    original_save_checkpoint = training.save_checkpoint
    original_evaluate = training.evaluate

    def wrapped_setup_model_and_optimizer(*args: Any, **kwargs: Any) -> Any:
        model, optimizer, opt_param_scheduler = original_setup(*args, **kwargs)
        megatron_args = training.get_args()
        manager = TrainingFeatureManager(model, optimizer, opt_param_scheduler, megatron_args)
        training._chi_training_feature_manager = manager
        if optimizer is not None:
            _attach_optimizer_dcp_debug(model, optimizer)
            _log_weight_decay_groups(model, optimizer)
        # LR resume-discount + scheduler-override (no-ops at factor 1.0 / off / no --load).
        manager.maybe_apply_lr_resume_discount()
        manager.maybe_override_param_group_lr()
        # From-scratch geometry init from converged envelope values (opt-in; iter-0 only).
        manager.maybe_apply_envelope_init()
        # The shared from-scratch init of the parity tests (iteration 0 only; after envelope_init).
        # Wrap the scheduler so the envelope curve persists after Megatron's scheduler.step
        # (else it resets lr to the group's peak). Apply once now so the first
        # post-resume update is on the curve.
        if manager._env_enabled and opt_param_scheduler is not None:
            _wrap_scheduler_step(opt_param_scheduler, manager)
            manager.apply_step_warmup(int(getattr(megatron_args, "iteration", 0)))
            _print_rank_0(
                f"enabled envelope LR schedule: warmup={manager._env_warmup_iters} "
                f"decay={manager._env_decay_start_iters}->{manager._env_decay_end_iters} "
                f"style={manager._env_decay_style} min_lr_ratio={manager._env_min_lr_ratio} "
                "(cutoff/alpha/beta group, independent of backbone)"
            )
        if optimizer is None and manager.ema is not None:
            # --skip-train (training.schedule.eval_only) builds no optimizer, but the evaluation swaps the EMA in
            # (maybe_ema_eval): it must be the checkpoint's, not a seed from the raw weights.
            manager.maybe_load_ema()
        if optimizer is not None:
            _wrap_optimizer_step(optimizer, manager)
            manager.maybe_load_ema()
            enabled = []
            if manager.async_boundary is not None:
                enabled.append(
                    "async-step-boundary(device clip"
                    + (", device grad-spike-skip" if manager.async_boundary.skipper is not None else "")
                    + ")"
                )
            if manager.ema is not None:
                enabled.append(f"ema(decay={manager.ema.decay})")
            if manager._env_enabled:
                enabled.append("envelope-lr")
            _print_rank_0("enabled training features: " + ", ".join(enabled))
        return model, optimizer, opt_param_scheduler

    def wrapped_save_checkpoint(*args: Any, **kwargs: Any) -> Any:
        result = original_save_checkpoint(*args, **kwargs)
        manager = getattr(training, "_chi_training_feature_manager", None)
        if manager is not None:
            iteration = args[0] if args else kwargs.get("iteration", manager.args.iteration)
            manager.maybe_save_ema(int(iteration))
            # AFTER the save (and after the EMA sidecar), so a crash mid-save can
            # never leave the run with nothing to resume from.
            manager.maybe_prune_checkpoints()
        return result

    def wrapped_evaluate(*args: Any, **kwargs: Any) -> Any:
        manager = getattr(training, "_chi_training_feature_manager", None)
        if manager is None:
            return original_evaluate(*args, **kwargs)
        with manager.maybe_ema_eval():
            return original_evaluate(*args, **kwargs)

    setattr(wrapped_setup_model_and_optimizer, "_chi_training_features_patch", True)
    setattr(wrapped_save_checkpoint, "_chi_training_features_patch", True)
    setattr(wrapped_evaluate, "_chi_training_features_patch", True)
    training.setup_model_and_optimizer = wrapped_setup_model_and_optimizer
    training.save_checkpoint = wrapped_save_checkpoint
    training.evaluate = wrapped_evaluate


def _attach_optimizer_dcp_debug(model: Any, optimizer: Any) -> None:
    """Print useful param details if Megatron optimizer DCP mapping fails."""
    target = getattr(optimizer, "chained_optimizers", [optimizer])[0]
    if getattr(target, "_chi_dcp_debug_wrapped", False):
        return
    if not hasattr(target, "sharded_state_dict"):
        return

    param_names = _param_names_by_identity(model)
    original = target.sharded_state_dict

    def wrapped_sharded_state_dict(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except KeyError as exc:
            missing = exc.args[0]
            _print_any_rank(f"optimizer DCP missing param id: {missing!r}")
            try:
                state = target.state_dict()
                optim_groups = state.get("optimizer", {}).get("param_groups", [])
                fp32_from_fp16_groups = state.get("fp32_from_fp16_params", [])
                model_params = list(chain.from_iterable(g for g in target.float16_groups))
                fp32_model_params = list(chain.from_iterable(g for g in target.fp32_from_fp32_groups))
                idx = int(missing)
                _print_any_rank(
                    "optimizer DCP group sizes: "
                    f"float16_model={[len(g) for g in target.float16_groups]}, "
                    f"fp32_shadow={[len(g) for g in target.fp32_from_float16_groups]}, "
                    f"fp32_model={[len(g) for g in target.fp32_from_fp32_groups]}, "
                    f"optim_state_groups={[len(g.get('params', [])) for g in optim_groups]}"
                )
                for group_idx, (optim_group, fp32_group) in enumerate(
                    zip(optim_groups, fp32_from_fp16_groups, strict=False)
                ):
                    optim_param_ids = list(optim_group.get("params", []))
                    _print_any_rank(
                        "optimizer DCP optim group "
                        f"{group_idx}: param_ids={optim_param_ids}, "
                        f"fp32_from_fp16_len={len(fp32_group)}"
                    )
                    if missing in optim_param_ids:
                        local_idx = optim_param_ids.index(missing)
                        model_group = target.float16_groups[group_idx]
                        fp32_group_params = target.fp32_from_float16_groups[group_idx]
                        if local_idx < len(model_group):
                            model_param = model_group[local_idx]
                            _print_param_debug(
                                f"missing id {missing} as float16 group {group_idx}[{local_idx}]",
                                model_param,
                                param_names,
                            )
                        else:
                            _print_any_rank(
                                "missing id maps past the float16 group: "
                                f"group={group_idx}, local_idx={local_idx}, "
                                f"float16_group_len={len(model_group)}, "
                                f"fp32_shadow_len={len(fp32_group_params)}"
                            )
                if 0 <= idx < len(model_params):
                    p = model_params[idx]
                    name = param_names.get(id(p), "<unknown>")
                    _print_any_rank(
                        "optimizer DCP missing param detail: "
                        f"idx={idx}, name={name}, shape={tuple(p.shape)}, "
                        f"dtype={p.dtype}, requires_grad={p.requires_grad}"
                    )
                else:
                    _print_any_rank(
                        "optimizer DCP missing param id is outside float16 model order: "
                        f"id={idx}, float16_param_count={len(model_params)}"
                    )
                _print_any_rank("optimizer DCP float16 model param order:")
                for i, param in enumerate(model_params):
                    _print_param_debug(str(i), param, param_names)
                if fp32_model_params:
                    _print_any_rank("optimizer DCP fp32 model params:")
                    for i, param in enumerate(fp32_model_params):
                        _print_param_debug(str(i), param, param_names)
            except Exception as debug_exc:
                _print_any_rank(f"optimizer DCP debug failed while handling {missing!r}: {debug_exc!r}")
            raise

    target.sharded_state_dict = wrapped_sharded_state_dict
    target._chi_dcp_debug_wrapped = True


def _log_weight_decay_groups(model: Any, optimizer: Any) -> None:
    """Print, once, which parameters the weight-decay policy decayed and which it spared.

    ``training.optimizer.wd_policy`` reaches Megatron as a ``ParamGroupOverride`` name
    predicate. The distributed optimizer's ``param_groups`` hold anonymous flattened
    shards, so the groups themselves cannot be audited by name; the predicate's recorded
    decisions (``_WD_DECISIONS``) can. This reports, per parameter kind (QK-norm gains,
    other norm gains, embedding tables, biases, other 1-D, matrices), how many tensors /
    params were decayed vs. excluded, lists every model parameter Megatron NEVER consulted
    (such a parameter falls back to whatever the remaining overrides say -- with the
    standard 1-D no-decay key removed, that would be DECAYED), and finally the shard-level
    group sizes by ``wd_mult`` as a cross-check. Rank 0 only; never raises.
    """
    try:
        from chi.trainers.shared.wd_policy import (
            WDPolicy,
            is_embedding_table,
            is_norm_gain,
            is_qk_norm_gain,
        )

        run_cfg = get_active_run_config()
        opt_cfg = run_cfg.training.get("optimizer")
        policy = WDPolicy.from_cfg(opt_cfg.get("wd_policy") if opt_cfg is not None else None)
        wd = getattr(getattr(optimizer, "config", None), "weight_decay", "?")
        lines = [
            f"weight-decay policy report (norms={policy.norms} embeddings={policy.embeddings} "
            f"biases={policy.biases}; weight_decay={wd}):"
        ]
        if policy.is_default:
            lines.append(
                "  default policy -> Megatron's standard rule: 1-D tensors and biases undecayed, all else decayed."
            )
        else:

            def kind(name: str, ndim: int) -> str:
                if name.endswith(".bias"):
                    return "bias"
                if is_qk_norm_gain(name):
                    return "qk_norm"
                if is_norm_gain(name):
                    return "norm"
                if is_embedding_table(name):
                    return "embedding"
                return "1d" if ndim <= 1 else "matrix"

            def strip(name: str) -> str:
                name = re.sub(r"^chunk\d+\.", "", name)
                while name.startswith("module."):
                    name = name[len("module.") :]
                return name

            kinds = ("matrix", "embedding", "qk_norm", "norm", "bias", "1d")
            tally = {k: {"decayed": [0, 0], "excluded": [0, 0]} for k in kinds}
            for name, (excluded, ndim, numel) in _WD_DECISIONS.items():
                slot = tally[kind(strip(name), ndim)]["excluded" if excluded else "decayed"]
                slot[0] += 1
                slot[1] += numel
            for k in kinds:
                d, e = tally[k]["decayed"], tally[k]["excluded"]
                if d[0] or e[0]:
                    lines.append(f"  {k:9s}: decayed {d[0]:3d}t/{d[1]:>12,}p   excluded {e[0]:3d}t/{e[1]:>12,}p")
            consulted = {strip(n) for n in _WD_DECISIONS}
            missing = []
            for chunk in _iter_model_chunks(model):
                inner = chunk
                seen: set[int] = set()
                while hasattr(inner, "module") and id(inner) not in seen:
                    seen.add(id(inner))
                    inner = inner.module
                for name, param in inner.named_parameters():
                    if param.requires_grad and strip(name) not in consulted:
                        missing.append(f"{name} shape={tuple(param.shape)}")
            if missing:
                lines.append(
                    f"  WARNING: {len(missing)} trainable parameter(s) never reached the wd_policy predicate:"
                )
                lines.extend(f"    {m}" for m in missing[:20])
            else:
                lines.append(
                    f"  every trainable parameter ({len(consulted)}) was routed through the wd_policy predicate."
                )
            names_qk = sorted(strip(n) for n, (ex, _, _) in _WD_DECISIONS.items() if is_qk_norm_gain(n) and not ex)
            names_emb = sorted(strip(n) for n, (ex, _, _) in _WD_DECISIONS.items() if is_embedding_table(n) and ex)
            if names_qk:
                lines.append(f"  decayed QK-norm gains e.g. {names_qk[0]} (+{len(names_qk) - 1} more)")
            if names_emb:
                lines.append(f"  undecayed embedding tables: {', '.join(names_emb)}")
        # Ground truth: the distributed optimizer keeps model_param -> (group index, order);
        # the group's wd_mult is where the parameter ACTUALLY landed. (The shard-level
        # group sizes below are this rank's slice of contiguous buckets and need not
        # reflect the global split, so they are only a sanity cross-check.)
        placed: dict[str, float] = {}
        names = _param_names_by_identity(model)
        chained = getattr(optimizer, "chained_optimizers", None) or [optimizer]
        for opt in chained:
            gmap = getattr(opt, "model_param_group_index_map", None)
            groups = getattr(opt, "param_groups", None)
            if not gmap or groups is None:
                continue
            for param, (gi, _order) in gmap.items():
                placed[names.get(id(param), f"<unknown id={id(param)}>")] = float(groups[gi].get("wd_mult", 1.0))
        # The distributed optimizer's map only covers the parameters THIS rank owns a
        # shard of, so merge the maps across the data-parallel group (every rank runs
        # this function; only rank 0 prints).
        if placed and _dist_ok():
            gathered: list[dict[str, float] | None] = [None] * torch.distributed.get_world_size(_data_parallel_group())
            torch.distributed.all_gather_object(gathered, placed, group=_data_parallel_group())
            for part in gathered:
                if part:
                    placed.update(part)
        if placed and not policy.is_default:
            actual = {k: {"decayed": [0, 0], "excluded": [0, 0]} for k in kinds}
            mismatch = []
            decisions = {strip(n): ex for n, (ex, _, _) in _WD_DECISIONS.items()}
            for name, wd_mult in placed.items():
                bare = strip(name)
                param_kind = "?"
                for pname, param in (
                    (n, q) for chunk in _iter_model_chunks(model) for n, q in chunk.named_parameters()
                ):
                    if strip(pname) == bare:
                        param_kind = kind(bare, param.dim())
                        actual[param_kind]["excluded" if wd_mult == 0.0 else "decayed"][0] += 1
                        actual[param_kind]["excluded" if wd_mult == 0.0 else "decayed"][1] += param.numel()
                        break
                want_excluded = decisions.get(bare)
                if want_excluded is not None and want_excluded != (wd_mult == 0.0):
                    mismatch.append(
                        f"{bare}: predicate said {'exclude' if want_excluded else 'decay'}, landed wd_mult={wd_mult:g}"
                    )
            lines.append(
                f"  ACTUAL placement ({len(placed)} model params via model_param_group_index_map, all DP ranks):"
            )
            for k in kinds:
                d, e = actual[k]["decayed"], actual[k]["excluded"]
                if d[0] or e[0]:
                    lines.append(f"    {k:9s}: decayed {d[0]:3d}t/{d[1]:>12,}p   excluded {e[0]:3d}t/{e[1]:>12,}p")
            if mismatch:
                lines.append(
                    f"  wd_policy MISMATCH ({len(mismatch)}): the optimizer did not honour the predicate for:"
                )
                lines.extend(f"    {m}" for m in mismatch[:20])
            else:
                lines.append("  wd_policy check: every parameter landed where the policy put it.")
        for gi, group in enumerate(getattr(optimizer, "param_groups", []) or []):
            params = group.get("params", [])
            numel = sum(int(p.numel()) for p in params)
            lines.append(
                f"  rank-local shard group {gi}: wd_mult={float(group.get('wd_mult', 1.0)):g} "
                f"lr_mult={float(group.get('lr_mult', 1.0)):g} shards={len(params)} params={numel:,}"
            )
        _print_rank_0("\n".join(lines))
    except Exception as exc:  # noqa: BLE001 -- diagnostics must never take the run down
        _print_rank_0(f"weight-decay policy report skipped: {type(exc).__name__}: {exc}")


def _param_names_by_identity(model: Any) -> dict[int, str]:
    out: dict[int, str] = {}
    for chunk_idx, chunk in enumerate(_iter_model_chunks(model)):
        inner = chunk
        seen = set()
        while hasattr(inner, "module") and id(inner) not in seen:
            seen.add(id(inner))
            inner = inner.module
        for name, param in inner.named_parameters():
            out[id(param)] = f"chunk{chunk_idx}.{name}"
    return out


def _print_param_debug(label: str, param: torch.nn.Parameter, param_names: dict[int, str]) -> None:
    _print_any_rank(
        f"  {label}: {param_names.get(id(param), '<unknown>')} "
        f"shape={tuple(param.shape)} dtype={param.dtype} requires_grad={param.requires_grad}"
    )


def _print_any_rank(message: str) -> None:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    print(f"[rank {rank}] {message}", flush=True)


def _step_lr_schedule(manager: Any) -> StepLRSchedule:
    """The manager's ``hooks.lr_warmup_envelope`` curve (``None`` = off); Megatron's scheduler owns the backbone."""
    envelope = None
    if manager._env_enabled:
        envelope = StepCurve(
            warmup_iters=manager._env_warmup_iters or 0,
            decay_start_iters=manager._env_decay_start_iters,
            decay_end_iters=manager._env_decay_end_iters,
            min_lr_ratio=manager._env_min_lr_ratio,
            decay_style=manager._env_decay_style,
            start_iter=getattr(manager, "_env_start_iter", 0),
        )
    return StepLRSchedule(backbone=None, envelope=envelope)


def _wrap_scheduler_step(opt_param_scheduler: Any, manager: TrainingFeatureManager) -> None:
    """Re-apply the envelope curve after every scheduler step.

    Megatron runs ``optimizer.step()`` then ``opt_param_scheduler.step()``; the latter
    writes its own lr into every param group. Re-applying the envelope factor here makes
    the curve's lr the value that persists (fed to the next update, visible in logs)
    instead of being overwritten each step.
    """
    if getattr(opt_param_scheduler, "_chi_step_warmup_wrapped", False):
        return
    original_step = opt_param_scheduler.step

    def wrapped_sched_step(*args: Any, **kwargs: Any) -> Any:
        result = original_step(*args, **kwargs)
        it = int(getattr(manager.args, "curr_iteration", getattr(manager.args, "iteration", 0)))
        manager.apply_step_warmup(it)
        return result

    opt_param_scheduler.step = wrapped_sched_step
    opt_param_scheduler._chi_step_warmup_wrapped = True


def _wrap_optimizer_step(optimizer: Any, manager: TrainingFeatureManager) -> None:
    if getattr(optimizer, "_chi_training_features_wrapped", False):
        return
    # Megatron's train loop reads get_loss_scale().item() every iteration for logging;
    # keep that read off the device (no grad scaler -> constant 1.0). Lazy import: this
    # module stays importable without megatron.
    from chi.trainers.mcore.mcore_patches import patch_loss_scale_host

    patch_loss_scale_host(optimizer)

    @torch.no_grad()
    def wrapped_step(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        # Envelope curve before the weight update so this step's lr reflects it.
        # curr_iteration is the batch-invariant optimizer-step counter (restored on
        # resume); no-op unless hooks.lr_warmup_envelope is set.
        step = int(getattr(manager.args, "curr_iteration", getattr(manager.args, "iteration", 0)))
        manager.apply_step_warmup(step)
        # The LR each group steps with (the jsonl record's; read here, before the update and the scheduler):
        # device tensors are cloned on the device, floats kept -- no host sync.
        manager.step_lrs = [
            (g, g["lr"].detach().clone() if isinstance(g.get("lr"), torch.Tensor) else g.get("lr"))
            for opt in (getattr(optimizer, "chained_optimizers", None) or [optimizer])
            for g in getattr(getattr(opt, "optimizer", opt), "param_groups", [])
            if g.get("params")
        ]
        # Turn Megatron's params-norm / num-zeros probes on only for steps whose values
        # are actually reported. MUST run before original_step: log_num_zeros_in_grad is
        # read off the OptimizerConfig INSIDE the step.
        manager.apply_log_step_gate(step)
        # EMA reads the params BEFORE the update. Here they are still the fully
        # all-gathered step-(N-1) weights this iteration's forward pre-hooks produced --
        # complete and rank-identical -- so the shadow needs no forced param all-gather.
        # Reading them after the step instead saw a buffer fresh only inside this rank's
        # optimizer shard, which would force an extra all-gather per
        # iteration. ``note_params_updated`` then marks the buffer shard-fresh-only until the next
        # forward re-gathers it, which is what the next step's guard checks.
        manager.ema_update_pre_step()
        manager.note_params_updated()
        with cpu_section("optimizer"):
            update_successful, grad_norm, num_zeros_in_grad = _step_async_boundary(optimizer, manager, step)
        manager.note_step_outcome(update_successful)
        return update_successful, grad_norm, num_zeros_in_grad

    optimizer.step = wrapped_step
    optimizer._chi_training_features_wrapped = True


def _validate_async_step_boundary(run_cfg: Any) -> None:
    """Reject configurations the device-decided step does not cover (see async_step.py)."""
    training_cfg = run_cfg.training
    par = training_cfg.parallel
    mp = (
        int(par.get("tensor_model_parallel_size", 1) or 1)
        * int(par.get("pipeline_model_parallel_size", 1) or 1)
        * int(par.get("context_parallel_size", 1) or 1)
    )
    if mp != 1:
        raise ValueError(
            f"the async step boundary requires TP=PP=CP=1 (got model-parallel size {mp}): "
            "the per-step model-parallel stat reductions are only made sync-free at size 1."
        )
    if int(par.get("expert_model_parallel_size", 1) or 1) != 1:
        raise ValueError("the async step boundary does not support expert parallelism (ChainedOptimizer).")
    opt = training_cfg.get("optimizer")
    if opt is not None and str(opt.get("name", "adam")).lower() != "adam":
        raise ValueError("the async step boundary requires optimizer.name=adam (TE FusedAdam).")
    if opt is not None and (opt.get("use_precision_aware_optimizer") or opt.get("optimizer_cpu_offload")):
        raise ValueError("the async step boundary is not supported with the precision-aware or CPU-offload optimizer.")
    precision = training_cfg.get("precision")
    if precision is not None and bool(precision.get("fp16", False)):
        raise ValueError("the async step boundary does not support fp16 loss scaling.")


def _step_async_boundary(optimizer: Any, manager: TrainingFeatureManager, step: int) -> tuple[bool, Any, Any]:
    """Optimizer step with the clip / skip decided on the device (async_step.py).

    First drains the one-step-late host view of earlier steps (skip logging, the
    ``max_consecutive`` kill + diagnostics dump), then runs the device-decided step.
    ``grad_norm`` comes back as a 0-dim device tensor: Megatron formats it on log steps
    only, and the wandb logger scalarises it there too.
    """
    ab = manager.async_boundary
    assert ab is not None

    def note_skip(_step_index: int, skipped: bool) -> None:
        manager.logger.note_grad_spike(skipped)

    def on_kill(info: dict[str, float]) -> None:
        _dump_spike_diagnostics(
            manager,
            optimizer,
            step,
            "max_consecutive spike kill (device-side skipper; the dump holds the NEXT step's batch/grads)",
            info.get("grad_norm"),
        )

    ab.consume(note_skip=note_skip, on_kill=on_kill)
    loss = None
    if ab.skipper is not None and ab.skipper.loss_factor is not None:
        # Loss arm: the per-microbatch sums note_loss accumulated (device), reduced to the
        # global mean ON THE DEVICE.
        loss = ab.global_mean_loss(manager.consume_step_loss())
    return ab.step(step, loss=loss)


def _dump_spike_diagnostics(
    manager: Any, optimizer: Any, step: int, reason: str, grad_norm: Any, dump_dir: str | None = None
) -> None:
    """On a spike KILL, write what is needed to find which part of the model blew up.

    The kill message reports one global scalar, which says a spike happened but not
    where. This writes, per rank, ``<save>/spike_dumps/step_<N>_rank<R>.pt`` holding:

    * ``param_grad_norms`` -- per-parameter grad norms (see ``_param_grad_norms`` for
      the per-rank caveat under ZeRO-1);
    * ``group_grad_norms`` -- exact, all-reduced norms per optimizer param group, so
      "envelope vs backbone" is answerable without the caveat;
    * ``batch`` -- the microbatch that produced it, tensors on CPU, so the step can be
      replayed offline;
    * the scalars around the decision (``grad_norm``, ``clip_grad``, ``step``).

    Grads here are UNCLIPPED: the device step folds the clip into FusedAdam's
    ``inv_scale`` instead of rescaling the gradients, and the kill is seen one step late,
    before the next device step (so the dump holds that next step's batch and grads).

    Deliberately does NOT write a Megatron checkpoint. ``save_checkpoint`` would move
    ``latest_checkpointed_iteration.txt`` to the spike step, and the spike monitor's
    REWIND logic exists to move the marker BACKWARD off a checkpoint that is primed to
    re-diverge; the two would fight, and the run would resume from the diverged state.
    The periodic checkpoint is at most ``save_interval`` steps behind, and this dump
    plus that checkpoint is enough to reconstruct the step.

    Never raises: it runs inside the kill path, and masking the real error with a
    diagnostics bug would be strictly worse than losing the diagnostics.
    """
    try:
        save_dir = dump_dir or getattr(manager.args, "save", None)
        if not save_dir:
            return
        out_dir = os.path.join(save_dir, "spike_dumps")
        os.makedirs(out_dir, exist_ok=True)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

        # The per-group all_reduce must be UNCONDITIONAL. A rank whose shard holds no
        # gradient for group idx would otherwise skip a collective its peers enter,
        # deadlocking the dump on the very path that is supposed to explain a failure.
        # (This runs ONLY on a spike kill, so it costs nothing in steady state -- the
        # a per-step variant of this diagnostic would not be free.)
        group_norms: dict[str, float] = {}
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        sharded = bool(getattr(getattr(optimizer, "config", None), "use_distributed_optimizer", False))
        for idx, param_group in enumerate(getattr(optimizer, "param_groups", []) or []):
            total_sq = torch.zeros((), dtype=torch.float32, device=device)
            for param in param_group.get("params", []):
                grad = getattr(param, "grad", None)
                if grad is None:
                    grad = getattr(param, "main_grad", None)
                if grad is None:
                    continue
                total_sq = total_sq + grad.detach().float().pow(2).sum()
            if sharded and torch.distributed.is_initialized():
                torch.distributed.all_reduce(total_sq, op=torch.distributed.ReduceOp.SUM)
            label = "envelope" if param_group.get("_chi_envelope") else f"group{idx}"
            group_norms[label] = float(total_sq.sqrt().item())

        def _to_cpu(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.detach().to("cpu")
            if isinstance(obj, dict):
                return {k: _to_cpu(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(_to_cpu(v) for v in obj)
            return obj

        batch = _LAST_BATCH
        batch_dump = None
        if batch is not None:
            # dataclasses.fields, NOT dir(). dir() also enumerates ChiBatch's four
            # @property accessors (dataset_name / eval_group / sid /
            # num_samples_dropped) and its methods, and the comprehension called
            # getattr TWICE per name -- once for the isinstance test and once for the
            # value -- so every property was evaluated twice. This is the kill path: a
            # diagnostic must not run arbitrary property code, least of all to decide
            # whether to run it again. The declared fields ARE the payload.
            batch_dump = {}
            for field in dataclasses.fields(batch):
                value = getattr(batch, field.name, None)
                if isinstance(value, (torch.Tensor, dict)):
                    batch_dump[field.name] = _to_cpu(value)

        clip_grad = float(getattr(getattr(optimizer, "config", None), "clip_grad", 0.0) or 0.0)
        payload = {
            "step": int(step),
            "rank": int(rank),
            "reason": reason,
            "total_grad_norm": None if grad_norm is None else float(grad_norm),
            "clip_grad": clip_grad,
            "preclip_rescale": (float(grad_norm) / clip_grad) if (grad_norm and clip_grad > 0) else None,
            "group_grad_norms": group_norms,
            "param_grad_norms": _param_grad_norms(manager.model),
            "envelope_lr": get_last_envelope_lr(),
            "batch": batch_dump,
        }
        path = os.path.join(out_dir, f"step_{int(step):07d}_rank{int(rank):05d}.pt")
        torch.save(payload, path)

        # Rank 0 also writes the BROKEN weights (the bf16 model params; TP=1 and ZeRO-1 keep
        # the full model on every rank). The grad norms above are POST-break and cannot say
        # which parameters a single normal-norm update moved onto the cliff; diffing these
        # against the pinned pre-break weights does. Plain torch.save, NOT save_checkpoint -- see above, the marker must not move.
        weights_path = None
        if rank == 0:
            try:
                for i, chunk in enumerate(_iter_model_chunks(manager.model)):
                    inner = chunk
                    seen_mods: set[int] = set()
                    while hasattr(inner, "module") and id(inner) not in seen_mods:
                        seen_mods.add(id(inner))
                        inner = inner.module
                    weights = {
                        k: v.detach().to("cpu") for k, v in inner.state_dict().items() if isinstance(v, torch.Tensor)
                    }
                    weights_path = os.path.join(out_dir, f"step_{int(step):07d}_model_chunk{i}.pt")
                    torch.save(weights, weights_path)
            except Exception as exc:  # noqa: BLE001 - diagnostics only
                _print_rank_0(f"spike dump: broken weights not written ({exc!r})")
                weights_path = None

        # Rank 0 also PINS the pre-break state: hard-link copies of the latest saved
        # checkpoint dir and its EMA sidecar under spike_dumps/. keep_last_n pruning
        # rmtree's the originals within a few saves, so the pin must outlive them: hard links cost no
        # extra space on one filesystem, and the pruner never looks inside spike_dumps.
        pinned = None
        if rank == 0:
            try:
                marker = os.path.join(save_dir, "latest_checkpointed_iteration.txt")
                with open(marker) as fh:
                    last = int(fh.read().strip())
                pinned = []
                for src_rel in (f"iter_{last:07d}", os.path.join("ema", f"iter_{last:07d}")):
                    src = os.path.join(save_dir, src_rel)
                    dst = os.path.join(out_dir, f"prebreak_{src_rel.replace(os.sep, '_')}")
                    if os.path.isdir(src) and not os.path.exists(dst):
                        try:
                            shutil.copytree(src, dst, copy_function=os.link)
                        except BaseException:
                            shutil.rmtree(
                                dst, ignore_errors=True
                            )  # no half-pinned dir: the exists() guard would skip it later
                            raise
                        pinned.append(dst)
            except Exception as exc:  # noqa: BLE001 - diagnostics only
                _print_rank_0(f"spike dump: pre-break checkpoint not pinned ({exc!r})")
                pinned = None

        if rank == 0:
            top = sorted(payload["param_grad_norms"].items(), key=lambda kv: -kv[1])[:20]
            lines = [
                f"spike dump @ step {step} -> {out_dir}",
                f"  broken weights (rank 0, bf16 params): {weights_path or 'not written'}",
                f"  pre-break checkpoint pinned (hard links): {pinned or 'none'}",
                f"  total grad norm {payload['total_grad_norm']} (clip_grad {clip_grad}); "
                f"multiply per-param values by {payload['preclip_rescale']} for pre-clip",
                "  group norms: " + ", ".join(f"{k}={v:.4g}" for k, v in sorted(group_norms.items())),
                "  top-20 parameters by grad norm (per-rank view):",
            ]
            lines += [f"    {v:12.4g}  {k}" for k, v in top]
            text = "\n".join(lines)
            _print_rank_0(text)
            with open(os.path.join(out_dir, f"step_{int(step):07d}_summary.txt"), "w") as fh:
                fh.write(text + "\n")
    except Exception as exc:  # noqa: BLE001 - never mask the real failure
        _print_any_rank(f"spike dump FAILED (training error is the real one): {exc!r}")


def _ema_shared_path(root: str, iteration: int) -> str:
    """The shared EMA sidecar: rank 0 writes it, every rank reads it.

    Named rank_00000.pt so it coincides with the rank-0 file of the per-rank
    layout (a directory written by either layout resolves).
    """
    return os.path.join(
        root,
        "ema",
        f"iter_{int(iteration):07d}",
        "rank_00000.pt",
    )


def _print_rank_0(message: str) -> None:
    try:
        from megatron.training import print_rank_0

        print_rank_0(message)
    except ImportError:
        print(message)


__all__ = [
    "collect_default_metric_tensors",
    "install_megatron_training_features",
]
