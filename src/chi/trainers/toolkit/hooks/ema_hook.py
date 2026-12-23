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

"""Shard-local EMA hook for the toolkit path (mirrors the multi-process trainer).

Wraps :class:`~chi.trainers.shared.ema.LocalShardEMA` (an fp32 shadow over this rank's live param
views) into a toolkit hook; no second full model is materialized.

Lifecycle (one regular hook, ``stage=None`` + ``_runs_on_stage``, plus its update hook):

- **SETUP**: build the shadow *after* the DDP wrap, cloning the final (replicated)
  param views, each read in its
  multi-process trainer storage dtype (``chi.config.precision.ema_input_dtypes``: RNE16 of the fp32 master for
  the bf16-storage roles of ``bf16-backbone-fp32-residual``, fp32 otherwise).
- **DO_OPTIMIZER_STEP** (:class:`EMAUpdateHook`, priority 50, after the spike skip at
  40): update once per optimizer step, BEFORE it -- the multi-process trainer's rule:
  the shadow averages the weights the step starts from
  (a one-step lag), in their storage dtype. Gradient-accumulation microbatches arrive
  vetoed (``will_skip``) and do not advance it; a spike-skipped step is a null-grad
  step that still runs, so the EMA advances on it, as under the multi-process trainer's async
  step boundary.
- **AFTER_VALIDATION**: swap the real weights back in.

EMA-weighted validation (``hooks.ema.disable_eval=false``) swaps the shadow in
via :meth:`enter_eval` (from the wrapped validation_fn on the first val forward)
and restores at AFTER_VALIDATION. Driven here rather than through
``ValidationConfig.use_ema`` (wired ``"never"``) because the toolkit has no
BEFORE_VALIDATION stage and its ``use_ema`` path expects a separate
``inference_model`` module, which this shard-local shadow avoids. A validation
exception is fatal, so leaving the live model averaged on error is harmless.
"""

from __future__ import annotations

from typing import Any

import torch
from nvalchemi.hooks._context import TrainContext
from nvalchemi.training._stages import TrainingStage
from nvalchemi.training.hooks.update import TrainingUpdateHook

from chi.config.precision import ema_input_dtypes
from chi.trainers.shared.distributed import unwrap_module
from chi.trainers.shared.ema import LocalShardEMA
from chi.trainers.toolkit.hooks._models import strip_potential_prefix, trained_model


__all__ = ["EMAUpdateHook", "LocalShardEMAHook", "wrap_validation_fn_with_ema"]


def wrap_validation_fn_with_ema(validation_fn: Any, ema_hook: LocalShardEMAHook) -> Any:
    """Wrap a validation_fn to swap EMA weights into the live model for eval.

    ``enter_eval`` is idempotent, so per-batch calls swap in only on the first
    forward; the hook's AFTER_VALIDATION handler swaps back.
    """

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        ema_hook.enter_eval()
        return validation_fn(*args, **kwargs)

    return wrapped


class LocalShardEMAHook:
    """Toolkit hook driving the EMA shadow (DDP / ZeRO-1: replicated params)."""

    frequency = 1
    # stage=None -> dispatched via _runs_on_stage (multi-stage); no orchestrator
    # wrapping.
    stage = None

    _STAGES = frozenset({TrainingStage.SETUP, TrainingStage.AFTER_VALIDATION})

    def __init__(self, *, decay: float, precision_policy: str, model_key: str = "main") -> None:
        self.decay = float(decay)
        self.precision_policy = str(precision_policy)
        self.model_key = model_key
        self.ema: LocalShardEMA | None = None
        # register this next to the hook (main.py): the pre-step update at DO_OPTIMIZER_STEP
        self.update_hook = EMAUpdateHook(self)

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if stage is TrainingStage.SETUP:
            self._build(ctx)
        elif stage is TrainingStage.AFTER_VALIDATION:
            if self.ema is not None:
                self.ema.swap_out()

    def _build(self, ctx: TrainContext) -> None:
        model = unwrap_module(trained_model(ctx.models, self.model_key))
        # The EMA averages the network's weights (``ChiTrainModel.potential``), not the loss coefficients beside it.
        network = getattr(model, "potential", model)
        named = [(n, p) for n, p in network.named_parameters() if p.requires_grad and torch.is_floating_point(p)]
        # Precision roles are keyed by network-relative names: a ``potential.``-prefixed name would read as OTHER.
        dtypes = ema_input_dtypes([strip_potential_prefix(n) for n, _ in named], self.precision_policy)
        self.ema = LocalShardEMA([p for _, p in named], self.decay, input_dtypes=dtypes)

    def enter_eval(self) -> None:
        """Swap the shadow into the live model for the validation window."""
        if self.ema is not None:
            self.ema.swap_in()

    @property
    def num_updates(self) -> int:
        return self.ema.num_updates if self.ema is not None else 0

    @property
    def shadow(self) -> list[torch.Tensor]:
        """The shadow tensors (replicated), for checkpointing."""
        return self.ema.shadow if self.ema is not None else []

    # NOTE: deliberately no state_dict/load_state_dict — the model-sized shadow is
    # persisted explicitly by the checkpoint hook (shard-local in DCP, gathered in
    # single_file), NOT through the generic {ClassName}_{i} hook-state mechanism
    # (which would double-save it into the small header). Reached via .ema.


class EMAUpdateHook(TrainingUpdateHook):
    """The EMA update, BEFORE each optimizer step (DO_OPTIMIZER_STEP, priority 50: after clip 30 and spike skip 40).

    Runs once per optimizer step: gradient-accumulation microbatches arrive vetoed (``will_skip``) and are ignored. A
    spike skip is a null-grad step that is not vetoed, so the EMA advances on it as on the multi-process trainer's async
    boundary. The params it reads are the weights the step starts from (the multi-process trainer's one-step lag).
    """

    priority = 50
    _exclusive_update_key = "EMAUpdateHook"

    def __init__(self, owner: LocalShardEMAHook) -> None:
        self.owner = owner

    def __call__(self, ctx: TrainContext, stage: TrainingStage, will_skip: bool) -> tuple[bool, torch.Tensor | None]:
        if stage == TrainingStage.DO_OPTIMIZER_STEP and not will_skip and self.owner.ema is not None:
            self.owner.ema.update()
        return True, ctx.loss
