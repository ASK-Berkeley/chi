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

"""The per-step jsonl record of the toolkit trainer (``chi.trainers.shared.jsonl``).

One line per optimizer step, written synchronously (one data-parallel all-reduce and one host read per step): the step's
mean loss and per-task losses over its microbatches and the data-parallel ranks, the pre-clip grad norm, the LR each
group stepped with (read before the step's first microbatch: the scheduler steps after the optimizer), the skip flag, the
host step time and the EMA update count. With ``digest_steps`` on the sink every rank also writes the sid digest of each
microbatch of the first N steps (:meth:`JsonlSink.write_digests`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from nvalchemi.hooks import TrainContext
from nvalchemi.training import TrainingStage

from chi.trainers.shared.distributed import get_world_size, is_initialized
from chi.trainers.shared.jsonl import JsonlSink, batch_digest, step_record
from chi.trainers.shared.param_groups import GROUP_KEY


__all__ = ["JsonlStepHook"]


class JsonlStepHook:
    """BEFORE_BATCH (the step's LR, once per step) / AFTER_BATCH (accumulate; record when the step completed).

    Args:
        sink: Where the records go.
        task_names: Names of the per-task losses, in the loss function's component order.
        clip_hook: Optional hook with ``last_grad_norm`` (the pre-clip norm).
        skip_hook: Optional hook with ``skipped_last``.
        group_key: The optimizer param-group entry that names a group (``group{i}`` when absent).
        ema_updates_fn: Optional ``ctx -> int | None``: the EMA update count after the step.
    """

    frequency = 1
    stage = None
    _STAGES = frozenset({TrainingStage.BEFORE_BATCH, TrainingStage.AFTER_BATCH, TrainingStage.AFTER_TRAINING})

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def __init__(
        self,
        sink: JsonlSink,
        *,
        task_names: tuple[str, ...],
        clip_hook: Any | None = None,
        skip_hook: Any | None = None,
        group_key: str = GROUP_KEY,
        ema_updates_fn: Callable[[TrainContext], int | None] | None = None,
    ) -> None:
        self.sink = sink
        self.task_names = tuple(task_names)
        self.clip_hook = clip_hook
        self.skip_hook = skip_hook
        self.group_key = group_key
        self.ema_updates_fn = ema_updates_fn
        self._open = False
        self._step0 = 0
        self._first_step: int | None = None
        self._lr: dict[str, float] = {}
        self._sum: torch.Tensor | None = None
        self._count = 0
        self._digests: list[str | None] = []
        self._t_last = time.perf_counter()

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if stage is TrainingStage.AFTER_TRAINING:
            self.sink.close()
            return
        if stage is TrainingStage.BEFORE_BATCH:
            if not self._open:
                self._open = True
                self._step0 = int(ctx.step_count)
                if self._first_step is None:
                    self._first_step = self._step0
                self._lr = {}
                for opt in ctx.optimizers or []:
                    for i, g in enumerate(opt.param_groups):
                        self._lr[str(g.get(self.group_key) or f"group{i}")] = float(g["lr"])
            return
        losses = ctx.losses or {}
        total = losses.get("total_loss")
        per = losses.get("per_component_unweighted") or {}
        if total is not None:
            vals = [torch.as_tensor(total, dtype=torch.float32).reshape(())]
            vals += [torch.as_tensor(v, dtype=torch.float32).reshape(()).to(vals[0].device) for v in per.values()]
            stacked = torch.stack([v.detach() for v in vals])
            self._sum = stacked if self._sum is None else self._sum + stacked
            self._count += 1
        self._digests.append(batch_digest(getattr(ctx, "batch", None)))
        if int(ctx.step_count) == self._step0:
            return  # mid-accumulation: the step has not run yet
        step = int(ctx.step_count)
        mean = self._sum / max(self._count, 1) if self._sum is not None else None
        if mean is not None and is_initialized() and get_world_size() > 1:
            torch.distributed.all_reduce(mean)
            mean = mean / get_world_size()
        values = mean.tolist() if mean is not None else []
        now = time.perf_counter()
        names = [f"loss_{i}" for i in range(max(0, len(values) - 1))]
        names[: len(self.task_names)] = list(self.task_names)[: len(names)]
        record = step_record(
            step=step,
            loss=values[0] if values else float("nan"),
            losses=dict(zip(names, values[1:], strict=False)),
            grad_norm=getattr(self.clip_hook, "last_grad_norm", None),
            lr=self._lr,
            skipped=bool(getattr(self.skip_hook, "skipped_last", False)),
            step_time=now - self._t_last,
            ema_updates=None if self.ema_updates_fn is None else self.ema_updates_fn(ctx),
            microbatches=self._count,
            lr_pre_step=True,
        )
        self.sink.write_step(record)
        self.sink.write_digests(step, self._digests, first_step=self._first_step or 0)
        self._t_last = now
        self._open = False
        self._sum, self._count, self._digests = None, 0, []
