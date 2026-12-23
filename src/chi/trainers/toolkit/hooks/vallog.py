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

"""Validation curve to the log (no wandb needed) plus an overfitting stop.

At every validation the hook drains the ``ValidationMetricsAccumulator``, reduces the means across data-parallel ranks
(``val/<task>_<metric>``), logs them with the toolkit's validation summary on rank 0, appends one JSON line to
``<out_dir>/val_curve.jsonl`` and, with ``patience``, raises :class:`EarlyStopDone` after that many validations in a row
where the watched metric (the first key containing every ``watch`` substring, default force + mae) did not improve on its
best.
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from nvalchemi.training import TrainingStage

from chi.trainers.toolkit.hooks.wandb import reduced_means


__all__ = ["EarlyStopDone", "ValLogHook"]

logger = logging.getLogger(__name__)


class EarlyStopDone(Exception):
    """Raised by :class:`ValLogHook` on the overfitting stop: the trainer's ``main`` catches it and returns (exit code 0)."""


class ValLogHook:
    frequency = 1
    stage = None
    _STAGES = frozenset({TrainingStage.AFTER_VALIDATION})

    def __init__(
        self,
        val_metrics: Any,
        *,
        rank: int,
        out_dir: str | None = None,
        patience: int = 0,
        watch: tuple[str, ...] = ("forces", "mae"),
    ) -> None:
        self.val_metrics = val_metrics
        self.rank = rank
        self.path = os.path.join(out_dir, "val_curve.jsonl") if out_dir else None
        self.patience = int(patience)
        self.watch = tuple(watch)
        self.best = math.inf
        self.best_step: int | None = None
        self.bad = 0
        self.last_step: int | None = None

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def __call__(self, ctx: Any, stage: TrainingStage) -> None:
        means = reduced_means(self.val_metrics.drain())  # collective: every rank
        self.val_metrics.drain_dropped()
        summary = ctx.validation or {}
        row: dict[str, Any] = {"step": int(ctx.step_count)}
        if summary.get("total_loss") is not None:
            row["val_loss"] = float(summary["total_loss"])
        row.update({f"val/{k}": float(v) for k, v in means.items()})
        watched = next((k for k in sorted(means) if all(w in k for w in self.watch)), None)
        # the toolkit's terminal validation repeats the last cadence step: logged, but not a new patience tick
        repeat = self.last_step == int(ctx.step_count)
        self.last_step = int(ctx.step_count)
        if watched is not None and not repeat:
            value = float(means[watched])
            if value < self.best:
                self.best, self.best_step, self.bad = value, int(ctx.step_count), 0
            else:
                self.bad += 1
            row.update(watched=watched, best=self.best, best_step=self.best_step, bad_evals=self.bad)
        if self.rank == 0:
            logger.info("validation %s", json.dumps(row, sort_keys=True))
            if self.path:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)  # a fresh run's save dir does not exist yet
                with open(self.path, "a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
        if self.patience and self.bad >= self.patience:
            if self.rank == 0:
                logger.info(
                    "val %s rose for %d validations in a row: stopping (best %.6g at step %s)",
                    watched,
                    self.bad,
                    self.best,
                    self.best_step,
                )
            raise EarlyStopDone(self.best_step)
