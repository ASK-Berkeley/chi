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

"""WandB logging hook for the toolkit trainer.

The key namespace (``train/*``, ``val/*``, ``cutoff/*``, ``envelope_*/*``) is shared with the multi-process trainer so runs
from both trainers overlay. The model the hook inspects is the training wrapper, whose network sits under ``potential``:
parameter names carry the ``potential.`` prefix, which the cutoff / envelope parsing (suffix match, ``.layers.<i>.``)
tolerates.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
from nvalchemi.hooks import TrainContext
from nvalchemi.training import TrainingStage

from chi.trainers.logging.keys import (
    CUTOFF_GROUP,
    ENVELOPE_ALPHA_GROUP,
    ENVELOPE_BETA_GROUP,
    disp_embedding_key,
    layer_key,
)
from chi.trainers.logging.media import log_cutoff_figure
from chi.trainers.shared.distributed import all_reduce, get_world_size, is_initialized, unwrap_module
from chi.trainers.shared.jsonl import mirror_metrics
from chi.trainers.toolkit.hooks._models import trained_model


__all__ = ["WandbHook", "reduced_means"]

logger = logging.getLogger(__name__)

_CUTOFF_SUFFIXES = {
    ".cutoff": CUTOFF_GROUP,
    ".raw_alpha_cutoff": ENVELOPE_ALPHA_GROUP,
    ".raw_beta_cutoff": ENVELOPE_BETA_GROUP,
}


class _MediaWriter:
    """Duck-typed ``log(dict, step)`` writer for media builders; forwards to the hook's rank-0 wandb run (values may be
    ``wandb.Image``)."""

    def __init__(self, hook: WandbHook) -> None:
        self._hook = hook

    def log(self, metrics: dict[str, Any], step: int) -> None:
        self._hook._log(metrics, step)


def reduced_means(sums: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Per-key mean from ``(2,) [total, numel]`` sums via one stacked SUM all-reduce.

    Collective: every rank must call with data-parallel-identical key sets. Keys with global ``numel`` 0 are dropped.
    """
    if not sums:
        return {}
    names = sorted(sums)
    reduced = all_reduce(torch.stack([sums[name] for name in names]))
    return {name: total / numel for name, (total, numel) in zip(names, reduced.tolist(), strict=True) if numel > 0}


class WandbHook:
    """Rank-0 wandb logging with data-parallel-reduced losses.

    Runs on every rank (the loss all-reduce is a collective); only rank 0 talks to wandb. The run is created lazily on
    the first logged step (the constructor stays side-effect free); the trainer only constructs the hook when wandb is
    enabled, so there is no enabled gate. ``wandb.finish`` is deferred past the strategy's end-of-training validation
    pass (AFTER_TRAINING fires *before* that final AFTER_VALIDATION) so the last ``val/*`` metrics land in the same run;
    once finished, logging is a no-op.

    Args:
        loss_fn: The strategy's composed loss; component order maps ``per_component_unweighted`` entries to task names,
            and its deduplicated component names key the validation summary's per-task entries.
        project, entity, run_name, save_dir: ``wandb.init`` arguments (``None`` entries are left out; the save dir is
            created when missing).
        config: Resolved run config for the wandb page (a plain dict), or ``None``.
        log_interval: Optimizer steps between train logs.
        cutoff_log_interval: Steps between cutoff / envelope logs (0 = off).
        grad_clip_hook: Optional hook with ``last_grad_norm``, supplying ``train/grad_norm``.
        spike_hook: Optional hook with ``skipped_total``, supplying ``train/grad_spike_skipped`` (per-window count).
        val_metrics: Optional ``ValidationMetricsAccumulator`` drained at AFTER_VALIDATION into ``val/*`` (the hook only
            prefixes ``val/``).
        eval_diag: Optional ``EvalDiagnostics``: per-batch rows recorded by the validation ``batch_callback``, gathered
            across data-parallel ranks here and rendered on rank 0.
        train_metrics: Optional ``TrainMetricsRecorder``: physical train metrics reduced on log steps into ``train/*``.
        cutoff_figure_fn: ``(writer, step, cutoffs, alphas, betas, embedding_cutoff) -> None`` rendering the
            per-layer cutoff figure (default ``chi.trainers.logging.media.log_cutoff_figure``; ``None`` = off); ``writer.log(dict, step)`` forwards to the run.
        run_fanout: Optional object with ``log(metrics, step)`` and ``finish()`` that mirrors every logged dict into
            further runs (one per distillation student).
        rank: Data-parallel rank of this process.
    """

    frequency = 1
    stage = None  # dispatched via _runs_on_stage

    _STAGES = frozenset(
        {
            TrainingStage.AFTER_BATCH,
            TrainingStage.AFTER_VALIDATION,
            TrainingStage.AFTER_TRAINING,
        }
    )

    def __init__(
        self,
        *,
        loss_fn: Any,
        project: str | None = None,
        entity: str | None = None,
        run_name: str | None = None,
        save_dir: str | None = None,
        config: dict[str, Any] | None = None,
        log_interval: int = 1,
        cutoff_log_interval: int = 0,
        grad_clip_hook: Any | None = None,
        spike_hook: Any | None = None,
        val_metrics: Any | None = None,
        eval_diag: Any | None = None,
        train_metrics: Any | None = None,
        cutoff_figure_fn: Callable[..., None] | None = log_cutoff_figure,
        run_fanout: Any | None = None,
        rank: int = 0,
    ) -> None:
        # The run is created lazily, but the package must import NOW: a missing dependency should kill the launch, not
        # `log_interval` steps into a multi-GPU run.
        if importlib.util.find_spec("wandb") is None:
            raise RuntimeError(
                "wandb logging is enabled but the 'wandb' package is not installed in this environment."
            )
        self.rank = rank
        self.log_interval = max(1, int(log_interval or 1))
        self.cutoff_log_interval = int(cutoff_log_interval or 0)
        self._init_kwargs = {
            "project": project,
            "entity": entity,
            "name": run_name,
            "dir": save_dir,
            "config": config,
        }
        self._tasks = [getattr(c, "task", None) for c in loss_fn.components]
        # The validation summary keys losses by deduplicated + sorted component names, so a positional zip would
        # misalign; map name -> task once.
        self._component_tasks = {
            name: getattr(comp, "task", None)
            for name, comp in zip(loss_fn.weight_factors(), loss_fn.components, strict=True)
        }
        self.grad_clip_hook = grad_clip_hook
        self.spike_hook = spike_hook
        self.val_metrics = val_metrics
        self.eval_diag = eval_diag
        self.train_metrics = train_metrics
        self._cutoff_figure_fn = cutoff_figure_fn
        self._run: Any | None = None
        self._fanout = run_fanout
        self._finished = False
        self._training_ended = False
        self._last_logged_step = -1
        self._last_log_time = time.monotonic()
        # Log-window accumulators, kept as tensors: scalarized and SUM-reduced only at log cadence so non-logged
        # microbatches stay sync-free (the window reduce is a collective).
        self._atoms_since_log: torch.Tensor | int = 0
        self._samples_since_log: torch.Tensor | int = 0
        self._slots_since_log = 0
        self._dropped_since_log: float | None = None
        self._dropped_fmax_since_log: float | None = None  # samples the force-magnitude filter dropped in collate
        self._dropped_nonfinite_since_log: float | None = (
            None  # samples dropped in collate for a non-finite position / cell
        )
        # Baseline for the per-window spike-skip count (skips since last flush).
        self._spike_skips_at_last_log = 0

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def _wandb(self) -> Any | None:
        if self._finished:
            return None
        if self._run is None:
            import wandb

            kwargs = {k: v for k, v in self._init_kwargs.items() if v}
            if kwargs.get("dir"):
                # wandb errors on a missing parent dir instead of creating it.
                os.makedirs(kwargs["dir"], exist_ok=True)
            self._run = wandb.init(**kwargs)
        return self._run

    def _log(self, metrics: dict[str, Any], step: int) -> None:
        run = self._wandb()
        if run is not None:
            run.log(metrics, step=step)
            if self._fanout is not None:
                self._fanout.log(metrics, step)
        # the val/* metrics also go to the jsonl sink, readable without wandb
        mirror_metrics("val", step, {k: v for k, v in metrics.items() if str(k).startswith("val/")})

    def _finish(self) -> None:
        """Finish the run exactly once; later ``_wandb()`` calls return None."""
        self._finished = True
        if self._fanout is not None:
            self._fanout.finish()
        if self._run is not None:
            self._run.finish()
            self._run = None

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if stage == TrainingStage.AFTER_BATCH:
            self._on_batch(ctx)
        elif stage == TrainingStage.AFTER_VALIDATION:
            self._on_validation(ctx)
            if self._training_ended:
                self._finish()
        elif stage == TrainingStage.AFTER_TRAINING:
            self._on_training_end(ctx)

    def _on_training_end(self, ctx: TrainContext) -> None:
        """Finish now, or defer past the strategy's final validation pass.

        When ``validation_config`` is set the toolkit runs a final validation pass
        after AFTER_TRAINING; finishing here would push the last ``val/*`` metrics
        into a fresh run.
        """
        if getattr(ctx.workflow, "validation_config", None) is not None:
            self._training_ended = True
        else:
            self._finish()

    def _accumulate_batch_counts(self, batch: Any) -> None:
        """Accumulate window atom/sample/drop counts — no host sync here.

        Window sums feed the SUM collective in ``_drain_batch_stats``.
        ``int(mask.sum())`` here would block the host every microbatch, so counters
        are scalarized only at log cadence.
        """
        atom_mask = getattr(batch, "atom_mask", None)
        if atom_mask is not None:
            self._atoms_since_log = self._atoms_since_log + atom_mask.sum()
            self._slots_since_log += atom_mask.numel()
        sample_mask = getattr(batch, "sample_mask", None)
        if sample_mask is not None:
            self._samples_since_log = self._samples_since_log + sample_mask.sum()
        meta = getattr(batch, "meta", None) or {}
        dropped = meta.get("num_samples_dropped")
        if dropped is not None:
            self._dropped_since_log = (self._dropped_since_log or 0.0) + float(dropped)
        dropped_fmax = meta.get("num_samples_dropped_fmax")
        if dropped_fmax is not None:
            self._dropped_fmax_since_log = (self._dropped_fmax_since_log or 0.0) + float(dropped_fmax)
        dropped_nonfinite = meta.get("num_samples_dropped_nonfinite")
        if dropped_nonfinite is not None:
            self._dropped_nonfinite_since_log = (self._dropped_nonfinite_since_log or 0.0) + float(dropped_nonfinite)

    @staticmethod
    def _window_scalar(value: torch.Tensor | float | int, anchor: torch.Tensor) -> torch.Tensor:
        """``value`` as a float64 scalar tensor on ``anchor``'s device."""
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=anchor.device, dtype=torch.float64)
        return anchor.new_tensor(float(value), dtype=torch.float64)

    def _drain_batch_stats(self) -> dict[str, float]:
        """Window-sum batch stats — a COLLECTIVE, runs on every rank.

        ``[atoms, samples, capacity, dropped]`` sums, SUM all-reduced once per
        window. ``*_on_rank`` keys report local sums; throughput,
        ``packing_efficiency`` and ``packing_samples_dropped`` use the global sums.
        """
        atoms = self._atoms_since_log
        samples = self._samples_since_log
        anchor = atoms if isinstance(atoms, torch.Tensor) else samples
        if not isinstance(anchor, torch.Tensor):
            anchor = torch.zeros((), dtype=torch.float64)
        local = torch.stack(
            [
                self._window_scalar(atoms, anchor),
                self._window_scalar(samples, anchor),
                self._window_scalar(self._slots_since_log, anchor),
                self._window_scalar(self._dropped_since_log or 0.0, anchor),
                self._window_scalar(self._dropped_fmax_since_log or 0.0, anchor),
                self._window_scalar(self._dropped_nonfinite_since_log or 0.0, anchor),
            ]
        )
        # One stacked SUM per window (every rank, identical cadence).
        reduced = all_reduce(local)
        values = torch.cat([local, reduced]).tolist()
        l_atoms, l_samples, _, _, _, _, g_atoms, g_samples, g_cap, g_dropped, g_dropped_fmax, g_dropped_nonfinite = (
            values
        )

        stats: dict[str, float] = {}
        if isinstance(atoms, torch.Tensor):
            stats["train/num_atoms_on_rank"] = l_atoms
            if g_cap > 0:
                stats["train/packing_efficiency"] = g_atoms / g_cap
        if isinstance(samples, torch.Tensor):
            stats["train/num_samples_on_rank"] = l_samples
        if self._dropped_since_log is not None:
            stats["train/packing_samples_dropped"] = g_dropped
        if self._dropped_fmax_since_log is not None:
            stats["train/packing_samples_dropped_fmax"] = g_dropped_fmax
        if self._dropped_nonfinite_since_log is not None:
            stats["train/packing_samples_dropped_nonfinite"] = g_dropped_nonfinite
        now = time.monotonic()
        dt = max(1e-9, now - self._last_log_time)
        stats["train/atoms_per_second"] = g_atoms / dt
        stats["train/samples_per_second"] = g_samples / dt
        self._last_log_time = now
        self._atoms_since_log = 0
        self._samples_since_log = 0
        self._slots_since_log = 0
        self._dropped_since_log = None
        self._dropped_fmax_since_log = None
        self._dropped_nonfinite_since_log = None
        return stats

    def _drain_spike_skips(self) -> int:
        """Spike-skipped steps since the last logged step (window count).

        ``skipped_last`` can't feed the series: a skipped step doesn't advance
        ``step_count`` and its flag is overwritten before a logged step reads it,
        so drain the monotonic ``skipped_total`` per window. Rank-local — no
        collective (skip decisions are consistent across ranks).
        """
        total = int(self.spike_hook.skipped_total)
        count = total - self._spike_skips_at_last_log
        self._spike_skips_at_last_log = total
        return count

    def _on_batch(self, ctx: TrainContext) -> None:
        # Every rank accumulates (incl. skipped-step microbatches, whose
        # AFTER_BATCH fires with unchanged step_count) for the SUM reduce below.
        self._accumulate_batch_counts(ctx.batch)
        step = ctx.step_count
        if step == self._last_logged_step or step % self.log_interval:
            return
        self._last_logged_step = step

        metrics: dict[str, float] = {"train/step": step}
        # Collective on every rank (step_count is synchronized across ranks).
        metrics.update(self._dp_loss_metrics(ctx))
        if self.train_metrics is not None:
            # Physical train metrics on log steps only (pays compute_metrics's host
            # syncs here, not per step). _reduced_means is a collective; non-finite
            # values skipped.
            reduced = reduced_means(self.train_metrics.collect())
            metrics.update({f"train/{k}": v for k, v in reduced.items() if math.isfinite(v)})
        # SUM collective inside, so every rank drains (and resets) before the gate.
        batch_stats = self._drain_batch_stats()

        if self.rank != 0:
            return

        if ctx.optimizers:
            metrics["train/lr"] = float(ctx.optimizers[0].param_groups[0]["lr"])
        if self.grad_clip_hook is not None and self.grad_clip_hook.last_grad_norm is not None:
            metrics["train/grad_norm"] = self.grad_clip_hook.last_grad_norm
        if self.spike_hook is not None:
            metrics["train/grad_spike_skipped"] = float(self._drain_spike_skips())
        metrics.update(batch_stats)

        if self.cutoff_log_interval and step % self.cutoff_log_interval == 0:
            by_group = self._cutoff_values(ctx)
            metrics.update(self._cutoff_metrics(by_group))
            self._log_cutoff_figure(by_group, step)

        self._log(metrics, step)

    def _dp_loss_metrics(self, ctx: TrainContext) -> dict[str, float]:
        """Data-parallel mean total + per-task train losses, one stacked collective.

        float32 cast before the SUM reduce (loss precision invariant); one
        all-reduce for all K+1 scalars. Every rank builds the identical stack.
        """
        keys: list[str] = []
        values: list[torch.Tensor] = []
        if ctx.loss is not None:
            keys.append("train/loss")
            values.append(ctx.loss)
        losses = ctx.losses or {}
        per_comp = losses.get("per_component_unweighted") or {}
        for task, value in zip(self._tasks, per_comp.values()):
            if task is not None:
                if "/" in task:  # multi-student "<student>/<task>" -> train/<student>/loss_<task>
                    student, name = task.split("/", 1)
                    keys.append(f"train/{student}/loss_{name}")
                else:
                    keys.append(f"train/loss_{task}")
                values.append(value)
        if not keys:
            return {}
        stacked = torch.stack([v.detach().float().reshape(()) for v in values])
        reduced = all_reduce(stacked) / get_world_size()
        return dict(zip(keys, reduced.tolist(), strict=True))

    def _cutoff_values(self, ctx: TrainContext) -> dict[str, dict[int | None, float]]:
        """Per-layer cutoff / envelope values, keyed ``{group: {layer | None:
        value}}`` (``None`` = disp embedding).

        Envelope alpha/beta are the EFFECTIVE softplus-and-clamped values; raw cutoff is
        read as-is.
        """
        trained = trained_model(ctx.models)
        model = unwrap_module(trained) if trained is not None else None
        if model is None:
            return {}
        by_group: dict[str, dict[int | None, float]] = {}
        for name, param in model.named_parameters():
            for suffix, group in _CUTOFF_SUFFIXES.items():
                if not name.endswith(suffix):
                    continue
                if param.numel() != 1:
                    continue
                value = param.detach().float()
                if group in (ENVELOPE_ALPHA_GROUP, ENVELOPE_BETA_GROUP):
                    value = torch.nn.functional.softplus(value)
                    owner = model.get_submodule(name.rsplit(".", 1)[0])
                    min_v = getattr(owner, "min_value", None)
                    max_v = getattr(owner, "max_value", None)
                    if min_v is not None or max_v is not None:
                        value = value.clamp(min=min_v, max=max_v)
                layer: int | None = None
                if ".layers." in name:
                    layer = int(name.split(".layers.")[1].split(".")[0])
                by_group.setdefault(group, {})[layer] = float(value)
                break
        return by_group

    @staticmethod
    def _cutoff_metrics(by_group: dict[str, dict[int | None, float]]) -> dict[str, float]:
        """Flatten ``_cutoff_values`` into the scalar keys."""
        metrics: dict[str, float] = {}
        for group, values in by_group.items():
            for layer, value in values.items():
                key = layer_key(group, layer) if layer is not None else disp_embedding_key(group)
                metrics[key] = value
        return metrics

    def _log_cutoff_figure(self, by_group: dict[str, dict[int | None, float]], step: int) -> None:
        """Render the ``cutoffs_by_layer`` media through ``cutoff_figure_fn`` (nothing when it is unset)."""
        if self._cutoff_figure_fn is None:
            return

        def _layers(group: str) -> list[tuple[int, float]]:
            return sorted((i, v) for i, v in by_group.get(group, {}).items() if i is not None)

        cutoff_list = _layers(CUTOFF_GROUP)
        if not cutoff_list:
            return
        self._cutoff_figure_fn(
            _MediaWriter(self),
            step,
            cutoff_list,
            _layers(ENVELOPE_ALPHA_GROUP),
            _layers(ENVELOPE_BETA_GROUP),
            by_group.get(CUTOFF_GROUP, {}).get(None, 0.0),
        )

    def _on_validation(self, ctx: TrainContext) -> None:
        metrics: dict[str, float] = {}
        if self.val_metrics is not None:
            metrics.update(self._drained_val_metrics())
        # DP gather is a collective — run on every rank; render rank-0 below.
        eval_diag_merged = self.eval_diag.gather(dist_ok=is_initialized()) if self.eval_diag is not None else None
        metrics.update(self._summary_metrics(ctx.validation))
        if self.rank != 0:
            return
        if metrics:
            self._log(metrics, ctx.step_count)
        if self.eval_diag is not None:
            # ``val/net_force_norm*`` scalars + momentum-bar / error-vs-property media.
            self.eval_diag.log(eval_diag_merged, _MediaWriter(self), ctx.step_count)

    def _drained_val_metrics(self) -> dict[str, float]:
        """``val/<name>`` from the validation callback; the accumulator builds
        the full name (aggregate ``{task}_{metric}`` or per-split
        ``{dataset}_{split}/...``), the hook only prefixes ``val/``.
        """
        metrics = {f"val/{name}": value for name, value in reduced_means(self.val_metrics.drain()).items()}
        # val samples the collate dropped (pack overflow), summed over data-parallel ranks: 0 under
        # the toolkit's dynamic validation packs. Collective.
        dropped = float(self.val_metrics.drain_dropped())
        if is_initialized():
            device = next(iter(self.val_metrics.model.parameters())).device
            t = torch.tensor([dropped], dtype=torch.float64, device=device)
            torch.distributed.all_reduce(t)
            dropped = float(t.item())
        metrics["val/packing_samples_dropped"] = dropped
        return metrics

    def _summary_metrics(self, summary: dict[str, Any] | None) -> dict[str, float]:
        """``val/loss`` + ``val/{task}`` from the toolkit summary.

        The toolkit cross-rank reduces the summary and hands it over on the
        publishing rank only (``ctx.validation`` is ``None`` elsewhere), so this
        stays local — no collective. Non-finite per-task losses (datasets unsampled
        in eval iters) are skipped.
        """
        if not summary:
            return {}
        metrics: dict[str, float] = {}
        total = summary.get("total_loss")
        if total is not None and math.isfinite(float(total)):
            metrics["val/loss"] = float(total)
        per_comp = summary.get("per_component_unweighted") or {}
        for name, value in per_comp.items():
            task = self._component_tasks.get(name)
            if task is None:
                continue
            scalar = float(value)
            if math.isfinite(scalar):
                metrics[f"val/{task}"] = scalar
        return metrics
