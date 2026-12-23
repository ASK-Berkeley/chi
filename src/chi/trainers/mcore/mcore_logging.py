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

"""Megatron wandb logging — fairchem-keyed train/* metrics + cutoff/envelope figures.

Re-emits metrics under *identical* wandb keys as the fairchem trainer so both
overlay. ``install_megatron_logging`` wraps ``training_log``/``evaluate`` to flush
accumulated metrics at the log interval.

``train/loss`` is the loss on the step that closes a log window;
``train/loss_interval`` is the DP-averaged mean over every successful step in the
completed Megatron window. Both totals are reconstructed as the sum of task losses,
so invariant to gradient accumulation.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import torch

from chi.trainers.logging.eval_diagnostics import EvalDiagnostics
from chi.trainers.logging.keys import (
    CUTOFF_GROUP,
    ENVELOPE_ALPHA_GROUP,
    ENVELOPE_BETA_GROUP,
    disp_embedding_key,
    layer_key,
)
from chi.trainers.logging.media import log_cutoff_figure as _log_cutoff_figure
from chi.trainers.mcore.profiling import collect_window_metrics


_WARNED: set[str] = set()


def _warn_once(message: str) -> None:
    if message in _WARNED:
        return
    _WARNED.add(message)
    print(f"[chi-mcore-logging] {message}", flush=True)


# Megatron accessors (lazy: no megatron import at module load).


_STUDENT_WRITER: dict[str, Any] = {}


def _wandb_writer() -> Any | None:
    try:
        from megatron.training import get_wandb_writer

        base = get_wandb_writer()
    except Exception:
        return None
    if base is None:
        return None
    return _with_student_runs(base)


def _with_student_runs(base: Any) -> Any:
    """Distillation: wrap Megatron's writer so every ``log`` also feeds one wandb run per student (``chi.trainers.logging.student_runs``).
    Megatron's own run stays the JOB run (raw ``train/<student>/...`` keys, figures, profile artifacts, its native keys)."""
    cached = _STUDENT_WRITER.get("w")
    if cached is not None and cached._base is base:  # noqa: SLF001
        return cached
    try:
        from chi.config.runconfig import derive_wandb_settings, get_active_run_config, has_active_run_config
        from chi.trainers.logging.student_runs import FanoutWriter, StudentRunFanout
        from chi.trainers.mcore.distill import DistillConfig

        if not has_active_run_config():
            return base
        run_cfg = get_active_run_config()
        dcfg = DistillConfig.from_cfg(run_cfg.training.get("hooks"))
        if not (dcfg.enabled and dcfg.students and dcfg.wandb_student_runs):
            return base
        settings = derive_wandb_settings(run_cfg)
        if settings is None:
            return base
        wb = run_cfg.training.logging.wandb
        same_run = bool(wb.get("resume_same_run", False))
        base_name = str(wb.get("run_name") or run_cfg.get("job", {}).get("run_name") or "chi_mcore")
        suffix = "" if same_run else settings["name"][len(base_name) :]  # derive_wandb_settings' "_resume@{iter}"
        fan = StudentRunFanout(
            [name for name, _ in dcfg.students],
            prefix=dcfg.wandb_run_prefix,
            project=settings["project"] or "chi",
            entity=settings["entity"],
            save_dir=settings["save_dir"],
            resume_same_run=same_run,
            name_suffix=suffix,
            distill_coef=dcfg.coef,
            avoid_ids=[x for x in (os.environ.get("WANDB_RUN_ID"), base_name) if x],
            config={"distill_job": str(run_cfg.get("job", {}).get("run_name") or ""), "distill_coef": dcfg.coef},
        )
        writer = FanoutWriter(base, fan)
        _STUDENT_WRITER["w"] = writer
        return writer
    except Exception as exc:  # logging must never break the run
        _warn_once(f"per-student wandb runs disabled: {exc!r}")
        return base


def _megatron_args() -> Any | None:
    try:
        from megatron.training import get_args

        return get_args()
    except Exception:
        return None


def _log_interval() -> int:
    args = _megatron_args()
    return int(getattr(args, "log_interval", 1) or 1) if args is not None else 1


def _num_global_layers() -> int | None:
    args = _megatron_args()
    if args is None:
        return None
    num_layers = getattr(args, "num_layers", None)
    return int(num_layers) if num_layers else None


def _dist_ok() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _data_parallel_group() -> Any | None:
    try:
        from megatron.core import parallel_state

        if not parallel_state.model_parallel_is_initialized():
            return None
        return parallel_state.get_data_parallel_group(with_context_parallel=True)
    except Exception:
        return None


def _scalar(value: Any) -> float | None:
    """Coerce a 0/1-element tensor or number to ``float``; ``None`` otherwise."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().float().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


_MEGATRON_LOSS_COUNTER_KEYS = {
    "advanced iterations",
    "skipped iterations",
    "nan iterations",
}


def _build_interval_loss_dict(
    loss_dict: dict[str, Any] | None,
    total_loss_dict: dict[str, Any] | None,
    *,
    skipped_iter: int | bool = 0,
) -> dict[str, Any] | None:
    """Snapshot Megatron's current loss window before ``training_log`` resets it.

    ``total_loss_dict`` holds completed iterations since the previous log but not the
    current ``loss_dict``; reconstruct the reported window (add current loss, divide
    by ``advanced iterations``). Skipped iterations contribute neither loss nor
    denominator (matching Megatron). Returns detached clones; ``None`` when the
    window has no successful iteration.
    """

    totals = total_loss_dict or {}
    advanced_scalar = _scalar(totals.get("advanced iterations", 0))
    advanced = int(advanced_scalar or 0)
    include_current = not bool(skipped_iter)
    if include_current:
        advanced += 1
    if advanced <= 0:
        return None

    keys = {key for key in totals if key not in _MEGATRON_LOSS_COUNTER_KEYS}
    if include_current and loss_dict:
        keys.update(loss_dict)

    window: dict[str, Any] = {}
    for key in sorted(keys):
        accumulated = totals.get(key)
        current = loss_dict.get(key) if include_current and loss_dict else None
        if accumulated is None:
            summed = current
        elif current is None:
            summed = accumulated
        else:
            summed = accumulated + current
        if summed is None:
            continue
        if isinstance(summed, torch.Tensor):
            window[key] = (summed.detach() / advanced).clone()
        else:
            scalar = _scalar(summed)
            if scalar is not None:
                window[key] = scalar / advanced
    return window or None


class McoreLogger:
    """Accumulates train metrics across a log window and emits fairchem keys.

    Producers (``record_microbatch`` / ``note_grad_spike``) run every
    microbatch/step; ``on_training_log`` (consumer) flushes at the log interval.
    """

    def __init__(
        self,
        *,
        log_packing_efficiency: bool = True,
        cutoff_log_interval: int = 0,
        eval_diagnostics: bool = True,
        eval_diagnostics_bins: int = 8,
    ) -> None:
        self.log_packing_efficiency = bool(log_packing_efficiency)
        self.cutoff_log_interval = int(cutoff_log_interval)
        self.eval_diag = EvalDiagnostics(enabled=eval_diagnostics, bins=eval_diagnostics_bins)
        self._pending_eval_diag: dict[str, Any] | None = None
        # [atoms, samples, capacity, dropped, dropped_fmax, dropped_nonfinite] accumulated over the log window.
        self._accum: torch.Tensor | None = None
        self._microbatches = 0
        self._t_last = time.perf_counter()
        # Spike-skipped steps in the window; reset at flush.
        self._grad_spike_skipped = 0
        # Reduced eval dict stashed by evaluate, logged at the train-aligned step.
        self._pending_val: dict[str, Any] | None = None
        # Sample-weighted val loss (fairchem's val/loss_correct): Σ(loss·samples)/Σsamples.
        self._val_loss_weighted = 0.0
        self._val_samples = 0.0
        self._pending_val_loss_correct: float | None = None
        # val samples the collate dropped (the train-sized fixed pack count), DP-summed at finalize
        self._val_dropped = 0.0
        self._pending_val_dropped: float | None = None
        # [total, numel] per task key over the flush step; DP-reduced at flush.
        self._train_metric_accum: dict[str, torch.Tensor] = {}
        # Train-weighted val loss: per-dataset (Σloss, count) accumulators + train
        # weights (sample + atom). All None until set_train_weights installs them.
        self._num_datasets: int | None = None
        self._train_w_sample: torch.Tensor | None = None
        self._train_w_atom: torch.Tensor | None = None
        self._val_loss_sum_by_ds: torch.Tensor | None = None
        self._val_loss_count_by_ds: torch.Tensor | None = None
        self._pending_train_weighted: dict[str, float] | None = None

    # producers

    def record_microbatch(self, batch: Any) -> None:
        """Accumulate local atom/sample/capacity/drop counts (DP all-reduce at flush)."""
        atom_mask = getattr(batch, "atom_mask", None)
        if atom_mask is None or atom_mask.ndim < 2:
            return
        atoms = atom_mask.sum().to(torch.float64)
        num_packs, max_atoms = int(atom_mask.shape[0]), int(atom_mask.shape[1])
        try:
            per_pack = float(batch.max_atoms_per_pack)
        except Exception:
            per_pack = float(max_atoms)
        # torch.full_like (a fill kernel) rather than new_tensor (a blocking host->device
        # copy that drains the stream): these run inside the forward every microbatch.
        capacity = torch.full_like(atoms, float(num_packs) * per_pack)
        sample_mask = getattr(batch, "sample_mask", None)
        samples = sample_mask.sum().to(torch.float64) if sample_mask is not None else atoms.new_tensor(0.0)
        try:
            dropped = torch.full_like(atoms, float(batch.num_samples_dropped))
        except Exception:
            dropped = torch.zeros_like(atoms)
        try:
            dropped_fmax = torch.full_like(atoms, float(batch.num_samples_dropped_fmax))
        except Exception:
            dropped_fmax = torch.zeros_like(atoms)
        meta = getattr(batch, "meta", None)
        nonfinite = float(meta.get("num_samples_dropped_nonfinite", 0) or 0) if isinstance(meta, dict) else 0.0
        dropped_nonfinite = torch.full_like(atoms, nonfinite)
        vec = torch.stack([atoms, samples, capacity, dropped, dropped_fmax, dropped_nonfinite])
        self._accum = vec if self._accum is None else self._accum + vec
        self._microbatches += 1

    def note_grad_spike(self, skipped: bool) -> None:
        """Count a spike-skipped step in the current log window (reset at flush)."""
        if skipped:
            self._grad_spike_skipped += 1

    def record_eval_loss(self, loss_value: float, batch: Any) -> None:
        """Accumulate this eval microbatch's loss·samples and samples (local)."""
        sample_mask = getattr(batch, "sample_mask", None)
        n = float(sample_mask.sum().item()) if sample_mask is not None else 0.0
        self._val_loss_weighted += float(loss_value) * n
        self._val_samples += n
        meta = getattr(batch, "meta", None)
        if isinstance(meta, dict) and not meta.get("is_padding_duplicate", False):
            self._val_dropped += float(meta.get("num_samples_dropped", 0) or 0) + float(
                meta.get("num_samples_dropped_nonfinite", 0) or 0
            )

    def finalize_val_loss_correct(self) -> float:
        """DP-reduce accumulated eval loss·samples / samples, then reset.

        DP collective — must run on every rank.
        """
        weighted, samples, dropped = self._val_loss_weighted, self._val_samples, self._val_dropped
        self._val_loss_weighted = 0.0
        self._val_samples = 0.0
        self._val_dropped = 0.0
        if _dist_ok():
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
            payload = torch.tensor([weighted, samples, dropped], dtype=torch.float64, device=device)
            torch.distributed.all_reduce(payload, op=torch.distributed.ReduceOp.SUM, group=_data_parallel_group())
            weighted, samples, dropped = (float(x) for x in payload.tolist())
        # the DP-summed dropped val samples of this eval (val/packing_samples_dropped)
        self._pending_val_dropped = dropped
        return weighted / samples if samples > 0 else float("nan")

    def set_train_weights(
        self,
        weights: dict[int, dict[str, float]],
        num_datasets: int,
        dataset_names: list[str] | None = None,
    ) -> None:
        """Install per-dataset train-distribution weights (sample + atom variants).

        ``weights`` maps ``dataset_id -> {w_sample, w_atom, ...}`` (train datasets
        only); ``num_datasets`` is the namespace width. Non-train datasets get weight
        0, dropping out of the weighted val loss. ``dataset_names`` (the
        ``dataset_id`` order) lets ``_log_val_metrics`` build the train-weighted
        in-distribution ``val/id/*`` metric keys from the per-dataset breakdown.
        """
        self._dataset_names = list(dataset_names) if dataset_names is not None else None
        num = int(num_datasets)
        w_sample = torch.zeros(num, dtype=torch.float64)
        w_atom = torch.zeros(num, dtype=torch.float64)
        for did, rec in weights.items():
            if 0 <= int(did) < num:
                w_sample[int(did)] = float(rec["w_sample"])
                w_atom[int(did)] = float(rec["w_atom"])
        self._train_w_sample = w_sample
        self._train_w_atom = w_atom
        self._num_datasets = num

    def record_eval_per_dataset_loss(self, per_sample_loss: torch.Tensor, batch: Any) -> None:
        """Accumulate Σ(per-sample loss) and sample count per ``dataset_id`` (local).

        ``per_sample_loss`` is ``(S,)`` (from ``MCoreBatchedLoss.per_structure_loss``,
        summed over slots). NOT in ``train/loss`` units when any branch uses the
        atom-level ``reduction="mean"`` -- see the warning on ``per_structure_loss``.
        No-op until weights are installed.
        """
        if self._num_datasets is None:
            return
        dataset_id = getattr(batch, "dataset_id", None)
        sample_mask = getattr(batch, "sample_mask", None)
        if dataset_id is None or sample_mask is None:
            return
        num = self._num_datasets
        ids = dataset_id.to(torch.long).clamp_(0, num - 1)
        mask = sample_mask.to(torch.float64)
        contrib = per_sample_loss.to(torch.float64) * mask
        if self._val_loss_sum_by_ds is None:
            self._val_loss_sum_by_ds = torch.zeros(num, dtype=torch.float64, device=per_sample_loss.device)
            self._val_loss_count_by_ds = torch.zeros(num, dtype=torch.float64, device=per_sample_loss.device)
        self._val_loss_sum_by_ds.scatter_add_(0, ids, contrib)
        self._val_loss_count_by_ds.scatter_add_(0, ids, mask)

    def finalize_train_weighted_val_loss(self) -> dict[str, float] | None:
        """DP-reduce per-dataset ``(Σloss, count)`` → ``L_d`` → train-weighted val losses.

        DP collective — must run on every rank. Emits ``val/loss_train_weighted``
        (sample-weighted) and ``..._atom`` (atom-weighted).

        NEITHER is comparable to ``train/loss`` under the shipped pre-training config: the
        forces branch trains against a global ATOM-count denominator while ``L_d``
        here is a per-SAMPLE mean, inflating that term by ~the dataset's mean system
        size. Both keys are trend lines at fixed mixture, not absolute losses, and
        cross-dataset ordering is distorted by system size. See
        ``MCoreBatchedLoss.per_structure_loss``. Weights renormalise over the ID datasets present this eval,
        so a missing dataset rescales rather than deflates. Resets accumulators.
        """
        if self._num_datasets is None or self._train_w_sample is None:
            return None
        num = self._num_datasets
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        sum_ds = self._val_loss_sum_by_ds
        count_ds = self._val_loss_count_by_ds
        if sum_ds is None:
            sum_ds = torch.zeros(num, dtype=torch.float64, device=device)
            count_ds = torch.zeros(num, dtype=torch.float64, device=device)
        self._val_loss_sum_by_ds = None
        self._val_loss_count_by_ds = None
        if _dist_ok():
            stacked = torch.stack([sum_ds.to(device), count_ds.to(device)])
            torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM, group=_data_parallel_group())
            sum_ds, count_ds = stacked[0], stacked[1]
        sum_ds = sum_ds.cpu()
        count_ds = count_ds.cpu()
        present = count_ds > 0
        per_dataset_loss = torch.where(present, sum_ds / count_ds.clamp(min=1.0), torch.zeros_like(sum_ds))
        out: dict[str, float] = {}
        for key, weights in (
            ("val/loss_train_weighted", self._train_w_sample),
            ("val/loss_train_weighted_atom", self._train_w_atom),
        ):
            w = weights.clone()
            w[~present] = 0.0
            denom = float(w.sum())
            if denom > 0:
                out[key] = float((w * per_dataset_loss).sum() / denom)
        if out and (not _dist_ok() or torch.distributed.get_rank() == 0):
            # Diagnostic: # in-distribution datasets with val samples this eval. With
            # one present the sample/atom variants coincide; they diverge at >1.
            n_ids = int(((self._train_w_sample > 0) & present).sum())
            print(
                f"[chi-mcore-logging] val/loss_train_weighted over {n_ids} ID dataset(s) present this eval", flush=True
            )
        return out or None

    def record_train_metrics(self, metric_tensors: dict[str, torch.Tensor]) -> None:
        """Accumulate local ``[total, numel]`` per task-metric over the flush step.

        ``metric_tensors`` is ``collect_default_metric_tensors`` output (physical
        units, per-rank local sums). Only on the flush step's microbatches; reduced +
        reset in ``_reduce_train_metrics``. No host sync / collective here.
        """
        for key, vec in metric_tensors.items():
            cur = self._train_metric_accum.get(key)
            self._train_metric_accum[key] = vec if cur is None else cur + vec

    def _reduce_train_metrics(self) -> dict[str, float]:
        """DP-reduce accumulated train ``[total, numel]`` -> ``train/<key>`` = Σtotal/Σnumel.

        Single DP all-reduce over a sorted-key stack (cross-rank-consistent order).
        Gated on a non-empty accumulator: only pipeline-last-stage ranks reduce, and
        every member of that DP group has the same task keys (masked-empty tasks emit
        numel=0). Resets the accumulator.
        """
        accum = self._train_metric_accum
        self._train_metric_accum = {}
        if not accum:
            return {}
        keys = sorted(accum.keys())
        stacked = torch.stack([accum[k].to(torch.float64) for k in keys])  # (K, 2)
        if _dist_ok():
            torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM, group=_data_parallel_group())
        out: dict[str, float] = {}
        for key, (total, numel) in zip(keys, stacked.tolist()):
            if numel > 0:
                value = total / numel
                if math.isfinite(value):
                    out[f"train/{key}"] = value
        return out

    # consumer

    def on_training_log(
        self,
        *,
        iteration: int,
        loss_dict: dict[str, Any] | None,
        interval_loss_dict: dict[str, Any] | None = None,
        learning_rate: Any,
        grad_norm: Any,
        params_norm: Any,
        num_zeros: Any,
        model: Any = None,
    ) -> None:
        interval = _log_interval()
        if interval <= 0 or iteration % interval != 0:
            return
        self._flush_train(
            iteration,
            loss_dict,
            interval_loss_dict,
            learning_rate,
            grad_norm,
            params_norm,
            num_zeros,
            model,
        )

    def _flush_train(
        self,
        iteration: int,
        loss_dict: dict[str, Any] | None,
        interval_loss_dict: dict[str, Any] | None,
        learning_rate: Any,
        grad_norm: Any,
        params_norm: Any,
        num_zeros: Any,
        model: Any = None,
    ) -> None:
        elapsed = max(time.perf_counter() - self._t_last, 1e-9)
        accum = self._accum
        local = accum.clone() if accum is not None else None
        # One DP all-reduce per log window (collective on all ranks).
        if accum is not None and _dist_ok():
            torch.distributed.all_reduce(accum, op=torch.distributed.ReduceOp.SUM, group=_data_parallel_group())

        # DP-average so train/loss matches fairchem's globally-reduced loss
        # (Megatron's scalar loss_dict is loss-rank-local).
        loss_metrics = self._dp_average_losses(loss_dict)
        # Mean over every successful iteration in the window; stable scalar for
        # post-hoc EWMA fits (train/loss keeps its flush-step semantics).
        interval_loss_metrics = self._dp_average_losses(
            interval_loss_dict,
            base_key="train/loss_interval",
        )
        # Physical train metrics — DP collective on all ranks before the writer gate.
        train_metrics = self._reduce_train_metrics()
        # Per-section step timings (profiler harness): DP-reduced on all ranks before
        # the writer gate. No-op + no collective when the profiler is off.
        prof_metrics, prof_data_wait_s = collect_window_metrics(iteration)

        # CUDA memory maxima over the full DP group, so writer-rank memory isn't
        # treated as the OOM bound when HSDP ranks / packed batches diverge.
        cuda_metrics: dict[str, float] = {}
        if torch.cuda.is_available():
            memory = torch.tensor(
                [
                    torch.cuda.memory_allocated(),
                    torch.cuda.memory_reserved(),
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved(),
                ],
                dtype=torch.float64,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            if _dist_ok():
                torch.distributed.all_reduce(memory, op=torch.distributed.ReduceOp.MAX, group=_data_parallel_group())
            gib = float(1024**3)
            cuda_metrics = {
                "train/cuda_allocated_gb": float(memory[0]) / gib,
                "train/cuda_reserved_gb": float(memory[1]) / gib,
                "train/cuda_max_allocated_gb": float(memory[2]) / gib,
                "train/cuda_max_reserved_gb": float(memory[3]) / gib,
            }

        writer = _wandb_writer()
        if writer is not None:
            metrics: dict[str, float] = {"train/step": float(iteration)}
            metrics.update(loss_metrics)
            metrics.update(interval_loss_metrics)
            metrics.update(train_metrics)
            metrics.update(prof_metrics)
            for name, value in (
                ("train/lr", learning_rate),
                ("train/grad_norm", grad_norm),
                ("train/num_zeros", num_zeros),
                ("train/params_norm", params_norm),
            ):
                scalar = _scalar(value)
                if scalar is not None:
                    metrics[name] = scalar
            metrics["train/grad_spike_skipped"] = float(self._grad_spike_skipped)
            # Geometry-envelope LR. `train/lr` above is Megatron's report, which reads
            # the FIRST param group only -- the backbone. The envelope group runs its
            # own peak/warmup/decay curve, so it needs its own key.
            # Imported lazily: training_features imports THIS module at module
            # scope, so a top-level import here is a cycle.
            from chi.trainers.mcore.training_features import get_last_envelope_lr

            envelope_lr = get_last_envelope_lr()
            if envelope_lr is not None:
                metrics[f"{CUTOFF_GROUP}/lr"] = envelope_lr
            metrics.update(cuda_metrics)
            if accum is not None:
                g_atoms, g_samples, g_cap, g_dropped, g_dropped_fmax, g_dropped_nonfinite = (
                    float(x) for x in accum.tolist()
                )
                metrics["train/atoms_per_second"] = g_atoms / elapsed
                metrics["train/samples_per_second"] = g_samples / elapsed
                # Compute-only throughput excludes the data-wait stall. Only emitted
                # when the profiler ran and the residual compute window is sane.
                compute_window_s = elapsed - prof_data_wait_s
                if prof_data_wait_s > 0.0 and compute_window_s > 1.0e-3:
                    metrics["train/atoms_per_second_compute"] = g_atoms / compute_window_s
                metrics["train/packing_samples_dropped"] = g_dropped
                metrics["train/packing_samples_dropped_fmax"] = g_dropped_fmax
                metrics["train/packing_samples_dropped_nonfinite"] = g_dropped_nonfinite
                if self.log_packing_efficiency and g_cap > 0:
                    metrics["train/packing_efficiency"] = g_atoms / g_cap
                if local is not None:
                    # [atoms, samples, capacity, dropped, dropped_fmax, dropped_nonfinite]: take the first two by
                    # position (a strict unpack here raised at the first log step when the
                    # vector grew, and the exception skipped rank 0's _collect_cutoffs all-reduce
                    # -> an NCCL timeout on every other rank).
                    l_atoms, l_samples = (float(x) for x in local.tolist()[:2])
                    metrics["train/num_atoms_on_rank"] = l_atoms
                    metrics["train/num_samples_on_rank"] = l_samples
            writer.log(metrics, iteration)

        # Envelope (cutoff/alpha/beta) SCALARS at train-log cadence -> dense traces of
        # the geometry params. Self-gates on cutoff_log_interval; world all_reduce on
        # ALL ranks, writer rank logs. The heavier per-layer figure + stdout stay at
        # eval cadence (maybe_log_cutoffs).
        self.log_cutoff_scalars(iteration, model)

        self._accum = None
        self._microbatches = 0
        self._grad_spike_skipped = 0
        self._t_last = time.perf_counter()

    def _dp_average_losses(
        self,
        loss_dict: dict[str, Any] | None,
        *,
        base_key: str = "train/loss",
    ) -> dict[str, float]:
        """Map a loss dict under ``base_key`` and DP-average every component.

        DP collective gated on non-empty loss_dict: only loss-holding (pipeline-last)
        ranks reduce, all sharing the dict so they stay in sync. Keys sorted for a
        consistent cross-rank reduce order.
        """
        if not loss_dict:
            return {}
        keys = sorted(loss_dict.keys())
        scalars = [_scalar(loss_dict[k]) for k in keys]
        if any(s is None for s in scalars):
            # Shouldn't happen; fall back to local, no reduce.
            return {self._loss_key(k, base_key=base_key): s for k, s in zip(keys, scalars) if s is not None}
        if _dist_ok():
            group = _data_parallel_group()
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
            payload = torch.tensor(scalars, dtype=torch.float64, device=device)
            torch.distributed.all_reduce(payload, op=torch.distributed.ReduceOp.SUM, group=group)
            world = (
                torch.distributed.get_world_size(group=group)
                if group is not None
                else torch.distributed.get_world_size()
            )
            scalars = [v / max(world, 1) for v in payload.tolist()]
        out = {self._loss_key(k, base_key=base_key): float(s) for k, s in zip(keys, scalars)}
        # Total as Σ(per-task losses), invariant to grad accumulation; Megatron's
        # "loss" scalar is the per-microbatch mean (Σ/ga), incomparable across ga.
        per_task = [float(s) for k, s in zip(keys, scalars) if k != "loss"]
        if per_task:
            out[base_key] = sum(per_task)
        return out

    @staticmethod
    def _loss_key(key: str, *, base_key: str = "train/loss") -> str:
        if key == "loss":
            return base_key
        if "/" in key:  # multi-student: "<student>/<task>" -> train/<student>/loss_<task>
            student, task = key.split("/", 1)
            head, tail = base_key.rsplit("/", 1)
            return f"{head}/{student}/{tail}_{task}"
        return f"{base_key}_{key}"

    # cutoff logging

    def maybe_log_cutoffs(self, iteration: int, model: Any) -> None:
        """Eval-cadence envelope logging: the per-layer FIGURE + stdout summary.

        The cutoff / alpha / beta SCALARS log densely at train cadence in
        ``_flush_train``; this eval hook adds the heavier per-layer figure + stdout at
        the coarser eval cadence. Both gate on ``cutoff_log_interval > 0`` — identical
        on every rank, so ``_collect_cutoffs``'s world all_reduce can't desync.
        """
        if self.cutoff_log_interval > 0 and model is not None:
            data = self._collect_cutoffs(model)  # collective on all ranks
            if data is None:
                return
            writer = _wandb_writer()
            if writer is not None:
                self._emit_cutoffs(writer, iteration, *data, scalars=False, figure=True, stdout=True)

    def log_cutoff_scalars(self, iteration: int, model: Any) -> None:
        """Train-cadence envelope logging: the cutoff / alpha / beta SCALARS only.

        Called from ``_flush_train`` each ``log_interval`` for dense traces of the
        geometry params. ``_collect_cutoffs``'s world all_reduce runs on ALL ranks;
        only the writer rank logs. Figure / stdout stay at eval cadence
        (``maybe_log_cutoffs``).
        """
        if self.cutoff_log_interval <= 0 or model is None:
            return
        data = self._collect_cutoffs(model)  # collective on all ranks
        if data is None:
            return
        writer = _wandb_writer()
        if writer is not None:
            self._emit_cutoffs(writer, iteration, *data, scalars=True, figure=False, stdout=False)

    def _collect_cutoffs(self, model: Any):
        """Gather per-layer attention + disp-embedding envelope params (collective).

        Envelope scalars replicate over TP / CP / DP and split over PP. Seed a ``-1``
        sentinel, overwrite where locally present, then ``all_reduce(MAX)`` over the
        whole world so the owning stage's values reach the writer; MAX is a no-op where
        the ranks replicate. Collectives on every rank; only the writer rank logs.
        """
        inners = iter_networks(model)
        num_layers = _num_global_layers()
        if not inners or not num_layers:
            return
        device = _logger_device(inners[0])
        # Per-head cutoff groups (``head_cutoff_caps``): G entries per layer, flat index
        # ``layer * G + group``; read from the config so every rank sizes the collective alike.
        groups = 1
        for inner in inners:
            for _, attn in network_attention_layers(inner):
                caps = getattr(attn, "head_envelopes", None)
                caps = getattr(caps, "cutoff_max", None)
                if isinstance(caps, torch.Tensor):
                    groups = max(groups, int(caps.numel()))
                    self._head_group_caps = [float(c) for c in caps.detach().float().reshape(-1).tolist()]
        self._num_head_groups = groups
        n = num_layers * groups

        cutoffs = torch.full((n,), -1.0, device=device)
        alphas = torch.full((n,), -1.0, device=device)
        betas = torch.full((n,), -1.0, device=device)
        disp = torch.full((3,), -1.0, device=device)  # displacement-embedding (cutoff, alpha, beta)
        has_learnable = False

        for inner in inners:
            for global_idx, attn in network_attention_layers(inner):
                envelope = getattr(attn, "envelope", None) if attn is not None else None
                head_envelopes = getattr(attn, "head_envelopes", None) if attn is not None else None
                if envelope is None and head_envelopes is None:
                    continue
                if not 0 <= global_idx < num_layers:
                    continue
                if head_envelopes is not None:
                    vals = _read_head_group_envelopes(head_envelopes, groups)
                    if vals is not None:
                        c, a, b = vals
                        sl = slice(global_idx * groups, (global_idx + 1) * groups)
                        cutoffs[sl] = c.to(device)
                        alphas[sl] = a.to(device)
                        betas[sl] = b.to(device)
                        has_learnable = True
                    # Lattice-image LIST head groups: group 0 runs under the layer's own
                    # ``envelope`` (cap envelope_cutoff_max); slot 0 of ``head_envelopes`` is an
                    # unused placeholder frozen at its init. Read group 0 from the live envelope,
                    # or the log shows the init forever.
                    if envelope is not None and vals is not None:
                        cutoff, alpha, beta, learnable = _read_envelope(envelope)
                        if cutoff is not None:
                            cutoffs[global_idx * groups] = cutoff
                        if learnable and alpha is not None:
                            alphas[global_idx * groups] = alpha
                            betas[global_idx * groups] = beta
                    continue
                cutoff, alpha, beta, learnable = _read_envelope(envelope)
                if cutoff is not None:
                    cutoffs[global_idx] = cutoff
                if learnable and alpha is not None:
                    has_learnable = True
                    alphas[global_idx] = alpha
                    betas[global_idx] = beta

            # Disp-embedding envelope lives on the first PP stage's chunk.
            embedding = inner.model.embed_tokens
            disp_env = getattr(embedding, "disp_envelope", None) if embedding is not None else None
            if disp_env is not None:
                cutoff, alpha, beta, learnable = _read_envelope(disp_env)
                if cutoff is not None:
                    disp[0] = cutoff
                if learnable and alpha is not None:
                    has_learnable = True
                    disp[1] = alpha
                    disp[2] = beta
            # Embedding cutoff groups (embed_cutoff_caps): report the SHORTEST group's live
            # cutoff / alpha / beta in the disp slot (the wide groups sit at their caps); the
            # per-group cutoffs go to stdout with the layer summary.
            group_env = getattr(embedding, "embed_group_envelopes", None) if embedding is not None else None
            if group_env is not None:
                try:
                    cuts = group_env.clamped_cutoffs()
                    if isinstance(cuts, torch.Tensor) and cuts.numel() > 0:
                        disp[0] = float(cuts.detach().float().reshape(-1)[0].item())
                        self._embed_group_cutoffs = [round(float(c), 3) for c in cuts.detach().float().tolist()]
                    alphas_g = group_env.alphas()
                    betas_g = group_env.betas()
                    if isinstance(alphas_g, torch.Tensor) and alphas_g.numel() > 0:
                        has_learnable = True
                        disp[1] = float(alphas_g.detach().float().reshape(-1)[0].item())
                        disp[2] = float(betas_g.detach().float().reshape(-1)[0].item())
                        self._embed_group_alphas = [round(float(a), 4) for a in alphas_g.detach().float().tolist()]
                        self._embed_group_betas = [round(float(b), 4) for b in betas_g.detach().float().tolist()]
                except Exception:  # noqa: S110 - logging must never break the step
                    pass

        if _dist_ok():
            # ONE fused all_reduce(MAX) over the world group: MAX gathers each PP stage's
            # layers (a no-op where the ranks replicate). Packing cutoffs/α/β/disp into
            # one tensor makes this a single small collective instead of five, and
            # reduces α/β UNCONDITIONALLY (a has_learnable conditional could desync ranks).
            n = cutoffs.numel()  # num_layers * head groups (1 without head_cutoff_caps)
            packed = torch.cat([cutoffs, alphas, betas, disp])
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.MAX)
            cutoffs, alphas, betas, disp = packed[:n], packed[n : 2 * n], packed[2 * n : 3 * n], packed[3 * n :]
        # Learnable iff some rank filled an α (its sentinel got overwritten to > 0).
        has_learnable = bool((alphas > 0).any().item())

        return cutoffs, alphas, betas, disp, has_learnable

    def _emit_cutoffs(
        self,
        writer: Any,
        iteration: int,
        cutoffs: torch.Tensor,
        alphas: torch.Tensor,
        betas: torch.Tensor,
        disp: torch.Tensor,
        has_learnable: bool,
        *,
        scalars: bool = True,
        figure: bool = True,
        stdout: bool = True,
    ) -> None:
        """Emit collected envelope values. ``scalars`` -> per-layer wandb scalars,
        ``figure`` -> the cutoffs_by_layer media figure, ``stdout`` -> summary line.
        Train path logs scalars-only (dense); eval path logs figure + stdout.
        """
        groups = int(getattr(self, "_num_head_groups", 1) or 1)

        def _label(i: int) -> int | str:
            # Per-head cutoff groups: ``layer_{l}_g{g}``; the plain path keeps ``layer_{l}``.
            return f"{i // groups}_g{i % groups}" if groups > 1 else i

        cutoff_list = [(i, v) for i, v in enumerate(cutoffs.tolist()) if v > 0]
        alpha_list = [(i, v) for i, v in enumerate(alphas.tolist()) if v > 0]
        beta_list = [(i, v) for i, v in enumerate(betas.tolist()) if v > 0]
        disp_cutoff, disp_alpha, disp_beta = (float(x) for x in disp.tolist())

        if scalars:
            metrics: dict[str, float] = {layer_key(CUTOFF_GROUP, _label(i)): v for i, v in cutoff_list}
            if has_learnable:
                metrics.update({layer_key(ENVELOPE_ALPHA_GROUP, _label(i)): v for i, v in alpha_list})
                metrics.update({layer_key(ENVELOPE_BETA_GROUP, _label(i)): v for i, v in beta_list})
            if disp_cutoff > 0:
                metrics[disp_embedding_key(CUTOFF_GROUP)] = disp_cutoff
            if disp_alpha > 0:
                metrics[disp_embedding_key(ENVELOPE_ALPHA_GROUP)] = disp_alpha
            if disp_beta > 0:
                metrics[disp_embedding_key(ENVELOPE_BETA_GROUP)] = disp_beta
            # Embedding cutoff groups: one scalar per group next to the group-0 disp key.
            for grp, vals in (
                (CUTOFF_GROUP, getattr(self, "_embed_group_cutoffs", None)),
                (ENVELOPE_ALPHA_GROUP, getattr(self, "_embed_group_alphas", None)),
                (ENVELOPE_BETA_GROUP, getattr(self, "_embed_group_betas", None)),
            ):
                if vals and len(vals) > 1:
                    for g, v in enumerate(vals):
                        metrics[f"{disp_embedding_key(grp)}_g{g}"] = float(v)
            if metrics:
                writer.log(metrics, iteration)
        if stdout:
            # Stdout summary (matches fairchem; survives without wandb inspection).
            layer_vals = [v for _, v in cutoff_list]
            if layer_vals:
                summary = (
                    f"cutoffs @ step {iteration}: attn[min={min(layer_vals):.3f}, "
                    f"max={max(layer_vals):.3f}, L0={cutoff_list[0][1]:.3f}], disp={disp_cutoff:.3f}"
                )
                embed_groups = getattr(self, "_embed_group_cutoffs", None)
                if embed_groups:
                    summary += f", disp_groups={embed_groups}"
                print(f"[chi-mcore-logging] {summary}", flush=True)
        if figure:
            # Per-head cutoff groups: the lists carry the FLAT layer * groups + group index;
            # the figure splits them into one series per group over the layer axis (a
            # widest-group reduction would draw every layer at one x).
            caps = getattr(self, "_head_group_caps", None) if groups > 1 else None
            group_labels = (
                [f"g{g} (cap {c:g} A)" for g, c in enumerate(caps)] if caps and len(caps) == groups else None
            )
            embed_groups = getattr(self, "_embed_group_cutoffs", None)
            _log_cutoff_figure(
                writer,
                iteration,
                cutoff_list,
                alpha_list,
                beta_list,
                disp_cutoff,
                groups=groups,
                group_labels=group_labels,
                disp_cutoffs=[float(c) for c in embed_groups] if embed_groups else None,
            )


# model traversal + envelope reads


def iter_networks(model: Any) -> list[Any]:
    """The Chi networks (``ChiForAtomisticsBase``) of Megatron's model container: every chunk's ``.module`` wrappers peeled to the
    :class:`~chi.trainers.mcore.model.McoreChiModel` (or each student of a ``MultiStudentModel``), then its ``potential``. Shared by the
    cutoff logging and the envelope re-sync."""
    chunks = model if isinstance(model, (list, tuple)) else [model]
    out: list[Any] = []
    for chunk in chunks:
        inner = chunk
        seen: set[int] = set()
        while hasattr(inner, "module") and id(inner) not in seen:
            seen.add(id(inner))
            inner = inner.module
        members = list(inner.students.values()) if hasattr(inner, "students") else [inner]
        out.extend(m.potential for m in members if hasattr(m, "potential"))
    return out


def network_attention_layers(network: Any) -> list[tuple[int, Any]]:
    """``(0-based layer index, attention module)`` of every decoder layer of a Chi network."""
    return [(i, getattr(layer, "self_attn", None)) for i, layer in enumerate(network.model.layers)]


def _logger_device(module: Any) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")


def _read_head_group_envelopes(env: Any, groups: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """``(cutoffs, alphas, betas)`` ``(G,)`` of a ``HeadGroupEnvelopes`` (live clamped values),
    or ``None`` when the module does not hold ``(G,)`` params."""
    cutoff = getattr(env, "cutoff", None)
    raw_alpha = getattr(env, "raw_alpha_cutoff", None)
    raw_beta = getattr(env, "raw_beta_cutoff", None)
    caps = getattr(env, "cutoff_max", None)
    if not all(isinstance(t, torch.Tensor) and t.numel() == groups for t in (cutoff, raw_alpha, raw_beta, caps)):
        return None
    c = torch.minimum(cutoff.detach().float().clamp(min=1.0), caps.detach().float().to(cutoff.device))
    a = torch.nn.functional.softplus(raw_alpha.detach().float()).clamp(min=env.min_value, max=env.max_value)
    b = torch.nn.functional.softplus(raw_beta.detach().float()).clamp(min=env.min_value, max=env.max_value)
    return c, a, b


def _read_envelope(envelope: Any) -> tuple[float | None, float | None, float | None, bool]:
    """Return ``(cutoff, alpha, beta, learnable)`` from an ``EnvelopeWithCutoff``.

    ``alpha``/``beta`` are the softplus-and-clamped learnable params, ``None`` for a
    polynomial envelope. An absent or empty param reads as ``None``.
    """
    cutoff_tensor = getattr(envelope, "cutoff", None)
    cutoff = None
    if isinstance(cutoff_tensor, torch.Tensor) and cutoff_tensor.numel() > 0:
        cutoff = float(cutoff_tensor.detach().float().reshape(-1)[0].item())

    inner = getattr(envelope, "envelope", None)
    alpha = beta = None
    learnable = False
    raw_alpha = getattr(inner, "raw_alpha_cutoff", None)
    raw_beta = getattr(inner, "raw_beta_cutoff", None)
    if isinstance(raw_alpha, torch.Tensor) and isinstance(raw_beta, torch.Tensor) and raw_alpha.numel() > 0:
        learnable = True
        a = torch.nn.functional.softplus(raw_alpha.detach().float())
        b = torch.nn.functional.softplus(raw_beta.detach().float())
        min_v = getattr(inner, "min_value", None)
        max_v = getattr(inner, "max_value", None)
        if min_v is not None or max_v is not None:
            a = a.clamp(min=min_v, max=max_v)
            b = b.clamp(min=min_v, max=max_v)
        alpha = float(a.reshape(-1)[0].item())
        beta = float(b.reshape(-1)[0].item())
    return cutoff, alpha, beta, learnable


# validation logging


def _id_weighted_metrics(metrics: dict[str, float], logger: Any) -> dict[str, float]:
    """``val/id/<task>_<metric>``: the per-dataset validation metrics averaged over the
    IN-DISTRIBUTION datasets (those with a training weight) with the train-mixture
    weights -- atom weights for atom-level tasks (``forces`` in the task name), sample
    weights otherwise -- renormalised over the datasets present this eval.

    This is the "total" statistic to track performance and overfitting against
    ``train/*``: the pooled ``val/<task>_<metric>`` also averages eval-only datasets
    (e.g. a release validation slice), whose distribution shift has nothing
    to do with generalisation from the training distribution.
    """
    names = getattr(logger, "_dataset_names", None)
    w_sample = getattr(logger, "_train_w_sample", None)
    w_atom = getattr(logger, "_train_w_atom", None)
    if not names or w_sample is None or w_atom is None:
        return {}
    groups: dict[str, list[tuple[int, float]]] = {}
    for key, value in metrics.items():
        parts = key.split("/")
        if len(parts) != 3 or parts[0] != "val" or parts[1] not in names:
            continue
        did = names.index(parts[1])
        if did >= len(w_sample) or float(w_sample[did]) <= 0:
            continue
        groups.setdefault(parts[2], []).append((did, value))
    out: dict[str, float] = {}
    for task_metric, items in groups.items():
        task = task_metric.rsplit("_", 1)[0] if "_" in task_metric else task_metric
        weights = w_atom if "forces" in task else w_sample
        den = sum(float(weights[d]) for d, _ in items)
        if den > 0:
            out[f"val/id/{task_metric}"] = sum(float(weights[d]) * v for d, v in items) / den
    return out


def _log_val_metrics(
    total_loss_dict: dict[str, Any], iteration: int, loss_correct: float | None = None, logger: Any = None
) -> None:
    """Log ``val/*`` metrics from Megatron's reduced eval dict (writer rank only).

    ``evaluate`` already reduces every value to a scalar: total loss -> ``val/loss``,
    per-task losses/metrics -> ``val/<key>``, ``loss_correct`` -> ``val/loss_correct``.
    Step is ``iteration`` from ``evaluate_and_print_results`` (train-flush-aligned).
    With ``logger`` (holding the train weights + dataset order) the train-weighted
    in-distribution ``val/id/*`` keys are derived from the per-dataset breakdown.
    """
    writer = _wandb_writer()
    metrics: dict[str, float] = {}
    loss_components: list[float] = []
    for key, value in total_loss_dict.items():
        scalar = _scalar(value)
        # Skip non-finite: a per-(dataset,task) metric is NaN (0/0) when that dataset
        # wasn't sampled this eval. Matches fairchem (numel > 0 only).
        if scalar is None or not math.isfinite(scalar):
            continue
        metrics["val/loss" if key == "loss" else f"val/{key}"] = scalar
        # Per-task loss components are the bare task keys (<dataset>_energy/_forces/
        # _stress); everything else is a metric.
        if key.endswith(("_energy", "_forces", "_stress")):
            loss_components.append(scalar)
    # val/loss = Σ(per-task losses), invariant to grad accumulation.
    if loss_components:
        metrics["val/loss"] = sum(loss_components)
    if loss_correct is not None and math.isfinite(loss_correct):
        metrics["val/loss_correct"] = float(loss_correct)
    dropped = getattr(logger, "_pending_val_dropped", None) if logger is not None else None
    if dropped is not None:
        metrics["val/packing_samples_dropped"] = float(dropped)
    metrics.update(_id_weighted_metrics(metrics, logger))
    # the run's jsonl sink (training.logging.jsonl; rank 0), readable without wandb
    from chi.trainers.shared.jsonl import mirror_metrics

    try:
        _ensure_jsonl()
    except Exception as exc:  # logging must never break the eval
        _warn_once(f"jsonl sink failed: {exc!r}")
    mirror_metrics("val", int(iteration), metrics)
    if metrics and writer is not None:
        fan = getattr(writer, "fanout", None)
        if fan is None:
            writer.log(metrics, int(iteration))
        else:  # per-student runs: the train-weighted val/id/* needs each student's stripped dict
            writer._base.log(metrics, int(iteration))  # noqa: SLF001
            fan.log(metrics, int(iteration), derive=lambda d: _id_weighted_metrics(d, logger))


def _logger_from(training: Any) -> McoreLogger | None:
    manager = getattr(training, "_chi_training_feature_manager", None)
    return getattr(manager, "logger", None) if manager is not None else None


# installation


def install_megatron_logging() -> None:
    """Patch ``training_log`` + ``evaluate`` to re-emit fairchem-keyed metrics to wandb."""
    import megatron.training.training as training

    _install_eval_logging(training)

    if getattr(training.training_log, "_chi_logging_patch", False):
        return

    original_training_log = training.training_log

    def wrapped_training_log(*args: Any, **kwargs: Any) -> Any:
        # Snapshot Megatron's interval accumulator BEFORE original_training_log adds
        # the current iteration and resets the window. The first in-process log doesn't
        # reset upstream accumulators, so defer its interval metric.
        interval_loss_dict = None
        try:
            iteration = int(kwargs.get("iteration", args[3] if len(args) > 3 else 0))
            is_first_iteration = bool(kwargs.get("is_first_iteration", args[12] if len(args) > 12 else False))
            interval = _log_interval()
            if not is_first_iteration and interval > 0 and iteration % interval == 0:
                loss_dict = kwargs.get("loss_dict", args[0] if args else None)
                total_loss_dict = kwargs.get(
                    "total_loss_dict",
                    args[1] if len(args) > 1 else None,
                )
                skipped_iter = kwargs.get("skipped_iter", args[6] if len(args) > 6 else 0)
                interval_loss_dict = _build_interval_loss_dict(
                    loss_dict,
                    total_loss_dict,
                    skipped_iter=skipped_iter,
                )
        except Exception as exc:  # logging must never break the training loop
            _warn_once(f"interval-loss snapshot failed: {exc!r}")

        _jsonl_step(training, args, kwargs)
        if _accumulate_only(training, args, kwargs):
            return _accumulate_training_log(args, kwargs)
        result = original_training_log(*args, **kwargs)
        try:
            manager = getattr(training, "_chi_training_feature_manager", None)
            logger = getattr(manager, "logger", None) if manager is not None else None
            if logger is not None and len(args) >= 10:
                # Positional args: loss_dict[0], learning_rate[2], iteration[3],
                # grad_norm[7], params_norm[8], num_zeros_in_grad[9].
                logger.on_training_log(
                    iteration=int(args[3]),
                    loss_dict=args[0],
                    interval_loss_dict=interval_loss_dict,
                    learning_rate=args[2],
                    grad_norm=args[7],
                    params_norm=args[8],
                    num_zeros=args[9],
                    model=getattr(manager, "model", None),
                )
        except Exception as exc:  # logging must never break the training loop
            _warn_once(f"wandb logging hook failed: {exc!r}")
        return result

    setattr(wrapped_training_log, "_chi_logging_patch", True)
    training.training_log = wrapped_training_log


class _McoreJsonl:
    """mcore's per-step jsonl record (``training.logging.jsonl``; ``trainers.shared.jsonl``), written ONE STEP LATE.

    The step's device scalars (task losses, the grad norm and the async boundary's skip flag when they live on the
    device, each group's LR when the capturable optimizer holds it on the device) are copied into a pinned host
    buffer with ``non_blocking=True`` and an event; the record is written at the next step, when the copy has long
    finished -- no host sync on the step's own path. The last record is flushed at exit. Batch digests (the first
    ``training.logging.batch_digest_steps`` steps) come from the stream's host ``meta["sid"]`` (``record_digest``).
    """

    def __init__(self, sink: Any) -> None:
        self.sink = sink
        self.pending: dict[str, Any] | None = None
        self.first_step: int | None = None
        self._t_last = time.perf_counter()

    def on_step(self, iteration: int, loss_dict: dict, grad_norm: Any, skipped_iter: Any, manager: Any) -> None:
        keys = sorted(k for k, v in (loss_dict or {}).items() if isinstance(v, torch.Tensor))
        parts: list[torch.Tensor] = []
        if keys:
            # the record is the DP mean, as on the toolkit: the train losses reach Megatron as [value, 1] pairs, which its
            # train_step already reduces over the DP group (then this mean of equal values changes nothing); a 1-element
            # loss_dict value is one rank's microbatch mean, which this reduces (an async all-reduce: no host sync)
            local = torch.cat([loss_dict[k].detach().reshape(-1)[:1].float() for k in keys])
            if _dist_ok():
                group = _data_parallel_group()
                torch.distributed.all_reduce(local, group=group)
                local = local / torch.distributed.get_world_size(group=group)
            parts.append(local)
        layout: list[str] = [f"loss:{k}" for k in keys]
        host: dict[str, Any] = {}
        device = parts[0].device if parts else None

        def add(name: str, value: Any) -> None:
            if isinstance(value, torch.Tensor) and device is not None:
                parts.append(value.detach().reshape(-1)[:1].float().to(device))
                layout.append(name)
            elif value is not None:
                host[name] = float(value)

        add("grad_norm", grad_norm)
        ab = getattr(manager, "async_boundary", None) if manager is not None else None
        add("skip", getattr(ab, "skip", None) if ab is not None else skipped_iter)
        # the LR each group stepped with, captured by the optimizer-step wrapper before the update and the scheduler
        for g, lr in getattr(manager, "step_lrs", None) or []:
            kind = (
                "envelope" if g.get("_chi_envelope") else ("decay" if float(g.get("wd_mult", 1.0)) > 0 else "no_decay")
            )
            add(f"lr:{kind}", lr)
        pinned = None
        event = None
        if parts:
            dev = torch.cat(parts)
            pinned = torch.empty(dev.shape, dtype=dev.dtype, pin_memory=True)
            pinned.copy_(dev, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        from chi.trainers.mcore.stream import pop_digests

        digests = pop_digests()
        now = time.perf_counter()
        self.finish()
        if self.first_step is None:
            self.first_step = int(iteration) - 1
        ema = getattr(manager, "ema", None) if manager is not None else None
        self.pending = {
            "step": int(iteration),
            "layout": layout,
            "pinned": pinned,
            "event": event,
            "host": host,
            "digests": digests,
            "step_time": now - self._t_last,
            "ema_updates": None if ema is None else int(ema.num_updates),
        }
        self._t_last = now

    def finish(self) -> None:
        p, self.pending = self.pending, None
        if p is None:
            return
        values = dict(p["host"])
        if p["pinned"] is not None:
            p["event"].synchronize()  # done long ago: one step has passed
            values.update(zip(p["layout"], p["pinned"].tolist(), strict=True))
        from chi.trainers.shared.jsonl import step_record

        losses = {k[len("loss:") :]: v for k, v in values.items() if k.startswith("loss:") and k != "loss:loss"}
        # the record's total is the sum of the task losses on both trainers (Megatron's own "loss" key, a different
        # reduction, rides along as megatron_loss)
        total = sum(losses.values()) if losses else values.get("loss:loss", float("nan"))
        record = step_record(
            step=p["step"],
            loss=total,
            losses=losses,
            grad_norm=values.get("grad_norm"),
            lr={k[len("lr:") :]: v for k, v in values.items() if k.startswith("lr:")},
            skipped=bool(values.get("skip", 0.0)),
            step_time=p["step_time"],
            ema_updates=p["ema_updates"],
            megatron_loss=values.get("loss:loss"),
            lr_pre_step=True,
            lr_captured=True,
        )
        self.sink.write_step(record)
        self.sink.write_digests(p["step"], p["digests"], first_step=self.first_step or 0)


_JSONL: Any = None


def _ensure_jsonl() -> Any:
    """The process's ``_McoreJsonl`` when ``training.logging.jsonl`` is set (built at the first call), else None."""
    global _JSONL
    if _JSONL is False:
        return None
    if _JSONL is None:
        from chi.config.runconfig import get_active_run_config

        log_cfg = get_active_run_config().training.logging
        path = log_cfg.get("jsonl")
        if not path:
            _JSONL = False
            return None
        import atexit

        from chi.trainers.shared.jsonl import JsonlSink

        rank = torch.distributed.get_rank() if _dist_ok() else 0
        sink = JsonlSink(str(path), rank=rank, digest_steps=int(log_cfg.get("batch_digest_steps", 0) or 0))
        _JSONL = _McoreJsonl(sink)
        atexit.register(lambda: (_JSONL.finish(), _JSONL.sink.close()))
    return _JSONL


def _jsonl_step(training: Any, args: tuple, kwargs: dict) -> None:
    """Feed the step to the jsonl sink when ``training.logging.jsonl`` is set."""
    try:
        if _ensure_jsonl() is None:
            return
        manager = getattr(training, "_chi_training_feature_manager", None)
        _JSONL.on_step(
            int(kwargs.get("iteration", args[3])),
            kwargs.get("loss_dict", args[0]),
            kwargs.get("grad_norm", args[7] if len(args) > 7 else None),
            kwargs.get("skipped_iter", args[6] if len(args) > 6 else 0),
            manager,
        )
    except Exception as exc:  # logging must never break the training loop
        _warn_once(f"jsonl step record failed: {exc!r}")


_MEGATRON_ADVANCED_KEY = "advanced iterations"
_MEGATRON_SKIPPED_KEY = "skipped iterations"
_MEGATRON_NAN_KEY = "nan iterations"


def _accumulate_only(training: Any, args: tuple, kwargs: dict) -> bool:
    """Whether this ``training_log`` call only accumulates (no reporting side effects).

    Megatron's ``training_log`` does two things: fold ``loss_dict`` into
    ``total_loss_dict`` every step, and report on log steps / the first iteration /
    when a tensorboard, wandb, one-logger or energy writer is attached. The
    accumulation builds its dict default as ``torch.tensor([0.0], device='cuda')`` for
    EVERY loss key on EVERY step -- a blocking host->device copy each, i.e. one stream
    drain per loss key. Free while the host is behind the GPU; a full stall for each
    once the host runs ahead across the step boundary. On pure accumulation steps we
    do the identical arithmetic ourselves (``_accumulate_training_log``) and skip the
    original. Any reporting condition -> the original runs untouched.
    """
    try:
        iteration = int(kwargs.get("iteration", args[3] if len(args) > 3 else 0))
        is_first_iteration = bool(kwargs.get("is_first_iteration", args[12] if len(args) > 12 else False))
        skipped_iter = kwargs.get("skipped_iter", args[6] if len(args) > 6 else 0)
        loss_dict = kwargs.get("loss_dict", args[0] if args else None)
        total_loss_dict = kwargs.get("total_loss_dict", args[1] if len(args) > 1 else None)
    except Exception:
        return False
    if loss_dict is None or total_loss_dict is None or is_first_iteration or skipped_iter:
        return False
    interval = _log_interval()
    if interval <= 0 or iteration % interval == 0:
        return False
    # Gate on ``args.log_energy`` (checked below), NOT ``get_energy_monitor``: Megatron builds the EnergyMonitor
    # object in every run, and ``training_log`` only reads it on log steps under ``args.log_energy`` -- gating on the object
    # kept the original (10 blocking host->device copies per step) running in every run. NOT ``get_wandb_writer``
    # either: every per-step wandb write in ``training_log`` sits under ``if writer and iteration %
    # tensorboard_log_interval == 0`` (the TENSORBOARD writer, gated here) or under the log-interval branch (never
    # an accumulate-only step), so a wandb run alone changes nothing on the steps we take over.
    for getter in ("get_tensorboard_writer", "get_one_logger"):
        fn = getattr(training, getter, None)
        try:
            if fn is not None and fn() is not None:
                _warn_once(
                    f"training_log: sync-free accumulation OFF -- {getter}() is set, Megatron's original runs "
                    "every step (one blocking host->device copy per loss key)"
                )
                return False
        except Exception:
            return False
    margs = getattr(training, "get_args", lambda: None)()
    if margs is None or getattr(margs, "log_energy", False) or getattr(margs, "num_experts", None):
        _warn_once("training_log: sync-free accumulation OFF -- log_energy / num_experts / no args")
        return False
    if not all(isinstance(v, torch.Tensor) for v in loss_dict.values()):
        _warn_once(
            "training_log: sync-free accumulation OFF -- non-tensor loss_dict values: "
            f"{[k for k, v in loss_dict.items() if not isinstance(v, torch.Tensor)]}"
        )
        return False
    return True


def _accumulate_training_log(args: tuple, kwargs: dict) -> Any:
    """Megatron's ``training_log`` accumulation (``training.py`` 1958-1982), sync-free.

    Same keys, same arithmetic, same dtypes: the only change is ``torch.zeros(1, ...)``
    (a fill kernel) in place of ``torch.tensor([0.0], ..., device='cuda')`` (a blocking
    copy) for a key's first appearance. Returns ``report_memory_flag`` unchanged, as the
    original does on a non-reporting step.
    """
    loss_dict = kwargs.get("loss_dict", args[0])
    total_loss_dict = kwargs.get("total_loss_dict", args[1])
    report_memory_flag = kwargs.get("report_memory_flag", args[5] if len(args) > 5 else False)
    total_loss_dict[_MEGATRON_ADVANCED_KEY] = total_loss_dict.get(_MEGATRON_ADVANCED_KEY, 0) + 1
    total_loss_dict[_MEGATRON_SKIPPED_KEY] = total_loss_dict.get(_MEGATRON_SKIPPED_KEY, 0) + 0
    for key, value in loss_dict.items():
        prev = total_loss_dict.get(key)
        if prev is None:
            prev = torch.zeros(1, dtype=torch.float, device=value.device)
        total_loss_dict[key] = prev + value
    total_loss_dict[_MEGATRON_NAN_KEY] = total_loss_dict.get(_MEGATRON_NAN_KEY, 0) + 0
    return report_memory_flag


def _install_eval_logging(training: Any) -> None:
    """Wire reduced ``val/*`` metrics to wandb at the train-aligned step.

    Two-step: ``evaluate`` returns ``total_loss_dict`` but no iteration,
    ``evaluate_and_print_results`` has the iteration — stash on the former, log on the
    latter.
    """
    if not getattr(training.evaluate, "_chi_eval_logging_patch", False):
        original_evaluate = training.evaluate

        def wrapped_evaluate(*args: Any, **kwargs: Any) -> Any:
            result = original_evaluate(*args, **kwargs)
            try:
                logger = _logger_from(training)
                if logger is not None:
                    # DP collectives — run on every rank, before the dict gate.
                    logger._pending_val_loss_correct = logger.finalize_val_loss_correct()
                    logger._pending_eval_diag = logger.eval_diag.gather(
                        group=_data_parallel_group(), dist_ok=_dist_ok()
                    )
                    logger._pending_train_weighted = logger.finalize_train_weighted_val_loss()
                    total_loss_dict = result[0] if isinstance(result, tuple) else None
                    if total_loss_dict:
                        logger._pending_val = dict(total_loss_dict)
            except Exception as exc:  # logging must never break evaluation
                _warn_once(f"val stash hook failed: {exc!r}")
            return result

        setattr(wrapped_evaluate, "_chi_eval_logging_patch", True)
        training.evaluate = wrapped_evaluate

    if not getattr(training.evaluate_and_print_results, "_chi_eval_logging_patch", False):
        original_eapr = training.evaluate_and_print_results

        def wrapped_evaluate_and_print_results(*args: Any, **kwargs: Any) -> Any:
            result = original_eapr(*args, **kwargs)
            try:
                logger = _logger_from(training)
                if logger is not None:
                    # signature: (prefix, forward_step_func, data_iterator, model, iteration, ...)
                    iteration = int(kwargs.get("iteration", args[4] if len(args) > 4 else 0))
                    if logger._pending_val:
                        _log_val_metrics(
                            logger._pending_val, iteration, logger._pending_val_loss_correct, logger=logger
                        )
                        logger._pending_val = None
                        logger._pending_val_loss_correct = None
                        logger._pending_val_dropped = None
                    # Momentum + error-vs-property figures (writer rank only).
                    logger.eval_diag.log(logger._pending_eval_diag, _wandb_writer(), iteration)
                    logger._pending_eval_diag = None
                    # Envelope scalars + figure. World all_reduce runs on every rank;
                    # only the writer rank logs.
                    manager = getattr(training, "_chi_training_feature_manager", None)
                    logger.maybe_log_cutoffs(iteration, getattr(manager, "model", None))
                    if logger._pending_train_weighted:
                        writer = _wandb_writer()
                        if writer is not None:
                            writer.log(logger._pending_train_weighted, iteration)
                        logger._pending_train_weighted = None
            except Exception as exc:  # logging must never break evaluation
                _warn_once(f"val logging hook failed: {exc!r}")
            return result

        setattr(wrapped_evaluate_and_print_results, "_chi_eval_logging_patch", True)
        training.evaluate_and_print_results = wrapped_evaluate_and_print_results


__all__ = ["McoreLogger", "install_megatron_logging"]
