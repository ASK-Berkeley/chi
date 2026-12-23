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

"""Megatron per-step throughput profiler.

Two low-overhead diagnostics wired into the training loop:

1. Per-section step timing (default ON): brackets each step (data-wait / forward /
   optimizer / loss-spike all-reduce / total) with CUDA events + wall timers,
   DP-reduces at the log flush (per-rank max/min to expose stragglers), logs
   ``train/time_*_ms``.
2. One torch.profiler chrome trace per run (default ON, at ``profile_trace_step``),
   uploaded to wandb as an artifact.

Config (``training.logging``):
  profile_step_timing: true     # section timing -> wandb train/time_*_ms
  profile_trace_step:  100      # steps into the segment to capture the trace (0 = off)
  profile_trace_steps: 4        # number of steps in the trace window
  profile_trace_dir:   ""       # where the traces go (default <cluster.run_dir>/profiling)
  profile_trace_local: false    # write the trace on global rank 0 even without a wandb run (probe jobs)
  profile_trace_shapes: false   # record operator input shapes (~2x the trace size)
  profile_trace_stack: false    # Python stacks on every host op (~3x the trace size; diagnostic)

SAFETY: hot path — every hook NEVER raises into the loop nor masks a real error. The
flush cross-rank reduce is UNCONDITIONAL (every rank reaches it with a fixed shape,
even if its local read failed) so a profiling fault can't desync/hang the collective.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


# Fixed section order/shape so the cross-rank reduce stays in sync even when a section
# did not run on some rank (e.g. a skipped step).
_CANON_SECTIONS = ("step_total", "data_wait", "forward", "optimizer", "loss_allreduce")

_WARNED: set[str] = set()


def _warn_once(message: str) -> None:
    if message in _WARNED:
        return
    _WARNED.add(message)
    print(f"[chi-mcore-profiling] {message}", flush=True)


def _dist_ok() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _global_rank() -> int:
    return torch.distributed.get_rank() if _dist_ok() else 0


def _dp_group() -> Any | None:
    """Data-parallel (with context-parallel) group, or None before init."""
    try:
        from megatron.core import parallel_state

        if not parallel_state.model_parallel_is_initialized():
            return None
        return parallel_state.get_data_parallel_group(with_context_parallel=True)
    except Exception:
        return None


def _wandb_run() -> Any | None:
    """Live wandb Run, set only on the writer rank (Megatron inits it on one rank)."""
    try:
        import wandb

        return wandb.run
    except Exception:
        return None


# Read once (config + env) and cached; off the hot path. Config-driven from the same
# composed YAML on every rank, so profiling_enabled() is identical across ranks and the
# flush collective is entered (or skipped) by all ranks together.
_SETTINGS: dict[str, Any] | None = None


def _settings() -> dict[str, Any]:
    global _SETTINGS
    if _SETTINGS is not None:
        return _SETTINGS
    s: dict[str, Any] = {
        "timing": True,
        "trace_step": 100,
        "trace_steps": 4,
        "trace_dir": "",
        "trace_local": False,
        "trace_shapes": False,
        "trace_stack": False,
    }
    try:
        from chi.config.runconfig import get_active_run_config

        lc = get_active_run_config().training.get("logging")
        if lc is not None:
            s["timing"] = bool(lc.get("profile_step_timing", True))
            s["trace_step"] = int(lc.get("profile_trace_step", 100) or 0)
            s["trace_steps"] = int(lc.get("profile_trace_steps", 4) or 4)
            s["trace_dir"] = str(lc.get("profile_trace_dir", "") or "").strip()
            for key in ("trace_local", "trace_shapes", "trace_stack"):
                s[key] = bool(lc.get(f"profile_{key}", False))
    except Exception:  # noqa: S110 -- best-effort: no active config (e.g. import-time) -> defaults
        pass
    _SETTINGS = s
    return s


def profiling_enabled() -> bool:
    """Per-section timing on (default True; the config disables it). Identical across ranks."""
    return bool(_settings()["timing"])


def _trace_local() -> bool:
    """Write the chrome trace on rank 0 even without a wandb run (probe jobs)."""
    return bool(_settings()["trace_local"])


def _trace_enabled() -> bool:
    return int(_settings()["trace_step"]) > 0


def install_active() -> bool:
    """Whether anything needs the train_step wrapper (timing total or the trace)."""
    return profiling_enabled() or _trace_enabled()


class StepProfiler:
    """Accumulates per-section timings over a log window; flushes at the log interval."""

    def __init__(self) -> None:
        # name -> [sum_seconds, count]  (wall-clock sections)
        self._cpu: dict[str, list[float]] = {}
        # name -> list[(start_event, end_event)]  (GPU sections, summed at flush)
        self._gpu: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self._step_count = 0
        self._device: torch.device | None = None
        # chrome-trace state, relative to the segment's first observed iteration (a
        # resume is a fresh process, so this singleton starts clean each segment).
        self._start_iter: int | None = None
        self._prof: Any = None
        self._trace_started = False
        self._trace_done = False
        # Resolved lazily (see _resolve_trace_dir): at __init__ the run config is not registered yet. Traces are per-rank
        # and tens of MB, so they go on the shared filesystem next to the run's other outputs, not into the checkout.
        self._trace_dir: str | None = None

    def _resolve_trace_dir(self) -> str:
        """Where chrome traces go, resolved once at first export.

        ``training.logging.profile_trace_dir``, else ``<cluster.run_dir>/profiling`` (the shared filesystem); cwd is the last
        resort if no run config is registered. Lazy because the config is registered after this singleton is constructed.
        """
        if self._trace_dir is not None:
            return self._trace_dir
        if _settings()["trace_dir"]:
            self._trace_dir = str(_settings()["trace_dir"])
            return self._trace_dir
        root = ""
        try:
            from chi.config.runconfig import get_active_run_config

            cfg = get_active_run_config()
            root = str(cfg.cluster.get("run_dir") or "") if cfg is not None else ""
        except Exception:  # noqa: BLE001 -- profiling must never take the run down
            root = ""
        self._trace_dir = os.path.join(root or os.getcwd(), "profiling")
        return self._trace_dir

    def _dev(self) -> torch.device:
        if self._device is None:
            self._device = (
                torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            )
        return self._device

    # producers (hot path)

    @contextmanager
    def cpu(self, name: str) -> Iterator[None]:
        """Wall-clock timer for a section that includes host syncs / collectives."""
        if not profiling_enabled():
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            slot = self._cpu.get(name)
            if slot is None:
                self._cpu[name] = [dt, 1.0]
            else:
                slot[0] += dt
                slot[1] += 1.0

    @contextmanager
    def gpu(self, name: str) -> Iterator[None]:
        """CUDA-event timer for a pure-GPU section (no sync until the flush).

        Event setup is guarded (CUDA failure -> run untimed), and the end-event record
        in ``finally`` can never mask a real exception raised by the wrapped code.
        """
        if not profiling_enabled() or not torch.cuda.is_available():
            yield
            return
        start = end = None
        try:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        except Exception:  # event setup failed -> run the wrapped code untimed
            yield
            return
        try:
            yield
        finally:
            try:
                end.record()
                self._gpu.setdefault(name, []).append((start, end))
            except Exception:  # noqa: S110 -- never let timing bookkeeping mask the wrapped exception
                pass

    def tick_step(self, total_seconds: float, iteration: int) -> None:
        """Record one completed training step (total wall time) + drive the trace."""
        if profiling_enabled():
            slot = self._cpu.get("step_total")
            if slot is None:
                self._cpu["step_total"] = [float(total_seconds), 1.0]
            else:
                slot[0] += float(total_seconds)
                slot[1] += 1.0
            self._step_count += 1
        if self._start_iter is None:
            self._start_iter = int(iteration)
        if _trace_enabled():
            try:
                self._maybe_trace(int(iteration))
            except Exception as exc:  # never let the trace break training
                _warn_once(f"trace step failed ({exc!r}); disabling trace for this run")
                self._trace_done = True
                self._prof = None

    # chrome trace (writer rank only, so it can upload to wandb)

    def _maybe_trace(self, iteration: int) -> None:
        if self._trace_done:
            return
        # Only the wandb-writer rank traces, so the artifact upload has a live run --
        # unless training.logging.profile_trace_local asks global rank 0 to write the trace without wandb (probe runs).
        if _wandb_run() is None and not (_trace_local() and _global_rank() == 0):
            return
        fire_at = (self._start_iter or 0) + int(_settings()["trace_step"])
        steps = int(_settings()["trace_steps"])
        if not self._trace_started and iteration >= fire_at:
            try:
                from torch.profiler import ProfilerActivity, profile

                self._prof = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=bool(_settings()["trace_shapes"]),
                    with_stack=bool(_settings()["trace_stack"]),
                    profile_memory=False,
                )
                self._prof.start()
                self._trace_started = True
                _warn_once(f"chrome trace: capturing iters {fire_at}..{fire_at + steps}")
            except Exception as exc:
                _warn_once(f"profiler start failed ({exc!r}); disabling trace")
                self._trace_done = True
                self._prof = None
                return
        if self._trace_started and self._prof is not None:
            try:
                self._prof.step()
            except Exception as exc:
                _warn_once(f"profiler step failed ({exc!r}); disabling trace")
                self._trace_done = True
                self._prof = None
                return
            if iteration >= fire_at + steps:
                self._export_and_upload(iteration)

    def _export_and_upload(self, iteration: int) -> None:
        prof = self._prof
        self._prof = None
        self._trace_done = True
        if prof is None:
            return
        job = os.environ.get("SLURM_JOB_ID", "manual")
        # Export (stop + write) guarded as a unit: a disk/trace failure must not crash
        # the step.
        try:
            prof.stop()
            trace_dir = self._resolve_trace_dir()
            os.makedirs(trace_dir, exist_ok=True)
            # Uncompressed *.pt.trace.json (NOT .gz): wandb renders the trace inline
            # only for a "profile" artifact whose file ends in ``.pt.trace.json`` and
            # is uncompressed (export_chrome_trace gzips only if the path ends in .gz).
            fname = f"chrome_trace_job{job}_iter{iteration:07d}_rank{_global_rank():05d}.pt.trace.json"
            path = os.path.join(trace_dir, fname)
            prof.export_chrome_trace(path)
            _warn_once(f"chrome trace written: {path}")
        except Exception as exc:
            _warn_once(f"chrome trace export failed: {exc!r}")
            return
        # Log as a "profile" artifact so wandb renders it inline. One-shot at
        # trace_step.
        try:
            import wandb

            run = wandb.run
            if run is not None:
                # Job id keeps artifact names unique per run/segment (project-scoped
                # names would collide across runs/re-traces at the same iter).
                art = wandb.Artifact(
                    name=f"chrome-trace-job{job}-iter{iteration:07d}",
                    type="profile",
                    metadata={"iteration": int(iteration), "rank": _global_rank()},
                )
                art.add_file(path, name=f"trace_iter{iteration:07d}.pt.trace.json")
                run.log_artifact(art)
                _warn_once(f"chrome trace uploaded to wandb artifact: {art.name} (type=profile, .pt.trace.json)")
        except Exception as exc:
            _warn_once(f"wandb trace artifact upload failed: {exc!r}")

    # consumer (log flush)

    def collect_window_metrics(self, iteration: int) -> tuple[dict[str, float], float]:
        """Reduce the window's section timings to wandb metrics; reset accumulators.

        Returns ``(metrics, data_wait_window_seconds)``. The DP collective inside runs
        UNCONDITIONALLY on EVERY rank (before the writer gate), so a local-timing fault
        can't skip it and hang the others. No-op only when timing is disabled.
        """
        if not profiling_enabled():
            return {}, 0.0
        return self._collect(iteration)

    def _collect(self, iteration: int) -> tuple[dict[str, float], float]:
        n = max(self._step_count, 1)

        # Local section values (guarded; on failure fall back to zeros so the reduce
        # below still runs with a fixed shape on every rank).
        window_ms = dict.fromkeys(_CANON_SECTIONS, 0.0)
        try:
            gpu_ms: dict[str, float] = {}
            if self._gpu:
                torch.cuda.synchronize()
                for name, pairs in self._gpu.items():
                    gpu_ms[name] = float(sum(s.elapsed_time(e) for s, e in pairs))
            cpu_ms = {name: slot[0] * 1000.0 for name, slot in self._cpu.items()}
            for sec in _CANON_SECTIONS:
                window_ms[sec] = cpu_ms.get(sec, 0.0) + gpu_ms.get(sec, 0.0)
        except Exception as exc:
            _warn_once(f"local timing read failed ({exc!r}); reporting zeros to keep the reduce in sync")

        data_wait_window_s = window_ms["data_wait"] / 1000.0
        metrics: dict[str, float] = {}
        for sec in _CANON_SECTIONS:
            metrics[f"train/time_{sec}_ms"] = window_ms[sec] / n
        backward_comm = (
            window_ms["step_total"] - window_ms["data_wait"] - window_ms["forward"] - window_ms["optimizer"]
        )
        metrics["train/time_backward_comm_ms"] = max(backward_comm, 0.0) / n
        metrics["train/profiled_steps"] = float(self._step_count)

        # UNCONDITIONAL cross-rank reduce: every rank reaches this with the same
        # fixed-size tensor (zeros if its read failed); skipping on one would hang the
        # rest. Guarded only against a genuine NCCL failure.
        if _dist_ok():
            try:
                dev = self._dev()
                per_step = torch.tensor([window_ms[s] / n for s in _CANON_SECTIONS], dtype=torch.float64, device=dev)
                group = _dp_group()
                mx = per_step.clone()
                mn = per_step.clone()
                torch.distributed.all_reduce(mx, op=torch.distributed.ReduceOp.MAX, group=group)
                torch.distributed.all_reduce(mn, op=torch.distributed.ReduceOp.MIN, group=group)
                for i, sec in enumerate(_CANON_SECTIONS):
                    metrics[f"train/time_{sec}_ms_max"] = float(mx[i])
                    metrics[f"train/time_{sec}_ms_min"] = float(mn[i])
            except Exception as exc:
                _warn_once(f"per-rank time reduce failed: {exc!r}")

        try:
            from torch._dynamo.utils import counters

            metrics["train/dynamo_recompiles"] = float(counters.get("stats", {}).get("unique_graphs", 0))
        except Exception:  # noqa: S110 -- recompile counter is best-effort telemetry
            pass

        self._reset()
        return metrics, data_wait_window_s

    def _reset(self) -> None:
        self._cpu = {}
        self._gpu = {}
        self._step_count = 0


_PROFILER: StepProfiler | None = None


def get_profiler() -> StepProfiler:
    global _PROFILER
    if _PROFILER is None:
        _PROFILER = StepProfiler()
    return _PROFILER


def cpu_section(name: str):
    return get_profiler().cpu(name)


def gpu_section(name: str):
    return get_profiler().gpu(name)


def collect_window_metrics(iteration: int) -> tuple[dict[str, float], float]:
    return get_profiler().collect_window_metrics(iteration)


def install_megatron_profiling() -> None:
    """Wrap Megatron ``train_step`` to time the whole step + drive the chrome trace.

    No-op when both timing and tracing are disabled. Per-section timers live at their
    call sites.
    """
    if not install_active():
        return
    import megatron.training.training as training

    if getattr(training.train_step, "_chi_profiling_patch", False):
        return

    original_train_step = training.train_step
    prof = get_profiler()

    def wrapped_train_step(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        result = original_train_step(*args, **kwargs)
        dt = time.perf_counter() - t0
        try:
            from megatron.training import get_args

            iteration = int(getattr(get_args(), "curr_iteration", 0))
        except Exception:
            iteration = 0
        prof.tick_step(dt, iteration)
        return result

    setattr(wrapped_train_step, "_chi_profiling_patch", True)
    training.train_step = wrapped_train_step
    s = _settings()
    print(
        f"[chi-mcore-profiling] enabled: step timing={s['timing']} "
        f"chrome_trace_step={s['trace_step'] if _trace_enabled() else 'off'} (steps={s['trace_steps']})",
        flush=True,
    )


__all__ = [
    "profiling_enabled",
    "get_profiler",
    "cpu_section",
    "gpu_section",
    "collect_window_metrics",
    "install_megatron_profiling",
]
