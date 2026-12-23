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

"""Training-update hooks for the toolkit ``TrainingStrategy``.

Priority buckets: 10 = gradient accumulation, 30 = gradient clipping, 40 = spike
skipping.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Protocol

import torch
from nvalchemi.hooks._context import TrainContext
from nvalchemi.training._stages import TrainingStage
from nvalchemi.training.hooks.update import TrainingUpdateHook

from chi.trainers.shared.distributed import is_initialized
from chi.trainers.toolkit.hooks._models import strip_potential_prefix, trained_model


__all__ = [
    "ConsoleLogHook",
    "FirstStepGradCheckHook",
    "GradAccumulationHook",
    "GradClipHook",
    "GradLossSpikeSkipHook",
]

logger = logging.getLogger(__name__)


class SpikeSkipper(Protocol):
    """The device-side spike decision :class:`GradLossSpikeSkipHook` drives (the shared skipper of both trainers).

    ``check`` returns a one-element device flag (nonzero = skip this step) and updates ``consecutive`` / ``last_mean``;
    ``history`` is a device tensor naming the device the decision lives on.
    """

    history: torch.Tensor
    consecutive: torch.Tensor
    last_mean: torch.Tensor
    force_skip_at: Any
    max_consecutive: int

    def check(self, grad_norm: torch.Tensor, loss: torch.Tensor | None, step: int) -> torch.Tensor: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


def _grad_params(ctx: TrainContext) -> list[torch.nn.Parameter]:
    """Parameters with gradients across every configured optimizer."""
    return [p for opt in ctx.optimizers for group in opt.param_groups for p in group["params"] if p.grad is not None]


class GradAccumulationHook(TrainingUpdateHook):
    """Gradient accumulation over ``accumulation_steps`` microbatches.

    Vetoes ``zero_gradients`` except at window start, scales the loss by
    ``1/accumulation_steps`` (window-mean gradient), and vetoes the optimizer step
    except at window end — so ``step_count`` (and step-gated hooks) advance only on
    window-end batches. Suppresses grad sync on non-final microbatches (DDP
    ``require_backward_grad_sync``, at BEFORE_BATCH) so one optimizer step does ONE
    all-reduce.
    """

    priority = 10
    _exclusive_update_key = "GradAccumulationHook"

    def __init__(self, accumulation_steps: int) -> None:
        if accumulation_steps < 1:
            raise ValueError(f"accumulation_steps must be >= 1; got {accumulation_steps}")
        self.accumulation_steps = int(accumulation_steps)
        self._microbatch = 0  # position within the current window

    def _set_grad_sync(self, ctx: TrainContext, enabled: bool) -> None:
        """Toggle DDP gradient sync for the upcoming backward."""
        for model in (getattr(ctx, "models", None) or {}).values():
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model.require_backward_grad_sync = enabled

    def __call__(
        self,
        ctx: TrainContext,
        stage: TrainingStage,
        will_skip: bool,
    ) -> tuple[bool, torch.Tensor | None]:
        if stage == TrainingStage.BEFORE_BATCH:
            if self.accumulation_steps > 1:
                is_final = self._microbatch == self.accumulation_steps - 1
                self._set_grad_sync(ctx, is_final)
            return self._microbatch == 0, ctx.loss
        if stage == TrainingStage.DO_BACKWARD:
            loss = ctx.loss
            if loss is not None and self.accumulation_steps > 1:
                loss = loss / self.accumulation_steps
            return True, loss
        if stage == TrainingStage.DO_OPTIMIZER_STEP:
            self._microbatch += 1
            if self._microbatch >= self.accumulation_steps:
                self._microbatch = 0
                return True, ctx.loss
            return False, ctx.loss
        return True, ctx.loss

    def state_dict(self) -> dict[str, Any]:
        return {"microbatch": self._microbatch}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._microbatch = int(state.get("microbatch", 0))


class FirstStepGradCheckHook(TrainingUpdateHook):
    """Loud first-step guard: after the FIRST backward, every trainable parameter must have a gradient.

    A step whose loss is disconnected from the parameters (a compiled graph that dropped the autograd link, a detached
    head) otherwise trains on silently: the gradient norm is tiny, the loss looks fine, and only DDP's reducer notices, a
    step later and only when DDP is on (FSDP / one GPU never do). Runs once, before the clip (``priority`` below
    :class:`GradClipHook`'s), on the first optimizer-step stage; raises a ``RuntimeError`` naming the first parameters whose
    ``.grad`` is ``None``. Compiled or eager alike; the check is a host loop over the parameter list, once.
    """

    priority = 20
    _exclusive_update_key = "FirstStepGradCheckHook"
    NAMED = 8

    def __init__(self, names: dict[int, str] | None = None, *, print_grad_norms: bool = False) -> None:
        self._done = False
        self._names = names or {}
        self.print_grad_norms = bool(print_grad_norms)

    def __call__(
        self,
        ctx: TrainContext,
        stage: TrainingStage,
        will_skip: bool,
    ) -> tuple[bool, torch.Tensor | None]:
        if stage == TrainingStage.DO_OPTIMIZER_STEP and not self._done:
            self._done = True
            params = [
                p for opt in ctx.optimizers for group in opt.param_groups for p in group["params"] if p.requires_grad
            ]
            missing = [p for p in params if p.grad is None]
            if self.print_grad_norms:  # debug: per-parameter grad norms, eager vs compiled
                for p in params:
                    g = None if p.grad is None else float(p.grad.detach().float().norm())
                    print(f"[gradnorm] {self._names.get(id(p), '<param>')} {g}", flush=True)
            if missing:
                shown = ", ".join(self._names.get(id(p), f"<param #{i}>") for i, p in enumerate(missing[: self.NAMED]))
                has = [p for p in params if p.grad is not None]
                have = ", ".join(self._names.get(id(p), "<param>") for p in has[: self.NAMED]) or "none"
                raise RuntimeError(
                    f"first-step gradient check: {len(missing)} of {len(params)} trainable parameters have no gradient "
                    f"after the first backward (the loss is disconnected from them). First: {shown}"
                    f"{' ...' if len(missing) > self.NAMED else ''}"
                    f". With a gradient ({len(params) - len(missing)}): {have}"
                )
        return True, ctx.loss


class GradClipHook(TrainingUpdateHook):
    """Global-norm gradient clipping at the optimizer step.

    Clips to ``max_norm``, records the pre-clip total norm in
    :attr:`last_grad_norm` (consumed by :class:`GradLossSpikeSkipHook` + logging).
    At DO_OPTIMIZER_STEP the DDP gradients are already all-reduced, so the norm
    (and any skip derived from it) is identical on every rank.
    """

    priority = 30
    _exclusive_update_key = "GradClipHook"

    def __init__(self, max_norm: float, *, diag_interval: int = 0, diag_ratio: float = 4.0, rank: int = 0) -> None:
        if max_norm <= 0:
            raise ValueError(f"max_norm must be > 0; got {max_norm}")
        self.max_norm = float(max_norm)
        self.last_grad_norm_t: torch.Tensor | None = None
        self._norm_float: float | None = None
        self._norm_src: torch.Tensor | None = None
        # Per-module gradient-norm diagnostics (training.hooks.grad_clip.diag_interval): every ``diag_interval`` steps, and on every step whose
        # total norm exceeds ``diag_ratio`` x the running mean, rank 0 logs the gradient norm
        # per model part -- embedding, attention, MLP, envelopes / cutoffs, heads -- so a spike
        # can be traced to the part of the model that produced it.
        self.diag_interval = int(diag_interval)
        self.diag_ratio = float(diag_ratio)
        self.rank = int(rank)
        self._norm_history: list[float] = []

    @property
    def last_grad_norm(self) -> float | None:
        """The pre-clip total norm of the last step as a host float, read from the device tensor on first use (the
        log / wandb / jsonl hooks and the spike message; not every step)."""
        t = self.last_grad_norm_t
        if t is not self._norm_src:
            self._norm_float = None if t is None else float(t)
            self._norm_src = t
        return self._norm_float

    @last_grad_norm.setter
    def last_grad_norm(self, value: float | None) -> None:
        self._norm_float = value
        self._norm_src = self.last_grad_norm_t

    @staticmethod
    def _module_bucket(name: str) -> str:
        if (
            "head_envelopes" in name
            or "embed_group_envelopes" in name
            or "group_envelopes" in name
            or "envelope" in name
        ):
            return "envelopes"
        name = strip_potential_prefix(name)
        if name.startswith("model.embed_tokens") or ".embed_tokens." in name:
            return "embedding"
        if ".self_attn." in name:
            return "attention"
        if ".mlp." in name:
            return "mlp"
        if name.startswith("heads") or ".heads." in name:
            return "heads"
        return "other"

    def _diagnose(self, ctx: TrainContext, total_norm: float) -> None:
        model = trained_model(getattr(ctx, "models", None))
        if model is None:
            return
        buckets: dict[str, float] = {}
        worst: list[tuple[float, str]] = []
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            n = float(torch.linalg.vector_norm(p.grad))
            key = self._module_bucket(name)
            buckets[key] = buckets.get(key, 0.0) + n * n
            worst.append((n, strip_potential_prefix(name.replace("module.", "", 1))))
        worst.sort(reverse=True)
        parts = " ".join(f"{k}={v**0.5:.3g}" for k, v in sorted(buckets.items(), key=lambda kv: -kv[1]))
        top = ", ".join(f"{nm}={n:.3g}" for n, nm in worst[:6])
        logger.info(
            "grad_norm_by_module step=%d total=%.4g | %s | top: %s", int(ctx.step_count), total_norm, parts, top
        )

    def __call__(
        self,
        ctx: TrainContext,
        stage: TrainingStage,
        will_skip: bool,
    ) -> tuple[bool, torch.Tensor | None]:
        if stage == TrainingStage.DO_OPTIMIZER_STEP and not will_skip:
            total_norm = torch.nn.utils.clip_grad_norm_(_grad_params(ctx), self.max_norm)
            self.last_grad_norm_t = total_norm.detach()  # the spike skipper's input, on the device
            if self.diag_interval > 0 and self.rank == 0:
                tn = self.last_grad_norm
                hist = self._norm_history
                spike = len(hist) >= 20 and tn > self.diag_ratio * (sum(hist) / len(hist))
                if spike or int(ctx.step_count) % self.diag_interval == 0:
                    self._diagnose(ctx, tn)
                if tn == tn:  # finite
                    hist.append(tn)
                    if len(hist) > 100:
                        del hist[0]
        return True, ctx.loss


def _batch_summary(batch: Any) -> str:
    """One line naming what was in the (last micro)batch a skipped step saw.

    Per-dataset sample counts, the atom count and the first few sample ids from the
    packed batch's ``meta`` sidecar, so a recurring non-finite gradient can be traced
    to a dataset or a sample. Never raises: ``"<no batch>"``
    or ``"<unreadable: ...>"`` when the context carries no packed batch.
    """
    if batch is None:
        return "<no batch>"
    try:
        meta = getattr(batch, "meta", None) or {}
        names = list(meta.get("dataset_name") or [])
        counts: dict[str, int] = {}
        for name in names:
            counts[str(name)] = counts.get(str(name), 0) + 1
        natoms = getattr(batch, "natoms", None)
        total_atoms = int(natoms.sum()) if torch.is_tensor(natoms) else None
        sids = meta.get("sid")
        sid_head = [str(x) for x in list(sids)[:8]] if sids is not None else []
        parts = [f"samples={len(names)}"]
        if total_atoms is not None:
            parts.append(f"atoms={total_atoms}")
        if counts:
            parts.append("datasets=" + ",".join(f"{k}:{v}" for k, v in sorted(counts.items())))
        if sid_head:
            parts.append("sids=" + ",".join(sid_head) + ("..." if len(sids) > 8 else ""))
        return " ".join(parts)
    except Exception as exc:  # noqa: BLE001 -- diagnostics must never take the step down
        return f"<unreadable: {type(exc).__name__}: {exc}>"


class _PendingSkip:
    """One device-gated step whose outcome the host has not read: a pinned ``[flag, consecutive, grad_avg]`` copy
    (non-blocking, behind the step's decision) and the event that marks it landed."""

    __slots__ = ("batch", "buf", "event", "norm_t", "step")

    def __init__(
        self,
        flag: torch.Tensor,
        skipper: SpikeSkipper,
        norm_t: torch.Tensor | None,
        step: int,
        batch: Any,
        pool: list[torch.Tensor],
    ):
        dev = flag.device
        packed = torch.cat(
            [flag.reshape(1).float(), skipper.consecutive.reshape(1).float(), skipper.last_mean.reshape(1).float()]
        )
        if dev.type == "cuda":
            # a pinned buffer of the hook's pool (returned once read): a fresh pin_memory() per step can device-sync
            self.buf = pool.pop() if pool else torch.empty(3, dtype=torch.float32, pin_memory=True)
            self.buf.copy_(packed, non_blocking=True)
            self.event: torch.cuda.Event | None = torch.cuda.Event()
            self.event.record()
        else:
            self.buf = packed.cpu()
            self.event = None
        self.norm_t = norm_t  # the clip hook's pre-clip norm (device scalar, read only if this step turns out skipped)
        self.step = step
        self.batch = batch  # kept for the skip message's batch summary (the batch object; no copy)

    def ready(self) -> bool:
        return self.event is None or self.event.query()

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()


class GradLossSpikeSkipHook(TrainingUpdateHook):
    """Skip optimizer steps on gradient-norm / loss spikes: a skip is a NULL-GRAD step.

    The decision is the shared device-side skipper (:class:`SpikeSkipper`) -- the rule the multi-process trainer's
    async step boundary runs, so both trainers decide bit-identically (incl. the deterministic ``force_skip_at``
    injection). Its inputs: the pre-clip grad norm of the composed
    :class:`GradClipHook` (a device tensor) and, with the loss arm on, the data-parallel mean of the window-mean loss (every rank
    decides identically). ``ctx.loss`` at DO_OPTIMIZER_STEP is only the last microbatch, so per-microbatch losses are
    summed across the window (the hook still fires on vetoed non-final microbatches with ``will_skip=True``). The step
    index is ``ctx.step_count``, which counts iterations because skipped steps advance it too.

    The step is NOT vetoed on a skip: the optimizer step runs and leaves the params, the Adam moments and the Adam
    step count unchanged, while the LR scheduler, ``step_count`` and the pre-step EMA advance -- exactly the multi-process trainer's async
    skip (the kernel's no-op flag). Two ways to get there:

    * **device-gated** (every optimizer of the context has ``set_skip_flag``, i.e. ``TEFormulaAdamW``): the skip flag
      stays on the device and rides into the optimizer step, whose update kernel leaves params / moments untouched
      and does not advance the step count where it is set. NO host read decides the step (the 36 ms / step of
      stream drain a host ``flag.item()`` costs). The host learns the outcome one step
      late from a pinned copy (:class:`_PendingSkip`): the skip warning and the ``max_consecutive`` raise come one step
      late (the multi-process trainer's ``async_step`` boundary does the same), and :attr:`skipped_total` / :attr:`skipped_last` drain it
      (one wait, at a log boundary).
    * **host-gated** (any other optimizer, e.g. the ZeRO-1 wrapper): the flag is read once per step and a skip sets
      every gradient to ``None``.

    ``max_consecutive`` consecutive skips raise and stop the run.

    :attr:`skipped_total` counts skips monotonically; the wandb hook drains the per-window delta into
    ``train/grad_spike_skipped``.
    """

    priority = 40
    _exclusive_update_key = "GradLossSpikeSkipHook"

    def __init__(
        self,
        skipper: SpikeSkipper,
        *,
        grad_norm_source: GradClipHook | None = None,
        use_loss_arm: bool = False,
    ) -> None:
        self.skipper = skipper
        self.grad_norm_source = grad_norm_source
        self.use_loss_arm = bool(use_loss_arm)
        self._skipped_last = False
        # Monotonic skip count; consumers log per-window deltas.
        self._skipped_total = 0
        # Device-gated mode: steps whose outcome the host has not read yet, oldest first.
        self._pending: deque[_PendingSkip] = deque()
        self._buf_pool: list[torch.Tensor] = []
        # Loss-arm window-mean accumulator (reset each step).
        self._loss_sum: torch.Tensor | None = None
        self._loss_count = 0

    def _device(self) -> torch.device:
        return self.skipper.history.device

    def _grad_norm(self, ctx: TrainContext) -> torch.Tensor:
        src = self.grad_norm_source
        if src is not None and src.last_grad_norm_t is not None:
            return src.last_grad_norm_t.to(self._device(), torch.float32).reshape(1)
        params = _grad_params(ctx)
        if not params:
            return torch.zeros(1, dtype=torch.float32, device=self._device())
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in params]))
        return norm.to(self._device(), torch.float32).reshape(1)

    def _window_mean_loss(self) -> torch.Tensor | None:
        """data-parallel mean of the accumulated per-microbatch losses for this step, on the device (no host read)."""
        if not self.use_loss_arm or self._loss_count == 0 or self._loss_sum is None:
            return None
        mean = (self._loss_sum / self._loss_count).float().reshape(1).to(self._device())
        if is_initialized():
            torch.distributed.all_reduce(mean, op=torch.distributed.ReduceOp.SUM)
            mean = mean / torch.distributed.get_world_size()
        return mean

    @staticmethod
    def _null_gradients(ctx: TrainContext) -> None:
        for opt in ctx.optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    p.grad = None

    # -- the host's (late) view of a device-gated step ------------------------------------------------------------

    def _drain(self, *, block: bool) -> None:
        """Account for the device-gated steps whose copies have landed (all of them when ``block``): the skip count,
        the warning, and the ``max_consecutive`` raise. Never waits when ``block`` is False; the pinned copy of step
        N is read from step N + 1's hook on, by when the stream has long passed it."""
        while self._pending and (block or self._pending[0].ready() or len(self._pending) > 2):
            pending = self._pending.popleft()
            pending.wait()
            flag, consecutive, grad_avg = (float(x) for x in pending.buf.tolist())
            if pending.event is not None:
                self._buf_pool.append(pending.buf)
            self._skipped_last = bool(flag)
            if not flag:
                continue
            self._skipped_total += 1
            consecutive = int(consecutive)
            forced = pending.step in self.skipper.force_skip_at
            norm = None if pending.norm_t is None else float(pending.norm_t)
            message = (
                f"{'Forced skip' if forced else 'Spike'} at step {pending.step}: grad_norm={norm!r}, "
                f"grad_avg={grad_avg:.6g}; null-grad step ({consecutive}/{self.skipper.max_consecutive})"
            )
            logger.warning("%s | batch: %s", message, _batch_summary(pending.batch))
            if consecutive >= self.skipper.max_consecutive:
                self._pending.clear()
                raise RuntimeError(f"Training stopped due to consecutive spikes: {message}")

    @property
    def skipped_total(self) -> int:
        """Skips so far; waits for the in-flight step's outcome (read at log boundaries, not per step)."""
        self._drain(block=True)
        return self._skipped_total

    @property
    def skipped_last(self) -> bool:
        """Whether the last decided step was a skip (waits for the in-flight outcome, like :attr:`skipped_total`)."""
        self._drain(block=True)
        return self._skipped_last

    @staticmethod
    def _device_gated(ctx: TrainContext) -> bool:
        opts = list(ctx.optimizers)
        return bool(opts) and all(callable(getattr(o, "set_skip_flag", None)) for o in opts)

    def __call__(
        self,
        ctx: TrainContext,
        stage: TrainingStage,
        will_skip: bool,
    ) -> tuple[bool, torch.Tensor | None]:
        if stage != TrainingStage.DO_OPTIMIZER_STEP:
            return True, ctx.loss
        # Accumulate every microbatch's loss (incl. vetoed non-final ones) so the
        # loss arm checks the window mean.
        if self.use_loss_arm and ctx.loss is not None:
            detached = ctx.loss.detach()
            self._loss_sum = detached if self._loss_sum is None else self._loss_sum + detached
            self._loss_count += 1
        if will_skip:
            return True, ctx.loss
        step = int(ctx.step_count)
        gated = self._device_gated(ctx)
        if gated:
            self._drain(block=False)  # earlier steps' outcomes (the raise of a max_consecutive streak)
        flag = self.skipper.check(self._grad_norm(ctx), self._window_mean_loss(), step)
        self._loss_sum = None
        self._loss_count = 0
        if gated:
            # The decision stays on the device: every optimizer's update kernel reads the flag and leaves params,
            # moments and the Adam step count alone where it is set. Gradients are untouched (the kernel never reads
            # them on a skip), and no host read happens here.
            for opt in ctx.optimizers:
                opt.set_skip_flag(flag)
            src = self.grad_norm_source
            self._pending.append(
                _PendingSkip(
                    flag,
                    self.skipper,
                    None if src is None else src.last_grad_norm_t,
                    step,
                    getattr(ctx, "batch", None),
                    self._buf_pool,
                )
            )
            return True, ctx.loss
        skip = bool(flag.item())  # host-gated: the one host read per step
        self._skipped_last = skip
        if skip:
            self._skipped_total += 1
            consecutive = int(self.skipper.consecutive.item())
            forced = step in self.skipper.force_skip_at
            src = self.grad_norm_source
            norm = src.last_grad_norm if src is not None else None
            message = (
                f"{'Forced skip' if forced else 'Spike'} at step {step}: grad_norm={norm!r}, "
                f"grad_avg={float(self.skipper.last_mean.item()):.6g}; null-grad step ({consecutive}/"
                f"{self.skipper.max_consecutive})"
            )
            logger.warning("%s | batch: %s", message, _batch_summary(getattr(ctx, "batch", None)))
            if consecutive >= self.skipper.max_consecutive:
                raise RuntimeError(f"Training stopped due to consecutive spikes: {message}")
            self._null_gradients(ctx)
        return True, ctx.loss

    def state_dict(self) -> dict[str, Any]:
        self._drain(block=True)  # a checkpoint never leaves an unread outcome behind
        return {"device_skipper": self.skipper.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.skipper.load_state_dict(state["device_skipper"])


class ConsoleLogHook:
    """Rank-0 stdout log line every ``log_interval`` completed batches.

    Plain Protocol hook (AFTER_BATCH): total loss, per-task losses, LR,
    the last grad norm when a :class:`GradClipHook` is wired in, and rank 0's
    CUDA high-water marks (allocated / reserved, GiB).
    """

    frequency = 1
    stage = TrainingStage.AFTER_BATCH

    def __init__(
        self,
        log_interval: int = 1,
        *,
        grad_clip_hook: GradClipHook | None = None,
        rank: int = 0,
    ) -> None:
        self.log_interval = max(1, int(log_interval))
        self.grad_clip_hook = grad_clip_hook
        self.rank = rank

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if self.rank != 0 or ctx.batch_count % self.log_interval:
            return
        losses = ctx.losses or {}
        total = losses.get("total_loss")
        per_comp = losses.get("per_component_unweighted") or {}
        lr = None
        if ctx.optimizers:
            lr = ctx.optimizers[0].param_groups[0].get("lr")
        grad_norm = self.grad_clip_hook.last_grad_norm if self.grad_clip_hook else None
        parts = [f"step={ctx.step_count}", f"batch={ctx.batch_count}"]
        # Stack + convert once: one D2H sync per logged batch, not per task.
        named = ([("loss", total)] if total is not None else []) + list(per_comp.items())
        if named:
            values = torch.stack([torch.as_tensor(v, dtype=torch.float32) for _, v in named]).tolist()
            parts.extend(f"{k}={v:.6g}" for (k, _), v in zip(named, values))
        if lr is not None:
            parts.append(f"lr={lr:.3e}")
        if grad_norm is not None:
            parts.append(f"grad_norm={grad_norm:.4g}")
        if torch.cuda.is_available():
            # Host-side counters, no sync. The high-water marks since process start, so
            # the line answers "how close to the card is this max_atoms_per_rank" without a probe run.
            gib = 1024**3
            parts.append(f"peak_alloc={torch.cuda.max_memory_allocated() / gib:.1f}GiB")
            parts.append(f"peak_rsv={torch.cuda.max_memory_reserved() / gib:.1f}GiB")
        logger.info(" ".join(parts))
