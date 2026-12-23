# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Async step boundary: the optimizer step decided on the device, the host runs ahead.

Today every Megatron step ends with the host waiting for the GPU: the grad norm is read
back (``get_grad_norm_fp32`` ``.item()``), the clip coefficient is a host branch, and the
spike skipper needs the norm as a float to decide whether the optimizer may run.
That one wait is also what stops the host from issuing the next step's forward while the
GPU is still finishing this one.

This module moves the decision to the device:

* **grad norm + clip** -- ``multi_tensor_l2norm`` into a persistent scratch buffer, the
  all-reduce on device, ``clip_coeff = clamp(max_norm / (norm + 1e-6), max=1)`` as a
  tensor. The clip is applied INSIDE the Adam kernel through its ``inv_scale`` argument
  (the loss-unscaling hook: ``grad * inv_scale`` before the moment updates), so the
  gradient buffers are never rescaled and no extra pass over them is needed.
* **spike skip** -- ``DeviceGradSpikeSkipper`` (same rule as the host skipper's gradient
  arm) produces a device flag that is copied into TE FusedAdam's capturable no-op buffer:
  when set, the fused kernel leaves params, moments AND the step counter untouched.
* **host view one step late** -- norm / skip / streak / clip go to a pinned buffer with a
  non-blocking copy; the next step's ``consume`` reads them once the recorded event has
  completed (never waiting), logs the skip and enforces ``max_consecutive``.

Requirements (validated by ``AsyncStepBoundary.__init__``): TE ``FusedAdam`` built with
``capturable=True`` (``install_capturable_fused_adam`` patches Megatron's factory), no grad
scaler (fp32 / bf16 params), model-parallel size 1, loss arm of the skipper off.

Deviations from the synchronous path, all one-step-late or rare-event effects:
``update_successful`` is reported True every step, so the LR scheduler advances and the
loss enters the log window on a skipped step; the EMA is not gated on the skip (a skipped
step re-averages unchanged params: one extra ``1 - decay`` pull toward a vector already
in the shadow); the ``max_consecutive`` kill fires one step late and its diagnostics dump
sees the next step's batch.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import torch

from chi.trainers.shared.features import DeviceGradSpikeSkipper, spike_skipper_kwargs


class _GradScalerShim:
    """The two ``GradScaler`` methods TE FusedAdam's capturable ``step`` consults.

    ``_check_inf_per_device`` -> our skip flag (copied into the kernel's no-op buffer);
    ``_get_scale_async`` -> ``1 / clip_coeff`` (TE inverts it back into ``inv_scale``).
    """

    def __init__(self, owner: AsyncStepBoundary) -> None:
        self._owner = owner

    def _check_inf_per_device(self, optimizer: Any) -> dict[torch.device, torch.Tensor]:
        return {self._owner.device: self._owner.skip}

    def _get_scale_async(self) -> torch.Tensor:
        return self._owner.scale


def install_capturable_fused_adam() -> type:
    """Make Megatron's optimizer factory build TE ``FusedAdam(capturable=True)``.

    ``megatron.core.optimizer`` binds ``Adam`` to TE's ``FusedAdam`` at import and
    ``_get_megatron_optimizer_based_on_param_groups`` instantiates that global; there is
    no ``OptimizerConfig`` knob for ``capturable``. A subclass keeps every ``isinstance``
    check in Megatron true. Idempotent.
    """
    import megatron.core.optimizer as mco
    from transformer_engine.pytorch.optimizers import FusedAdam

    current = getattr(mco, "Adam", None)
    if current is not None and getattr(current, "_chi_capturable", False):
        return current
    if current is not FusedAdam:
        raise RuntimeError(
            f"async_step_boundary needs Megatron's Adam to be TransformerEngine's FusedAdam; found {current!r}."
        )

    class CapturableFusedAdam(FusedAdam):
        """TE FusedAdam with ``capturable=True`` forced (device lr / step / no-op flag)."""

        _chi_capturable = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["capturable"] = True
            super().__init__(*args, **kwargs)

    mco.Adam = CapturableFusedAdam
    return CapturableFusedAdam


def _top_optimizer(optimizer: Any) -> Any:
    """The one ``MegatronOptimizer`` doing the work under Megatron's ``ChainedOptimizer``.

    ``get_megatron_optimizer`` wraps even a single optimizer in a ``ChainedOptimizer``;
    with one non-stub member the chain's step is exactly that member's, so the device
    step drives the member directly. More members (MoE expert groups) are refused.
    """
    chained = getattr(optimizer, "chained_optimizers", None)
    if not chained:
        return optimizer
    members = [m for m in chained if not getattr(m, "is_stub_optimizer", False)]
    if len(members) != 1:
        raise ValueError(
            "async_step_boundary supports a ChainedOptimizer with exactly one working member "
            f"(got {len(members)}; MoE expert-parallel optimizer groups are not supported)."
        )
    return members[0]


class AsyncStepBoundary:
    """Per-run state for the device-decided optimizer step. Built once per optimizer."""

    def __init__(
        self,
        optimizer: Any,
        *,
        spike_cfg: Any | None,
        print_fn: Any = print,
    ) -> None:
        from megatron.core.optimizer.clip_grads import l2_norm_impl, multi_tensor_applier

        self.wrapped = optimizer  # what Megatron holds (usually a ChainedOptimizer)
        self.optimizer = _top_optimizer(optimizer)  # the DistributedOptimizer doing the work
        self.clip_grad = float(getattr(self.optimizer.config, "clip_grad", 0.0) or 0.0)
        self._l2_norm_impl = l2_norm_impl
        self._multi_tensor_applier = multi_tensor_applier
        self._print = print_fn
        if getattr(self.optimizer, "grad_scaler", None) is not None:
            raise ValueError("async_step_boundary does not support a grad scaler (fp16 loss scaling).")
        adam = getattr(self.optimizer, "optimizer", None)
        if adam is None:
            raise ValueError("async_step_boundary: the Megatron optimizer has no inner torch optimizer.")
        if not getattr(adam, "capturable", False) or not hasattr(adam, "_dummy_overflow_buf"):
            raise ValueError(
                "async_step_boundary needs TE FusedAdam(capturable=True); call "
                "install_capturable_fused_adam() before the optimizer is built."
            )
        self.adam = adam
        self.device = torch.device("cuda", torch.cuda.current_device())
        dev = self.device
        self.norm_scratch = torch.zeros(1, dtype=torch.int, device=dev)  # multi_tensor_applier noop buf
        self.skip = torch.zeros(1, dtype=torch.float32, device=dev)
        self.scale = torch.ones(1, dtype=torch.float32, device=dev)
        self.clip_coeff = torch.ones(1, dtype=torch.float32, device=dev)
        self.skipper = (
            DeviceGradSpikeSkipper(**spike_skipper_kwargs(spike_cfg), device=dev) if spike_cfg is not None else None
        )
        self._lr_tensors: dict[int, torch.Tensor] = {}
        self._readbacks: deque[tuple[torch.Tensor, torch.cuda.Event, int]] = deque()
        self._pool: list[torch.Tensor] = [torch.zeros(7, dtype=torch.float32).pin_memory() for _ in range(4)]
        self.last_host: dict[str, float] | None = None
        self.skips_seen = 0
        self._last_loss: torch.Tensor | None = None
        shim = _GradScalerShim(self)
        self._wrap_inner_step(adam, shim)
        self._wrap_inner_state_dict(adam)

    # -- inner FusedAdam plumbing -------------------------------------------------

    @staticmethod
    def _wrap_inner_step(adam: Any, shim: _GradScalerShim) -> None:
        """Megatron calls ``self.optimizer.step()`` bare; feed TE our shim as the scaler."""
        if getattr(adam, "_chi_async_step_wrapped", False):
            return
        original = adam.step

        def step(closure: Any = None, grad_scaler: Any = None) -> Any:
            return original(closure=closure, grad_scaler=shim if grad_scaler is None else grad_scaler)

        adam.step = step
        adam._chi_async_step_wrapped = True

    @staticmethod
    def _wrap_inner_state_dict(adam: Any) -> None:
        """Checkpoints want ``param_group["step"]`` as an int (Megatron's TE path hashes it).

        In capturable mode TE keeps one device int tensor per group; Megatron's
        ``DistributedOptimizer.state_dict`` builds ``set(g["step"] ...)`` over the groups
        and asserts a single value, which distinct tensor objects would fail. Reading the
        step back at save time is one sync per checkpoint.
        """
        if getattr(adam, "_chi_async_state_dict_wrapped", False):
            return
        original = adam.state_dict

        def state_dict() -> dict[str, Any]:
            sd = original()
            for group in sd.get("param_groups", []):
                step = group.get("step")
                if isinstance(step, torch.Tensor):
                    group["step"] = int(step.reshape(-1)[0].item())
                lr = group.get("lr")
                if isinstance(lr, torch.Tensor):
                    group["lr"] = float(lr.reshape(-1)[0].item())
            return sd

        adam.state_dict = state_dict
        adam._chi_async_state_dict_wrapped = True

    def _lr_tensor(self, group: dict) -> torch.Tensor:
        t = self._lr_tensors.get(id(group))
        if t is None:
            t = torch.zeros(1, dtype=torch.float32, device=self.device)
            self._lr_tensors[id(group)] = t
        return t

    # -- the step ------------------------------------------------------------------

    @torch.no_grad()
    def device_grad_norm(self) -> torch.Tensor:
        """L2 norm of this rank's main grads, summed across the grad-stats group. ``(1,)`` fp32."""
        grads = self.optimizer.get_main_grads_for_grad_norm()
        if grads:
            norm, _ = self._multi_tensor_applier(self._l2_norm_impl, self.norm_scratch, [grads], False)
            total = (norm * norm).reshape(1).to(torch.float32)
        else:
            total = torch.zeros(1, dtype=torch.float32, device=self.device)
        group = self.optimizer.get_grad_stats_parallel_group()
        if torch.distributed.is_initialized() and torch.distributed.get_world_size(group=group) > 1:
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM, group=group)
        return total.sqrt()

    @torch.no_grad()
    def global_mean_loss(self, local: tuple[torch.Tensor, int] | None) -> torch.Tensor | None:
        """The global mean step loss, reduced on the device: ``(1,)`` fp32 or ``None``.

        Sums ``(loss_sum, count)`` across the grad-stats group on the device; a non-finite
        loss propagates. ``None`` when no rank could have recorded a loss (count 0 locally
        and no other ranks), so the skipper's loss arm is simply inactive for the step.
        """
        if local is None and not (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1):
            return None
        loss_sum, count = (None, 0) if local is None else local
        dev = self.device
        payload = torch.stack(
            [
                torch.zeros((), dtype=torch.float64, device=dev)
                if loss_sum is None
                else loss_sum.detach().to(device=dev, dtype=torch.float64).reshape(()),
                torch.full((), float(count), dtype=torch.float64, device=dev),
            ]
        )
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            torch.distributed.all_reduce(payload, op=torch.distributed.ReduceOp.SUM)
        # count == 0 everywhere -> NaN mean -> would read as a spike; guard to a finite 0/1.
        mean = payload[0] / torch.clamp(payload[1], min=1.0)
        return mean.to(torch.float32).reshape(1)

    @torch.no_grad()
    def step(self, step_index: int, loss: torch.Tensor | None = None) -> tuple[bool, torch.Tensor, Any]:
        """One optimizer step with the skip / clip decided on the device.

        Mirrors ``MixedPrecisionOptimizer.step`` (prepare -> norm/clip -> count_zeros ->
        step_with_ready_grads) minus every host read. ``loss`` is the global-mean step loss
        as a device tensor for the skipper's loss arm (``None`` = arm inactive this step).
        Returns ``(True, grad_norm, num_zeros)`` with ``grad_norm`` a 0-dim device tensor
        (consumers ``.item()`` it on log steps only).
        """
        opt = self.optimizer
        opt.prepare_grads()  # copies model grads -> main grads; no scaler, so never True
        norm = self.device_grad_norm()
        if self.clip_grad > 0.0:
            coeff = torch.clamp(self.clip_grad / (norm + 1.0e-6), max=1.0)
        else:
            coeff = torch.ones_like(norm)
        self.clip_coeff.copy_(coeff)
        # TE: inv_scale = scale.double().reciprocal().float(); we want inv_scale == coeff.
        self.scale.copy_(1.0 / coeff)
        if self.skipper is not None:
            self.skip.copy_(self.skipper.check(norm, loss, step_index))
        else:
            self.skip.zero_()
        self._last_loss = loss
        # The kernel's no-op flag. TE increments group["step"] from this buffer at the top
        # of step() (BEFORE it copies found_inf in), so set it here for a consistent view.
        self.adam._dummy_overflow_buf.copy_(self.skip.to(torch.int))
        config = opt.config
        num_zeros = opt.count_zeros() if getattr(config, "log_num_zeros_in_grad", False) else None
        # capturable FusedAdam wants lr as a device tensor; Megatron's scheduler writes a
        # float into each group after every step. Swap in for the launch, restore after,
        # so every other reader (scheduler, logs, warmup hook, checkpoints) sees floats.
        saved = []
        for group in self.adam.param_groups:
            lr = group.get("lr")
            if not isinstance(lr, torch.Tensor):
                t = self._lr_tensor(group)
                t.fill_(float(lr))
                group["lr"] = t
                saved.append((group, lr))
        try:
            opt.step_with_ready_grads()
        finally:
            for group, lr in saved:
                group["lr"] = lr
        self._enqueue_readback(norm, step_index)
        return True, norm.reshape(()), num_zeros

    # -- one-step-late host view ---------------------------------------------------

    def _enqueue_readback(self, norm: torch.Tensor, step_index: int) -> None:
        if len(self._readbacks) >= len(self._pool):
            # Never block the host: drop the oldest unread entry (its skip, if any, is
            # still counted through the streak counter on the next read).
            self._readbacks.popleft()
        buf = self._pool[step_index % len(self._pool)]
        zeros1 = torch.zeros(1, dtype=torch.float32, device=self.device)
        skipper = self.skipper
        consecutive = skipper.consecutive.reshape(1).to(torch.float32) if skipper is not None else zeros1
        mean = skipper.last_mean.reshape(1) if skipper is not None else zeros1
        loss = self._last_loss.reshape(1).to(torch.float32) if self._last_loss is not None else zeros1
        loss_mean = skipper.last_loss_mean.reshape(1) if skipper is not None else zeros1
        packed = torch.cat(
            [norm.reshape(1), self.skip.reshape(1), consecutive, self.clip_coeff.reshape(1), mean, loss, loss_mean]
        )
        buf.copy_(packed, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._readbacks.append((buf, event, step_index))

    def consume(self, note_skip: Any = None, on_kill: Any = None) -> list[dict[str, float]]:
        """Read every completed readback (no waiting). Enforces ``max_consecutive``.

        ``note_skip(step, skipped: bool)`` is called per completed step; ``on_kill(info)``
        before the ``RuntimeError`` when the streak reached ``max_consecutive``.
        """
        done: list[dict[str, float]] = []
        while self._readbacks and self._readbacks[0][1].query():
            buf, _event, step_index = self._readbacks.popleft()
            vals = buf.tolist()
            info = {
                "step": float(step_index),
                "grad_norm": vals[0],
                "skipped": vals[1] > 0.5,
                "consecutive": int(round(vals[2])),
                "clip_coeff": vals[3],
                "grad_avg": vals[4],
                "loss": vals[5],
                "loss_avg": vals[6],
            }
            self.last_host = info
            done.append(info)
            if note_skip is not None:
                note_skip(step_index, bool(info["skipped"]))
            if info["skipped"]:
                self.skips_seen += 1
                loss_part = (
                    f", loss={info['loss']:.6g}, loss_avg={info['loss_avg']:.6g}"
                    if self.skipper is not None and self.skipper.loss_factor is not None
                    else ""
                )
                self._print(
                    f"spike at step {step_index} (decided on device): "
                    f"grad_norm={info['grad_norm']:.6g}, grad_avg={info['grad_avg']:.6g}{loss_part}; optimizer step "
                    f"skipped ({info['consecutive']}/{self.skipper.max_consecutive if self.skipper else 0})"
                )
            if self.skipper is not None and info["consecutive"] >= self.skipper.max_consecutive:
                if on_kill is not None:
                    on_kill(info)
                raise RuntimeError(
                    "Training stopped due to consecutive spikes (device-side skipper, reported one "
                    f"step late): {info['consecutive']} consecutive skips as of step {step_index}, "
                    f"last grad_norm={info['grad_norm']:.6g} vs grad_avg={info['grad_avg']:.6g}."
                )
        return done

    def state_dict(self) -> dict[str, Any]:
        return {"skipper": self.skipper.state_dict() if self.skipper is not None else None}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.skipper is not None and state.get("skipper") is not None:
            self.skipper.load_state_dict(state["skipper"])
