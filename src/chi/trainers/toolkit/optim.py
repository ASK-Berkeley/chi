# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optimizer + LR schedule for the toolkit path, mirroring the multi-process trainer's.

The toolkit's ``setup_optimizers`` passes a flat parameter list to
``optimizer_cls`` (no param-group factory hook), so the weight-decay split lives
in an optimizer subclass and the model's name-based decay exemptions ride along as
the ``model`` kwarg in ``optimizer_kwargs``.

Parity with the multi-process trainer: the update is TE FusedAdam's (``TEFormulaAdamW``), the groups are
the multi-process trainer's ``[decay, no-decay, envelope]`` (``matrix_decay_param_groups``), the per-group LR is the multi-process trainer's
scheduler plus the multi-process trainer's step-keyed envelope hook (``build_lr_lambdas`` over
``chi.trainers.shared.param_groups``), and a sample-based schedule converts to optimizer steps by the global
batch (``resolve_iteration_schedule``).
"""

from __future__ import annotations

import struct
import types
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.optim.optimizer import _get_scalar_dtype

from chi.trainers.shared.param_groups import (
    DECAY,
    ENVELOPE,
    GROUP_KEY,
    NO_DECAY,
    EnvelopeSchedule,
    MegatronLR,
    StepLRSchedule,
    is_envelope_param,
    is_head_param,
    megatron_lr,
    scheduled_group_lr,
)
from chi.trainers.shared.wd_policy import WDPolicy, is_embedding_table, is_norm_gain, wd_excluded


# training.finetune.head_lr_mult: the head stacks (``potential.heads.*``) get their own group at ``lr * mult`` (same schedule shape as the trunk)
HEAD = "head"


__all__ = [
    "AdamWDecayMatrixOnly",
    "SampleClock",
    "TEFormulaAdamW",
    "ZeRO1AdamWDecayMatrixOnly",
    "configure_ddp_optimizer",
    "zero1_bucket_view_kwargs",
    "build_lr_lambda",
    "build_lr_lambdas",
    "decay_group_report",
    "group_kinds",
    "legacy_decay2_param_groups",
    "matrix_decay_param_groups",
    "optimizer_layout_tag",
    "is_sample_based",
    "resolve_iteration_schedule",
    "toolkit_optimizer_setup",
]


def _no_decay_param_ids(model: torch.nn.Module | None) -> frozenset[int]:
    """Resolve ``model.no_weight_decay()`` names to parameter identities.

    Empty set when ``model`` is ``None`` / lacks the method. Raises on an exempted
    name that isn't a model parameter — a drifted contract would otherwise silently
    re-enable decay.
    """
    no_wd = getattr(model, "no_weight_decay", None)
    if no_wd is None:
        return frozenset()
    names = set(no_wd())
    by_name = dict(model.named_parameters())
    missing = names - by_name.keys()
    if missing:
        raise ValueError(f"no_weight_decay() names missing from model parameters: {sorted(missing)}")
    return frozenset(id(by_name[name]) for name in names)


def matrix_decay_param_groups(
    params: Iterable[torch.nn.Parameter],
    *,
    weight_decay: float = 0.0,
    model: torch.nn.Module | None = None,
    wd_policy: WDPolicy | None = None,
    envelope_lr: float | None = None,
    head_lr: float | None = None,
) -> list[dict[str, Any]]:
    """The toolkit's optimizer groups: ``[decay, no-decay, head, envelope]``, empty groups dropped (``head`` only with ``head_lr``).

    Each group carries its kind under ``GROUP_KEY`` (``"decay"`` / ``"no_decay"`` / ``"envelope"``), so the
    optimizer state describes its own layout; ``build_lr_lambdas`` and the checkpoint migration read it.

    Weight decay:

    * default ``wd_policy``: >=2-D params decay minus ``model.no_weight_decay()`` (the toolkit's
      rule; the multi-process trainer's shape rule with the model's exemptions, the heads always exempt).
      ``model=None`` is the pure shape rule;
    * any non-default ``wd_policy`` (``training.optimizer.wd_policy``): EVERY parameter is decided by
      ``chi.trainers.shared.wd_policy.wd_excluded`` on its name -- exactly the predicate the multi-process trainer
      installs, so the policy means the same on both trainers. That decays the stacked-head weights
      and ``down_b`` as the multi-process trainer does.

    ``envelope_lr`` (``training.hooks.lr_warmup_envelope``'s peak): the geometry-envelope parameters
    (``ENVELOPE_PARAM_GLOBS``) go into a third group starting at that LR, driven by its own ``LambdaLR``
    factor -- the multi-process trainer's ``ParamKey(name=ENVELOPE_PARAM_GLOBS)`` group. They never decay (1-D); a decayed
    envelope parameter raises.
    """
    params = list(params)
    exempt = _no_decay_param_ids(model)
    policy = wd_policy if wd_policy is not None else WDPolicy()
    names: dict[int, str] = {}
    if not policy.is_default or envelope_lr is not None or head_lr is not None:
        if model is None:
            raise ValueError(
                "matrix_decay_param_groups: a non-default wd_policy or an envelope group needs model= (name-based rule)"
            )
        names = {id(p): n for n, p in model.named_parameters()}
        missing = [i for i, p in enumerate(params) if id(p) not in names]
        if missing:
            raise ValueError(
                f"matrix_decay_param_groups: {len(missing)} params are not the model's named parameters; "
                "wd_policy / the envelope group cannot name them"
            )

    def decays(p: torch.nn.Parameter) -> bool:
        if policy.is_default:
            return p.ndim >= 2 and id(p) not in exempt
        return not wd_excluded(names[id(p)], p.ndim, policy)

    def is_env(p: torch.nn.Parameter) -> bool:
        return envelope_lr is not None and is_envelope_param(names[id(p)])

    env = [p for p in params if is_env(p)]
    decayed_env = [names[id(p)] for p in env if decays(p)]
    if decayed_env:
        raise ValueError(f"matrix_decay_param_groups: envelope parameters would decay: {decayed_env[:5]}")
    head = [p for p in params if head_lr is not None and not is_env(p) and is_head_param(names[id(p)])]
    head_ids = {id(p) for p in head}
    rest = [p for p in params if not is_env(p) and id(p) not in head_ids]
    groups = [
        {"params": [p for p in rest if decays(p)], "weight_decay": weight_decay, GROUP_KEY: DECAY},
        {"params": [p for p in rest if not decays(p)], "weight_decay": 0.0, GROUP_KEY: NO_DECAY},
    ]
    if head:
        if head_lr <= 0:
            raise ValueError(f"head_lr must be > 0; got {head_lr}")
        groups.append({"params": head, "weight_decay": 0.0, "lr": float(head_lr), GROUP_KEY: HEAD})
    if env:
        if envelope_lr <= 0:
            raise ValueError(f"hooks.lr_warmup_envelope peak lr must be > 0; got {envelope_lr}")
        groups.append({"params": env, "weight_decay": 0.0, "lr": float(envelope_lr), GROUP_KEY: ENVELOPE})
    return [g for g in groups if g["params"]]


def group_kinds(groups: Sequence[dict[str, Any]]) -> list[str]:
    """The ``GROUP_KEY`` kind of each group (``matrix_decay_param_groups`` / a live optimizer's groups)."""
    kinds = [g.get(GROUP_KEY) for g in groups]
    if any(k not in (DECAY, NO_DECAY, ENVELOPE, HEAD) for k in kinds):
        raise ValueError(f"optimizer param groups without a known {GROUP_KEY!r} tag: {kinds}")
    return kinds


def optimizer_layout_tag(kinds: Sequence[str]) -> str:
    """The checkpoint's ``optimizer_layout`` tag: ``"decay_nodecay_env"`` with an envelope group,
    ``"decay_nodecay_head"`` with a head-lr group (``training.finetune.head_lr_mult``), else ``"decay2"`` (decay / no-decay only)."""
    if ENVELOPE in kinds:
        return "decay_nodecay_env"
    return "decay_nodecay_head" if HEAD in kinds else "decay2"


def legacy_decay2_param_groups(
    params: Iterable[torch.nn.Parameter],
    *,
    weight_decay: float = 0.0,
    model: torch.nn.Module | None = None,
    wd_policy: WDPolicy | None = None,
) -> list[dict[str, Any]]:
    """The earlier toolkit rule, ``[decay group, no-decay group]``; checkpoint migration only.

    Every toolkit optimizer checkpoint written before the ``optimizer_layout`` tag was grouped by this rule.
    ``hooks.checkpoint`` rebuilds a legacy checkpoint's
    flat param order from it and remaps the per-parameter state onto today's groups by name. Groups are
    tagged with their kind (``GROUP_KEY``) like the live ones.

    >=2-D params decay minus ``model.no_weight_decay()`` exemptions; everything else
    (1-D params + exemptions) is ``weight_decay=0.0``. Empty groups dropped.
    ``model=None`` is the pure shape rule (the pre-exemption checkpoints' layout,
    which resume no longer migrates).

    ``wd_policy`` (``training.optimizer.wd_policy``; the multi-process trainer's rule) overrides the three contested kinds BY NAME, exactly as
    ``chi.trainers.shared.wd_policy.wd_excluded`` decides them in the multi-process trainer: norm gains
    (``norms: none | qk | all``), the atomic / dataset embedding tables (``embeddings``)
    and ``.bias`` tensors (``biases``). Every other parameter keeps the rule above
    (shape + ``no_weight_decay()``, so ``decay_head_weights`` still governs the heads).
    A non-default policy needs ``model`` for the names. The default policy is inert:
    the toolkit keeps exempting the embedding tables through ``no_weight_decay()``
    where the multi-process trainer's classic rule would decay them.
    """
    params = list(params)
    exempt = _no_decay_param_ids(model)
    policy = wd_policy if wd_policy is not None else WDPolicy()
    names: dict[int, str] = {}
    if not policy.is_default:
        if model is None:
            raise ValueError("legacy_decay2_param_groups: a non-default wd_policy needs model= (name-based rule)")
        names = {id(p): n for n, p in model.named_parameters()}
        missing = [i for i, p in enumerate(params) if id(p) not in names]
        if missing:
            raise ValueError(
                f"legacy_decay2_param_groups: {len(missing)} params are not the model's named parameters; "
                "wd_policy cannot name them"
            )

    def decays(p: torch.nn.Parameter) -> bool:
        base = p.ndim >= 2 and id(p) not in exempt
        if policy.is_default:
            return base
        name = names[id(p)]
        if is_norm_gain(name) or is_embedding_table(name) or name.endswith(".bias"):
            return not wd_excluded(name, p.ndim, policy)
        return base

    groups = [
        {"params": [p for p in params if decays(p)], "weight_decay": weight_decay, GROUP_KEY: DECAY},
        {"params": [p for p in params if not decays(p)], "weight_decay": 0.0, GROUP_KEY: NO_DECAY},
    ]
    return [g for g in groups if g["params"]]


def decay_group_report(model: torch.nn.Module, groups: list[dict[str, Any]]) -> str:
    """One line per kind: how many tensors / params decay vs. not, plus the envelope group (startup log).

    The kinds are the multi-process trainer's ``_log_weight_decay_groups`` kinds (``.bias`` only counts as a bias;
    the stacked head's 2-D ``down_b`` is a matrix), so the line reads against the multi-process trainer printout.
    """
    from chi.trainers.shared.wd_policy import is_qk_norm_gain

    names = {id(p): n for n, p in model.named_parameters()}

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

    tally: dict[str, list[int]] = {}
    env = [0, 0]
    for g in groups:
        decayed = float(g.get("weight_decay", 0.0)) > 0.0
        for p in g["params"]:
            k = kind(names.get(id(p), "?"), p.ndim)
            slot = tally.setdefault(k, [0, 0, 0, 0])
            slot[0 if decayed else 2] += 1
            slot[1 if decayed else 3] += p.numel()
            if g.get(GROUP_KEY) == ENVELOPE:
                env[0] += 1
                env[1] += p.numel()
    parts = [
        f"{k}: decayed {v[0]}t/{v[1]:,}p excluded {v[2]}t/{v[3]:,}p"
        for k, v in sorted(tally.items(), key=lambda kv: -(kv[1][1] + kv[1][3]))
    ]
    if env[0]:
        parts.append(f"envelope LR group: {env[0]}t/{env[1]:,}p")
    return "; ".join(parts)


def _f32(x: float) -> float:
    """``x`` rounded to fp32 (round-to-nearest-even), returned as a Python float."""
    return struct.unpack("f", struct.pack("f", float(x)))[0]


class _PinnedRing:
    """Host -> device hand-off of a small per-step vector through a few REUSED pinned buffers (a fresh
    ``pin_memory()`` per step is a ``cudaHostAlloc`` / device sync on some allocators). A slot is rewritten only after its
    copy's event has completed (almost always already)."""

    def __init__(self, depth: int = 4) -> None:
        self.depth = depth
        self.bufs: list[torch.Tensor | None] = [None] * depth
        self.events: list[Any] = [None] * depth
        self.i = 0

    def put(self, host: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            return host
        k = self.i % self.depth
        self.i += 1
        if self.bufs[k] is None:
            self.bufs[k] = torch.empty_like(host, pin_memory=True)
        elif self.events[k] is not None:
            self.events[k].synchronize()
        self.bufs[k].copy_(host)
        out = self.bufs[k].to(device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.events[k] = ev
        return out


def _gated_update(
    ps: list[torch.Tensor],
    ms: list[torch.Tensor],
    vs: list[torch.Tensor],
    gs: list[torch.Tensor],
    c: torch.Tensor,
    bc: torch.Tensor,
    flag: torch.Tensor,
) -> None:
    """The TE update of :class:`TEFormulaAdamW` for a list of params, one fused pass per tensor, gated on the device.

    ``c`` = ``[lr, wd, b1, 1 - b1, b2, 1 - b2, eps]`` and ``bc`` = ``[bc1, bc2]`` (fp32 device tensors), ``flag`` the
    ``(1,)`` skip flag (1.0 = skip). Same operation order as ``TEFormulaAdamW._update_chunk``. Where the flag is set the
    param and both moments are written back unchanged (``where`` picks the old value even when the gradient is
    NaN / inf), which is the capturable no-op flag of TE FusedAdam. Compiled by Inductor on CUDA (one fused kernel per
    tensor, ~3x fewer passes over the 1.5B state than the foreach chain); plain eager elsewhere.
    """
    keep = flag[0] == 0
    for p, m, v, g in zip(ps, ms, vs, gs, strict=True):
        m2 = m * c[2] + c[3] * g
        v2 = v * c[4] + (c[5] * g) * g
        den = torch.sqrt(v2 / bc[1]) + c[6]
        upd = (m2 / bc[0]) / den + c[1] * p
        p2 = p - c[0] * upd
        p.copy_(torch.where(keep, p2, p))
        m.copy_(torch.where(keep, m2, m))
        v.copy_(torch.where(keep, v2, v))


class TEFormulaAdamW(torch.optim.AdamW):
    """AdamW with Transformer Engine FusedAdam's update (``ADAM_MODE_1``), the optimizer the multi-process trainer trains with.

    Per element, in fp32 math on the fp32 master (``p``), with ``g`` the (already clipped) gradient::

        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        upd = (m / bc1) / (sqrt(v / bc2) + eps) + wd * p
        p = p - lr * upd

    The weight decay is FOLDED into the one rounded update. torch's AdamW applies it as a separate
    ``p.mul_(1 - lr * wd)``, and that factor rounds to the fp32 grid below 1 (spacing 5.96e-8): at the pre-training
    schedule's late cosine (lr * wd = 1.3e-7) the decay it applies is 12 % short, and below lr * wd ~ 3e-8 it is exactly 0.
    ``p.add_(p, alpha=-lr * wd)`` would still round the decay alone onto p's grid; only the folded form
    matches the multi-process trainer.

    The scalars are TE's: ``beta1`` / ``beta2`` / ``eps`` / ``lr`` / ``weight_decay`` enter as fp32, and the bias
    corrections are computed on the host in double from the fp32 betas and rounded to fp32
    (``bc = 1 - pow(beta, step)``, TE ``multi_tensor_adam``). Same state keys and state dtypes as
    ``torch.optim.AdamW`` (per-param host ``step``, fp32 ``exp_avg`` / ``exp_avg_sq``), so checkpoints written by
    either load in the other. The update runs as ``torch._foreach_*`` over chunks of at most
    ``chunk_numel`` elements, which bounds the two transient buffers.
    """

    chunk_numel = 1 << 26
    # Device-gated skip (GradLossSpikeSkipHook): the update runs as ``_gated_update`` chunks of at most this many tensors,
    # each its own compiled function (so the dynamo cache limit never bites), when ``compile_gated`` and on CUDA.
    gated_chunk_tensors = 64
    compile_gated = True
    supports_device_skip = True

    def set_skip_flag(self, flag: torch.Tensor | None) -> None:
        """Gate the NEXT ``step`` on the device: where ``flag`` (``(1,)`` float, 1.0 = skip) is set the step leaves
        params, both Adam moments and the Adam step count untouched. Consumed (cleared) by that step."""
        self._skip_flag = flag

    def _flush_skips(self) -> None:
        """Fold the device skip count into the host step counters (one host read). The gated path keeps
        ``state["step"]`` as the number of steps ATTEMPTED and the skips on the device; this makes them agree again
        (before a checkpoint, an ungated step, or a change of the set of params with gradients)."""
        skipped = getattr(self, "_skipped", None)
        self._skipped = None
        if skipped is None:
            return
        n = int(skipped.item())
        if n:
            for st in self.state.values():
                if "step" in st:
                    st["step"] -= n

    def state_dict(self) -> dict[str, Any]:
        self._flush_skips()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._skipped = None
        super().load_state_dict(state_dict)

    def _ring(self, key: int) -> _PinnedRing:
        rings = self.__dict__.setdefault("_rings", {})
        if key not in rings:
            rings[key] = _PinnedRing()
        return rings[key]

    def _gated_fn(self, key: tuple[int, int], device: torch.device) -> Callable[..., None]:
        fns = self.__dict__.setdefault("_gated_fns", {})
        fn = fns.get(key)
        if fn is None:
            if self.compile_gated and device.type == "cuda":
                # dynamo's recompile limit is per CODE OBJECT, and every chunk has its own tensor shapes: give each
                # chunk's function a private copy of the code object so no chunk can exhaust the shared limit (which
                # would silently drop later chunks to the eager path).
                own = types.FunctionType(_gated_update.__code__.replace(), _gated_update.__globals__, "_gated_update")
                own.__kwdefaults__ = _gated_update.__kwdefaults__
                # dynamic=False: DDP bucket-view grads sit at different storage offsets, and the default
                # automatic-dynamic path walks static -> dynamic offsets -> 0/1-specialised offsets (`2 <= offset`
                # guards), ~4 compiles per chunk per rank. Every chunk's shapes / offsets are fixed across steps, so
                # one static compile per chunk is all it takes.
                # triton.autotune_pointwise off: autotuning picks each pointwise kernel's config by timing it in each
                # process, so the data-parallel ranks could run different kernels on the same input and their replicas
                # drift apart in the last bits; one fixed config keeps them bitwise equal, at no measured step cost.
                fn = torch.compile(own, dynamic=False, options={"triton.autotune_pointwise": False})
            else:
                fn = _gated_update
            fns[key] = fn
        return fn

    @torch.no_grad()
    def _step_gated(self, flag: torch.Tensor) -> None:
        flag = flag.reshape(1).to(torch.float32)
        skipped_before = getattr(self, "_skipped", None)
        any_dev: torch.device | None = None
        for gi, group in enumerate(self.param_groups):
            if group.get("amsgrad") or group.get("maximize"):
                raise ValueError("TEFormulaAdamW: amsgrad / maximize are not supported")
            beta1, beta2 = (_f32(b) for b in group["betas"])
            c_host = torch.tensor(
                [
                    _f32(group["lr"]),
                    _f32(group["weight_decay"]),
                    beta1,
                    _f32(1.0 - beta1),
                    beta2,
                    _f32(1.0 - beta2),
                    _f32(group["eps"]),
                ],
                dtype=torch.float32,
            )
            buckets: dict[tuple[Any, ...], list[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("TEFormulaAdamW does not support sparse gradients")
                if p.dtype not in (torch.float32, torch.float64):
                    raise RuntimeError(f"TEFormulaAdamW updates fp32 masters; got a {p.dtype} parameter")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0, dtype=_get_scalar_dtype())
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                step = int(state["step"].item())  # a host (CPU) tensor: no device sync
                buckets.setdefault((p.device, p.dtype, step), []).append(p)
            for bi, ((dev, _, step), ps) in enumerate(buckets.items()):
                any_dev = dev
                if skipped_before is None:
                    skipped_before = torch.zeros((), dtype=torch.float64, device=dev)
                c = self._ring(gi * 1000 + bi).put(c_host, dev)
                # effective step = attempted - skipped (device, fp64 like the host path's ``beta ** step``), -> fp32
                eff = float(step) - skipped_before
                b1d = torch.full((), beta1, dtype=torch.float64, device=dev)
                b2d = torch.full((), beta2, dtype=torch.float64, device=dev)
                bc = torch.stack([1.0 - torch.pow(b1d, eff), 1.0 - torch.pow(b2d, eff)]).to(torch.float32)
                fl = flag.to(dev)
                n = self.gated_chunk_tensors
                for ci in range(0, len(ps), n):
                    part = ps[ci : ci + n]
                    self._gated_fn((gi * 1000 + bi, ci // n), dev)(
                        [p.data for p in part],
                        [self.state[p]["exp_avg"] for p in part],
                        [self.state[p]["exp_avg_sq"] for p in part],
                        [p.grad for p in part],
                        c,
                        bc,
                        fl,
                    )
        if any_dev is not None:
            self._skipped = skipped_before + flag.to(any_dev).double().reshape(())

    def _grad_signature(self) -> int:
        return hash(tuple(id(p) for g in self.param_groups for p in g["params"] if p.grad is not None))

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        **kwargs: Any,
    ) -> None:
        unsupported = [k for k in ("maximize", "capturable", "differentiable", "fused") if kwargs.get(k)]
        if amsgrad or unsupported:
            raise ValueError(f"TEFormulaAdamW does not support {(['amsgrad'] if amsgrad else []) + unsupported}")
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=False, **kwargs)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        flag = getattr(self, "_skip_flag", None)
        self._skip_flag = None  # one step's flag: never a stale one
        sig = self._grad_signature()
        if flag is not None:
            if getattr(self, "_gated_sig", sig) != sig:
                self._flush_skips()  # the skip count is per params-with-grads: fold it before the set changes
            self._gated_sig = sig
            self._step_gated(flag)
            return loss
        self._flush_skips()
        for group in self.param_groups:
            if group.get("amsgrad") or group.get("maximize"):
                raise ValueError("TEFormulaAdamW: amsgrad / maximize are not supported")
            beta1, beta2 = (_f32(b) for b in group["betas"])
            consts = {
                "b1": beta1,
                "b2": beta2,
                "omb1": _f32(1.0 - beta1),  # exact in fp32 (Sterbenz), as TE's float (1 - beta1)
                "omb2": _f32(1.0 - beta2),
                "eps": _f32(group["eps"]),
                "lr": _f32(group["lr"]),
                "wd": _f32(group["weight_decay"]),
            }
            buckets: dict[tuple[Any, ...], list[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("TEFormulaAdamW does not support sparse gradients")
                if p.dtype not in (torch.float32, torch.float64):
                    raise RuntimeError(f"TEFormulaAdamW updates fp32 masters; got a {p.dtype} parameter")
                state = self.state[p]
                if len(state) == 0:
                    # torch.optim.Adam._init_group's layout (non-capturable, non-fused).
                    state["step"] = torch.tensor(0.0, dtype=_get_scalar_dtype())
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                step = int(state["step"].item())
                buckets.setdefault((p.device, p.dtype, step), []).append(p)
            for (_, _, step), ps in buckets.items():
                bc1 = _f32(1.0 - beta1**step)
                bc2 = _f32(1.0 - beta2**step)
                self._update(ps, bc1=bc1, bc2=bc2, **consts)
        return loss

    def _update(self, ps: list[torch.Tensor], **c: float) -> None:
        chunk: list[torch.Tensor] = []
        size = 0
        for p in ps:
            chunk.append(p)
            size += p.numel()
            if size >= self.chunk_numel:
                self._update_chunk(chunk, **c)
                chunk, size = [], 0
        if chunk:
            self._update_chunk(chunk, **c)

    def _update_chunk(
        self,
        ps: list[torch.Tensor],
        *,
        b1: float,
        b2: float,
        omb1: float,
        omb2: float,
        eps: float,
        lr: float,
        wd: float,
        bc1: float,
        bc2: float,
    ) -> None:
        gs = [p.grad for p in ps]
        ms = [self.state[p]["exp_avg"] for p in ps]
        vs = [self.state[p]["exp_avg_sq"] for p in ps]
        torch._foreach_mul_(ms, b1)
        torch._foreach_add_(ms, gs, alpha=omb1)
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, gs, gs, value=omb2)
        denom = torch._foreach_div(vs, bc2)
        torch._foreach_sqrt_(denom)
        torch._foreach_add_(denom, eps)
        upd = torch._foreach_div(ms, bc1)
        torch._foreach_div_(upd, denom)
        del denom
        if wd != 0.0:
            torch._foreach_add_(upd, ps, alpha=wd)
        torch._foreach_add_(ps, upd, alpha=-lr)


class AdamWDecayMatrixOnly(TEFormulaAdamW):
    """``TEFormulaAdamW`` over ``matrix_decay_param_groups``' ``[decay, no-decay, envelope]`` groups.

    Base split mirrors the multi-process trainer's default: 1-D params (biases, norm gains,
    learnable-cutoff scalars) never decay; matrices (and stacked-head 3-D weights)
    do. ``model.no_weight_decay()`` names are additionally exempt — for Chi the
    atomic-embedding weight, head params unless ``config.decay_head_weights``, and
    always the stacked-head ``*_b`` biases (2-D, so the shape rule alone would decay
    them).

    Exemptions resolve to parameter identities at construction: the toolkit builds
    optimizers after SETUP, and ``named_parameters()`` yields the same objects as
    ``params``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        model: torch.nn.Module | None = None,
        wd_policy: WDPolicy | None = None,
        envelope_lr: float | None = None,
        head_lr: float | None = None,
        **kwargs: Any,
    ) -> None:
        groups = matrix_decay_param_groups(
            params,
            weight_decay=weight_decay,
            model=model,
            wd_policy=wd_policy,
            envelope_lr=envelope_lr,
            head_lr=head_lr,
        )
        super().__init__(groups, lr=lr, betas=betas, eps=eps, **kwargs)


class ZeRO1AdamWDecayMatrixOnly(ZeroRedundancyOptimizer):
    """:class:`AdamWDecayMatrixOnly` with the optimizer STATE partitioned (ZeRO-1).

    Same decay split, same AdamW math, same param groups — the only difference is
    that each rank keeps the Adam moments for a slice of the parameters and the
    step is followed by a parameter broadcast. Params and gradients stay
    REPLICATED, so this composes with plain DDP and changes nothing about forward
    or backward.

    That last property is why this exists. FSDP2 wires resharding
    and the gradient reduce-scatter into one-shot autograd hooks that assume ONE
    backward per forward, while a gradient head's force
    ``autograd.grad(create_graph=True)`` runs inside the forward and fires them
    early. ZeRO-1 touches neither pass, so it is the one sharding that a
    double-backward can use. At 1.5B fp32 it returns the Adam moments — 11.8 GiB
    total, so ``11.8/world`` per rank — while leaving the ~11.8 GiB of params +
    grads replicated.

    ``model`` is consumed here rather than forwarded: ``ZeroRedundancyOptimizer``
    copies its ``**defaults`` into ``param_groups``, and a ``Module`` sitting in
    ``param_groups`` would land in every ``state_dict()`` (and break the
    ``weights_only=True`` load that resume uses). Pre-building the groups keeps
    the defaults plain.

    Checkpointing: ``state_dict()`` is only valid on rank 0 and only after a
    COLLECTIVE ``consolidate_state_dict()`` — see ``hooks.checkpoint``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        model: torch.nn.Module | None = None,
        wd_policy: WDPolicy | None = None,
        envelope_lr: float | None = None,
        head_lr: float | None = None,
        **kwargs: Any,
    ) -> None:
        groups = matrix_decay_param_groups(
            params,
            weight_decay=weight_decay,
            model=model,
            wd_policy=wd_policy,
            envelope_lr=envelope_lr,
            head_lr=head_lr,
        )
        # Bucketed parameter sync. Without it ZeRO broadcasts every parameter tensor on its
        # own after the step -- hundreds of small NCCL broadcasts on the low-latency protocol:
        # 192 ms of a 1.5B step at 4 x 8 (the whole 5.9 GB gradient all-reduce, moving
        # twice the bytes, took 101 ms). With bucket views each rank's slice is one contiguous
        # buffer and the sync is world_size large broadcasts at link bandwidth. Params become
        # views into the buckets (no extra memory); the checkpoint paths read optimizer state
        # per parameter and DCP fills the live param tensors in place, so both are unaffected.
        kwargs.setdefault("parameters_as_bucket_view", True)  # main.py forces it off under a compiled step
        super().__init__(
            groups,
            optimizer_class=TEFormulaAdamW,
            lr=lr,
            betas=betas,
            eps=eps,
            **kwargs,
        )


def zero1_bucket_view_kwargs(optimizer_kwargs: dict, *, zero1: bool, compiled: bool) -> tuple[dict, bool]:
    """``optimizer_kwargs`` for the optimizer class, and whether ZeRO-1's ``parameters_as_bucket_view`` was forced OFF.

    With the bucket view every parameter is a view into one flat buffer, at an offset that depends on the rank's partition. A compiled step
    can fail with ``CUDA error: misaligned address`` in an Inductor Triton kernel that reads a parameter at such an offset.
    Padding every parameter offset of the flat buffer to 16 bytes would be the way to keep the bucket view; that is untested.
    So ``zero1`` + ``compiled`` turns the bucket view off, at the cost of the per-parameter post-step broadcasts it removes."""
    if zero1 and compiled:
        return {**optimizer_kwargs, "parameters_as_bucket_view": False}, True
    return dict(optimizer_kwargs), False


class SampleClock:
    """The multi-process trainer's scheduler position (``num_steps`` = consumed samples, i.e. packs) at a toolkit optimizer step.

    A sample-based schedule (``*_samples`` knobs) follows the run's CONSUMED SAMPLES, as the multi-process trainer's does, not
    ``step x`` this run's global batch: a run resumed at another world size (another global batch) continues the
    curve where the samples left it. ``samples(step) = samples0 + (step - step0) x global_batch``; a fresh run is
    anchored at ``(0, 0)``, a resume at the checkpoint's ``(step_count, batch_count x dp_world_size x packs)``
    (``anchor``, before the restored schedule is first evaluated). The LambdaLR factors read it lazily.
    """

    def __init__(self, global_batch: int, *, step0: int = 0, samples0: int = 0) -> None:
        if int(global_batch) <= 0:
            raise ValueError(f"global batch must be positive; got {global_batch}")
        self.global_batch = int(global_batch)
        self.step0 = int(step0)
        self.samples0 = int(samples0)

    def anchor(self, step: int, samples: int) -> None:
        self.step0, self.samples0 = int(step), int(samples)

    def __call__(self, step: int) -> int:
        return self.samples0 + (int(step) - self.step0) * self.global_batch

    def step_at(self, samples: int) -> int:
        """The first optimizer step at which ``samples`` have been consumed (the samples-based stop)."""
        return self.step0 + max(0, -(-(int(samples) - self.samples0) // self.global_batch))


def _in_samples(sched: MegatronLR, clock: SampleClock | None) -> MegatronLR:
    """``sched`` (iteration units) in the multi-process trainer's sample units (exact: the knobs were sample multiples of the GBS)."""
    if clock is None:
        return sched
    g = clock.global_batch
    return MegatronLR(
        init_lr=sched.init_lr,
        warmup_iters=sched.warmup_iters * g,
        decay_iters=sched.decay_iters * g,
        decay_style=sched.decay_style,
    )


def megatron_schedule(optimizer_cfg: Any, train_iters: int) -> MegatronLR:
    """``training.optimizer`` as the multi-process trainer's ``OptimParamScheduler`` in optimizer steps (iteration knobs only).

    ``lr_warmup_iters`` / ``lr_decay_iters`` (default ``train_iters``) / ``lr_decay_style`` / ``lr_warmup_init``;
    a sample-based config goes through ``resolve_iteration_schedule`` first.
    """
    lr = float(optimizer_cfg.lr)
    if lr <= 0:
        raise ValueError(f"optimizer.lr must be > 0; got {lr}")
    warmup_iters = int(optimizer_cfg.get("lr_warmup_iters", 0) or 0)
    decay_iters = int(optimizer_cfg.get("lr_decay_iters") or train_iters)
    style = str(optimizer_cfg.get("lr_decay_style", "constant"))
    if style not in ("constant", "linear", "cosine"):
        raise ValueError(f"Unknown lr_decay_style {style!r}")
    if warmup_iters >= decay_iters and style != "constant":
        raise ValueError(
            f"lr_warmup_iters ({warmup_iters}) must be < lr_decay_iters ({decay_iters}) for decay style {style!r}."
        )
    return MegatronLR(
        init_lr=float(optimizer_cfg.get("lr_warmup_init", 0.0) or 0.0),
        warmup_iters=warmup_iters,
        decay_iters=max(1, decay_iters),
        decay_style=style,
    )


def build_lr_lambda(
    optimizer_cfg: Any, train_iters: int, *, clock: SampleClock | None = None
) -> Callable[[int], float]:
    """LambdaLR factor reproducing the multi-process trainer's ``OptimParamScheduler`` (the trunk groups).

    From ``training.optimizer``: linear warmup ``lr_warmup_init`` → ``lr`` over
    ``lr_warmup_iters``, then ``lr_decay_style`` (constant|linear|cosine) ``lr`` →
    ``min_lr`` over ``lr_decay_iters`` (default ``train_iters``), then flat
    ``min_lr``. Factors multiply the optimizer's base ``lr``. The value is
    ``chi.trainers.shared.param_groups.megatron_lr``, i.e. ``get_lr``'s own branches
    and expressions.

    Warmup indexing matches the multi-process trainer: the toolkit steps ``LambdaLR`` after each
    optimizer step, so step ``i`` trains at ``factor(i)`` -- the multi-process trainer's lr at
    ``num_steps = i`` global batches: the first step at exactly ``lr_warmup_init``,
    max LR at step ``lr_warmup_iters``.

    Sample-based knobs (``lr_warmup_samples`` etc.) are converted by
    ``resolve_iteration_schedule`` before this is called.
    """
    lr = float(optimizer_cfg.lr)
    min_lr = float(optimizer_cfg.get("min_lr", 0.0) or 0.0)
    sched = _in_samples(megatron_schedule(optimizer_cfg, train_iters), clock)

    def factor(step: int) -> float:
        return megatron_lr(step if clock is None else clock(step), lr, min_lr, sched) / lr

    return factor


def build_lr_lambdas(
    optimizer_cfg: Any,
    train_iters: int,
    num_groups: int | Sequence[str],
    *,
    envelope: EnvelopeSchedule | None = None,
    clock: SampleClock | None = None,
) -> list[Callable[[int], float]]:
    """One ``LambdaLR`` factor per group of ``matrix_decay_param_groups``' ``[decay, no-decay, envelope]`` layout.

    ``num_groups`` is the list of the groups' kinds (``group_kinds``); a plain int means the first ``n`` of
    ``[decay, no-decay]`` (the pre-envelope call form).

    * ``decay``: ``build_lr_lambda`` (the multi-process trainer's scheduler at ``optimizer.lr`` / ``min_lr``).
    * ``no_decay``: the same factor as ``decay`` (multi-process trainer has one schedule for both).
    * ``envelope``: the multi-process trainer's envelope group exactly: the step hook's
      ``group_lr_factor`` curve at the hook's peak, and at the steps where the hook writes nothing (both
      factors at peak) the value the multi-process trainer's group keeps -- ``scheduled_group_lr``. The group's base LR is
      ``envelope.peak_lr``.

    Resume: with ``training.hooks.resume.override_opt_param_scheduler`` the rebuilt schedule re-applies to the
    restored groups; without it the checkpointed per-group ``initial_lr`` wins, as for every other schedule
    change.
    """
    kinds = [DECAY, NO_DECAY][: int(num_groups)] if isinstance(num_groups, int) else list(num_groups)
    if isinstance(num_groups, int) and num_groups not in (1, 2):
        raise ValueError(f"expected the [decay, no-decay] param-group layout (1 or 2 groups); got {num_groups}")
    base = build_lr_lambda(optimizer_cfg, train_iters, clock=clock)
    if isinstance(num_groups, int) and num_groups == 1:
        return [base]

    fns: list[Callable[[int], float]] = []
    for kind in kinds:
        if kind in (DECAY, NO_DECAY, HEAD):
            fns.append(base)
        elif kind == ENVELOPE:
            if envelope is None:
                raise ValueError("an envelope param group needs the hooks.lr_warmup_envelope schedule")
            fns.append(_envelope_lambda(optimizer_cfg, train_iters, envelope, clock=clock))
        else:
            raise ValueError(f"unknown param-group kind {kind!r}")
    return fns


def _envelope_lambda(
    optimizer_cfg: Any, train_iters: int, envelope: EnvelopeSchedule, *, clock: SampleClock | None = None
) -> Callable[[int], float]:
    # the curve is iteration-keyed (the multi-process trainer's step hook); its fall-through is the multi-process trainer's scheduler at the samples
    megatron = _in_samples(megatron_schedule(optimizer_cfg, train_iters), clock)
    schedule = StepLRSchedule(backbone=None, envelope=envelope.curve)
    peak, floor = envelope.peak_lr, envelope.min_lr

    def factor(step: int) -> float:
        lr = scheduled_group_lr(
            step,
            ENVELOPE,
            max_lr=peak,
            min_lr=floor,
            megatron=megatron,
            schedule=schedule,
            num_steps=None if clock is None else clock(step),
        )
        return lr / peak

    return factor


_SAMPLE_KNOBS = (
    ("schedule", "train_samples", "train_iters"),
    ("optimizer", "lr_warmup_samples", "lr_warmup_iters"),
    ("optimizer", "lr_decay_samples", "lr_decay_iters"),
)


def is_sample_based(t_cfg: Any) -> bool:
    """The multi-process trainer's mode rule (``trainers.mcore.configs._schedule_lr_argv``): any ``*_samples`` knob set."""
    opt, sched = t_cfg.optimizer, t_cfg.schedule
    return (
        int(opt.get("lr_warmup_samples", 0) or 0) > 0
        or opt.get("lr_decay_samples") is not None
        or sched.get("train_samples") is not None
    )


def resolve_iteration_schedule(t_cfg: Any) -> tuple[int, Any]:
    """``(train_iters, optimizer_cfg)`` in optimizer steps, converting a sample-based schedule.

    The toolkit counts optimizer steps; the multi-process trainer counts samples (global-batch packs) whenever any
    ``*_samples`` knob is set (``trainers.mcore.configs._schedule_lr_argv``, the same mode rule and the same
    mixing errors). Each sample knob converts by ``training.batch.global_batch_size`` (packs per optimizer
    step, ``micro_batch_size * dp * num_microbatches``), which is exact at a constant global batch: the multi-process trainer's
    ``num_steps / warmup_steps`` is then the same ratio as ``step / warmup_iters``. A global batch that does
    not divide a sample knob raises (the schedules would differ by a fraction of a step). ``lr_warmup_fraction``
    stays unsupported on the toolkit. Returns a copy of ``training.optimizer`` with ``lr_warmup_iters`` /
    ``lr_decay_iters`` filled and the sample knobs cleared; the run config is not modified.
    """
    from omegaconf import OmegaConf

    opt = t_cfg.optimizer
    sched = t_cfg.schedule
    if opt.get("lr_warmup_fraction"):
        raise NotImplementedError(
            "optimizer.lr_warmup_fraction is not supported by the toolkit entrypoint; use lr_warmup_iters or "
            "lr_warmup_samples."
        )
    warmup_samples = int(opt.get("lr_warmup_samples", 0) or 0)
    decay_samples = opt.get("lr_decay_samples")
    train_samples = sched.get("train_samples")
    resolved = (
        OmegaConf.create(OmegaConf.to_container(opt, resolve=True))
        if OmegaConf.is_config(opt)
        else (OmegaConf.create(dict(opt)))
    )
    sample_based = warmup_samples > 0 or decay_samples is not None or train_samples is not None
    if not sample_based:
        return int(sched.train_iters), resolved
    if int(opt.get("lr_warmup_iters", 0) or 0):
        raise ValueError(
            "sample-based LR schedule selected (lr_warmup_samples / lr_decay_samples / train_samples set), but "
            "lr_warmup_iters is also set; use lr_warmup_samples instead."
        )
    if opt.get("lr_decay_iters") is not None:
        raise ValueError("sample-based LR schedule selected, but lr_decay_iters is also set; use lr_decay_samples.")
    gbs = int(t_cfg.batch.global_batch_size)
    if gbs <= 0:
        raise ValueError(f"training.batch.global_batch_size must be positive; got {gbs}")

    def to_iters(knob: str, samples: int) -> int:
        if samples % gbs:
            raise ValueError(
                f"{knob}={samples} is not a multiple of the global batch {gbs} (packs per optimizer step); the "
                "toolkit's step schedule would not equal the multi-process trainer's sample schedule."
            )
        return samples // gbs

    train_iters = (
        to_iters("schedule.train_samples", int(train_samples)) if train_samples is not None else int(sched.train_iters)
    )
    resolved.lr_warmup_iters = to_iters("optimizer.lr_warmup_samples", warmup_samples) if warmup_samples else 0
    resolved.lr_decay_iters = (
        to_iters("optimizer.lr_decay_samples", int(decay_samples)) if decay_samples is not None else train_iters
    )
    resolved.lr_warmup_samples = 0
    resolved.lr_decay_samples = None
    return train_iters, resolved


def toolkit_optimizer_setup(model: torch.nn.Module, t_cfg: Any) -> dict[str, Any]:
    """The toolkit trainer's optimizer + LR-schedule construction for ``model`` under ``training`` (``t_cfg``).

    Single-sourced for ``trainers.alchemi.main`` and the checkpoint converters (``scripts/tools/
    mcore_to_toolkit_ckpt.py`` builds the optimizer a resume will rebuild, so the state it writes has the live
    layout). Returns ``train_iters`` (optimizer steps), ``opt_cfg`` (the iteration-resolved optimizer block),
    ``weight_decay``, ``wd_policy``, ``envelope``, ``clock`` (the ``SampleClock`` of a sample-based schedule,
    else ``None``; a resume anchors it), ``groups`` (``matrix_decay_param_groups``), ``kinds``,
    ``lr_lambdas`` (one per group) and ``optimizer_kwargs`` (for ``AdamWDecayMatrixOnly`` /
    ``ZeRO1AdamWDecayMatrixOnly`` over the trainable params).
    """
    from chi.trainers.shared.param_groups import envelope_schedule_from_cfg

    train_iters, opt_cfg = resolve_iteration_schedule(t_cfg)
    # a sample-based schedule follows the consumed samples (anchored at a resume), as the multi-process trainer's does
    clock = SampleClock(int(t_cfg.batch.global_batch_size)) if is_sample_based(t_cfg) else None
    weight_decay = float(opt_cfg.get("weight_decay", 0.0) or 0.0)
    wd_policy = WDPolicy.from_cfg(opt_cfg.get("wd_policy"))
    envelope = envelope_schedule_from_cfg(t_cfg.hooks.get("lr_warmup_envelope"), base_lr=float(opt_cfg.lr))
    envelope_lr = envelope.peak_lr if envelope is not None else None
    ft = t_cfg.get("finetune")
    head_mult = float(ft.get("head_lr_mult", 1.0)) if ft is not None and ft.get("enabled", False) else 1.0
    head_lr = float(opt_cfg.lr) * head_mult if head_mult != 1.0 else None
    groups = matrix_decay_param_groups(
        [p for p in model.parameters() if p.requires_grad],
        weight_decay=weight_decay,
        model=model,
        wd_policy=wd_policy,
        envelope_lr=envelope_lr,
        head_lr=head_lr,
    )
    kinds = group_kinds(groups)
    return {
        "train_iters": train_iters,
        "opt_cfg": opt_cfg,
        "weight_decay": weight_decay,
        "wd_policy": wd_policy,
        "envelope": envelope,
        "groups": groups,
        "kinds": kinds,
        "clock": clock,
        "lr_lambdas": build_lr_lambdas(opt_cfg, train_iters, kinds, envelope=envelope, clock=clock),
        "optimizer_kwargs": {
            "lr": float(opt_cfg.lr),
            "weight_decay": weight_decay,
            "model": model,
            "wd_policy": wd_policy,
            "envelope_lr": envelope_lr,
            "head_lr": head_lr,
        },
    }


def configure_ddp_optimizer(*, compiled: bool, vjp_compile: bool, world_size: int) -> str | None:
    """Turn Dynamo's DDPOptimizer OFF for a compiled multi-rank step; returns the reason (None: left as is).

    The DDPOptimizer splits a compiled graph at DDP bucket boundaries to overlap the all-reduce with compute. The compiled chain-rule vjp
    split (``torch.func.vjp`` output) does not survive the split ("Cannot access storage of TensorWrapper" on the first step), and a split
    between the stacked head's custom autograd function and the backbone can leave backbone parameters WITHOUT a gradient (the loss looks
    fine, only the head trains). Disabling it costs the bucket overlap inside the compiled graph, not correctness: DDP still all-reduces
    every gradient. A first-step gradient check catches a silent loss of gradients either way."""
    if world_size <= 1 or not (compiled or vjp_compile):
        return None
    import torch

    torch._dynamo.config.optimize_ddp = False
    return (
        "compiled gradient VJP split"
        if vjp_compile
        else "compiled step (custom head autograd function not split-safe)"
    )
