# SPDX-License-Identifier: Apache-2.0
"""The multi-process trainer <-> toolkit full-state checkpoint interchange: the torch-only half.

A converter loads a multi-process trainer run (model, distributed optimizer, scheduler, EMA sidecar), maps every tensor to the Chi
names, and hands the result to :func:`build_toolkit_state`, which writes the per-parameter Adam state into the
optimizer and LR schedule the toolkit trainer itself builds, so the state has the live layout by construction. The
inverse converter reads a toolkit state back by name with :func:`toolkit_state_by_name`.

The toolkit side is a single-file ``state.pt`` (:mod:`chi.trainers.toolkit.hooks.checkpoint`): a consolidated optimizer state
restores under every sharding mode (plain, ZeRO-1), and the first toolkit save re-writes it in the run's own format.
Names follow the checkpoint layout of :mod:`chi.trainers.shared.checkpoint_layout`: the network by its native name (no
``potential.`` prefix), the loss tensors by their own. Torch only; importable in the multi-process trainer container and the toolkit
environment alike.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from chi.trainers.shared.checkpoint_layout import (
    checkpoint_name,
    optimizer_groups_record,
    optimizer_layout_tag,
    split_train_state,
)
from chi.trainers.shared.checkpoint_retention import MARKER, megatron_iter_dirs


__all__ = [
    "OPTIMIZER_LAYOUT",
    "build_toolkit_state",
    "ema_shadow_names",
    "refuse_protected_output",
    "toolkit_counters",
    "toolkit_state_by_name",
    "trainable_named",
    "write_toolkit_checkpoint",
]

OPTIMIZER_LAYOUT = "decay_nodecay_env"


def trainable_named(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    """The trainable parameters by checkpoint name, in the toolkit's order: ``named_parameters()`` with ``requires_grad``
    and a float dtype.

    It is the order of the EMA shadow and of a fresh optimizer's parameters.
    """
    return [
        (checkpoint_name(n), p) for n, p in model.named_parameters() if p.requires_grad and torch.is_floating_point(p)
    ]


def ema_shadow_names(model: torch.nn.Module) -> list[str]:
    """The checkpoint names of the EMA shadow, in its order: the trainable floating-point
    parameters of ``model.potential`` (the network only, no loss tensors), the set the EMA hook averages."""
    return [
        checkpoint_name(n)
        for n, p in model.potential.named_parameters()
        if p.requires_grad and torch.is_floating_point(p)
    ]


def toolkit_counters(*, iteration: int, consumed_packs: int, packs_per_rank_batch: int, world_size: int) -> dict:
    """The toolkit counters of a multi-process trainer position: ``step_count``, per-rank ``batch_count``, ``dp_world_size``.

    ``consumed_packs`` is the multi-process trainer's ``consumed_train_samples`` (one sample = one pack); one global sampler-batch is
    ``packs_per_rank_batch`` packs, so the run consumed ``consumed_packs / packs_per_rank_batch`` global batches,
    ``batch_count`` of them per rank at ``world_size`` ranks (the stream resumes at ``batch_count x dp_world_size``).
    Raises when either division is inexact.
    """
    if consumed_packs % packs_per_rank_batch:
        raise ValueError(
            f"consumed packs {consumed_packs} is not a multiple of {packs_per_rank_batch} packs per batch"
        )
    global_batches = consumed_packs // packs_per_rank_batch
    if global_batches % world_size:
        raise ValueError(f"{global_batches} global batches do not split over {world_size} ranks")
    return {
        "step_count": int(iteration),
        "batch_count": global_batches // world_size,
        "dp_world_size": int(world_size),
        "epoch_count": 0,
    }


def build_toolkit_state(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    *,
    exp_avg: Mapping[str, torch.Tensor],
    exp_avg_sq: Mapping[str, torch.Tensor],
    adam_step: int,
    ema_shadow: Mapping[str, torch.Tensor] | None,
    ema_num_updates: int,
    counters: Mapping[str, int],
    chi_config: Any,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """A toolkit single-file checkpoint state of ``model`` (which already holds the fp32 masters and buffers).

    ``opt`` and ``sched`` are the optimizer and LR schedule the toolkit trainer builds over ``model``'s trainable
    parameters (in :func:`trainable_named` order), so the groups, their hyper-parameters and the param order are what a
    resume rebuilds; each trainable parameter gets ``{step: adam_step, exp_avg, exp_avg_sq}`` by checkpoint name
    (``adam_step`` = the multi-process trainer FusedAdam's group step, which skipped steps leave below the iteration). The schedule is put at
    ``counters["step_count"]`` (the resume override semantics). ``hooks`` is empty (multi-process trainer persists no skipper state)
    and there is no ``rng``.
    """
    from torch.optim.optimizer import _get_scalar_dtype

    named = trainable_named(model)
    names = [n for n, _ in named]
    live = [p for g in opt.param_groups for p in g["params"]]
    if len(live) != len(named) or any(a is not b for a, (_, b) in zip(live, named, strict=True)):
        raise ValueError("opt does not hold the model's trainable parameters in trainable_named order")
    shadow_names = ema_shadow_names(model)
    for label, table, expected in (
        ("exp_avg", exp_avg, names),
        ("exp_avg_sq", exp_avg_sq, names),
        *((("ema_shadow", ema_shadow, shadow_names),) if ema_shadow is not None else ()),
    ):
        missing, extra = sorted(set(expected) - set(table)), sorted(set(table) - set(expected))
        if missing or extra:
            raise KeyError(f"{label}: names differ: missing {missing[:5]}, extra {extra[:5]}")
    step_tensor = torch.tensor(float(adam_step), dtype=_get_scalar_dtype())
    for name, p in named:
        m, v = exp_avg[name], exp_avg_sq[name]
        if tuple(m.shape) != tuple(p.shape) or tuple(v.shape) != tuple(p.shape):
            raise ValueError(f"{name}: moment shapes {tuple(m.shape)} / {tuple(v.shape)} != param {tuple(p.shape)}")
        opt.state[p] = {
            "step": step_tensor.clone(),
            "exp_avg": m.detach().to(torch.float32).contiguous().clone(),
            "exp_avg_sq": v.detach().to(torch.float32).contiguous().clone(),
        }
    iteration = int(counters["step_count"])
    # The resume-override semantics: the schedule at the iteration.
    sched.last_epoch = iteration
    for group, base_lr, fn in zip(opt.param_groups, sched.base_lrs, sched.lr_lambdas, strict=True):
        group["initial_lr"] = base_lr
        group["lr"] = base_lr * fn(iteration)
    sched._last_lr = [g["lr"] for g in opt.param_groups]  # noqa: SLF001
    record = optimizer_groups_record(opt, model)
    if record is None:
        raise ValueError("opt holds parameters that are not model parameters")
    potential, other = split_train_state({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()})
    state: dict[str, Any] = {
        **{k: int(v) for k, v in counters.items()},
        "model": potential,
        "loss_state": other,
        "optimizers": [opt.state_dict()],
        "schedulers": [sched.state_dict()],
        "hooks": {},
        "optimizer_layout": optimizer_layout_tag([g["kind"] for g in record]),
        "optimizer_groups": [record],
        "chi_config": chi_config.to_dict(),
        "provenance": dict(provenance),
    }
    if state["optimizer_layout"] != OPTIMIZER_LAYOUT:
        raise ValueError(f"optimizer layout {state['optimizer_layout']!r}, expected {OPTIMIZER_LAYOUT!r}")
    if ema_shadow is not None:
        state["ema_shadow"] = [
            ema_shadow[n].detach().to(torch.float32).cpu().contiguous().clone() for n in shadow_names
        ]
        state["ema_num_updates"] = int(ema_num_updates)
    return state


def toolkit_state_by_name(state: Mapping[str, Any], model: torch.nn.Module) -> dict[str, Any]:
    """The tensors of a toolkit single-file state by checkpoint name (the inverse converter's input).

    ``model`` is the train model of the state's ``chi_config`` (it supplies the order of the EMA shadow).
    Returns ``masters`` (the trainable params of the state), ``exp_avg`` / ``exp_avg_sq`` / ``adam_steps`` (the distinct
    per-parameter steps) from the consolidated optimizer state (indexed through ``optimizer_groups``), and
    ``ema_shadow`` / ``ema_num_updates`` when present.
    """
    if len(state["optimizers"]) != 1:
        raise ValueError(f"expected one optimizer, got {len(state['optimizers'])}")
    groups = (state.get("optimizer_groups") or [None])[0]
    if groups is None:
        raise ValueError("the state carries no optimizer_groups (an untagged checkpoint)")
    index_names = [n for g in groups for n in g["names"]]
    opt_state = state["optimizers"][0]["state"]
    names = [n for n, _ in trainable_named(model)]
    if sorted(index_names) != sorted(names):
        raise ValueError("optimizer_groups names differ from the model's trainable params")
    exp_avg, exp_avg_sq, steps = {}, {}, set()
    for i, name in enumerate(index_names):
        st = opt_state.get(i)
        if not st:
            raise KeyError(f"no optimizer state for {name} (index {i})")
        exp_avg[name], exp_avg_sq[name] = st["exp_avg"], st["exp_avg_sq"]
        steps.add(float(st["step"]))
    tensors = {**state["model"], **(state.get("loss_state") or {})}
    out: dict[str, Any] = {
        "masters": {n: tensors[n] for n in names},
        "exp_avg": exp_avg,
        "exp_avg_sq": exp_avg_sq,
        "adam_steps": sorted(steps),
    }
    if state.get("ema_shadow") is not None:
        shadow = list(state["ema_shadow"])
        shadow_names = ema_shadow_names(model)
        if len(shadow) != len(shadow_names):
            raise ValueError(f"ema_shadow has {len(shadow)} tensors for {len(shadow_names)} network params")
        out["ema_shadow"] = dict(zip(shadow_names, shadow, strict=True))
        out["ema_num_updates"] = int(state.get("ema_num_updates", 0))
    return out


def refuse_protected_output(out_dir: str | Path, protected: Sequence[str | Path]) -> None:
    """Raise when ``out_dir`` lies under a protected tree (a run dir, a frozen acceptance dir) or holds the multi-process trainer
    ``iter_*`` checkpoints: converters write only into fresh directories of their own."""
    out = Path(os.path.realpath(out_dir))
    for root in protected:
        if not root:
            continue
        r = Path(os.path.realpath(root))
        if out == r or r in out.parents:
            raise ValueError(f"refusing to write under the protected tree {r}: {out}")
    if megatron_iter_dirs(out):
        raise ValueError(f"refusing to write into {out}: it holds checkpoints of the other trainer")


def write_toolkit_checkpoint(out_dir: str | Path, state: Mapping[str, Any]) -> Path:
    """Write ``state`` as ``<out_dir>/iter_<step>/state.pt`` (atomic), then the marker (last, as the hook does)."""
    out = Path(out_dir)
    step = int(state["step_count"])
    iter_dir = out / f"iter_{step:07d}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    path = iter_dir / "state.pt"
    tmp = iter_dir / "state.pt.tmp"
    torch.save(dict(state), tmp)
    os.replace(tmp, path)
    (out / MARKER).write_text(f"{step}\n")
    return path
