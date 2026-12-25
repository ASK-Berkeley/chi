# SPDX-License-Identifier: Apache-2.0
"""Checkpoint save / resume for the toolkit trainer.

Custom rather than the toolkit's ``CheckpointHook``, which serializes through spec inference and does not fit a
:class:`~chi.trainers.toolkit.model.ChiTrainModel` (its network is built from a config, not from constructor arguments).

The toolkit trains under ``ddp`` or ``zero1`` sharding, so params and the EMA shadow are replicated. A save is one
``state.pt``: rank 0 gathers model + optimizer (+ EMA) into it (a ZeRO-1 optimizer is consolidated onto rank 0 first).

A ZeRO-1 run saves by default one optimizer slice per rank next to ``state.pt`` (``optim_rank*.pt``) and holds an empty
``optimizers`` list in ``state.pt``: such a checkpoint resumes only at the world size that wrote it, and the converters
that expect the full optimizer state in ``state.pt`` (the multi-process trainer interchange) need a checkpoint saved with
``zero1_slices=False``.

**Names.** The trained module is a ``ChiTrainModel``: its network is ``.potential``, so its parameter names read
``potential.<name>``. The checkpoint stores the network in the native layout of a Chi model: a save copies the trained
weights into ``chi_model.potential`` and writes that state under ``"model"`` (names without the prefix); the loss
tensors (``group_losses.*``) go under ``"loss_state"``; a restore is the reverse. Every name the file records (the
optimizer's groups, the adapter-only filter) is a checkpoint name with the prefix stripped
(:func:`~chi.trainers.shared.checkpoint_layout.checkpoint_name`).

Layout::

    <save_dir>/iter_{step:07d}/state.pt
    <save_dir>/latest_checkpointed_iteration.txt   # marker (written last)

Restore is strict: a full resume restores every saved per-parameter Adam state and refuses to continue with less; a
weights-only seed carries ``warm_start: True`` and restores no optimizer or scheduler state; a checkpoint directory of the other trainer
is refused.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from nvalchemi.hooks._context import TrainContext
from nvalchemi.training._stages import TrainingStage

from chi.export.serving_metadata import config_record, recall_source, remember_source

# the module, not its names: checkpoint_layout imports hooks._models, so either module may be imported first
from chi.trainers.shared import checkpoint_layout as _layout
from chi.trainers.shared.checkpoint_retention import (
    MARKER,
    megatron_iter_dirs,
    prune_old_checkpoints,
    refuse_megatron_dir,
)
from chi.trainers.shared.distributed import barrier, get_rank, get_world_size, is_initialized, unwrap_module
from chi.trainers.shared.param_groups import DECAY, GROUP_KEY
from chi.trainers.toolkit.hooks._models import trained_model


__all__ = ["CheckpointHook", "host_coordination_group", "latest_checkpoint_step", "restore_strategy_state"]

logger = logging.getLogger(__name__)


# Per-rank ZeRO-1 optimizer slices: ``<iter dir>/optim_rank00003.pt`` holds that rank's local optimizer state (the
# params it owns, keyed by the global parameter index of the consolidated layout) next to the rank-0 ``state.pt``.
_ZERO_SHARD = "optim_rank{rank:05d}.pt"
_ZERO_SHARD_GLOB = "optim_rank*.pt"
ZERO1_SLICES = "zero1_rank_shards"


_HOST_GROUP: Any = None


def host_coordination_group() -> Any:
    """A gloo process group for the small host-side coordination broadcasts (the wall-time end, the launch token).

    Keeps that traffic off the device group (no device buffers or fresh NCCL workspace for a first-time collective on a
    nearly full card). Created once, lazily, on every rank (the creation is collective, so every rank must call it at
    the same point); ``None`` when ``torch.distributed`` is not initialized.
    """
    global _HOST_GROUP
    if not is_initialized():
        return None
    if _HOST_GROUP is None:
        _HOST_GROUP = torch.distributed.new_group(backend="gloo")
    return _HOST_GROUP


def _is_zero_optimizer(opt: Any) -> bool:
    """True for ``ZeroRedundancyOptimizer`` (``consolidate_state_dict`` is its tell)."""
    return callable(getattr(opt, "consolidate_state_dict", None))


def _all_zero_optimizers(optimizers: list[Any]) -> bool:
    """Whether every optimizer is ZeRO-1 (and there is at least one); a mix of ZeRO-1 and plain optimizers raises."""
    zero = [_is_zero_optimizer(opt) for opt in optimizers]
    if any(zero) and not all(zero):
        raise ValueError("mixed ZeRO-1 and plain optimizers are not supported by the checkpoint")
    return bool(zero) and all(zero)


def _zero1_local_state_dict(opt: Any) -> dict[str, Any]:
    """This rank's slice of a ZeRO-1 optimizer's state, in the consolidated layout.

    ``ZeroRedundancyOptimizer.state_dict()`` is only valid after the collective ``consolidate_state_dict``, which
    broadcasts every rank's Adam moments to rank 0. This reads the LOCAL wrapped optimizer instead: ``state`` holds only
    the params this rank owns, keyed by the GLOBAL param index the consolidated dict uses, plus the global
    ``param_groups``. ``load_state_dict`` accepts exactly that on the owning rank (it skips indices it does not own and
    syncs ``param_groups`` globally), so a save is ``world`` parallel writes and no collective. A resume needs the same
    world size: each rank reads the slice it wrote.
    """
    # Base-class packing gives the global param_groups with integer param indices (ZeRO's own override is the
    # consolidation-gated one, and its exposed ``state`` is a stale copy of the last load).
    param_groups = torch.optim.Optimizer.state_dict(opt)["param_groups"]
    param_to_index = opt._param_to_index  # noqa: SLF001 -- the index the consolidated dict keys by
    local = opt.optim.state
    state: dict[int, Any] = {}
    for group in opt.optim.param_groups:
        for param in group["params"]:
            if param in local:
                state[param_to_index[param]] = {
                    k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in local[param].items()
                }
    return {"state": state, "param_groups": param_groups}


def _consolidate_zero_optimizers(optimizers: list[Any]) -> None:
    """Pull every ZeRO-1 rank's optimizer shard onto rank 0.

    ``ZeroRedundancyOptimizer.state_dict()`` returns the FULL state, but only on rank 0 and only after this collective;
    without it rank 0 raises, and any silent fallback would write a checkpoint whose Adam moments are missing for
    ``(world - 1) / world`` of the parameters. Collective, so it runs on every rank before the rank-0 gate.

    A no-op for plain optimizers.
    """
    for opt in optimizers:
        consolidate = getattr(opt, "consolidate_state_dict", None)
        if callable(consolidate):
            consolidate(to=0)


def _gather_optimizer_states(optimizers: list[Any]) -> list[dict[str, Any]]:
    """The optimizers' consolidated states (rank 0; other ranks hold none under ZeRO-1).

    The ZeRO-1 consolidation is collective, so all ranks must call.
    """
    _consolidate_zero_optimizers(optimizers)
    if get_rank() != 0 and any(_is_zero_optimizer(opt) for opt in optimizers):
        return []
    return [opt.state_dict() for opt in optimizers]


def _layout_record(optimizers: list[Any], model: torch.nn.Module) -> dict[str, Any]:
    """The checkpoint's ``optimizer_layout`` tag (first optimizer) and every optimizer's groups by checkpoint name."""
    groups = [_layout.optimizer_groups_record(opt, model) for opt in optimizers]
    kinds = [g["kind"] for g in groups[0]] if groups and groups[0] is not None else []
    tag = _layout.optimizer_layout_tag(kinds) if kinds and None not in kinds else None
    return {"optimizer_layout": tag, "optimizer_groups": groups}


def _same_layout(a: list[dict[str, Any]] | None, b: list[dict[str, Any]] | None) -> bool:
    """Same groups, same names in the same order; kinds equal where both sides know them."""
    if a is None or b is None or len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if x["names"] != y["names"]:
            return False
        if x["kind"] is not None and y["kind"] is not None and x["kind"] != y["kind"]:
            return False
    return True


def _remap_optimizer_state(
    opt: Any,
    saved_state: dict[Any, Any],
    saved_groups: list[dict[str, Any]],
    saved_layout: list[dict[str, Any]],
    live_layout: list[dict[str, Any]],
    *,
    owned: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    """The saved per-parameter state re-indexed onto the live groups BY NAME (consolidated layout).

    ``saved_state`` is keyed by the saved flat index (the saved groups' order); the result is keyed by the live flat
    index, as ``opt.load_state_dict`` expects. Group hyper-parameters follow the saved group of the same KIND; a kind
    the checkpoint lacks (a new group) keeps the live group's. A parameter the checkpoint has no state for starts fresh;
    a saved parameter the model no longer has raises. ``owned(param) -> bool`` keeps only those parameters' state
    (a ZeRO-1 rank's own).
    """
    saved_index = {}
    for i, name in enumerate(n for g in saved_layout for n in g["names"]):
        saved_index[name] = i
    live_names = {n for g in live_layout for n in g["names"]}
    gone = sorted(set(saved_index) - live_names)
    if gone:
        raise ValueError(f"checkpointed optimizer state holds parameters the model no longer has: {gone[:5]}")
    hyper_by_kind: dict[Any, dict[str, Any]] = {}
    for saved_group, lay in zip(saved_groups, saved_layout, strict=True):
        hyper_by_kind.setdefault(lay["kind"], {k: v for k, v in saved_group.items() if k != "params"})
    state: dict[int, Any] = {}
    groups: list[dict[str, Any]] = []
    flat = 0
    fresh: list[str] = []
    for gi, (live_group, lay) in enumerate(zip(opt.param_groups, live_layout, strict=True)):
        indices = []
        for p, name in zip(live_group["params"], lay["names"], strict=True):
            entry = saved_state.get(saved_index[name]) if name in saved_index else None
            if entry is None:
                fresh.append(name)
            elif owned is None or owned(p):
                exp_avg = entry.get("exp_avg")
                if exp_avg is not None and tuple(exp_avg.shape) != tuple(p.shape):
                    raise ValueError(
                        f"optimizer state of {name} has shape {tuple(exp_avg.shape)}, the parameter {tuple(p.shape)}; "
                        "checkpoint and model disagree."
                    )
                state[flat] = entry
            indices.append(flat)
            flat += 1
        if lay["kind"] is not None and lay["kind"] in hyper_by_kind:
            hyper = dict(hyper_by_kind[lay["kind"]])
        elif lay["kind"] is None and gi < len(saved_groups):  # untagged live optimizer: positional
            hyper = {k: v for k, v in saved_groups[gi].items() if k != "params"}
        else:  # a kind the checkpoint lacks (a new group): the live group's
            hyper = {k: v for k, v in live_group.items() if k != "params"}
        if lay["kind"] is not None:
            hyper[GROUP_KEY] = lay["kind"]
        groups.append({**hyper, "params": indices})
    if fresh:
        logger.warning(
            "optimizer state migration: %d parameter(s) start with fresh moments, e.g. %s", len(fresh), fresh[:3]
        )
    logger.info(
        "Migrated optimizer param groups %s -> %s (per-parameter state kept, by name).",
        [(g["kind"], len(g["names"])) for g in saved_layout],
        [(g["kind"], len(g["names"])) for g in live_layout],
    )
    return {"state": state, "param_groups": groups}


def _stamp_group_kinds(opt: Any, live_layout: list[dict[str, Any]] | None) -> None:
    """Re-tag the live groups after ``load_state_dict`` (which replaces each group dict with the saved one, so an untagged
    checkpoint would drop ``GROUP_KEY``)."""
    if live_layout is None:
        return
    for group, lay in zip(opt.param_groups, live_layout, strict=True):
        if lay["kind"] is not None:
            group[GROUP_KEY] = lay["kind"]
    if _is_zero_optimizer(opt):
        opt._sync_param_groups(opt.param_groups, opt.optim.param_groups)  # noqa: SLF001


def _flatten_hooks(hooks: list[Any]) -> list[Any]:
    """Flatten the hook list, expanding orchestrator hooks (``iter_hooks``) so callers see every leaf."""
    flat: list[Any] = []
    for hook in hooks:
        children = getattr(hook, "iter_hooks", None)
        if children is not None:
            flat.extend(children())
        else:
            flat.append(hook)
    return flat


def _named_stateful_hooks(hooks: list[Any]) -> dict[str, Any]:
    """Stable ``{ClassName}_{i}`` name -> hook for stateful hooks; per-class indices match construction order on
    save / load."""
    named: dict[str, Any] = {}
    counts: dict[str, int] = {}
    for hook in _flatten_hooks(hooks):
        if not (hasattr(hook, "state_dict") and hasattr(hook, "load_state_dict")):
            continue
        cls = type(hook).__name__
        idx = counts.get(cls, 0)
        counts[cls] = idx + 1
        named[f"{cls}_{idx}"] = hook
    return named


def _ema_of(ema_hook: Any | None) -> Any | None:
    """The shard-local EMA (``shadow``, ``num_updates``, ``reset_from_current()``) of an EMA hook, else ``None``."""
    return getattr(ema_hook, "ema", None) if ema_hook is not None else None


class CheckpointHook:
    """Checkpoint every ``step_interval`` optimizer steps, plus once at end of training (multi-process trainer semantics:
    ``AFTER_TRAINING`` persists the final step unless the cadence already did, keeping tail steps / sub-interval runs).

    Captures the unwrapped train model, optimizers, schedulers, strategy counters, checkpointable hooks (accumulation,
    spike-skip), the EMA shadow of ``ema_hook`` and the serialized ``chi_config``. The network is written through
    ``chi_model`` (see the module docstring); without it the train model's own ``potential`` state is written.
    ``chi_model`` may be a ``{student name: ChiModel}`` dict (a multi-student run): the checkpoint then holds one network
    state per student under its name (``"model": {name: state}``) and ``chi_config`` a ``{name: config dict}``.

    ZeRO-1 optimizers: with ``zero1_slices`` (default) every rank writes its own optimizer slice next to ``state.pt``
    (``optim_rank*.pt``; no collective, the resume needs the same world size); without it the shards consolidate onto
    rank 0 and ``state.pt`` holds the full optimizer state (resumable under another sharding; every checkpoint resumes
    only at the save-time DP world size, the data position being per rank). Plain optimizers always use
    the consolidated layout.
    Dataloader position = ``batch_count`` (PER-RANK) * ``dp_world_size`` (save-time DP world size) = the stream's GLOBAL
    ``start_global_batch`` offset.

    ``adapter_only`` (an adapter-only fine-tune): the checkpoint holds only the TRAINABLE tensors (adapter, new slot,
    their optimizer state and EMA); this dict (base path, hash, ...) is stored in it and the base is loaded from there on
    resume.
    """

    frequency = 1
    # stage=None -> dispatched via _runs_on_stage. AFTER_BATCH carries the cadence save (counters final; step_count
    # advanced only if the optimizer step ran); AFTER_TRAINING the end-of-run save.
    stage = None

    _STAGES = frozenset({TrainingStage.AFTER_BATCH, TrainingStage.AFTER_TRAINING})

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def __init__(
        self,
        save_dir: str | Path,
        *,
        step_interval: int,
        chi_config: Any | None = None,
        chi_model: Any | None = None,
        ema_hook: Any | None = None,
        rank: int = 0,
        keep_last_n: int | None = None,
        keep_every_n_iters: int | None = None,
        adapter_only: dict[str, Any] | None = None,
        zero1_slices: bool = True,
        strict_serving_metadata: bool = False,
    ) -> None:
        if step_interval < 1:
            raise ValueError(f"step_interval must be >= 1; got {step_interval}")
        if keep_last_n is not None and int(keep_last_n) < 1:
            raise ValueError(f"keep_last_n must be >= 1 or None; got {keep_last_n}")
        if keep_every_n_iters is not None and int(keep_every_n_iters) < 1:
            raise ValueError(f"keep_every_n_iters must be >= 1 or None; got {keep_every_n_iters}")
        self.save_dir = Path(save_dir)
        self.step_interval = int(step_interval)
        self.chi_config = chi_config
        self.chi_model = chi_model
        self.ema_hook = ema_hook
        self.rank = rank
        self.adapter_only = adapter_only
        self.zero1_slices = bool(zero1_slices)
        # the serving metadata of the run's source checkpoint (chi.export.serving_metadata): carried into every saved chi_config;
        # a drop is logged once per record (cached), or refuses the save when strict
        self.strict_serving_metadata = bool(strict_serving_metadata)
        self._config_cache: dict[Any, dict[str, Any]] = {}
        # None = keep every checkpoint. EMA sidecars are never pruned regardless.
        self.keep_last_n = int(keep_last_n) if keep_last_n is not None else None
        # With keep_last_n: also keep every iteration that is a multiple of this (a permanent ladder). Inert without
        # keep_last_n.
        self.keep_every_n_iters = int(keep_every_n_iters) if keep_every_n_iters is not None else None
        self._last_saved_step = -1

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        step = ctx.step_count
        if step == 0 or step == self._last_saved_step:
            return
        # Cadence gate is AFTER_BATCH only; AFTER_TRAINING saves the final step the cadence missed.
        if stage is not TrainingStage.AFTER_TRAINING and step % self.step_interval:
            return
        self.save_now(ctx, step)

    def save_now(self, ctx: TrainContext, step: int) -> bool:
        """The one save path: a full checkpoint at ``step`` (the interval and end-of-training saves, and a wall-time save
        off the interval). A step this hook already saved is skipped. Returns whether it saved. Collective: every rank
        calls it with the same ``step`` (at an optimizer-step boundary, so the accumulation window is empty).
        """
        if step == self._last_saved_step:
            return False
        self._last_saved_step = step
        # The ZeRO-1 consolidation is collective: every rank enters save(), only rank 0 writes the file.
        self.save(ctx, step)
        barrier()
        return True

    def _prune(self) -> None:
        """Drop all but the newest ``keep_last_n`` checkpoints, plus the ``keep_every_n_iters`` ladder (rank 0, post-save).

        Called after the MARKER write, the last act of a save, so the checkpoint being kept is already complete and
        visible, and a crash mid-save cannot leave the run with nothing. EMA sidecars are out of scope; see
        :mod:`chi.trainers.shared.checkpoint_retention`.
        """
        if self.keep_last_n is None or get_rank() != 0:
            return
        # Never prune a dir that holds iter_* checkpoints of the other trainer (the rmtree would take that run's checkpoints).
        prune_old_checkpoints(
            self.save_dir,
            self.keep_last_n,
            keep_every=self.keep_every_n_iters,
            log=logger.info,
            refuse_megatron=True,
        )

    def _model_tensors(self, model: torch.nn.Module) -> tuple[dict[str, Any], dict[str, Any]]:
        """(the network's tensors by native name, the other tensors by their own name) of the train model.

        With ``chi_model`` the trained weights are copied into ``chi_model.potential`` and that state is returned; with a
        ``{student name: ChiModel}`` dict the first element is ``{student name: network tensors}``. An adapter-only save takes the
        trainable tensors from the TRAIN network directly: the fine-tune structure (adapters, parametrized weights) is registered
        on the train network only, so ``chi_model.potential`` has no slot for them.
        """
        students = self.chi_model if isinstance(self.chi_model, Mapping) else None
        if students is not None:
            potential, other = _layout.split_student_state(model.state_dict(), list(students))
            if self.adapter_only is None:
                for name, holder in students.items():
                    holder.potential.load_state_dict(potential[name])
                    potential[name] = holder.potential.state_dict()
            else:
                trainable = {n for n, p in model.named_parameters() if p.requires_grad}
                potential = {
                    name: {k: v for k, v in sd.items() if _layout.student_potential_prefix(name) + k in trainable}
                    for name, sd in potential.items()
                }
                other = {k: v for k, v in other.items() if k in trainable}
            return potential, other
        potential, other = _layout.split_train_state(model.state_dict())
        if self.adapter_only is None and self.chi_model is not None:
            self.chi_model.potential.load_state_dict(potential)
            potential = self.chi_model.potential.state_dict()
        if self.adapter_only is not None:
            trainable = {_layout.checkpoint_name(n) for n, p in model.named_parameters() if p.requires_grad}
            potential = {k: v for k, v in potential.items() if k in trainable}
            other = {k: v for k, v in other.items() if k in trainable}
        return potential, other

    def _config_record(self, cfg: Any, source: Any, potential: Mapping[str, Any], *, key: Any) -> dict[str, Any]:
        """The config dict of one saved network: ``cfg`` with the serving metadata (presets, variants, isolated-atom references) of the run's
        source checkpoint carried over by name (:func:`chi.export.serving_metadata.carry_serving_metadata`). The saved variants are the
        source's whose tensors this save holds: the network's state only, so never a LoRA variant's ``variants.<name>.`` adapters; an
        adapter-only save references its base for the head rows of a head-only variant. Computed (and its drops logged) once per record."""
        if key not in self._config_cache:
            self._config_cache[key] = config_record(
                cfg,
                source,
                state_keys=potential.keys(),
                full_network=True,
                strict=self.strict_serving_metadata,
                log=logger.warning,
            )
        return copy.deepcopy(self._config_cache[key])

    def save(self, ctx: TrainContext, step: int) -> None:
        # A toolkit save never lands in a run directory of the other trainer (its iter_* would sit beside the multi-process trainer's, and the marker it
        # writes would point the multi-process trainer resume at a toolkit checkpoint). Checked on every rank alike.
        megatron = megatron_iter_dirs(self.save_dir)
        if megatron:
            raise RuntimeError(
                f"refusing to save a toolkit checkpoint into {self.save_dir}: it holds checkpoints of the other trainer "
                f"({[p.name for p in megatron[:3]]}). Point the checkpoint save dir at a toolkit directory."
            )
        model = unwrap_module(trained_model(ctx.models))
        ema = _ema_of(self.ema_hook)
        out_dir = self.save_dir / f"iter_{step:07d}"
        t0 = time.perf_counter()
        # Slices: every rank writes its own file (no collective). Else the ZeRO-1 consolidation is collective: run on
        # every rank before the rank gate.
        sliced = self.zero1_slices and _all_zero_optimizers(ctx.optimizers)
        if sliced:
            out_dir.mkdir(parents=True, exist_ok=True)
            shard = out_dir / _ZERO_SHARD.format(rank=get_rank())
            tmp_shard = shard.with_suffix(".pt.tmp")
            torch.save([_zero1_local_state_dict(opt) for opt in ctx.optimizers], tmp_shard)
            os.replace(tmp_shard, shard)
            opt_states: list[dict[str, Any]] = []
            # every slice is on disk before rank 0 writes state.pt and the marker (the last act of a save)
            barrier()
        else:
            opt_states = _gather_optimizer_states(ctx.optimizers)
        t1 = time.perf_counter()
        if self.rank != 0:
            return
        potential, other = self._model_tensors(model)
        out_dir.mkdir(parents=True, exist_ok=True)

        state: dict[str, Any] = {
            "step_count": step,
            "batch_count": ctx.batch_count,
            # PER-RANK; resume needs the save-time DP world size to recover the sampler's GLOBAL offset.
            "dp_world_size": get_world_size(),
            "epoch_count": ctx.epoch,
            "model": potential,
            "loss_state": other,
            "optimizers": opt_states,
            "schedulers": [sched.state_dict() if sched is not None else None for sched in ctx.lr_schedulers],
            "hooks": {
                name: hook.state_dict()
                for name, hook in _named_stateful_hooks(
                    list(ctx.workflow.hooks) if ctx.workflow is not None else []
                ).items()
            },
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            # "decay2" | "decay_nodecay_env" | ... + every group's parameter names: resume migrates by name.
            **_layout_record(ctx.optimizers, model),
        }
        if ema is not None:
            state["ema_shadow"] = [t.detach().cpu() for t in ema.shadow]
            state["ema_num_updates"] = ema.num_updates
        if sliced:
            state["optimizer_format"] = ZERO1_SLICES
        if isinstance(self.chi_config, Mapping):
            state["chi_config"] = {
                name: self._config_record(cfg, recall_source(model, name), potential[name], key=name)
                for name, cfg in self.chi_config.items()
            }
        elif self.chi_config is not None:
            state["chi_config"] = self._config_record(self.chi_config, recall_source(model), potential, key=None)
        if self.adapter_only is not None:
            state["adapter_only"] = dict(self.adapter_only)

        tmp = out_dir / "state.pt.tmp"
        torch.save(state, tmp)
        t2 = time.perf_counter()
        os.replace(tmp, out_dir / "state.pt")
        (self.save_dir / MARKER).write_text(f"{step}\n")
        logger.info(
            "Saved checkpoint at step %d -> %s (optimizer %.1fs, torch.save %.1fs, %.1f GB)",
            step,
            out_dir,
            t1 - t0,
            t2 - t1,
            (out_dir / "state.pt").stat().st_size / 1e9,
        )
        self._prune()


def latest_checkpoint_step(load_dir: str | Path) -> int | None:
    """Step number from the marker file, or ``None`` when absent."""
    marker = Path(load_dir) / MARKER
    if not marker.is_file():
        return None
    text = marker.read_text().strip()
    return int(text) if text.isdigit() else None


def _load_optimizer_state(
    opt: Any,
    opt_state: dict[str, Any],
    model: torch.nn.Module,
    *,
    saved_layout: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]] | None:
    """``opt.load_state_dict`` of a consolidated (integer-keyed) state, migrating the group layout by name.

    ``saved_layout`` is the checkpoint's own record (``optimizer_groups``). When it differs from the live layout (a
    group added, a parameter re-grouped) the per-parameter state is re-indexed onto the live groups by name
    (:func:`_remap_optimizer_state`). A checkpoint without a record loads positionally, and only when its group sizes
    equal the live ones. Works for plain optimizers and for a ZeRO-1 optimizer's consolidated state. Returns the saved
    layout (for the scheduler remap), ``None`` when unknown.
    """
    live_layout = _layout.optimizer_groups_record(opt, model)
    saved_groups = opt_state["param_groups"]
    if saved_layout is None:
        saved_sizes = [len(g["params"]) for g in saved_groups]
        live_sizes = [len(g["params"]) for g in opt.param_groups]
        if saved_sizes != live_sizes:
            raise ValueError(
                f"Checkpointed optimizer group sizes {saved_sizes} differ from the live optimizer's {live_sizes} and "
                "the checkpoint records no group layout (optimizer_groups); cannot migrate."
            )
    if saved_layout is None or live_layout is None or _same_layout(saved_layout, live_layout):
        opt.load_state_dict(opt_state)
    else:
        opt.load_state_dict(_remap_optimizer_state(opt, opt_state["state"], saved_groups, saved_layout, live_layout))
    _stamp_group_kinds(opt, live_layout)
    return saved_layout


def _load_zero1_slice(
    opt: Any,
    opt_state: dict[str, Any],
    model: torch.nn.Module,
    slice_dir: Path,
    index: int,
    *,
    saved_layout: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Load this rank's ZeRO-1 slice into ``opt`` (the slice is in the consolidated layout, see
    :func:`_zero1_local_state_dict`), migrating the group layout by name when the live groups differ from the saved ones.

    The ZeRO partition follows the groups, so after a regroup this rank's params may sit in any rank's slice: the saved
    state is gathered from every slice (memory-mapped) and this rank keeps its own. Returns the saved layout.
    """
    if not _is_zero_optimizer(opt):
        raise ValueError(
            "a ZeRO-1 rank-slice checkpoint needs training.toolkit.sharding=zero1 to resume "
            f"(got {type(opt).__name__}); only the consolidated format resumes under another sharding."
        )
    live_layout = _layout.optimizer_groups_record(opt, model)
    saved_groups = opt_state["param_groups"]
    if saved_layout is None:
        saved_sizes = [len(g["params"]) for g in saved_groups]
        live_sizes = [len(g["params"]) for g in opt.param_groups]
        if saved_sizes != live_sizes:
            raise ValueError(
                f"Checkpointed optimizer group sizes {saved_sizes} differ from the live optimizer's {live_sizes} and "
                "the checkpoint records no group layout (optimizer_groups); cannot migrate."
            )
    if saved_layout is None or live_layout is None or _same_layout(saved_layout, live_layout):
        opt.load_state_dict(opt_state)
    else:
        merged: dict[int, Any] = {}
        for path in sorted(slice_dir.glob(_ZERO_SHARD_GLOB)):
            other = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            merged.update({k: v for k, v in other[index]["state"].items() if v is not None})
        owner = opt._param_to_rank  # noqa: SLF001

        def owned(p: Any) -> bool:
            return owner[p] == opt.rank

        opt.load_state_dict(_remap_optimizer_state(opt, merged, saved_groups, saved_layout, live_layout, owned=owned))
    _stamp_group_kinds(opt, live_layout)
    return saved_layout


def _check_weight_decay(opts: list[Any], weight_decay: float | None, *, override: bool) -> None:
    """The CONFIG's weight decay holds at resume, as in the multi-process trainer.

    The decay group must carry the configured weight decay and every other group 0. A checkpoint whose groups disagree
    raises, unless ``override`` is set, in which case the config's value is written. Untagged groups are skipped.
    """
    if weight_decay is None:
        return
    for opt in opts:
        changed = False
        for group in opt.param_groups:
            kind = group.get(GROUP_KEY)
            if kind is None:
                continue
            want = float(weight_decay) if kind == DECAY else 0.0
            have = float(group.get("weight_decay", 0.0))
            if have == want:
                continue
            if not override:
                raise ValueError(
                    f"weight decay at resume: the checkpoint's {kind} group has weight_decay={have}, the config "
                    f"{want}. Set override_opt_param_scheduler=true to apply the config's value (multi-process trainer semantics), "
                    "or restore the config's weight decay."
                )
            group["weight_decay"] = want
            changed = True
            logger.info("override_opt_param_scheduler: %s group weight_decay %g -> %g", kind, have, want)
        if changed and _is_zero_optimizer(opt):
            opt._sync_param_groups(opt.param_groups, opt.optim.param_groups)  # noqa: SLF001


def _load_scheduler_state(
    sched: Any,
    opt: Any,
    sched_state: dict[str, Any],
    saved_layout: list[dict[str, Any]] | None,
) -> None:
    """``sched.load_state_dict``, with the per-group lists re-mapped by group kind after a layout migration.

    A group kind the checkpoint lacks keeps the fresh schedule's base LR and gets its LR at the restored step; the
    others keep the checkpoint's (``base_lrs`` carry a resume discount).
    """
    live_kinds = [g.get(GROUP_KEY) for g in opt.param_groups]
    saved_kinds = [g["kind"] for g in saved_layout] if saved_layout is not None else None
    base = list(sched_state.get("base_lrs", []))
    if saved_kinds is None or None in live_kinds or (saved_kinds == live_kinds and len(base) == len(live_kinds)):
        sched.load_state_dict(sched_state)
        return

    def remap(saved: list[Any], fresh: list[Any]) -> list[Any]:
        out = []
        for j, kind in enumerate(live_kinds):
            i = saved_kinds.index(kind) if kind in saved_kinds else None
            out.append(saved[i] if i is not None and i < len(saved) else fresh[j])
        return out

    state = dict(sched_state)
    state["base_lrs"] = remap(base, list(sched.base_lrs))
    state["_last_lr"] = remap(list(sched_state.get("_last_lr", base)), [g["lr"] for g in opt.param_groups])
    state["lr_lambdas"] = [None] * len(live_kinds)
    sched.load_state_dict(state)
    for j, kind in enumerate(live_kinds):
        if kind not in saved_kinds:
            group = opt.param_groups[j]
            group["initial_lr"] = sched.base_lrs[j]
            group["lr"] = sched.base_lrs[j] * sched.lr_lambdas[j](sched.last_epoch)
    sched._last_lr = [g["lr"] for g in opt.param_groups]  # noqa: SLF001
    if _is_zero_optimizer(opt):
        opt._sync_param_groups(opt.param_groups, opt.optim.param_groups)  # noqa: SLF001


def _optimizer_state_census(opt: Any) -> tuple[int, int, list[float]]:
    """``(params with Adam state, params, distinct Adam steps)`` of this rank's view of ``opt``.

    ZeRO-1 reads its local wrapped optimizer (the params this rank owns); everything else the optimizer itself.
    """
    inner = opt.optim if _is_zero_optimizer(opt) else opt
    params = [p for g in inner.param_groups for p in g["params"]]
    with_state, steps = 0, set()
    for p in params:
        st = inner.state.get(p)
        if st:
            with_state += 1
            if "step" in st:
                steps.add(float(st["step"]))
    return with_state, len(params), sorted(steps)


def _report_restored_optimizers(opts: list[Any], saved: list[Any] | None, *, warm_start: bool) -> None:
    """Log what the resume restored, and refuse a full resume that restored less than the checkpoint held.

    A full resume restores every saved per-parameter state (a consolidated state is checked entry for entry; under
    ZeRO-1 a rank holds only the params it owns, so it must restore SOME state wherever it has trainable params). A warm
    start restores none, by construction.
    """
    for i, opt in enumerate(opts):
        with_state, total, steps = _optimizer_state_census(opt)
        if warm_start:
            logger.info("Optimizer %d: warm start, fresh Adam state (%d params).", i, total)
            continue
        step_text = (
            "none" if not steps else (f"{steps[0]:.0f}" if len(steps) == 1 else f"{steps[0]:.0f}..{steps[-1]:.0f}")
        )
        logger.info(
            "Optimizer %d restored: %d / %d params with Adam state, Adam step %s.", i, with_state, total, step_text
        )
        saved_state = saved[i].get("state") if saved is not None and i < len(saved) else None
        if saved_state is not None and not _is_zero_optimizer(opt) and with_state != len(saved_state):
            raise RuntimeError(
                f"strict optimizer restore: the checkpoint holds state for {len(saved_state)} params of optimizer {i}, "
                f"{with_state} were restored."
            )
        if total and not with_state:
            raise RuntimeError(
                f"strict optimizer restore: optimizer {i} restored no Adam state for its {total} params. A weights-only "
                "checkpoint must say so (warm_start: True); a full resume must carry the optimizer."
            )


class _DeferredOptimizerRestore:
    """One-shot BEFORE_TRAINING hook loading deferred checkpoint state.

    Ordering: run() moves models to device, SETUP hooks (DDP wrap) run, fresh optimizers build over the final params;
    THIS hook loads at the first batch, before any forward / backward. Loading earlier pins optimizer state to
    pre-move CPU params.

    The weights are already loaded eagerly by :func:`restore_strategy_state`; this restores optimizer + scheduler +
    EMA shadow. ``has_ema_state=False`` resets the shadow to the restored weights.

    Stays registered all run so held state drops after applying.
    """

    frequency = 1
    stage = TrainingStage.BEFORE_TRAINING

    def __init__(
        self,
        opt_states: list[Any] | None,
        sched_states: list[Any] | None,
        lr_discount_factor: float = 1.0,
        *,
        override_opt_param_scheduler: bool = False,
        ema_hook: Any | None = None,
        ema_shadow: list[Any] | None = None,
        ema_num_updates: int = 0,
        has_ema_state: bool = False,
        saved_layouts: list[Any] | None = None,
        weight_decay: float | None = None,
        warm_start: bool = False,
        slice_dir: Path | None = None,
    ) -> None:
        self.opt_states = opt_states
        self.sched_states = sched_states
        self.lr_discount_factor = lr_discount_factor
        self.override_opt_param_scheduler = override_opt_param_scheduler
        self.ema_hook = ema_hook
        # has_ema_state is read by every rank from the same file, so the reset fires identically everywhere.
        self.ema_shadow = ema_shadow
        self.ema_num_updates = int(ema_num_updates)
        self.has_ema_state = has_ema_state
        # The checkpoint's optimizer groups by name (None = no record): resume migrates the per-parameter state onto a
        # different live layout by name.
        self.saved_layouts = saved_layouts
        # The config's weight decay must match the checkpoint's (or the override applies it); None skips the check.
        self.weight_decay = weight_decay
        # A weights-only seed restores no optimizer / scheduler state; everything else is strict.
        self.warm_start = bool(warm_start)
        # ZeRO-1 slices: the iteration dir holding ``optim_rank*.pt`` (each rank loads its own); ``opt_states`` is unused.
        self.slice_dir = slice_dir
        self._used_layouts: list[Any] = []
        self._done = False

    def _saved_layout(self, i: int) -> list[dict[str, Any]] | None:
        layouts = self.saved_layouts or []
        return layouts[i] if i < len(layouts) else None

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if self._done:
            return
        self._done = True
        model = unwrap_module(trained_model(ctx.models))
        if (
            not self.warm_start
            and self.slice_dir is None  # a slice checkpoint is counted per rank in ``_read_slices``
            and self.opt_states is not None
            and len(self.opt_states) != len(ctx.optimizers)
        ):
            # zip() below would silently restore a prefix
            raise ValueError(
                f"the checkpoint holds {len(self.opt_states)} optimizer state(s), the run builds "
                f"{len(ctx.optimizers)}; a full resume restores every optimizer."
            )
        saved_states = self.opt_states
        if self.slice_dir is not None:
            saved_states = self._read_slices(len(ctx.optimizers))
            self._used_layouts = [
                _load_zero1_slice(opt, opt_state, model, self.slice_dir, i, saved_layout=self._saved_layout(i))
                for i, (opt, opt_state) in enumerate(zip(ctx.optimizers, saved_states))
            ]
        else:
            self._used_layouts = [
                _load_optimizer_state(opt, opt_state, model, saved_layout=self._saved_layout(i))
                for i, (opt, opt_state) in enumerate(zip(ctx.optimizers, self.opt_states or []))
            ]
        _report_restored_optimizers(ctx.optimizers, saved_states, warm_start=self.warm_start)
        _check_weight_decay(ctx.optimizers, self.weight_decay, override=self.override_opt_param_scheduler)
        # EMA runs after model params restore so a reset re-seeds the shadow from the RESTORED weights.
        self._restore_ema()
        if self.override_opt_param_scheduler:
            for opt, sched in zip(ctx.optimizers, ctx.lr_schedulers):
                if sched is not None:
                    _override_scheduler(opt, sched, int(ctx.step_count))
        else:
            for i, (opt, sched, sched_state) in enumerate(
                zip(ctx.optimizers, ctx.lr_schedulers, self.sched_states or [])
            ):
                if sched is not None and sched_state is not None:
                    layout = self._used_layouts[i] if i < len(self._used_layouts) else self._saved_layout(i)
                    _load_scheduler_state(sched, opt, sched_state, layout)
        _apply_lr_discount(ctx.optimizers, ctx.lr_schedulers, self.lr_discount_factor)
        self.opt_states = None
        self.sched_states = None
        self.ema_shadow = None
        logger.info("Deferred optimizer/scheduler state restored.")

    def _read_slices(self, n_optimizers: int) -> list[dict[str, Any]]:
        """This rank's slice file of the checkpoint (one local state per optimizer)."""
        shard = self.slice_dir / _ZERO_SHARD.format(rank=get_rank())  # type: ignore[operator]
        if not shard.is_file():
            raise FileNotFoundError(
                f"{shard} is missing: a ZeRO-1 rank-slice checkpoint resumes only at the world size that wrote it "
                "(one optim_rank*.pt per rank)."
            )
        slices = torch.load(shard, map_location="cpu", weights_only=True)
        if len(slices) != n_optimizers:
            raise ValueError(f"{shard} holds {len(slices)} optimizer slice(s), the run builds {n_optimizers}.")
        return slices

    def _restore_ema(self) -> None:
        """Restore (or reset) the shard-local EMA shadow after model params load."""
        ema = _ema_of(self.ema_hook)
        if ema is None:
            return
        if not self.has_ema_state:
            ema.reset_from_current()  # EMA restarts from the restored weights
            return
        # Load the full (replicated) shadow directly.
        for dst, src in zip(ema.shadow, self.ema_shadow or [], strict=True):
            dst.copy_(src.to(dtype=dst.dtype, device=dst.device))
        ema.num_updates = self.ema_num_updates


def _override_scheduler(opt: Any, sched: Any, step: int) -> None:
    """The multi-process trainer ``--override-opt_param-scheduler``: ignore the checkpointed schedule, advance the freshly built one
    (current config) to the restored step.

    Resyncs each group's ``lr`` / ``initial_lr`` from the fresh schedule; else the old lr applies for the first
    resumed step (the toolkit steps schedulers only AFTER each optimizer step).
    """
    lambdas = getattr(sched, "lr_lambdas", None)
    if lambdas is None:
        raise NotImplementedError(
            f"override_opt_param_scheduler supports LambdaLR schedulers only; got {type(sched).__name__}."
        )
    sched.last_epoch = step
    for group, base_lr, fn in zip(opt.param_groups, sched.base_lrs, lambdas, strict=True):
        group["initial_lr"] = base_lr
        group["lr"] = base_lr * fn(step)
    # get_last_lr() on the first resumed step (before any scheduler.step()) reports the LR the optimizer applies
    sched._last_lr = [group["lr"] for group in opt.param_groups]
    logger.info("override_opt_param_scheduler: rebuilt LR schedule from current args at step %d.", step)


def _apply_lr_discount(opts: list[Any], scheds: list[Any], factor: float) -> None:
    if factor == 1.0:
        return
    for opt in opts:
        for group in opt.param_groups:
            group["lr"] *= factor
            if "initial_lr" in group:
                group["initial_lr"] *= factor
    # LambdaLR recomputes each group's lr from base_lrs every step(), so scaling only the param groups would be undone
    # next step.
    for sched in scheds:
        if sched is None or not hasattr(sched, "base_lrs"):
            continue
        sched.base_lrs = [lr * factor for lr in sched.base_lrs]
        if hasattr(sched, "eta_min"):
            sched.eta_min *= factor
    logger.info("Applied LR resume discount factor %.4g", factor)


def restore_strategy_state(
    strategy: Any,
    load_dir: str | Path,
    *,
    chi_model: Any | None = None,
    ema_hook: Any | None = None,
    lr_discount_factor: float = 1.0,
    override_opt_param_scheduler: bool = False,
    weight_decay: float | None = None,
) -> dict[str, Any]:
    """Restore a strategy (pre-``run``) from the newest checkpoint.

    Counters, hook state, RNG and the weights load immediately on every rank; optimizer, scheduler and EMA state load
    through a one-shot BEFORE_TRAINING hook after run() has moved / wrapped models and built optimizers (see
    :class:`_DeferredOptimizerRestore`). The weights are the reverse of a save: the checkpoint's network state loads
    into ``chi_model.potential`` (when given; strict) and is copied into the train model; without ``chi_model`` it loads
    straight into the train model's ``.potential`` (the saved names are network-relative). ``chi_model`` may be a
    ``{student name: ChiModel}`` dict for a checkpoint of a multi-student run. Without ``ema_hook`` the strategy's own
    ``LocalShardEMAHook`` (found by class name) is restored, if it has one.

    A ZeRO-1 slice checkpoint (``optimizer_format``) resumes only at the world size that wrote it: each rank loads its own
    slice, a different world size raises.

    Optimizer layout: the checkpoint's ``optimizer_groups`` is compared with the live groups and the per-parameter
    state migrates by name when they differ (see :func:`_load_optimizer_state`). ``weight_decay`` (the config's) is
    checked against the restored groups (see :func:`_check_weight_decay`); ``None`` skips the check.

    ``override_opt_param_scheduler`` mirrors the multi-process trainer's flag. ``epoch_step_count`` stays 0: the data stream applies the
    consumed-batch offset itself, so the strategy must not skip again.

    Returns only counters + ``dp_world_size`` (``None`` when the file lacks it) + ``warm_start`` (a weights-only seed)
    -- never the checkpoint, so callers cannot pin full state all run.
    """
    step = latest_checkpoint_step(load_dir)
    if step is None:
        raise FileNotFoundError(f"No {MARKER} under {load_dir}.")
    iter_dir = Path(load_dir) / f"iter_{step:07d}"
    # A checkpoint directory of the other trainer is not a toolkit checkpoint.
    refuse_megatron_dir(iter_dir)

    path = iter_dir / "state.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    dp_world_size = state.get("dp_world_size")
    # A weights-only seed (no optimizer / scheduler state, or the explicit marker): the caller re-applies its
    # build-time weight rules.
    slice_dir = None
    if state.get("optimizer_format") == ZERO1_SLICES:
        if dp_world_size is None or int(dp_world_size) != get_world_size():
            raise ValueError(
                f"{iter_dir} holds ZeRO-1 optimizer slices for world size {dp_world_size}; resuming at "
                f"{get_world_size()} is not possible (each rank reads the slice it wrote). Resume at the saved world "
                "size: every checkpoint resumes only there (the data position is per rank). zero1_slices=false saves "
                "the consolidated format, which also resumes under another training.toolkit.sharding."
            )
        slice_dir = iter_dir
        warm_start = False
    else:
        warm_start = _is_warm_start(state, path)
    adapter = state.get("adapter_only")
    train_model = unwrap_module(trained_model(strategy.models))
    _remember_saved_source(train_model, state.get("chi_config"))
    potential = state.pop("model")
    other = state.pop("loss_state", {})
    per_student = bool(potential) and all(isinstance(v, Mapping) for v in potential.values())

    def joined(net: Any) -> dict[str, Any]:
        return _layout.join_student_state(net, other) if per_student else _layout.join_train_state(net, other)

    if adapter is None:
        if chi_model is not None:
            holders = chi_model if per_student else {None: chi_model}
            for name, holder in holders.items():
                holder.potential.load_state_dict(potential[name] if per_student else potential)
            potential = (
                {name: holder.potential.state_dict() for name, holder in holders.items()}
                if per_student
                else chi_model.potential.state_dict()
            )
        train_model.load_state_dict(joined(potential))
    else:
        # an adapter-only checkpoint: the frozen weights are the BASE's, already loaded at build; only the trainable
        # tensors are in the file
        res = train_model.load_state_dict(joined(potential), strict=False)
        if res.unexpected_keys:
            raise KeyError(f"adapter-only checkpoint has keys the model lacks: {res.unexpected_keys[:5]}")
        logger.info(
            "adapter-only checkpoint: %d trainable tensors restored over the base %s",
            sum(len(v) for v in potential.values()) if per_student else len(potential) + len(other),
            adapter.get("base_checkpoint"),
        )
    if ema_hook is None:
        ema_hook = next(
            (h for h in _flatten_hooks(list(strategy.hooks)) if type(h).__name__ == "LocalShardEMAHook"), None
        )
    strategy.register_hook(
        _DeferredOptimizerRestore(
            [] if warm_start else state["optimizers"],
            [] if warm_start else state["schedulers"],
            lr_discount_factor,
            override_opt_param_scheduler=override_opt_param_scheduler,
            ema_hook=ema_hook,
            ema_shadow=state.get("ema_shadow"),
            ema_num_updates=int(state.get("ema_num_updates", 0)),
            has_ema_state="ema_shadow" in state,
            saved_layouts=state.get("optimizer_groups"),
            # A weights-only seed has no optimizer state to check.
            weight_decay=None if warm_start else weight_decay,
            warm_start=warm_start,
            slice_dir=slice_dir,
        )
    )
    _finish_restore(strategy, state, load_dir)

    return {
        "step_count": strategy.step_count,
        "batch_count": strategy.batch_count,
        "epoch_count": strategy.epoch_count,
        "dp_world_size": int(dp_world_size) if dp_world_size is not None else None,
        "warm_start": warm_start,
    }


def _remember_saved_source(train_model: Any, saved_config: Any) -> None:
    """The serving metadata a checkpoint saved is the source of the run that restores it (a resume saves the same record again; a
    weights-only seed passes its record on). Only a record that carries presets is remembered: otherwise the source the run was built
    from (init / fine-tune base) stays."""
    if not isinstance(saved_config, Mapping):
        return
    students = getattr(train_model, "students", None)
    if students is not None:
        for name, cfg in saved_config.items():
            if name in students and isinstance(cfg, Mapping) and cfg.get("presets"):
                remember_source(students[name], cfg)
    elif saved_config.get("presets"):
        remember_source(train_model, saved_config)


def _is_warm_start(state: dict[str, Any], path: Any) -> bool:
    """A weights-only seed: ``warm_start: True``, or the shape of a seed without the marker
    (``optimizers == [] and schedulers == []``, logged). Anything else is a full resume, restored strictly."""
    if bool(state.get("warm_start")):
        logger.info("Warm start from %s: weights only (warm_start marker); fresh optimizer and LR schedule.", path)
        return True
    if state.get("optimizers") == [] and state.get("schedulers") == []:
        logger.warning(
            "Warm start from %s: no optimizer / scheduler state and no warm_start marker; fresh optimizer and LR "
            "schedule.",
            path,
        )
        return True
    return False


def _finish_restore(strategy: Any, state: dict[str, Any], load_dir: Any) -> None:
    """Hook state, counters, RNG, and resume guards."""
    named = _named_stateful_hooks(list(strategy.hooks))
    for name, hook_state in (state.get("hooks") or {}).items():
        hook = named.get(name)
        if hook is None:
            logger.warning("Checkpoint hook state %r has no live hook; skipped.", name)
            continue
        hook.load_state_dict(hook_state)

    strategy.step_count = int(state["step_count"])
    strategy.batch_count = int(state["batch_count"])
    strategy.epoch_count = int(state.get("epoch_count", 0))
    strategy.epoch_step_count = 0

    # The restored step is a save multiple; under grad accumulation the first resumed batches leave step_count parked on
    # it. Seed the checkpoint hook's fired-at memo, else it overwrites the just-loaded iter_N with mid-accumulation
    # state.
    for hook in strategy.hooks:
        if isinstance(hook, CheckpointHook):
            hook._last_saved_step = strategy.step_count  # noqa: SLF001

    rng = state.get("rng") or {}
    if rng.get("torch") is not None:
        torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])

    logger.info(
        "Restored checkpoint step=%d batch_count=%d from %s",
        strategy.step_count,
        strategy.batch_count,
        load_dir,
    )
