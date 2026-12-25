# SPDX-License-Identifier: Apache-2.0
"""The Megatron-Core training entry point.

The script ``torchrun`` invokes: composes the Hydra config, translates it to Megatron ``pretrain()`` argv, and trains the Chi
network (:class:`chi.trainers.mcore.model.McoreChiModel`) under Megatron's data-parallel wrapper, optimizer and checkpointing.

    torchrun --standalone --nproc-per-node=1 -m chi.trainers.mcore.pretrain -c configs/chi/commonchem.yaml
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any


# Fail fast (before the heavy imports below) if not launched under torchrun.
if "RANK" not in os.environ and __name__ == "__main__":
    raise SystemExit(
        "chi.trainers.mcore.pretrain must be launched under torchrun.\n"
        "  Local:  torchrun --standalone --nproc-per-node=N -m chi.trainers.mcore.pretrain -c configs/chi/<name>.yaml"
    )

import torch
from hydra import compose, initialize_config_dir
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.training import get_args, get_timers, pretrain, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from omegaconf import DictConfig

from chi import startup
from chi.config.runconfig import (
    build_resolved_config,
    check_sampler_index_cache,
    check_site_paths,
    get_active_run_config,
    make_model_config,
    resolve_precision_env,
    resolve_routes,
    run_routes,
    set_active_run_config,
    validate_trainer_knobs,
)
from chi.config.torch_support import check_torch_version
from chi.trainers.mcore.configs import to_megatron_argv
from chi.trainers.mcore.distill import (
    ChiTeacherProvider,
    DistillConfig,
    distill_hidden_loss,
    select_packs,
    validate_distill_config,
)
from chi.trainers.mcore.mcore_logging import install_megatron_logging
from chi.trainers.mcore.mcore_patches import (
    _patch_distributed_optimizer_load_no_grad,
    _patch_dynamo_skip_fsdp_param_to_overrides,
    _patch_force_mcore_async_ckpt,
    _patch_model_parallel_stat_reduces,
    _patch_skip_wandb_checkpoint_artifacts,
    _patch_torch_norm_sharded_state_dict,
    patch_skip_prebuilt_dataset_helpers,
)
from chi.trainers.mcore.model import build_mcore_model
from chi.trainers.mcore.profiling import cpu_section, gpu_section, install_megatron_profiling
from chi.trainers.mcore.stream import ToolkitMicrobatchIterator
from chi.trainers.mcore.training_features import (
    collect_default_metric_tensors,
    install_megatron_training_features,
    set_last_batch,
)
from chi.trainers.shared.tf32 import apply_cublas_fp32_emulation, apply_tf32, apply_tf32_from_env


# Import-time default; main() re-applies it from training.precision.tf32 once the
# config is composed (still before any CUDA GEMM, which is what TE/cuBLAS need).
apply_tf32_from_env()


def _debug_cfg() -> Any:
    """``training.debug`` (diagnostics, all off by default): ``cuda_sync_debug`` (``warn`` / ``error``: every synchronising CUDA
    call warns / raises with its call site), ``sync_debug_from_step`` (the same, ``warn``, from that forward on), ``mem_trace``
    (a per-step memory line), ``pred_dump_dir`` / ``pred_dump_max`` / ``pred_dump_node_reps`` (parity probes: the first train
    microbatches' denormalised head outputs)."""
    return get_active_run_config().training.get("debug") or {}


def model_provider(
    pre_process: bool = True,
    post_process: bool = True,
    config: Any | None = None,
    pg_collection: Any | None = None,
    vp_stage: int | None = None,
) -> Any:
    del vp_stage
    if not (pre_process and post_process):
        raise ValueError("the Chi network trains as one pipeline stage")
    args = get_args()
    run_cfg = get_active_run_config()
    if config is None:
        config = core_transformer_config_from_args(args)
    dcfg = validate_distill_config(run_cfg)
    if dcfg.enabled:
        from chi.trainers.mcore.distill import write_distill_meta

        write_distill_meta(run_cfg.training.checkpoint.get("save"), dcfg)
    if dcfg.students and (dcfg.enabled or dcfg.export_teacher_hidden > 0):
        return _multi_student_provider(run_cfg, dcfg, config, pg_collection)
    _setup_distillation(run_cfg, post_process=post_process)
    device = torch.device("cuda", torch.cuda.current_device())
    with startup.stage("model build") as out:
        model, report = build_mcore_model(
            run_cfg,
            config,
            device=device,
            distill=_distill_projection_spec(),
            rank=int(os.environ.get("RANK", "0")),
            pg_collection=pg_collection,
        )
        out["detail"] = f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters"
    print_rank_0(
        f"Chi network under Megatron-Core: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters"
    )
    for line in report:
        print_rank_0(f"  training route: {line}")
    return model


def _multi_student_provider(run_cfg: DictConfig, dcfg: DistillConfig, config: Any, pg_collection: Any = None) -> Any:
    """N students in one model chunk (``training.hooks.distill.students``): each built from the run config with its shape
    overrides of the ``model`` block, with its own distillation projection and ONE shared teacher, composed into a
    ``MultiStudentModel``."""
    from chi.trainers.mcore.distill import resolve_student_init, student_run_cfg
    from chi.trainers.mcore.multi_student_model import MultiStudentModel
    from chi.trainers.toolkit.main import effective_init_from_checkpoint

    if dcfg.enabled:
        _setup_distillation(run_cfg, post_process=True)
    device = torch.device("cuda", torch.cuda.current_device())
    rank = int(os.environ.get("RANK", "0"))
    t_cfg = run_cfg.training
    init_map = effective_init_from_checkpoint(
        t_cfg.hooks.get("init_from_checkpoint"), t_cfg.checkpoint.get("load"), rank
    )
    sources = resolve_student_init(init_map) if init_map else {}
    students: dict[str, Any] = {}
    for name, overrides in dcfg.students:
        student, report = build_mcore_model(
            student_run_cfg(run_cfg, overrides),
            config,
            device=device,
            distill=_distill_projection_spec(dcfg),
            init_from=sources.get(name),
            rank=rank,
            pg_collection=pg_collection,
        )
        print_rank_0(
            f"student {name!r}: {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M parameters; routes {report}"
        )
        students[name] = student
    model = MultiStudentModel(students)
    model.pg_collection = pg_collection  # read by Megatron's train loop on the model chunk
    print_rank_0(f"multi-student: {model.parameter_counts()} parameters per student (+ shared teacher forward)")
    return model


class _DistillState:
    """Process-global distillation state (``training.hooks.distill``): the validated config, the teacher provider
    (a :class:`~chi.trainers.mcore.distill.TeacherProvider`; None when off or on a non-last pipeline stage) and the
    host-side generator of the pack selection."""

    cfg: DistillConfig = DistillConfig()
    provider: Any = None
    generator: torch.Generator | None = None


_DISTILL = _DistillState()


def _distill_projection_spec(dcfg: DistillConfig | None = None) -> dict[str, Any] | None:
    """The student's distillation projection (teacher hidden width, form, init), or None without distillation."""
    dcfg = _DISTILL.cfg if dcfg is None else dcfg
    hidden = int(_DISTILL.provider.hidden_size) if _DISTILL.provider is not None else int(dcfg.export_teacher_hidden)
    if hidden <= 0:
        return None
    return {"teacher_hidden": hidden, "form": dcfg.proj, "init": dcfg.proj_init}


def _setup_distillation(run_cfg: DictConfig, *, post_process: bool) -> None:
    """Online distillation: load the frozen teacher beside the student and check its dataset list against the student's.
    A no-op unless ``training.hooks.distill.enabled``."""
    cfg = validate_distill_config(run_cfg)
    _DISTILL.cfg = cfg
    if not cfg.enabled or not post_process or _DISTILL.provider is not None:
        return
    provider = ChiTeacherProvider.from_checkpoint(
        cfg.teacher_path,
        device=torch.device("cuda", torch.cuda.current_device()),
        high_precision=cfg.teacher_high_precision,  # the teacher's precision class, as the toolkit trainer loads it
        prefetch=cfg.teacher_prefetch,
    )
    provider.check_compatible(make_model_config(run_cfg, trainer="mcore"), dict(cfg.teacher_dataset_map))
    _DISTILL.provider = provider
    rank = int(os.environ.get("RANK", "0"))
    _DISTILL.generator = torch.Generator().manual_seed(20261106 + rank)
    print_rank_0(
        f"distillation: teacher {cfg.teacher_path} (hidden {provider.hidden_size}) -> student; coef={cfg.coef} "
        f"pack_fraction={cfg.pack_fraction} loss={cfg.loss} prefetch={provider.prefetch_enabled}"
    )


def train_valid_test_datasets_provider(
    train_val_test_num_samples: Any,
    vp_stage: int | None = None,
) -> tuple[Any, Any, Any]:
    del vp_stage
    run_cfg = get_active_run_config()

    order_list = list(run_cfg.data.dataset_order)
    if not order_list:
        raise ValueError("data.dataset_order is empty; declare at least one dataset.")

    # Reclaim this job's /dev/shm sampler-index segments on exit (idempotent; no-op
    # when the cache is disabled).
    if run_cfg.data.packing.get("index_cache_dir"):
        import atexit

        from chi.data.shared_index_store import cleanup_job_shm, staging_root_of

        atexit.register(cleanup_job_shm, staging_root_of(run_cfg))

    def _has_split(key: str) -> bool:
        mixture = run_cfg.data.get(key)
        return mixture is not None and mixture.get("sampling") is not None

    print_rank_0(
        f"building the external data iterators (datasets={order_list}, "
        f"requested samples={train_val_test_num_samples}) ..."
    )
    train_iter = ToolkitMicrobatchIterator(split="train")
    valid_iter = ToolkitMicrobatchIterator(split="valid") if _has_split("val") else None
    test_iter = ToolkitMicrobatchIterator(split="test") if _has_split("test") else None

    # full_validation: set eval_iters to one full pass over the capped val split.
    # Megatron consumes get_num_microbatches() microbatches per eval iter, so divide
    # the per-rank batch count by that (the raw count would re-scan the val set
    # num_microbatches times under grad accumulation).
    if valid_iter is not None and getattr(valid_iter, "exact_val", False):
        from megatron.core.num_microbatches_calculator import get_num_microbatches

        args = get_args()
        n_batches = valid_iter.num_eval_batches()
        nmb = max(1, int(get_num_microbatches()))
        args.eval_iters = max(1, (int(n_batches) + nmb - 1) // nmb)
        print_rank_0(
            f"full_validation: set eval_iters={args.eval_iters} "
            f"(one full pass = {n_batches} microbatches / {nmb} per eval step)"
        )

    # Per-dataset train-distribution weights for the train-comparable val loss.
    # Best-effort: a failure just disables the extra metric.
    manager = _feature_manager()
    if manager is not None and getattr(manager, "logger", None) is not None:
        try:
            from chi.trainers.mcore.val_weights import load_or_compute_train_weights

            weights = load_or_compute_train_weights(run_cfg, train_iter.dataset)
            manager.logger.set_train_weights(
                weights, num_datasets=len(run_cfg.data.dataset_order), dataset_names=list(run_cfg.data.dataset_order)
            )
            print_rank_0(f"train-weighted val loss: installed weights for {len(weights)} train datasets")
        except Exception as exc:  # weight setup must never break dataset build
            print_rank_0(f"train-weighted val loss disabled (weight setup failed: {exc!r})")

    return (train_iter, valid_iter, test_iter)


def _unwrap_model(model: Any) -> Any:
    """Peel Megatron/DDP/FSDP ``.module`` wrappers to reach the Chi module."""
    inner = model
    seen = set()
    while hasattr(inner, "module") and id(inner) not in seen:
        seen.add(id(inner))
        inner = inner.module
    return inner


def _feature_manager() -> Any | None:
    """Active training-feature manager (wandb logger + spike skipper + EMA), or None."""
    import megatron.training.training as training

    return getattr(training, "_chi_training_feature_manager", None)


_PRED_DUMP_COUNT = {"n": 0}


def _dp_mean_pairs(reduced: dict[str, Any]) -> dict[str, Any]:
    """The train losses as ``[value, 1]`` pairs, so Megatron's ``train_step`` all-reduces them over the data-parallel group.

    Megatron averages a 1-element loss over the microbatches of ONE rank (the logging rank prints its own value); a 2-element
    ``[sum, count]`` is summed over the microbatches, all-reduced over the data-parallel group and divided, once per step. The
    logged train loss is then the mean over every rank's microbatches, as the toolkit trainer logs it.
    """
    out: dict[str, Any] = {}
    for name, value in reduced.items():
        v = value.detach().float().reshape(())
        out[name] = torch.stack([v, torch.ones_like(v)])
    return out


def _maybe_dump_predictions(unwrapped: Any, predictions: Any, batch: Any) -> None:
    """``training.debug.pred_dump_dir`` (parity probes only, off by default): the first ``pred_dump_max`` (default 8) TRAIN
    microbatches of this rank write the denormalised head outputs to ``<dir>/rank<r>_mb<i>.pt`` (:mod:`chi.trainers.shared.pred_dump`;
    ``node_reps`` only with ``pred_dump_node_reps``). Host copies (syncs): the first microbatches only."""
    dbg = _debug_cfg()
    out_dir = str(dbg.get("pred_dump_dir", "") or "")
    if not out_dir or not unwrapped.training:
        return
    i = _PRED_DUMP_COUNT["n"]
    if i >= int(dbg.get("pred_dump_max", 8)):
        return
    _PRED_DUMP_COUNT["n"] = i + 1
    from chi.trainers.shared.pred_dump import dump_record

    with torch.no_grad():
        den = unwrapped.denormalize_predictions(predictions, batch)
        rec = dump_record(den, batch, node_reps=bool(dbg.get("pred_dump_node_reps", False)))
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    os.makedirs(out_dir, exist_ok=True)
    torch.save(rec, os.path.join(out_dir, f"rank{rank:03d}_mb{i:04d}.pt"))


def _multi_student_loss(
    composite: Any, predictions: dict[str, Any], batch: Any, teacher_out: Any
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The step loss of a ``MultiStudentModel``: every student's supervised losses + its hidden-matching term against the
    ONE shared teacher output, summed (parameters are disjoint, so each student gets exactly its own gradient). Loss and
    metric keys are namespaced ``<student>/...`` (logged as ``train/<student>/...``); the train total sums the students."""
    training = composite.training
    dcfg = _DISTILL.cfg
    manager = _feature_manager()
    reduced: dict[str, torch.Tensor] = {}
    total = None
    supervised_total = None
    eval_metrics: dict[str, torch.Tensor] = {}
    for name, student in composite.students.items():
        pred = predictions[name]
        with torch.profiler.record_function(f"student_sup_loss_{name}"):
            loss_dict = student.compute_loss(None, pred, batch)
        sup = sum(loss_dict.values())
        loss_i = sup
        for task, value in loss_dict.items():
            reduced[f"{name}/{task}"] = value.detach()
        if teacher_out is not None:
            pack_mask = (
                select_packs(batch.atom_mask.shape[0], dcfg.pack_fraction, _DISTILL.generator, batch.atom_mask.device)
                if training
                else None
            )
            with torch.profiler.record_function(f"student_distill_loss_{name}"):
                d_loss, d_cos, _ = distill_hidden_loss(
                    pred["distill_pred"],
                    teacher_out.hidden,
                    batch.atom_mask,
                    kind=dcfg.loss,
                    pack_mask=pack_mask,
                    eps=dcfg.eps,
                )
            d_term = dcfg.coef * d_loss
            reduced[f"{name}/distill_hidden"] = d_term.detach()
            if training:
                loss_i = loss_i + d_term
                if manager is not None:
                    one = torch.ones_like(d_cos)
                    # the plain variance-normalised MSE of EVERY configuration, whatever its training loss
                    with torch.no_grad():
                        plain, _, _ = distill_hidden_loss(
                            pred["distill_pred"],
                            teacher_out.hidden,
                            batch.atom_mask,
                            kind="mse",
                            pack_mask=pack_mask,
                            eps=dcfg.eps,
                        )
                    manager.logger.record_train_metrics(
                        {
                            f"{name}/distill_cos": torch.stack([d_cos, one]),
                            f"{name}/distill_mse": torch.stack([plain, one]),
                        }
                    )
        total = loss_i if total is None else total + loss_i
        supervised_total = sup if supervised_total is None else supervised_total + sup
        if manager is not None and training:
            log_interval = int(getattr(manager.args, "log_interval", 1) or 1)
            step = int(getattr(manager.args, "curr_iteration", getattr(manager.args, "iteration", 0)))
            if log_interval > 0 and step % log_interval == 0:
                with torch.no_grad():
                    metrics = collect_default_metric_tensors(student, pred, batch, allow_per_split=False)
                    manager.logger.record_train_metrics({f"{name}/{k}": v for k, v in metrics.items()})
        if not training:
            eval_metrics.update(
                {f"{name}/{k}": v for k, v in collect_default_metric_tensors(student, pred, batch).items()}
            )
    if manager is not None and training:
        manager.logger.record_microbatch(batch)
        if teacher_out is not None:
            ms = teacher_out.teacher_ms
            known = ms is not None
            one = torch.ones((), device=total.device)
            manager.logger.record_train_metrics(
                {"distill_teacher_ms": torch.stack([one * (float(ms) if known else 0.0), one if known else one * 0.0])}
            )
        ab = getattr(manager, "async_boundary", None)
        skipper = ab.skipper if ab is not None else None
        if skipper is not None and skipper.loss_factor is not None:
            manager.note_loss(total.detach())
    train_total = total if training else supervised_total
    reduced["loss"] = train_total.detach()
    if not training and manager is not None:
        manager.logger.record_eval_loss(float(supervised_total.detach()), batch)
    if training:
        reduced = _dp_mean_pairs(reduced)
    reduced.update(eval_metrics)
    return train_total, reduced


_LOOKAHEAD: dict[int, Any] = {}  # id(iterator) -> the batch pulled one step ahead for the teacher prefetch


def _next_batch(data_iterator: Any, model: Any) -> tuple[Any, Any]:
    """``(batch, upcoming)``: the next batch and, with ``distill.teacher_prefetch`` on a TRAINING step, the one after it
    (pulled early and handed out on the next call, so the teacher can run on a side stream one step ahead); else
    ``(next(it), None)``. A stream that ends just yields ``upcoming=None``."""
    prov = _DISTILL.provider
    if prov is None or not prov.prefetch_enabled or not getattr(_unwrap_model(model), "training", False):
        return next(data_iterator), None
    key = id(data_iterator)
    batch = _LOOKAHEAD.pop(key) if key in _LOOKAHEAD else next(data_iterator)
    try:
        upcoming = next(data_iterator)
    except StopIteration:
        return batch, None
    _LOOKAHEAD[key] = upcoming
    return batch, upcoming


_SYNC_DEBUG_CALLS = 0


def _maybe_sync_debug() -> None:
    """``training.debug.sync_debug_from_step`` (N > 0): from the N-th forward on, CUDA sync points warn (Python's default filter
    prints each unique call site once, with its stack): the host-sync audit of the step."""
    global _SYNC_DEBUG_CALLS
    start = int(_debug_cfg().get("sync_debug_from_step", 0) or 0)
    if start <= 0:
        return
    _SYNC_DEBUG_CALLS += 1
    if start == _SYNC_DEBUG_CALLS:
        torch.cuda.set_sync_debug_mode("warn")


def _mem_trace_step_boundary() -> None:
    """``training.debug.mem_trace``: per-step memory report at the start of every forward_step (the previous step's peak and
    what is still allocated), then reset the peak counter."""
    if bool(_debug_cfg().get("mem_trace", False)) and os.environ.get("RANK", "0") == "0":
        print(
            f"[mem] step boundary: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, previous step peak "
            f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB, "
            f"alloc retries {torch.cuda.memory_stats().get('num_alloc_retries', 0)}",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()


_FIRST_ITERATION: list[int] = []  # the iteration of the first training forward_step (empty until it runs)


def _startup_first_step(model: Any) -> None:
    """The start-up's last two lines (chi.startup): the first training step starts at its first forward_step, and is done
    when a forward_step of the next iteration runs. Validation forwards do not count."""
    if not getattr(_unwrap_model(model), "training", False):
        return
    iteration = int(getattr(get_args(), "curr_iteration", 0) or 0)
    if not _FIRST_ITERATION:
        _FIRST_ITERATION.append(iteration)
        startup.first_step_started()
    elif len(_FIRST_ITERATION) == 1 and iteration != _FIRST_ITERATION[0]:
        _FIRST_ITERATION.append(iteration)
        startup.first_step_done()


def forward_step(data_iterator: Any, model: Any) -> tuple[Any, Any]:
    _startup_first_step(model)
    _mem_trace_step_boundary()
    _maybe_sync_debug()
    timers = get_timers()
    timers("batch generator", log_level=2).start()
    with cpu_section("data_wait"):
        batch, upcoming = _next_batch(data_iterator, model)
    # Published so a spike kill can dump the batch that produced it (see
    # _dump_spike_diagnostics). One replaced reference; no accumulation.
    set_last_batch(batch)
    timers("batch generator").stop()

    # online distillation: the teacher's hidden states for this batch, before the student forward (synchronous v1)
    teacher_out = None
    if _DISTILL.provider is not None and parallel_state.is_pipeline_last_stage():
        with gpu_section("distill_teacher"):
            teacher_out = _DISTILL.provider.get(batch)
            if upcoming is not None:
                _DISTILL.provider.prefetch(upcoming)  # the next step's teacher overlaps this step's student

    with gpu_section("forward"):
        output = model(batch)

    if not parallel_state.is_pipeline_last_stage():
        return output, None

    def loss_func(predictions: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        unwrapped = _unwrap_model(model)
        if hasattr(unwrapped, "students"):
            return _multi_student_loss(unwrapped, predictions, batch, teacher_out)
        loss_dict = unwrapped.compute_loss(None, predictions, batch)
        total_loss = sum(loss_dict.values())
        distill_stats = None
        if teacher_out is not None:
            dcfg = _DISTILL.cfg
            pack_mask = (
                select_packs(batch.atom_mask.shape[0], dcfg.pack_fraction, _DISTILL.generator, batch.atom_mask.device)
                if unwrapped.training
                else None
            )
            d_loss, d_cos, _ = distill_hidden_loss(
                predictions["distill_pred"],
                teacher_out.hidden,
                batch.atom_mask,
                kind=dcfg.loss,
                pack_mask=pack_mask,
                eps=dcfg.eps,
            )
            d_term = dcfg.coef * d_loss
            loss_dict = {**loss_dict, "distill_hidden": d_term}
            with torch.no_grad():  # the plain variance-normalised MSE, whatever the training loss
                plain_mse, _, _ = distill_hidden_loss(
                    predictions["distill_pred"],
                    teacher_out.hidden,
                    batch.atom_mask,
                    kind="mse",
                    pack_mask=pack_mask,
                    eps=dcfg.eps,
                )
            distill_stats = (d_cos, teacher_out.teacher_ms, plain_mse)
            if unwrapped.training:
                total_loss = total_loss + d_term  # val keeps the supervised total (comparable with plain runs)
        reduced = {name: value.detach() for name, value in loss_dict.items()}
        reduced["loss"] = total_loss.detach()
        _maybe_dump_predictions(unwrapped, predictions, batch)

        manager = _feature_manager()
        if manager is not None and unwrapped.training:
            # Train only: throughput metrics travel via the logger side channel, not
            # loss_dict (which Megatron averages as losses); eval batches stay out.
            manager.logger.record_microbatch(batch)
            if distill_stats is not None:
                # train/distill_cos, train/distill_teacher_ms: [total, numel] accumulators on the device (no sync);
                # the teacher time is unknown until the first event pair completes -> numel 0 there (every rank
                # records both keys every step, so the DP reduce stays key-symmetric).
                d_cos, t_ms, d_mse = distill_stats
                one = torch.ones_like(d_cos)
                known = t_ms is not None
                manager.logger.record_train_metrics(
                    {
                        "distill_cos": torch.stack([d_cos, one]),
                        "distill_mse": torch.stack([d_mse, one]),
                        "distill_teacher_ms": torch.stack(
                            [d_cos.new_full((), float(t_ms) if known else 0.0), one if known else one * 0.0]
                        ),
                    }
                )
            # The device spike skipper of the async step boundary: its loss arm consumes the
            # on-device loss side channel.
            ab = getattr(manager, "async_boundary", None)
            skipper = ab.skipper if ab is not None else None
            if skipper is not None and skipper.loss_factor is not None:
                # Keep the loss on-device (no float()/.item()): a per-microbatch sync
                # stalls the hot path. Reduced on the device once per step (global_mean_loss).
                manager.note_loss(total_loss.detach())
            # Physical train metrics so train compares 1:1 with val. Gated to the flush
            # step to bound compute_metrics's host syncs; no_grad keeps it off the
            # graph. collect_* returns {} when hooks.metrics is off.
            log_interval = int(getattr(manager.args, "log_interval", 1) or 1)
            step = int(getattr(manager.args, "curr_iteration", getattr(manager.args, "iteration", 0)))
            if log_interval > 0 and step % log_interval == 0:
                with torch.no_grad():
                    # allow_per_split=False: TRAIN batches carry eval_group labels
                    # outside the per-split VAL grid; flipping per_split on here would
                    # emit an all-zero val-grid key set and drop train metrics.
                    manager.logger.record_train_metrics(
                        collect_default_metric_tensors(unwrapped, predictions, batch, allow_per_split=False)
                    )
        # Eval-only: per-task metrics ([total, numel]) flow through Megatron's eval
        # reduction (Σtotal/Σnumel), kept out of the train loss_dict. With
        # hooks.metrics.per_split on, keys come per eval group over the config-derived
        # grid (DP-symmetric; absent groups emit (0,0)).
        if not unwrapped.training:
            if manager is not None:
                manager.logger.record_eval_loss(float(total_loss.detach()), batch)
                manager.logger.eval_diag.record(unwrapped, predictions, batch)
            reduced.update(collect_default_metric_tensors(unwrapped, predictions, batch))
        else:
            reduced = _dp_mean_pairs(reduced)
        return total_loss, reduced

    return output, loss_func


def main() -> None:
    startup.mark_launch()
    check_torch_version(torch.__version__)
    # Hydra composes the config only (no @hydra.main); we own the entrypoint.
    parser = argparse.ArgumentParser(description="Chi Megatron-Core training worker (Hydra-composed config).")
    parser.add_argument(
        "-c",
        "--config",
        required=True,
        help="Path to the root config YAML (e.g. configs/chi/commonchem.yaml).",
    )
    args, overrides = parser.parse_known_args()

    # Compose from the root config's dir; leftover CLI tokens are Hydra overrides.
    config_path = Path(args.config).resolve()
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        cfg = compose(config_name=config_path.stem, overrides=overrides)

    # WORLD_SIZE (from torchrun) only derives global_batch_size.
    run_cfg = build_resolved_config(cfg, world_size=int(os.environ.get("WORLD_SIZE", "1")))
    set_active_run_config(run_cfg)
    # Knobs only the toolkit trainer reads, set to an active value, raise here instead of being ignored.
    check_site_paths(run_cfg)  # the dataset root and the run dir are set (cluster.data_path_full / cluster.run_dir)
    check_sampler_index_cache(run_cfg)  # warns when the sampler index is not cached on the shared filesystem
    validate_trainer_knobs(run_cfg, "mcore")
    validate_distill_config(run_cfg)  # fail before any CUDA / Megatron init

    # Before megatron touches CUDA: no cuBLAS/TE handle exists yet, so the driver
    # override apply_tf32 exports still lands.
    # (TF32 is refused in the high-precision class; cublas_emulate_fp32 is read at handle creation too)
    tf32_cfg, emulate_cfg = resolve_precision_env(run_cfg)
    tf32_on = apply_tf32(tf32_cfg)
    emulate_on = apply_cublas_fp32_emulation(emulate_cfg)
    if os.environ.get("RANK", "0") == "0":
        print(
            f"precision: policy={run_cfg.training.precision.policy} "
            f"bf16_backbone={run_routes(run_cfg)['bf16_backbone']} tf32={tf32_on} "
            f"cublas_emulate_fp32={emulate_on} (matmul={torch.get_float32_matmul_precision()}, "
            f"NVIDIA_TF32_OVERRIDE={os.environ.get('NVIDIA_TF32_OVERRIDE', '<unset>')})",
            flush=True,
        )

    # Megatron's parser reads argv; the network's knobs travel via the active config.
    sys.argv = [sys.argv[0], *to_megatron_argv(run_cfg)]

    # Sync audit (training.debug.cuda_sync_debug = warn | error): every synchronising CUDA call (item, nonzero, blocking
    # copies, ...) warns / raises with its Python call site. Diagnostic only; slows the run.
    sync_debug = str(_debug_cfg().get("cuda_sync_debug", "") or "")
    if sync_debug:
        torch.cuda.set_sync_debug_mode(sync_debug)
        if os.environ.get("RANK", "0") == "0":
            print(f"torch.cuda sync debug mode = {sync_debug!r}", flush=True)
    patch_skip_prebuilt_dataset_helpers()
    _patch_distributed_optimizer_load_no_grad()
    _patch_torch_norm_sharded_state_dict()
    _patch_dynamo_skip_fsdp_param_to_overrides()
    _patch_force_mcore_async_ckpt()
    _patch_model_parallel_stat_reduces()
    # Megatron logs a wandb "model" artifact after every checkpoint save; the public
    # artifact API can time out from compute nodes, so it is off unless asked for.
    try:
        _wandb_ckpt_artifacts = bool(get_active_run_config().training.logging.wandb.get("checkpoint_artifacts", False))
    except Exception:
        _wandb_ckpt_artifacts = False
    if not _wandb_ckpt_artifacts:
        _patch_skip_wandb_checkpoint_artifacts()
    install_megatron_training_features()
    install_megatron_logging()
    install_megatron_profiling()
    setattr(train_valid_test_datasets_provider, "is_distributed", True)
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=None,
        args_defaults={
            "tokenizer_type": "NullTokenizer",
            "vocab_size": 128,
            "dataloader_type": "external",
        },
    )
    from nvalchemi_models.models.chi.training import FusedImageLists

    # which image-list builder the run took (model.routes.fused_image_lists): calls kept on the torch reference per reason, per
    # rank (empty = every call on the kernel)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    print(f"rank {rank}: fused image lists fallbacks: {FusedImageLists.fallbacks()}", flush=True)
    if str(resolve_routes(run_cfg.model).get("fused_head_gemm", "off")) != "off":
        from nvalchemi_models.models.chi.training import FusedHeadGemm

        # the stacked-head GEMMs (model.routes.fused_head_gemm): products run per kernel, and calls kept on the torch reference
        # per reason, per rank
        print(
            f"rank {rank}: fused head gemm served: {FusedHeadGemm.served()}, fallbacks: {FusedHeadGemm.fallbacks()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
