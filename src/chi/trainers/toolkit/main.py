# SPDX-License-Identifier: Apache-2.0
"""Chi training entrypoint on the nvalchemi-toolkit ``TrainingStrategy``.

Trains a :class:`~nvalchemi_models.models.chi.ChiModel` network with the Hydra config tree and the ``chi.data`` datapath::

    python -m chi.trainers.toolkit.main -c configs/chi/<name>.yaml [hydra overrides...]
    torchrun --standalone --nproc-per-node 8 -m chi.trainers.toolkit.main -c configs/chi/<name>.yaml [hydra overrides...]

The model is built by :func:`chi.trainers.toolkit.model_build.build_train_model` and prepared for training by the model package's routes
(:func:`chi.trainers.toolkit.routes.training_routes`); the optimizer, hooks and the distillation / fine-tune / multi-student modes are the
sibling modules of :mod:`chi.trainers.toolkit`. Sample-based schedule knobs are converted to optimizer steps by the global batch size. The
``bf16-backbone-fp32-residual`` policy keeps fp32 master weights pre-rounded to bf16 (``round_weights_to_bf16_``).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from nvalchemi.training import OptimizerConfig, TrainingStage, TrainingStrategy, ValidationConfig
from nvalchemi.training.distributed import (
    distributed_device,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed,
)
from nvalchemi_models.models.chi.training import (
    FusedHeadGemm,
    FusedImageLists,
    FusedListAttentionRefused,
    prepare_for_training,
    round_weights_to_bf16_,
    set_torch_fallback_allowed,
)

from chi import startup
from chi.config.runconfig import (
    build_resolved_config,
    check_finetune_bf16_backbone,
    check_sampler_index_cache,
    check_site_paths,
    make_model_config,
    resolve_precision_env,
    set_active_run_config,
    validate_trainer_knobs,
)
from chi.config.torch_support import check_torch_version
from chi.finetune.init import init_from_checkpoint
from chi.trainers.logging.eval_diagnostics import EvalDiagnostics
from chi.trainers.shared.distributed import unwrap_module
from chi.trainers.shared.envelope_init import apply_envelope_init, hf_envelope_targets, read_envelope_init
from chi.trainers.shared.tf32 import apply_cublas_fp32_emulation, apply_tf32
from chi.trainers.toolkit.losses import build_stacked_loss_fn
from chi.trainers.toolkit.metrics import TrainMetricsRecorder, ValidationMetricsAccumulator, _is_padding_duplicate
from chi.trainers.toolkit.model_build import build_train_model
from chi.trainers.toolkit.optim import (
    AdamWDecayMatrixOnly,
    ZeRO1AdamWDecayMatrixOnly,
    configure_ddp_optimizer,
    decay_group_report,
    resolve_iteration_schedule,
    toolkit_optimizer_setup,
    zero1_bucket_view_kwargs,
)
from chi.trainers.toolkit.routes import routes_line, training_routes
from chi.trainers.toolkit.step_graph import disable as disable_step_graph
from chi.trainers.toolkit.step_graph import has_step_graph
from chi.trainers.toolkit.step_graph import shutdown as shutdown_step_graph
from chi.trainers.toolkit.stream import (
    CappedReiterable,
    ChiDataStream,
    CountedReiterable,
    data_parallel_info,
)
from chi.trainers.toolkit.training_fn import chi_training_fn, chi_validation_fn, make_capturing_training_fn


logger = logging.getLogger(__name__)

# training.toolkit.sharding. "ddp" and "zero1" both leave params and grads replicated and differ only in whether the optimizer
# STATE is partitioned, so they share the DDP wrapper (a gradient head's double backward cannot run under FSDP's one-shot
# reshard / reduce-scatter hooks).
_SHARDING_MODES = frozenset({"ddp", "zero1"})


def _init_distributed(timeout_min: float | None = None) -> tuple[int, int]:
    """Init torch.distributed from torchrun env; returns (world, rank).

    Pins the CUDA device here (not just in the DDP hook, which a world-size-1 run never registers).
    """
    if timeout_min:
        # the first compiled steps can take longer than NCCL's 10 min default on some rank (a cold backward compile) while the others
        # already wait in the gradient all-reduce: training.toolkit.pg_timeout_min lifts the watchdog
        from datetime import timedelta

        init_distributed(timeout=timedelta(minutes=float(timeout_min)))
    else:
        init_distributed()
    if torch.cuda.is_available():
        torch.cuda.set_device(get_local_rank())
    return get_world_size(), get_rank()


def _set_seeds(seed: int) -> None:
    """Seed every RNG family from ``job.seed``, IDENTICALLY on all ranks.

    No rank offset, on purpose: every replica must start from the same init (DDP broadcasts rank 0's parameters, but the EMA seed
    and any pre-wrap state are per-rank). Per-rank data decorrelation comes from the samplers.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _round_bf16_masters(model: torch.nn.Module, rank: int, *, when: str) -> int:
    """bf16-backbone-fp32-residual: a fresh run builds the bf16-storage weights in bf16 and its fp32 master is ``clone().float()``,
    so every master of those roles starts bf16-representable. ``round_weights_to_bf16_`` rounds the training network's fp32
    parameters the same way (the ``Bf16Backbone`` route must be applied first). Call it after the build and after a warm start
    (whose seed weights are fp32), never on a full resume. Logs the census line (rank 0); returns the bf16 numel."""
    bf16 = int(round_weights_to_bf16_(model.potential))
    if rank == 0:
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(
            "bf16 backbone (fp32 masters) compute census -- bf16 %.1fM, fp32 %.1fM (masters pre-rounded %s)",
            bf16 / 1e6,
            (total - bf16) / 1e6,
            when,
        )
    return bf16


def _prepare_network(
    train_model: Any, trainer_options: dict[str, Any], device: Any, rank: int, *, eval_only: bool
) -> None:
    """Apply the training routes of the run to ``train_model.potential`` (``prepare_for_training``) and log the reports.

    Gradient heads on CUDA train only on the list-attention kernels: :func:`training_routes` raises where the run config does not ask
    for them, and a kernel refusal (``FusedListAttention(mode="kernel")``) is turned into an error naming the cause. An ``eval_only``
    pass runs no backward, so it takes the routes of a non-CUDA device (no kernel requirement, no step graph).
    """
    route_device = "cpu" if eval_only else device
    routes = training_routes(
        trainer_options,
        direct_forces=bool(train_model.config.direct_forces),
        device=route_device,
        linear_gemm_impl=getattr(train_model.config, "linear_gemm_impl", None),
    )
    try:
        lines = prepare_for_training(train_model.potential, routes)
    except FusedListAttentionRefused as exc:
        raise ValueError(
            "gradient heads train on CUDA only through the list-attention kernels, and the kernel line refused this model or "
            f"device: {exc}"
        ) from exc
    if rank == 0:
        for line in [routes_line(trainer_options), *lines]:
            logger.info("%s", line)


def _attach_distill_projection(distill: Any, train_model: Any) -> None:
    """Give a student the projection of the hidden-matching distillation term (``distill_proj``; in place)."""
    from chi.distill.distill import attach_distill_projection

    attach_distill_projection(distill, train_model)


def _maybe_apply_envelope_init(
    t_cfg: Any, model: torch.nn.Module, iteration: int, rank: int, *, loaded: bool = False
) -> int:
    """``training.hooks.envelope_init.from``: the converged geometry-envelope values of the JSON, written at iteration 0 of a fresh
    run (or on a resume with ``force_on_resume``). A run that loaded weights (a resume, or a warm start from a checkpoint at step 0)
    keeps its trained envelopes. Applied before the EMA seeds (SETUP), so the shadow starts from the written values. Returns the
    number of tensors written."""
    cfg = t_cfg.hooks.get("envelope_init") if t_cfg.get("hooks") is not None else None
    src = cfg.get("from") if cfg else None
    if not src:
        return 0
    if (loaded or iteration != 0) and not bool(cfg.get("force_on_resume", False)):
        return 0  # loaded weights keep their trained envelopes
    applied = apply_envelope_init(read_envelope_init(src), hf_envelope_targets(unwrap_module(model).potential))
    if rank == 0:
        logger.info(
            "envelope_init: applied %d envelope tensors from %s (%s).",
            applied,
            src,
            "from-scratch init @ iter 0" if iteration == 0 else f"FORCED on resume @ iter {iteration}",
        )
    return applied


def _apply_finetune(model: Any, run_cfg: Any, ft_cfg: Any, rank: int) -> bool:
    """``training.finetune`` on the built train model (base load, PEFT, freeze; ``chi.finetune.finetune``). Returns True for a
    ``fit_refs`` job (the new slot's per-element references fitted by least squares on the train mix and written): main exits."""
    from chi.finetune.finetune import FinetuneSettings, apply_finetune

    apply_finetune(model, model.config, FinetuneSettings.from_cfg(ft_cfg), rank=rank)
    fit_cfg = ft_cfg.get("fit_refs")
    if fit_cfg is None or not fit_cfg.get("out"):
        return False
    from chi.finetune.finetune import fit_element_refs

    stats = fit_element_refs(
        model, run_cfg, model.config, out_dir=str(fit_cfg.out), max_frames=int(fit_cfg.get("max_frames", 60000)),
        device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    )  # fmt: skip
    for d, fit_stat in stats.items():
        logger.info("fit_refs %s: %s", d, fit_stat)
    return True


def _sharding_mode(t_cfg: Any) -> str:
    """``training.toolkit.sharding`` (``ddp`` | ``zero1``), validated: every reader goes through here, so a typo'd mode raises before anything is
    built instead of training silently unsharded."""
    sharding = str((t_cfg.get("toolkit") or {}).get("sharding", "ddp") or "ddp")
    if sharding not in _SHARDING_MODES:
        raise ValueError(f"Unknown training.toolkit.sharding={sharding!r}; expected one of {sorted(_SHARDING_MODES)}.")
    return sharding


def _resume_global_batch_offset(state: dict[str, Any], num_replicas: int) -> int:
    """Consumed GLOBAL sampler-batches from the restored strategy counters.

    ``batch_count`` is PER-RANK while ``ToolkitBatchSampler.start_global_batch`` is
    GLOBAL, so consumed-global = per-rank count × the DP world size AT SAVE TIME.

    Args:
        state: Counters returned by ``restore_strategy_state``.
        num_replicas: Current DP world size.

    Raises:
        RuntimeError: Checkpoint saved at a different DP world size — the restored
            per-rank ``batch_count`` would be re-saved against the NEW world size,
            mis-skipping the stream on the next resume.
    """
    batch_count = int(state["batch_count"])
    saved_world = state.get("dp_world_size")
    if saved_world is None:
        # Pre-dp_world_size checkpoint: assume save-time == today's world size
        # (exact for W=1 and same-size resumes).
        if num_replicas > 1:
            logger.warning(
                "Checkpoint has no dp_world_size (older save format); assuming it "
                "was written at the current DP world size %d. If it was not, the "
                "train-stream resume offset is wrong.",
                num_replicas,
            )
        saved_world = num_replicas
    elif int(saved_world) != num_replicas:
        raise RuntimeError(
            f"Checkpoint was saved at DP world size {int(saved_world)} but this "
            f"run has {num_replicas}. The strategy's batch_count is per-rank, so "
            "checkpoints written after such a resume would mis-skip the train "
            "stream. Resume at the save-time world size."
        )
    return batch_count * int(saved_world)


class _EvalOnlyDone(Exception):
    """Raised by ``_EvalOnlyHook`` once the validation pass ran (``training.schedule.eval_only``)."""


class _EvalOnlyHook:
    """BEFORE_TRAINING: one ``strategy.validate()`` at the restored step, then stop before the first update."""

    frequency = 1
    stage = TrainingStage.BEFORE_TRAINING

    def __init__(self, strategy: Any) -> None:
        self.strategy = strategy

    def __call__(self, ctx: Any, stage: Any) -> None:
        self.strategy.validate()
        raise _EvalOnlyDone


class _EvalDiagRecorder:
    """Adapt shared ``EvalDiagnostics.record`` to the toolkit ``batch_callback``.

    Captures the bare model for slot routing + denorm. Skips wrap-padding duplicate
    batches — safe because ``record`` is per-batch with no collective (the DP
    gather runs once at AFTER_VALIDATION).
    """

    def __init__(self, model: Any, diag: Any) -> None:
        self.model = model
        self.diag = diag

    def __call__(self, *, batch: Any, predictions: Any, **kwargs: Any) -> None:
        if _is_padding_duplicate(batch):
            return
        self.diag.record(self.model, predictions, batch)


def _compose_batch_callbacks(*callbacks: Any) -> Any | None:
    """One ``batch_callback`` from the optional per-batch accumulators."""
    active = [cb for cb in callbacks if cb is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def composed(**kwargs: Any) -> None:
        for cb in active:
            cb(**kwargs)

    return composed


class _EvalOnlyDone(Exception):
    """Raised by ``_EvalOnlyHook`` once the validation pass ran (``training.schedule.eval_only``)."""


class _EvalOnlyHook:
    """BEFORE_TRAINING: one ``strategy.validate()`` at the restored step, then stop before the first update."""

    frequency = 1
    stage = TrainingStage.BEFORE_TRAINING

    def __init__(self, strategy: Any) -> None:
        self.strategy = strategy

    def __call__(self, ctx: Any, stage: Any) -> None:
        self.strategy.validate()
        raise _EvalOnlyDone


class _EvalDiagRecorder:
    """Adapt shared ``EvalDiagnostics.record`` to the toolkit ``batch_callback``.

    Captures the bare model for slot routing + denorm. Skips wrap-padding duplicate batches: safe because ``record`` is per-batch
    with no collective (the DP gather runs once at AFTER_VALIDATION).
    """

    def __init__(self, model: Any, diag: Any) -> None:
        self.model = model
        self.diag = diag

    def __call__(self, *, batch: Any, predictions: Any, **kwargs: Any) -> None:
        if _is_padding_duplicate(batch):
            return
        self.diag.record(self.model, predictions, batch)


def _compose_batch_callbacks(*callbacks: Any) -> Any | None:
    """One ``batch_callback`` from the optional per-batch accumulators."""
    active = [cb for cb in callbacks if cb is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def composed(**kwargs: Any) -> None:
        for cb in active:
            cb(**kwargs)

    return composed


def _build_validation_config(
    run_cfg: Any,
    train_iters: int,
    model_config: Any,
    val_metrics: Any | None,
    eval_diag_recorder: Any | None = None,
    ema_hook: Any | None = None,
) -> ValidationConfig | None:
    """Validation from ``training.schedule``.

    ``val_metrics`` runs per validation batch as the toolkit's ``batch_callback``. EMA-weighted validation (``hooks.ema.disable_eval=false``
    with EMA on) swaps the shard-local shadow in via the wrapped ``validation_fn``;
    the toolkit's ``use_ema``/``inference_model`` path is unused (``LocalShardEMA``
    has no separate module), so ``use_ema="never"``.
    """
    schedule = run_cfg.training.schedule
    eval_interval = int(schedule.get("eval_interval", 0) or 0)
    eval_iters = int(schedule.get("eval_iters", 0) or 0)
    full_validation = bool(schedule.get("full_validation", False))
    eval_only = bool(schedule.get("eval_only", False))
    if not eval_only and (eval_interval <= 0 or eval_interval > train_iters):
        return None
    if not full_validation and eval_iters <= 0:
        return None
    if not full_validation:
        # Capped validation reads only the unshuffled head of the FIRST val mixture
        # entry (mixture weights inert), so reject a multi-entry capped mixture
        # loudly rather than silently evaluate one dataset.
        val_mixture = run_cfg.data.get("val")
        val_sampling = val_mixture.get("sampling") if val_mixture is not None else None
        val_entries = list(val_sampling.get("entries") or []) if val_sampling is not None else []
        if len(val_entries) > 1:
            datasets = [str(e.get("dataset")) for e in val_entries]
            raise ValueError(
                "Capped validation (training.schedule.full_validation=false with "
                f"eval_iters={eval_iters}) reads only the unshuffled head of the "
                f"first val mixture entry, so the multi-entry val mixture {datasets} "
                "would silently evaluate a single dataset and ignore the mixture "
                "weights. Set training.schedule.full_validation=true to evaluate "
                "every val split, or reduce data.val.sampling.entries to one dataset."
            )
    val_loader = ChiDataStream(run_cfg, split="val", model_config=model_config).one_epoch_dataloader()
    if not full_validation:
        val_loader = CappedReiterable(val_loader, eval_iters)
    if eval_only:
        val_loader = CountedReiterable(val_loader, tag="eval-only")
    disable_eval = bool(run_cfg.training.hooks.ema.get("disable_eval", False))
    validation_fn = chi_validation_fn
    if ema_hook is not None and not disable_eval:
        # Swap the EMA shadow in for the eval window; the hook's AFTER_VALIDATION
        # handler restores the training weights.
        from chi.trainers.toolkit.hooks.ema_hook import wrap_validation_fn_with_ema

        validation_fn = wrap_validation_fn_with_ema(chi_validation_fn, ema_hook)
    return ValidationConfig(
        validation_data=val_loader,
        every_n_steps=max(1, eval_interval),
        validation_fn=validation_fn,
        batch_callback=_compose_batch_callbacks(val_metrics, eval_diag_recorder),
        use_ema="never",
    )


def warm_start(
    model: Any, init_from: Any, *, multi_student: bool, distill: bool, rank: int = 0
) -> list[tuple[str | None, str, bool]]:
    """``training.hooks.init_from_checkpoint``: a fresh run from native checkpoints' weights (the master pre-round of the trainer keeps
    an already-rounded checkpoint). Multi-student: a ``{name: checkpoint}`` map or a directory with ``students.json``. A distillation
    student's hidden-matching projection rides beside its checkpoint (``distill_proj.safetensors``) and is loaded with it, as in the
    Megatron-Core build: a gradient distillation warm start carries the direct student's projection. Returns ``[(student, checkpoint, projection loaded)]``."""
    from chi.distill.distill import load_distill_proj, resolve_student_init

    if multi_student:
        sources = resolve_student_init(init_from)
        targets = [(n, s, sources[n]) for n, s in model.students.items()]
    else:
        targets = [(None, model, str(init_from))]
    done = []
    for sname, target, src in targets:
        init_from_checkpoint(target, src, extra_missing_ok=("distill_proj.",) if distill else (), rank=rank)
        proj = bool(distill and load_distill_proj(target, src))
        if rank == 0:
            logger.info(
                "init_from_checkpoint%s: weights from %s; distillation projection %s",
                f"[{sname}]" if sname else "",
                src,
                ("loaded" if proj else "not found (fresh)") if distill else "n/a",
            )
        done.append((sname, src, proj))
    return done


def effective_init_from_checkpoint(init_from_checkpoint: Any, load: Any, rank: int = 0) -> Any:
    """``training.hooks.init_from_checkpoint`` is a FRESH-start knob: a resume chain passes the same command line to every segment and the
    launcher adds ``training.checkpoint.load`` once a checkpoint exists, so with both set the checkpoint wins and the warm start is
    ignored (logged). Returns the path to load, or ``None``."""
    if init_from_checkpoint and load:
        if rank == 0:
            logger.info(
                "training.hooks.init_from_checkpoint=%s ignored: resuming from training.checkpoint.load=%s",
                init_from_checkpoint,
                load,
            )
        return None
    return init_from_checkpoint or None


def main() -> None:
    # force=True: imports may already have attached a root handler, making basicConfig a no-op and dropping INFO lines.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    startup.mark_launch()
    check_torch_version(torch.__version__)
    # training keeps the torch reference for a kernel this GPU lacks (warned once); inference never does
    set_torch_fallback_allowed(True)
    parser = argparse.ArgumentParser(description="Chi toolkit-trainer entrypoint (Hydra-composed config).")
    parser.add_argument("-c", "--config", required=True, help="Root config YAML.")
    args, overrides = parser.parse_known_args()

    config_path = Path(args.config).resolve()
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        cfg = compose(config_name=config_path.stem, overrides=overrides)

    world_size, rank = _init_distributed((cfg.get("training", {}).get("toolkit", {}) or {}).get("pg_timeout_min"))
    run_cfg = build_resolved_config(cfg, world_size=world_size)
    if run_cfg.data.packing.get("index_cache_dir"):
        # Reclaim this job's /dev/shm sampler-index segments at exit (idempotent).
        import atexit

        from chi.data.shared_index_store import cleanup_job_shm, staging_root_of

        atexit.register(cleanup_job_shm, staging_root_of(run_cfg))
    set_active_run_config(run_cfg)
    t_cfg = run_cfg.training
    # training.distill.teacher_export: distillation on the toolkit DistillationStrategy (chi.distill.distill)
    distill_cfg = t_cfg.get("distill")
    distill_on = bool(distill_cfg and distill_cfg.get("teacher_export"))
    # training.distill.on_policy: the toolkit's on-policy segment loop (the student's own dynamics generate the frames the teacher
    # labels; chi.distill.on_policy). No dataset stream: the structures come from the block.
    on_policy_cfg = distill_cfg.get("on_policy") if distill_on else None
    if distill_cfg is not None and distill_cfg.get("on_policy") is not None and not distill_on:
        raise ValueError(
            "training.distill.on_policy needs training.distill.teacher_export (the teacher that labels the frames)"
        )
    on_policy_settings = None
    if on_policy_cfg is not None:
        from chi.distill.on_policy import parse_on_policy

        on_policy_settings = parse_on_policy(on_policy_cfg, world_size=world_size)
        if t_cfg.hooks.get("distill") is not None and bool(t_cfg.hooks.distill.get("enabled", False)):
            raise ValueError(
                "training.distill.on_policy is not combinable with the hidden-state distillation (training.hooks.distill)"
            )
    # Knobs only the multi-process trainer reads, set to an active value, raise instead of being ignored.
    check_site_paths(run_cfg)  # the dataset root and the run dir are set (cluster.data_path_full / cluster.run_dir)
    check_sampler_index_cache(run_cfg)  # warns when the sampler index is not cached on the shared filesystem
    validate_trainer_knobs(run_cfg, "toolkit")
    # A sample-based (multi-process trainer) schedule in optimizer steps, by the global batch.
    train_iters, opt_cfg = resolve_iteration_schedule(t_cfg)
    # Seed before anything stochastic: model init + hook construction must be post-seed.
    _set_seeds(int(run_cfg.job.seed))

    device = distributed_device(None, "cpu")
    if rank == 0:
        logger.info("strategy device: %s (cuda available: %s)", device, torch.cuda.is_available())

    # Before the first GEMM. TF32 is refused on the high-precision line; the cuBLAS bf16x9 emulation of its fp32 remainder is
    # read when the cuBLAS handle is created, so here.
    tf32_cfg, emulate_cfg = resolve_precision_env(run_cfg)
    tf32_on = apply_tf32(tf32_cfg)
    emulate_on = apply_cublas_fp32_emulation(emulate_cfg)
    # SDPA's cuDNN backend can fail at eval time where the venv's torch and the system cuDNN differ (a sublibrary version
    # mismatch under no_grad); the training path never selects it. training.toolkit.enable_cudnn_sdp: true re-enables it.
    if not bool((t_cfg.get("toolkit") or {}).get("enable_cudnn_sdp", False)) and torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
    if rank == 0:
        logger.info("precision: policy=%s tf32=%s cublas_emulate_fp32=%s", t_cfg.precision.policy, tf32_on, emulate_on)

    # Online distillation (training.distill, shared with the multi-process trainer): the single student's shape overrides apply to the
    # run config and the frozen teacher loads BEFORE the student is built (kernel switches are process-global, the last model
    # built wins).
    from chi.distill.distill import (
        ToolkitDistillation,
        apply_student_shape,
        distill_loss_tasks,
        validate_distill_config,
    )
    from chi.distill.multi_student import iter_students

    run_cfg = apply_student_shape(run_cfg, validate_distill_config(run_cfg))
    t_cfg = run_cfg.training
    _sharding_mode(t_cfg)  # a mistyped training.toolkit.sharding raises before anything is built
    # Validates training.precision.policy before the (potentially huge) model builds.
    model_config = make_model_config(run_cfg)
    check_finetune_bf16_backbone(run_cfg, bool(model_config["routes"]["bf16_backbone"]))
    hooks_distill = validate_distill_config(run_cfg)
    with (
        startup.stage("teacher load", str(hooks_distill.teacher_path))
        if hooks_distill.enabled
        else contextlib.nullcontext()
    ):
        distill = ToolkitDistillation.setup(
            run_cfg,
            model_config,
            torch.device(device) if torch.device(device).type == "cuda" else torch.device("cuda", 0),
        )
    if distill is not None:
        from chi.trainers.toolkit.training_fn import set_validation_zero_losses

        set_validation_zero_losses(
            distill_loss_tasks(distill.cfg)
        )  # validation has no teacher: the hidden terms are 0 there
    for key in ("pair_diff", "teacher_consistency"):
        if t_cfg.get(key):
            raise ValueError(f"training.{key} is not part of this trainer")
    eval_only = bool(t_cfg.schedule.get("eval_only", False))
    student_specs = distill.cfg.students if distill is not None else ()
    chi_model: Any
    with startup.stage("model build") as build_out:
        if len(student_specs) > 1:
            # multi-student distillation: N students in ONE module, one teacher forward per batch
            from chi.distill.distill import student_run_cfg
            from chi.distill.multi_student import ToolkitMultiStudent

            # training.toolkit.sharding=ddp: checked with the config (validate_trainer_knobs)
            students, chi_model, student_options = {}, {}, {}
            for name, student_overrides in student_specs:
                students[name], chi_model[name], student_options[name] = build_train_model(
                    student_run_cfg(run_cfg, student_overrides), device=device
                )
                _attach_distill_projection(distill, students[name])
            model = ToolkitMultiStudent(students)
            trainer_options = next(iter(student_options.values()))
        else:
            model, chi_model, trainer_options = build_train_model(run_cfg, device=device)
            if distill is not None:
                _attach_distill_projection(distill, model)
        build_out["detail"] = f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters"
    init_from_ckpt = effective_init_from_checkpoint(
        t_cfg.hooks.get("init_from_checkpoint"), t_cfg.checkpoint.get("load"), rank
    )
    if init_from_ckpt:
        with startup.stage("checkpoint load", f"initial weights from {init_from_ckpt}"):
            warm_start(
                model, init_from_ckpt, multi_student=len(student_specs) > 1, distill=distill is not None, rank=rank
            )
    ft_cfg = t_cfg.get("finetune")
    if ft_cfg is not None and ft_cfg.get("enabled", False):
        # training.finetune: PEFT of a finished gradient model at a NEW level of theory (LoRA on the decoder linears + a new
        # head slot, everything else frozen; chi.finetune.finetune). Not combinable with init_from_checkpoint (the base IS the init).
        if init_from_ckpt:
            raise ValueError(
                "training.finetune and training.hooks.init_from_checkpoint both set: the finetune base is the init"
            )
        if distill is not None or len(student_specs) > 1:
            raise ValueError("training.finetune is not combinable with distillation / multi-student training")
        with startup.stage("fine-tune setup", "the base model and the new head"):
            fit_refs_job = _apply_finetune(model, run_cfg, ft_cfg, rank)
        if fit_refs_job:
            return  # a fit_refs job: the references are written
    # the model package's training routes (precision line, fused kernels, double backward, compiled force vjp, step graph)
    for sname, student in iter_students(model):
        _prepare_network(student, trainer_options, device, rank, eval_only=eval_only)
    bf16_backbone = bool(trainer_options.get("routes", {}).get("bf16_backbone"))
    if bf16_backbone:
        for sname, student in iter_students(model):
            _round_bf16_masters(student, rank, when="at build" + (f" [{sname}]" if sname else ""))
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        logger.info("Chi network built: %.1fM params", n_params / 1e6)

    # ZeRO-1 only pays off with someone to shard against, and ZeroRedundancyOptimizer needs an initialized process group; at
    # world size 1 it would be pure overhead.
    sharding = _sharding_mode(t_cfg)
    zero1 = sharding == "zero1" and get_world_size() > 1
    if sharding == "zero1" and not zero1:
        logger.info("training.toolkit.sharding=zero1 at world size 1: using the plain optimizer.")

    # Dynamo's DDPOptimizer splits a compiled graph at DDP bucket boundaries; the compiled steps cannot take the split
    # (see ``configure_ddp_optimizer``: the vjp split's functorch wrappers, the bf16x6 head's autograd function).
    compiled = has_step_graph(model)
    why = configure_ddp_optimizer(
        compiled=compiled,
        vjp_compile=bool(trainer_options.get("routes", {}).get("compiled_force_vjp"))
        and not bool(model.config.direct_forces),
        world_size=get_world_size(),
    )
    if why:
        logger.info("Compiled step under DDP (%s): disabled Dynamo's DDPOptimizer.", why)
    # training.optimizer.wd_policy: the name-based rule for norm gains / embedding tables / biases; the default policy leaves
    # AdamWDecayMatrixOnly's shape + no_weight_decay() rule. training.hooks.lr_warmup_envelope: the geometry-envelope params get
    # their own group and a step-keyed envelope LR. One LambdaLR factor per optimizer group ([decay, no-decay, envelope]).
    setup = toolkit_optimizer_setup(model, t_cfg)
    weight_decay, wd_policy, envelope = setup["weight_decay"], setup["wd_policy"], setup["envelope"]
    decay_groups, kinds, lr_lambdas = setup["groups"], setup["kinds"], setup["lr_lambdas"]
    logger.info(
        "Weight decay %g, policy norms=%s embeddings=%s biases=%s -> %s",
        weight_decay,
        wd_policy.norms,
        wd_policy.embeddings,
        wd_policy.biases,
        decay_group_report(model, decay_groups),
    )
    if envelope is not None:
        logger.info(
            "Envelope LR group (%s): peak %g, floor %g, %s; %s",
            "present" if "envelope" in kinds else "INERT: no envelope parameters",
            envelope.peak_lr,
            envelope.min_lr,
            envelope.curve,
            f"schedule train_iters={train_iters} warmup={opt_cfg.get('lr_warmup_iters')} "
            f"decay={opt_cfg.get('lr_decay_iters')}",
        )
    optimizer_kwargs, bucket_view_off = zero1_bucket_view_kwargs(
        setup["optimizer_kwargs"], zero1=zero1, compiled=compiled
    )
    if bucket_view_off:
        logger.warning(
            "training.toolkit.sharding=zero1 with a compiled step: ZeRO-1 parameters_as_bucket_view forced OFF "
            "(misaligned bucket-view parameter pointers crash a compiled step across ranks)."
        )
    optimizer_configs = [
        OptimizerConfig(
            optimizer_cls=ZeRO1AdamWDecayMatrixOnly if zero1 else AdamWDecayMatrixOnly,
            # Bare model (not a DDP wrapper): resolves no_weight_decay() exemptions at build time.
            optimizer_kwargs=optimizer_kwargs,
            scheduler_cls=torch.optim.lr_scheduler.LambdaLR,
            scheduler_kwargs={"lr_lambda": lr_lambdas},
        )
    ]

    loss_fn = build_stacked_loss_fn(model, extra_tasks=distill_loss_tasks(distill.cfg) if distill is not None else ())
    # Gradient accumulation keeps .grad across microbatches: the step graph's pool tensors would be overwritten by the next replay.
    accum = int(t_cfg.batch.get("num_microbatches", 1) or 1)
    if accum > 1:
        for _, student in iter_students(model):
            disable_step_graph(
                student, f"gradient accumulation (num_microbatches={accum}) keeps .grad across microbatches"
            )
    # The metric accumulators are built before the hooks so the wandb hook (their only drain site) gets them. Gated on BOTH knobs:
    # without wandb they would accumulate with no reader. training.logging.val_log.enabled: the validation curve to the log /
    # <save_dir>/val_curve.jsonl without wandb (the val-log hook).
    val_log_cfg = t_cfg.logging.get("val_log") or {}
    val_log_on = bool(val_log_cfg.get("enabled", False)) and not t_cfg.logging.wandb.enabled
    val_metrics = (
        ValidationMetricsAccumulator(model)
        if t_cfg.hooks.metrics.enabled and (t_cfg.logging.wandb.enabled or val_log_on) and not distill_on
        else None
    )
    # Physical train metrics: same gating as val_metrics; fed by the capturing training_fn, drained by the wandb hook on log steps.
    train_metrics = (
        TrainMetricsRecorder(model)
        if t_cfg.hooks.metrics.enabled and t_cfg.logging.wandb.enabled and not distill_on
        else None
    )
    # Eval-time diagnostics (momentum conservation + error-vs-property media), wandb-gated like the accumulators above.
    eval_diag = (
        EvalDiagnostics(bins=int(t_cfg.logging.get("eval_diagnostics_bins", 8) or 8))
        if bool(t_cfg.logging.get("eval_diagnostics", False)) and t_cfg.logging.wandb.enabled
        else None
    )
    # every hook of the run: updates, logging, EMA, DDP, checkpoints, wall-time save, val log, compile cache, trace
    from chi.trainers.toolkit.hooks import build_hooks

    hooks = build_hooks(
        run_cfg,
        model,
        chi_model,
        loss_fn=loss_fn,
        val_metrics=val_metrics,
        train_metrics=train_metrics,
        eval_diag=eval_diag,
        device=device,
    )
    eval_diag_recorder = _EvalDiagRecorder(model, eval_diag) if eval_diag is not None else None
    ema_hook = next((h for h in hooks if type(h).__name__ == "LocalShardEMAHook"), None)
    # Distillation validates offline against the teacher; the stock validation stream carries DFT labels.
    validation_config = (
        None
        if distill_on
        else _build_validation_config(
            run_cfg, train_iters, model_config, val_metrics, eval_diag_recorder, ema_hook=ema_hook
        )
    )

    if distill_on:
        from chi.distill.distill import (
            describe_precision_classes,
            load_teacher,
            mixture_datasets,
            switches_snapshot,
            teacher_label_strategy,
        )

        with startup.stage("teacher load", str(distill_cfg.teacher_export)):
            teacher = load_teacher(
                str(distill_cfg.teacher_export),
                device=device,
                high_precision=bool(distill_cfg.get("teacher_high_precision", False)),
                preset=distill_cfg.get("teacher_preset"),
                dense_periodic=distill_cfg.get("teacher_dense_periodic"),
                wrapper=dict(distill_cfg.get("wrapper") or {}) or None,
                dataset_names=sorted(set(run_cfg.data.dataset_order)),
                required_datasets=mixture_datasets(run_cfg),
            )
        logger.info("switches after the student build + the teacher build: %s", switches_snapshot())
        logger.info(describe_precision_classes(model.config, teacher))
        on_policy_kwargs: dict[str, Any] = {}
        if on_policy_cfg is not None:
            from chi.distill.on_policy import build_on_policy

            on_policy, reference_dataset, _, on_policy_signals, progress = build_on_policy(
                on_policy_settings,
                model,
                teacher.raw(),  # the scorer translates its structures' ids itself; the strategy's teacher translates the datapath's
                device=device,
                workdir=str(t_cfg.checkpoint.get("save") or "."),
                rank=rank,
                world_size=world_size,
                resuming=bool(t_cfg.checkpoint.get("load")),
            )
            on_policy_kwargs = {"on_policy": on_policy, "reference_dataset": reference_dataset}
            hooks = [*hooks, progress.hook()]
        strategy = teacher_label_strategy(
            model,
            teacher,
            optimizer_configs=optimizer_configs,
            loss_fn=loss_fn,
            distill_cfg=distill_cfg,
            device=device,
            teacher_signals=on_policy_signals if on_policy_cfg is not None else None,
            num_steps=train_iters,
            hooks=hooks,
            **on_policy_kwargs,
        )
        if on_policy_cfg is not None:
            progress.strategy = strategy
    else:
        strategy = TrainingStrategy(
            models=model,
            optimizer_configs=optimizer_configs,
            loss_fn=loss_fn,
            training_fn=(
                distill.training_fn(train_metrics)
                if distill is not None
                else (make_capturing_training_fn(train_metrics) if train_metrics is not None else chi_training_fn)
            ),
            devices=[device],
            num_steps=train_iters,
            hooks=hooks,
            validation_config=validation_config,
        )

    # Resume: restore weights/optimizer/counters first, then offset the train stream by consumed GLOBAL sampler-batches (the
    # strategy doesn't re-skip: restore zeroed epoch_step_count).
    ckpt_cfg = t_cfg.checkpoint
    start_global_batch = 0
    load_dir = ckpt_cfg.get("load")
    if load_dir:
        from chi.trainers.toolkit.hooks.checkpoint import restore_strategy_state

        resume_cfg = t_cfg.hooks.resume
        with startup.stage("checkpoint load", f"resume from {load_dir}"):
            state = restore_strategy_state(
                strategy,
                load_dir,
                lr_discount_factor=float(resume_cfg.get("lr_discount_factor", 1.0) or 1.0),
                override_opt_param_scheduler=bool(resume_cfg.get("override_opt_param_scheduler", False)),
                # the config's weight decay holds at resume (a mismatch raises without the override)
                weight_decay=weight_decay,
            )
        num_replicas, _ = data_parallel_info()
        start_global_batch = _resume_global_batch_offset(state, num_replicas)
        clock = setup["clock"]
        if clock is not None:
            # A sample-based schedule follows the consumed samples (the multi-process trainer's num_steps), not step x this run's global batch:
            # anchored here, before the deferred restore first evaluates it, so a resume at another global batch (another world
            # size) continues the curve where the samples left it. The samples-based stop follows the same clock.
            consumed = start_global_batch * int(run_cfg.data.packing.fixed_num_packs)
            clock.anchor(int(state["step_count"]), consumed)
            train_samples = t_cfg.schedule.get("train_samples")
            if train_samples is not None:
                strategy.num_steps = clock.step_at(int(train_samples))
            if rank == 0:
                logger.info(
                    "Sample-based schedule anchored at step %d = %d consumed samples (global batch %d); stop at "
                    "step %s.",
                    int(state["step_count"]),
                    consumed,
                    clock.global_batch,
                    strategy.num_steps,
                )
        # data.loader.resume_skip_batches: skip N MORE global batches on THIS resume. Head segment only: the next checkpoint's
        # batch_count counts the batches trained, so the segment after replays these positions once.
        skip = int(run_cfg.data.loader.get("resume_skip_batches", 0) or 0)
        if skip > 0:
            start_global_batch += skip
            if rank == 0:
                logger.info(
                    "train data resume: skipping %d extra global batches (data.loader.resume_skip_batches).", skip
                )
        if bf16_backbone and state.get("warm_start"):
            # a weights-only seed (fresh optimizer) loaded fp32 weights eagerly; the EMA re-seeds from the model later
            # (BEFORE_TRAINING), so it sees the rounded masters too
            for sname, student in iter_students(model):
                _round_bf16_masters(student, rank, when="after the warm start" + (f" [{sname}]" if sname else ""))
    _maybe_apply_envelope_init(t_cfg, model, int(strategy.step_count), rank, loaded=bool(load_dir))

    train_stream = (
        None
        if on_policy_cfg is not None
        else ChiDataStream(
            run_cfg,
            split="train",
            start_global_batch=start_global_batch,
            model_config=model_config,
            toolkit_batches=distill_on,
        )
    )
    if distill is not None and train_stream is not None:
        train_stream = distill.wrap_stream(train_stream, device)
    from chi.trainers.shared.jsonl import active_sink
    from chi.trainers.toolkit.hooks.vallog import EarlyStopDone
    from chi.trainers.toolkit.hooks.walltime import WallTimeSaveDone

    if eval_only:
        # training.schedule.eval_only: one validation pass at the restored step, then exit. It runs at BEFORE_TRAINING, after the
        # deferred restore (weights, EMA) and the device moves, before any update; the EMA swap is the validation_fn's, as in
        # training.
        if validation_config is None:
            raise ValueError("training.schedule.eval_only needs a validation config (full_validation or eval_iters)")
        strategy.register_hook(_EvalOnlyHook(strategy))
        try:
            strategy.run(train_stream)
        except _EvalOnlyDone:
            if rank == 0:
                logger.info("eval_only: validated at step %d; exiting without training.", strategy.step_count)
        sink = active_sink()
        if sink is not None:
            sink.close()
        return
    from chi.trainers.toolkit.hooks.first_step import FirstStepNoticeHook

    strategy.register_hook(FirstStepNoticeHook(rank))
    try:
        strategy.run() if train_stream is None else strategy.run(train_stream)
    except EarlyStopDone as stop:
        # the val-log hook: the watched validation metric rose `patience` times in a row; the checkpoints stay on disk
        sink = active_sink()
        if sink is not None:
            sink.close()
        if rank == 0:
            logger.info("Early stop at step %d (best validation at step %s); exiting 0.", strategy.step_count, stop)
        return
    except WallTimeSaveDone as done:
        # The wall-time save ran: leave like a finished segment, exit code 0. The AFTER_TRAINING stage (jsonl close, final
        # validation) is skipped, so close the sink as eval_only does.
        sink = active_sink()
        if sink is not None:
            sink.close()
        if rank == 0:
            logger.info(
                "Stopped at step %s on the wall-time save (%d batches); exiting 0.", done, strategy.batch_count
            )
        return
    finally:
        shutdown_step_graph(model)  # release the graph pools collectively before the process (and NCCL) tears down
    if trainer_options.get("routes", {}).get("fused_image_lists", "off") != "off":
        # per rank: the list builds auto kept on the torch reference ({} = every build ran on the kernel)
        logger.info("rank %d: fused image lists fallbacks: %s", rank, FusedImageLists.fallbacks())
    if trainer_options.get("routes", {}).get("fused_head_gemm", "off") != "off":
        # per rank: the head GEMMs run on the kernel, and those auto kept on the reference product ({} = none)
        logger.info(
            "rank %d: fused head gemm served: %s; fallbacks: %s",
            rank,
            FusedHeadGemm.served(),
            FusedHeadGemm.fallbacks(),
        )
    if rank == 0:
        logger.info(
            "Training complete: %d optimizer steps, %d batches.",
            strategy.step_count,
            strategy.batch_count,
        )


if __name__ == "__main__":
    main()
