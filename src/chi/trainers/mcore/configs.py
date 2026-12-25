# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The resolved run config -> the argv Megatron's ``pretrain()`` parses.

The trainer-agnostic pieces (``build_resolved_config``, ``derive_heads_spec`` / ``derive_task_metadata``, ``run_output_dir``,
the active-config singleton) live in :mod:`chi.config.runconfig`.
"""

from __future__ import annotations

import os

from omegaconf import DictConfig

from chi.config.precision import BF16_BACKBONE_FP32_RESIDUAL, validate_policy
from chi.config.runconfig import derive_wandb_settings, run_output_dir, run_routes


def _schedule_lr_argv(t: DictConfig) -> list[str]:
    """Emit training-length + LR-schedule flags in one coherent mode.

    Megatron is iteration-based XOR sample-based (``*_iters`` vs ``*_samples`` are
    mutually exclusive). Any ``*_samples`` / ``train_samples`` knob selects
    sample-based (survives batch-size-changing resumes via ``consumed_samples``);
    else iteration-based. Mixing modes raises here.
    """
    o = t.optimizer
    sched = t.schedule
    warmup_iters = int(o.get("lr_warmup_iters", 0) or 0)
    warmup_samples = int(o.get("lr_warmup_samples", 0) or 0)
    warmup_fraction = o.get("lr_warmup_fraction")
    decay_iters = o.get("lr_decay_iters")
    decay_samples = o.get("lr_decay_samples")
    train_samples = sched.get("train_samples")

    sample_based = warmup_samples > 0 or decay_samples is not None or train_samples is not None
    argv: list[str] = []
    if sample_based:
        if warmup_iters:
            raise ValueError(
                "sample-based LR schedule selected (lr_warmup_samples / lr_decay_samples / "
                "train_samples set), but lr_warmup_iters is also set; use lr_warmup_samples instead."
            )
        if decay_iters is not None:
            raise ValueError(
                "sample-based LR schedule selected, but lr_decay_iters is also set; use lr_decay_samples instead."
            )
        if warmup_samples > 0 and warmup_fraction is not None:
            raise ValueError("can only specify one of lr_warmup_samples and lr_warmup_fraction.")
        # Defaults to iters*global_batch; set train_samples to fix it across a
        # batch-size resume.
        if train_samples is None:
            train_samples = int(sched.train_iters) * int(t.batch.global_batch_size)
        argv += ["--train-samples", str(int(train_samples))]
        if warmup_samples > 0:
            argv += ["--lr-warmup-samples", str(warmup_samples)]
        if decay_samples is not None:
            argv += ["--lr-decay-samples", str(decay_samples)]
    else:
        if warmup_iters and warmup_fraction is not None:
            raise ValueError("can only specify one of lr_warmup_iters and lr_warmup_fraction.")
        argv += ["--train-iters", str(sched.train_iters)]
        if warmup_iters:
            argv += ["--lr-warmup-iters", str(warmup_iters)]
        if decay_iters is not None:
            argv += ["--lr-decay-iters", str(decay_iters)]
    if warmup_fraction is not None:
        argv += ["--lr-warmup-fraction", str(warmup_fraction)]
    if float(o.get("lr_warmup_init", 0.0) or 0.0):
        argv += ["--lr-warmup-init", str(o.lr_warmup_init)]
    return argv


def _check_no_megatron_cuda_graphs(t: DictConfig) -> None:
    """Megatron's per-layer CUDA graphs capture the layers of its ``TransformerBlock``; the Chi network has none, so
    ``training.hooks.cuda_graphs.impl`` must be ``none``. The network's own graph routes (the direct-step and force-vjp graphs,
    ``model.routes.direct_step_cuda_graph`` / ``model.routes.force_vjp_cuda_graph``) are the CUDA-graph knobs of this trainer."""
    cg = t.hooks.get("cuda_graphs")
    impl = "none" if cg is None else str(cg.get("impl", "none") or "none").strip().lower()
    if impl not in ("", "none"):
        raise ValueError(
            f"training.hooks.cuda_graphs.impl={impl!r}: Megatron's per-layer CUDA graphs have no layers to capture in the Chi "
            "network; use the network's graph routes (model.routes.direct_step_cuda_graph / model.routes.force_vjp_cuda_graph) instead"
        )


def to_megatron_argv(cfg: DictConfig) -> list[str]:
    """Translate the resolved config into the argv Megatron's ``pretrain()`` parses.

    Only Megatron-consumed fields are emitted; the network's knobs travel via the active resolved config. Megatron-arg
    invariants (precision, parallelism) are checked here.
    """
    argv: list[str] = []
    m = cfg.model
    t = cfg.training
    pk = cfg.data.packing

    # Validate the flags this bridge emits (string matches are exact). The policy vocabulary and its refusals (the
    # local non-TE spec under a bf16 backbone) are the one shared rule of chi.config.precision.
    policy = (
        BF16_BACKBONE_FP32_RESIDUAL if run_routes(cfg)["bf16_backbone"] else t.precision.policy
    )  # with the layout rule
    validate_policy(m, "mcore", policy=policy)
    if bool(m.get("use_moe", False)):
        raise ValueError("model.use_moe: Mixture-of-Experts is not supported")

    # Model shape
    argv += ["--num-layers", str(m.num_hidden_layers)]
    argv += ["--hidden-size", str(m.hidden_size)]
    argv += ["--ffn-hidden-size", str(m.intermediate_size)]
    argv += ["--num-attention-heads", str(m.num_attention_heads)]
    argv += ["--kv-channels", str(m.head_dim)]
    argv += ["--attention-dropout", "0.0"]
    argv += ["--hidden-dropout", "0.0"]
    argv += ["--norm-epsilon", str(m.rms_norm_eps)]

    # Sequence / position
    argv += ["--seq-length", str(pk.max_atoms_per_pack)]
    argv += ["--max-position-embeddings", str(pk.max_atoms_per_pack)]

    # Seed: Megatron's RNG and the datapath's iterators / samplers all key off job.seed.
    argv += ["--seed", str(cfg.job.seed)]

    # Batch / schedule. Training length (--train-iters vs --train-samples) is emitted by _schedule_lr_argv.
    argv += ["--micro-batch-size", str(t.batch.micro_batch_size)]
    argv += ["--global-batch-size", str(t.batch.global_batch_size)]
    argv += ["--eval-interval", str(t.schedule.eval_interval)]
    argv += ["--eval-iters", str(t.schedule.eval_iters)]
    if bool(t.schedule.get("eval_only", False)):
        # evaluate the loaded state (training.schedule.eval_only; the toolkit trainer's equivalent)
        argv += ["--skip-train"]
    argv += ["--log-interval", str(t.schedule.log_interval)]

    # Optimizer
    o = t.optimizer
    argv += ["--optimizer", str(o.name)]
    argv += ["--lr", str(o.lr)]
    argv += ["--min-lr", str(o.min_lr)]
    argv += ["--weight-decay", str(o.weight_decay)]
    argv += ["--clip-grad", str(o.clip_grad)]
    argv += ["--lr-decay-style", str(o.lr_decay_style)]
    argv += _schedule_lr_argv(t)

    # Parallelism: data parallel only (the network has no tensor-, pipeline-, context- or expert-parallel form)
    p = t.parallel
    other = {
        k: int(p.get(k, 1))
        for k in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
            "expert_model_parallel_size",
        )
    }
    if any(v != 1 for v in other.values()):
        raise ValueError(f"training.parallel: the Chi network trains data parallel only, got {other}")

    # Distributed
    if t.distributed.use_distributed_optimizer:
        argv += ["--use-distributed-optimizer"]
    if t.distributed.overlap_grad_reduce:
        argv += ["--overlap-grad-reduce"]
    if t.distributed.overlap_param_gather:
        argv += ["--overlap-param-gather"]
    # Precision: Megatron stays fp32 for every policy (never ``--bf16`` / ``--fp16``). The network keeps fp32 masters and the
    # bf16-backbone policy is its Bf16Backbone training route (bf16 GEMM operands rounded from the masters at use), the same
    # numerics as the toolkit trainer. validate_policy (top of this function) refused what the network does not support.

    # Checkpoint. ``save`` defaults to ``<run_output_dir>/checkpoints``; YAML
    # ``false`` disables saving (throughput probes); a string overrides the
    # destination. ``load`` empty == unset.
    output_dir = run_output_dir(cfg)
    save_setting = t.checkpoint.get("save")
    save_path = None if save_setting is False else save_setting
    if save_setting in (None, ""):
        save_path = os.path.join(output_dir, "checkpoints")
    if save_path not in (None, ""):
        argv += ["--save", str(save_path)]
    load_path = t.checkpoint.get("load")
    if load_path not in (None, ""):
        argv += ["--load", str(load_path)]
    argv += ["--save-interval", str(t.checkpoint.save_interval)]
    argv += ["--ckpt-format", str(t.checkpoint.format)]
    # Rebuild LR scheduler from args (resume with a changed schedule).
    if t.hooks.resume.get("override_opt_param_scheduler", False):
        argv += ["--override-opt_param-scheduler"]

    _check_no_megatron_cuda_graphs(t)

    # Logging: Megatron owns the wandb lifecycle. Leave --tensorboard-dir unset by
    # default so Megatron's TB-gated native wandb block stays off and we own the
    # key namespace.
    log_cfg = t.get("logging")
    # Run identity from the shared derivation so mcore and toolkit runs present
    # identically on wandb.
    wandb_settings = derive_wandb_settings(cfg)
    if wandb_settings is not None:
        argv += ["--wandb-project", wandb_settings["project"]]
        argv += ["--wandb-exp-name", wandb_settings["name"]]
        if wandb_settings["entity"]:
            argv += ["--wandb-entity", wandb_settings["entity"]]
        argv += ["--wandb-save-dir", wandb_settings["save_dir"]]
        # Expose params-norm / num-zeros to the training_log wrapper.
        #
        # Both are EVERY-STEP costs that `log_interval` does not gate: Megatron reads
        # `args` once, so `--log-params-norm` runs an fp32 multi_tensor_l2norm over every
        # parameter and `--log-num-zeros-in-grad` a count_zeros_fp32,
        # each ending in an all-reduce plus a host `.item()`. Together they add NCCL all-reduces
        # ON THE COMPUTE STREAM plus 2 host syncs per step. Turning either off drops its wandb series
        # (`params-norm`, `num-zeros`), which is why these default to ON -- the cost is
        # only worth paying deliberately, but the series are a real diagnostic.
        if log_cfg.get("log_params_norm", True):
            argv += ["--log-params-norm"]
        if log_cfg.get("log_num_zeros_in_grad", True):
            argv += ["--log-num-zeros-in-grad"]
        tb_dir = log_cfg.get("tensorboard_dir")
        if tb_dir:
            argv += ["--tensorboard-dir", str(tb_dir)]

    argv += ["--num-workers", str(cfg.data.loader.num_workers)]

    # Backend toggles
    if t.backend_options.no_persist_layer_norm:
        argv += ["--no-persist-layer-norm"]
    if not t.backend_options.gradient_accumulation_fusion:  # on by default in Megatron
        argv += ["--no-gradient-accumulation-fusion"]
    if t.backend_options.disable_bias_linear:
        argv += ["--disable-bias-linear"]
    # Megatron's per-bucket NaN/Inf grad assertion. It is ON by default there
    # (``TrainingConfig.check_for_nan_in_loss_and_grad``; the only CLI spelling is the
    # negative ``--no-check-for-nan-in-loss-and-grad``, an ``action="store_false"`` onto
    # that same dest). Every bucket check ends in ``if result_rejected:`` on a 0-dim bool
    # tensor -> ``is_nonzero`` -> ``item()`` -> ``cudaStreamSynchronize``, INSIDE the
    # backward pass, so the cost is 2 host-blocking syncs per grad bucket per step.
    # ``.get(..., True)`` preserves Megatron's default for configs predating the knob, and
    # only the negative flag is ever emitted, so the argv is unchanged unless it is
    # explicitly turned off.
    if not t.backend_options.get("check_for_nan_in_loss_and_grad", True):
        argv += ["--no-check-for-nan-in-loss-and-grad"]

    # Escape hatch: raw tokens for Megatron flags not plumbed through the typed bridge.
    for token in list(t.get("megatron_extra_argv", []) or []):
        argv.append(str(token))

    return argv


RUN_IO_FLAGS = ("--save", "--load", "--wandb-project", "--wandb-exp-name", "--wandb-entity", "--wandb-save-dir")


def without_run_io(argv: list[str]) -> list[str]:
    """``argv`` minus the run's checkpoint dirs and wandb identity (each of ``RUN_IO_FLAGS`` takes one value).

    For tools that only BUILD the model through ``initialize_megatron`` (manifests, surgery checks, dtype tests):
    composed with a run's root, those flags point at the run dir, where Megatron's wandb
    writer would make a timestamped subdir and open a stray wandb run under the run's name.
    """
    out, i = [], 0
    while i < len(argv):
        if argv[i] in RUN_IO_FLAGS:
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out
