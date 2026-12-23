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

"""Assembly of the toolkit trainer's hook list from the run config.

Registration order matters: the grad-accumulation hook first, then the first-step guard, clip, spike skip, the EMA hook
and its update hook, the DDP hook, the logging hooks, the compile-cache hook, the validation log, the checkpoint hook,
and the wall-time save hook LAST (after the checkpoint hook, so a due interval save lands first and is not repeated).

Every run-config field is read through :func:`_cfg_get` with a typed default. Everything else comes from the process
(rank / world size, node-local topology) or is derived from the model and the config (the spike skipper, the task names,
the checkpoint directory, the compile-cache staging, the adapter-only record).
"""

from __future__ import annotations

import atexit
import logging
import os
import uuid
from typing import Any

from chi.config.precision import BF16_BACKBONE_FP32_RESIDUAL
from chi.config.runconfig import derive_wandb_settings
from chi.trainers.shared.distributed import get_rank, get_world_size, is_initialized
from chi.trainers.shared.jsonl import JsonlSink
from chi.trainers.toolkit.hooks.checkpoint import CheckpointHook, host_coordination_group
from chi.trainers.toolkit.hooks.compile_cache import (
    CompileCacheHook,
    compile_cache_key,
    compile_cache_payload,
    compile_cache_summary,
    stage_compile_cache,
)
from chi.trainers.toolkit.hooks.ddp import ChiDDPHook
from chi.trainers.toolkit.hooks.ema_hook import LocalShardEMAHook
from chi.trainers.toolkit.hooks.jsonl_hook import JsonlStepHook
from chi.trainers.toolkit.hooks.nonfinite_hook import NonFinitePredictionHook
from chi.trainers.toolkit.hooks.profile import TraceHook
from chi.trainers.toolkit.hooks.update import (
    ConsoleLogHook,
    FirstStepGradCheckHook,
    GradAccumulationHook,
    GradClipHook,
    GradLossSpikeSkipHook,
)
from chi.trainers.toolkit.hooks.vallog import ValLogHook
from chi.trainers.toolkit.hooks.walltime import WallTimeSaveHook
from chi.trainers.toolkit.hooks.wandb import WandbHook


__all__ = ["build_hooks", "uses_gradient_accumulation"]

logger = logging.getLogger(__name__)


def _cfg_get(cfg: Any, path: str, default: Any = None) -> Any:
    """``cfg`` at the dotted ``path`` (mappings and OmegaConf nodes alike), ``default`` when any step is absent or ``None``."""
    node = cfg
    for key in path.split("."):
        if node is None or not hasattr(node, "get"):
            return default
        node = node.get(key)
    return default if node is None else node


def uses_gradient_accumulation(cfg: Any) -> bool:
    """Whether the run accumulates gradients over several microbatches (``training.batch.num_microbatches`` > 1)."""
    return int(_cfg_get(cfg, "training.batch.num_microbatches", 1) or 1) > 1


def _resolved_container(cfg: Any) -> dict[str, Any] | None:
    """The run config as a resolved plain dict for the wandb page; ``None`` for a config that is not an OmegaConf node."""
    try:
        from omegaconf import OmegaConf

        container = OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        return None
    return container if isinstance(container, dict) else None


def _precision_policy(cfg: Any, train_model: Any) -> str:
    """The precision policy the EMA reads parameter dtypes under: the model's own, else ``training.precision.policy``."""
    if _cfg_get(cfg, "model.routes.bf16_backbone", False):
        return BF16_BACKBONE_FP32_RESIDUAL
    policy = getattr(getattr(train_model, "config", None), "precision_policy", None)
    return str(policy or _cfg_get(cfg, "training.precision.policy", "fp32") or "fp32")


def _container(node: Any) -> Any:
    """``node`` as plain data (an OmegaConf node resolved to a dict / list), else ``node`` itself."""
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node
    except Exception:
        return node


def _local_world_size(device: Any) -> int:
    """Number of ranks on this node, from the process group: the ranks that are local rank 0 count the nodes, and the
    nodes are of equal size. 1 without a process group."""
    world_size = get_world_size()
    if world_size <= 1 or not is_initialized():
        return 1
    import torch
    from nvalchemi.training.distributed import get_local_rank

    nodes = torch.tensor([1.0 if get_local_rank() == 0 else 0.0], device=device)
    torch.distributed.all_reduce(nodes)
    return max(1, world_size // max(1, int(nodes.item())))


def _launch_token() -> str:
    """One token shared by every rank of this launch (it scopes the node-local compile-cache staging markers, so a
    previous launch's markers on the same node are never read)."""
    token = [uuid.uuid4().hex[:12]]
    if is_initialized():
        import torch

        torch.distributed.broadcast_object_list(token, src=0, group=host_coordination_group())
    return token[0]


def _stage_compile_cache(
    cfg: Any, train_model: Any, chi_model: Any, *, local_rank: int, device: Any
) -> tuple[str, dict[str, Any]] | None:
    """``training.toolkit.compile_cache_dir``: load the previous segment's mega-cache into the node-local Inductor cache
    (every rank, before the first compile) and return ``(cache dir, payload)`` for :class:`CompileCacheHook`; ``None``
    when the cache is off or its setup failed (the run then compiles cold)."""
    root = _cfg_get(cfg, "training.toolkit.compile_cache_dir", None)
    if not root:
        return None
    try:
        model_config = getattr(train_model, "config", None)
        if model_config is None:
            model_config = next(iter(chi_model.values())).config if isinstance(chi_model, dict) else chi_model.config
        payload = compile_cache_payload(
            model_config,
            world_size=get_world_size(),
            settings={
                "toolkit": _container(_cfg_get(cfg, "training.toolkit", None)),
                "precision": _container(_cfg_get(cfg, "training.precision", None)),
                "max_atoms_per_rank": _cfg_get(cfg, "data.packing.max_atoms_per_rank", None),
            },
        )
        key_dir = stage_compile_cache(str(root), payload, local_rank=local_rank, job_id=_launch_token())
        if key_dir is None:
            return None
        rank = get_rank()
        if rank == 0:
            logger.info("compile cache key %s (%s)", compile_cache_key(payload), key_dir)
        atexit.register(lambda: logger.info("rank %d compile cache: %s", rank, compile_cache_summary()))
        return key_dir, payload
    except Exception:
        logger.warning("compile cache setup failed; compiling cold.", exc_info=True)
        return None


def _adapter_record(cfg: Any) -> dict[str, Any] | None:
    """The adapter-only fine-tune record the checkpoint stores (``training.finetune`` enabled with ``save_mode: adapter``),
    else ``None``."""
    ft_cfg = _cfg_get(cfg, "training.finetune", None)
    if (
        ft_cfg is None
        or not bool(ft_cfg.get("enabled", False))
        or str(ft_cfg.get("save_mode", "adapter")) != "adapter"
    ):
        return None
    from chi.finetune.finetune import FinetuneSettings, adapter_checkpoint_info

    return adapter_checkpoint_info(FinetuneSettings.from_cfg(ft_cfg))


def build_hooks(
    run_cfg: Any,
    train_model: Any,
    chi_model: Any,
    *,
    loss_fn: Any | None = None,
    val_metrics: Any | None = None,
    train_metrics: Any | None = None,
    eval_diag: Any | None = None,
    device: Any = "cpu",
) -> list[Any]:
    """The hooks of a run, in registration order, from the ``training:`` block of the resolved run config ``run_cfg``.

    Args:
        run_cfg: The resolved run config.
        train_model: The trained module (``ChiTrainModel``, or the multi-student composite); its named parameters feed
            the first-step guard and its heads name the per-task losses.
        chi_model: The network holder the checkpoint hook writes its weights through (see ``CheckpointHook``), or a
            ``{student name: ChiModel}`` dict for a multi-student run.
        loss_fn: The loss function (``.components`` / ``.weight_factors()``); required when wandb logging is on.
        val_metrics / eval_diag / train_metrics: The metric accumulators the wandb hook drains; ``val_metrics`` also
            feeds the validation-log hook.
        device: Device of the spike skipper's state and of the node-topology collective.

    Rank, world size and the node-local topology come from the process group (``chi.trainers.shared.distributed`` and the toolkit's
    ``get_local_rank``); the spike skipper, task names, checkpoint directory, compile-cache staging and adapter record
    are derived here from ``run_cfg`` / ``train_model``. The DDP hook is added when the world size is above 1.

    Raises:
        ValueError: A malformed or inconsistent ``training`` setting.
    """
    from chi.trainers.toolkit.losses import stacked_task_names
    from chi.trainers.toolkit.stream import resolved_save_dir

    cfg = run_cfg
    rank, world_size = get_rank(), get_world_size()
    save_dir = resolved_save_dir(cfg)
    hooks: list[Any] = []

    accumulation = int(_cfg_get(cfg, "training.batch.num_microbatches", 1) or 1)
    if accumulation > 1:
        hooks.append(GradAccumulationHook(accumulation))

    # a loss disconnected from the parameters must not train silently
    hooks.append(FirstStepGradCheckHook({id(p): n for n, p in train_model.named_parameters()}))

    clip_hook = None
    clip_grad = float(_cfg_get(cfg, "training.optimizer.clip_grad", 0.0) or 0.0)
    if clip_grad > 0:
        clip_hook = GradClipHook(
            clip_grad,
            diag_interval=int(_cfg_get(cfg, "training.hooks.grad_clip.diag_interval", 0) or 0),
            diag_ratio=float(_cfg_get(cfg, "training.hooks.grad_clip.diag_ratio", 4.0) or 4.0),
            rank=rank,
        )
        hooks.append(clip_hook)

    spike_hook = None
    if bool(_cfg_get(cfg, "training.hooks.grad_spike_skip.enabled", False)):
        from chi.trainers.shared.features import DeviceGradSpikeSkipper, spike_skipper_kwargs

        spike_hook = GradLossSpikeSkipHook(
            DeviceGradSpikeSkipper(
                **spike_skipper_kwargs(_cfg_get(cfg, "training.hooks.grad_spike_skip")), device=device
            ),
            grad_norm_source=clip_hook,
            use_loss_arm=_cfg_get(cfg, "training.hooks.grad_spike_skip.loss_factor", None) is not None,
        )
        hooks.append(spike_hook)

    ema_hook = None
    if bool(_cfg_get(cfg, "training.hooks.ema.enabled", False)):
        decay = _cfg_get(cfg, "training.hooks.ema.decay", None)
        if not decay:
            raise ValueError("training.hooks.ema.enabled requires training.hooks.ema.decay.")
        ema_hook = LocalShardEMAHook(decay=float(decay), precision_policy=_precision_policy(cfg, train_model))
        hooks.append(ema_hook)
        hooks.append(ema_hook.update_hook)

    if world_size > 1:
        bucket_cap_mb = _cfg_get(cfg, "training.toolkit.ddp_bucket_cap_mb", None)
        hooks.append(ChiDDPHook(bucket_cap_mb=None if bucket_cap_mb is None else int(bucket_cap_mb)))

    log_interval = int(_cfg_get(cfg, "training.schedule.log_interval", 1) or 1)
    # always on, whether or not the spike skipper is: a non-finite prediction's loss is zeroed, so it would train on silently
    hooks.append(
        NonFinitePredictionHook(
            int(_cfg_get(cfg, "training.hooks.grad_spike_skip.max_consecutive", 10) or 10), log_interval, rank=rank
        )
    )
    hooks.append(ConsoleLogHook(log_interval, grad_clip_hook=clip_hook, rank=rank))

    jsonl_path = _cfg_get(cfg, "training.logging.jsonl", None)
    if jsonl_path:
        sink = JsonlSink(
            str(jsonl_path),
            rank=rank,
            digest_steps=int(_cfg_get(cfg, "training.logging.batch_digest_steps", 0) or 0),
        )
        hooks.append(
            JsonlStepHook(
                sink,
                task_names=stacked_task_names(train_model),
                clip_hook=clip_hook,
                skip_hook=spike_hook,
                ema_updates_fn=None if ema_hook is None else (lambda ctx: ema_hook.num_updates),
            )
        )

    trace_step = int(_cfg_get(cfg, "training.logging.profile_trace_step", 0) or 0)
    if trace_step > 0:
        hooks.append(
            TraceHook(
                trace_step,
                int(_cfg_get(cfg, "training.logging.profile_trace_steps", 2) or 2),
                trace_dir=os.path.join(str(_cfg_get(cfg, "cluster.run_dir", None) or os.getcwd()), "profiling"),
                rank=rank,
                run_name=str(_cfg_get(cfg, "job.run_name", "run")),
            )
        )

    wandb_on = bool(_cfg_get(cfg, "training.logging.wandb.enabled", False))
    if wandb_on:
        if loss_fn is None:
            raise ValueError("training.logging.wandb.enabled needs loss_fn.")
        settings = derive_wandb_settings(cfg) or {}
        hooks.append(
            WandbHook(
                loss_fn=loss_fn,
                project=settings.get("project"),
                entity=settings.get("entity"),
                run_name=settings.get("name"),
                save_dir=settings.get("save_dir"),
                config=_resolved_container(cfg),
                log_interval=log_interval,
                cutoff_log_interval=int(_cfg_get(cfg, "training.logging.cutoff_log_interval", 0) or 0),
                grad_clip_hook=clip_hook,
                spike_hook=spike_hook,
                val_metrics=val_metrics,
                eval_diag=eval_diag,
                train_metrics=train_metrics,
                rank=rank,
            )
        )

    from nvalchemi.training.distributed import get_local_rank

    local_rank = get_local_rank()
    staged = _stage_compile_cache(cfg, train_model, chi_model, local_rank=local_rank, device=device)
    if staged is not None:
        hooks.append(
            CompileCacheHook(
                staged[0],
                staged[1],
                rank=rank,
                local_rank=local_rank,
                local_world_size=_local_world_size(device),
            )
        )

    # the validation curve without wandb (patience = the overfitting stop after that many non-improving validations)
    if bool(_cfg_get(cfg, "training.logging.val_log.enabled", False)) and not wandb_on and val_metrics is not None:
        hooks.append(
            ValLogHook(
                val_metrics,
                rank=rank,
                out_dir=save_dir,
                patience=int(_cfg_get(cfg, "training.logging.val_log.patience", 0) or 0),
            )
        )

    save_interval = int(_cfg_get(cfg, "training.checkpoint.save_interval", 0) or 0)
    save_before_wall_s = float(_cfg_get(cfg, "training.checkpoint.save_before_wall_s", 0.0) or 0.0)
    if save_before_wall_s < 0:
        raise ValueError(f"training.checkpoint.save_before_wall_s must be >= 0; got {save_before_wall_s}")
    if save_before_wall_s > 0 and save_interval <= 0:
        raise ValueError("training.checkpoint.save_before_wall_s needs training.checkpoint.save_interval > 0.")
    if save_interval > 0:
        keep_last_n = _cfg_get(cfg, "training.checkpoint.keep_last_n", None)
        keep_every_n = _cfg_get(cfg, "training.checkpoint.keep_every_n_iters", None)
        multi = isinstance(chi_model, dict)
        checkpoint_hook = CheckpointHook(
            save_dir,
            step_interval=save_interval,
            chi_config={name: m.config for name, m in chi_model.items()}
            if multi
            else getattr(chi_model, "config", None),
            chi_model=chi_model,
            ema_hook=ema_hook,
            rank=rank,
            keep_last_n=None if keep_last_n is None else int(keep_last_n),
            keep_every_n_iters=None if keep_every_n is None else int(keep_every_n),
            adapter_only=_adapter_record(cfg),
            zero1_slices=bool(_cfg_get(cfg, "training.checkpoint.zero1_slices", True)),
            strict_serving_metadata=bool(_cfg_get(cfg, "training.checkpoint.strict_serving_metadata", False)),
        )
        hooks.append(checkpoint_hook)
        if save_before_wall_s > 0:
            hooks.append(
                WallTimeSaveHook(
                    checkpoint_hook, margin_s=save_before_wall_s, coordination_group_fn=host_coordination_group
                )
            )
    return hooks
