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

"""Megatron/torch monkeypatches applied once at trainer startup.

Each patch is defensive (no-op if the target is absent) and idempotent; applied
from ``chi.trainers.mcore.pretrain.main`` after Megatron is imported.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from megatron.core import parallel_state


logger = logging.getLogger(__name__)


def patch_skip_prebuilt_dataset_helpers() -> None:
    """A pip / uv install of Megatron-Core ships the compiled ``helpers_cpp`` module but not the Makefile that
    ``initialize_megatron`` runs through ``compile_helpers``, which then exits the process. Skip the compile when the
    compiled module is importable."""
    try:
        import megatron.core.datasets.helpers_cpp  # noqa: F401
        from megatron.core.datasets import utils as ds_utils
    except ImportError:
        return
    ds_utils.compile_helpers = lambda: None


def _patch_distributed_optimizer_load_no_grad() -> None:
    """Avoid autograd tracking while Megatron restores distributed optimizer state."""

    try:
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    except Exception:
        return

    original = DistributedOptimizer._set_main_param_and_optimizer_states
    if getattr(original, "_chi_no_grad_load_patch", False):
        return

    def wrapped(self: Any, model_param: Any, tensors: Any) -> Any:
        with torch.no_grad():
            return original(self, model_param, tensors)

    setattr(wrapped, "_chi_no_grad_load_patch", True)
    DistributedOptimizer._set_main_param_and_optimizer_states = wrapped


def _patch_torch_norm_sharded_state_dict() -> None:
    """Add ``sharded_state_dict`` to Torch/legacy norm fallbacks for MCore checkpointing.

    MCore calls child ``sharded_state_dict`` directly during distributed
    checkpointing, but the Apex-less norm fallbacks lack it.
    """

    try:
        from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
    except Exception:
        return

    def sharded_state_dict(
        self: Any,
        prefix: str = "",
        sharded_offsets: tuple[Any, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tp_group = None
        dp_cp_group = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if parallel_state.model_parallel_is_initialized():
                tp_group = parallel_state.get_tensor_model_parallel_group()
                dp_cp_group = (
                    metadata.get("dp_cp_group")
                    if metadata is not None and "dp_cp_group" in metadata
                    else parallel_state.get_data_parallel_group(with_context_parallel=True)
                )
        return make_sharded_tensors_for_checkpoint(
            self.state_dict(prefix="", keep_vars=True),
            prefix,
            {},
            sharded_offsets,
            tp_group=tp_group,
            dp_cp_group=dp_cp_group,
        )

    norm_classes = [torch.nn.LayerNorm, getattr(torch.nn, "RMSNorm", None)]
    try:
        from megatron.legacy.model.rms_norm import RMSNorm as LegacyRMSNorm

        norm_classes.append(LegacyRMSNorm)
    except ImportError:
        logger.info(
            "mcore_patches: megatron.legacy.model.rms_norm is not installed; skipping its sharded_state_dict patch"
        )
        norm_classes.append(None)
    try:
        from megatron.core.transformer.torch_norm import L2Norm

        norm_classes.append(L2Norm)
    except ImportError:
        norm_classes.append(None)

    for norm_cls in norm_classes:
        if norm_cls is None:
            continue
        if hasattr(norm_cls, "sharded_state_dict"):
            continue
        norm_cls.sharded_state_dict = sharded_state_dict


def _patch_dynamo_skip_fsdp_param_to_overrides() -> None:
    """torch._dynamo.disable Megatron-FSDP's per-parameter ``.to``/``.cpu`` override
    closures so they don't force a recompile per parameter under
    ``optim_grads_params``.
    """

    try:
        from megatron.core.distributed.fsdp.src.megatron_fsdp import megatron_fsdp as mfsdp
    except ImportError:
        try:
            from megatron_fsdp import megatron_fsdp as mfsdp
        except ImportError:
            logger.info("mcore_patches: Megatron-FSDP is not installed; skipping the dynamo-skip patch")
            return

    original = getattr(mfsdp, "override_sharded_param_methods_with_safety_checks", None)
    if original is None or getattr(original, "_chi_dynamo_skip_patch", False):
        return

    def wrapped(params: Any, all_gather_pipeline: Any) -> Any:
        result = original(params, all_gather_pipeline)
        for p in params:
            for name in ("to", "cpu"):
                fn = getattr(p, name, None)
                if callable(fn):
                    setattr(p, name, torch._dynamo.disable(fn))
        return result

    setattr(wrapped, "_chi_dynamo_skip_patch", True)
    mfsdp.override_sharded_param_methods_with_safety_checks = wrapped


def _patch_force_mcore_async_ckpt() -> None:
    """Force Megatron's 'mcore' torch_dist save strategy.

    Megatron picks the ``nvrx`` writer whenever ``nvidia_resiliency_ext`` imports,
    ignoring ``args.async_strategy``; this container's drifted ``filesystem_async``
    API crashes at save time. ``HAVE_NVRX = False`` falls back to ``mcore``.
    """
    try:
        from megatron.core.dist_checkpointing.strategies import torch as dist_ckpt_torch
    except Exception:
        return
    dist_ckpt_torch.HAVE_NVRX = False


def _patch_skip_wandb_checkpoint_artifacts() -> None:
    """Turn Megatron's per-checkpoint wandb "model" artifact into a no-op.

    ``megatron.training.checkpointing.save_checkpoint`` calls
    ``wandb_utils.on_save_checkpoint_success`` on the last rank after every save (and
    ``on_load_checkpoint_success`` after every load). Both go through wandb's public
    artifact API, which can time out from compute nodes without outbound access and
    then costs seconds per save. The artifact only carries a ``file://`` reference to the checkpoint dir plus
    the tracker file, so nothing is lost.
    Gated by ``training.logging.wandb.checkpoint_artifacts`` (default false = skip).
    """
    try:
        from megatron.training import wandb_utils
    except Exception:
        return

    def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    wandb_utils.on_save_checkpoint_success = _noop  # type: ignore[assignment]
    wandb_utils.on_load_checkpoint_success = _noop  # type: ignore[assignment]


def _patch_model_parallel_stat_reduces() -> None:
    """Make Megatron's per-step model-parallel stat reductions sync-free at MP=1.

    ``train_step`` runs ``logical_and_across_model_parallel_group(update_successful)``
    and ``reduce_max_stat_across_model_parallel_group(grad_norm)`` every iteration, and
    ``training_log`` the same reduce for the learning rate. Each builds a CUDA tensor
    from a Python scalar (a blocking host->device copy), all-reduces it over the
    model-parallel group and reads it back with ``.item()`` -- three stream drains per
    step whose only purpose is to hand the value to ranks that hold no optimizer. With
    a model-parallel group of size one every rank holds the value already, so the
    reduction is the identity. Larger groups fall through to the originals.
    """
    import megatron.training.training as training
    from megatron.training import utils as training_utils

    original_reduce = training_utils.reduce_max_stat_across_model_parallel_group
    original_logical_and = training_utils.logical_and_across_model_parallel_group
    if getattr(original_reduce, "_chi_mp1_patch", False):
        return

    def _mp_world_size() -> int:
        try:
            return int(torch.distributed.get_world_size(group=parallel_state.get_model_parallel_group()))
        except Exception:
            return 0

    def reduce_max_stat(stat: Any) -> Any:
        if _mp_world_size() == 1:
            return stat
        return original_reduce(stat)

    def logical_and(value: Any) -> bool:
        if _mp_world_size() == 1:
            return bool(value)
        return original_logical_and(value)

    setattr(reduce_max_stat, "_chi_mp1_patch", True)
    setattr(logical_and, "_chi_mp1_patch", True)
    for module in (training, training_utils):
        module.reduce_max_stat_across_model_parallel_group = reduce_max_stat
        module.logical_and_across_model_parallel_group = logical_and


def patch_loss_scale_host(optimizer: Any) -> None:
    """Keep ``optimizer.get_loss_scale()`` off the device when there is no grad scaler.

    Megatron's train loop reads ``optimizer.get_loss_scale().item()`` every iteration
    purely for logging; ``MixedPrecisionOptimizer`` hands back ``_scale_one``, a CUDA
    tensor, so the read is a stream drain. Without a grad scaler the value is the
    constant 1.0: a 0-dim CPU tensor gives the same ``.item()`` for free and still
    broadcasts as a scalar in ``scale_loss`` (``get_loss_scale() * loss``).
    """
    for opt in [optimizer, *(getattr(optimizer, "chained_optimizers", None) or [])]:
        if getattr(opt, "grad_scaler", None) is None and hasattr(opt, "_scale_one"):
            opt._scale_one = torch.tensor(1.0, dtype=torch.float32)
