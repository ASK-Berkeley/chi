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

"""
Tiny ``torch.distributed`` wrappers shared by the trainers and their hooks.
Every helper no-ops gracefully when ``torch.distributed`` is uninitialized.
No multi-process-trainer or nvalchemi dependency — importable from both trainer paths.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist


def is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_initialized() else 0


def barrier() -> None:
    """Synchronize all ranks; no-op single-process."""
    if is_initialized():
        dist.barrier()


def all_reduce(
    data: torch.Tensor | float,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    device: torch.device | None = None,
) -> torch.Tensor | float:
    """Reduce ``data`` across the default process group (SUM unless ``op``).

    Non-distributed: returns ``data`` untouched. Scalars are promoted to a
    tensor on ``device`` so callers can ``.clamp`` without branching.
    """
    if not is_initialized():
        return data

    if isinstance(data, torch.Tensor):
        out = data.clone().contiguous()
    else:
        # torch.full (a fill kernel) rather than torch.tensor (a blocking host->device
        # copy that drains the stream): this runs inside the loss every step.
        out = torch.full((), data, device=device)

    dist.all_reduce(out, op=op)
    return out


def dp_mean(value: torch.Tensor) -> float:
    """Mean of a scalar tensor across all ranks, reduced in float32.

    float32 before the collective (loss precision); SUM-then-divide (not
    NCCL-only ``ReduceOp.AVG``) stays backend-agnostic.
    """
    out = value.detach().clone().float()
    if is_initialized():
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        out = out / dist.get_world_size()
    return float(out)


def unwrap_module(module: Any) -> Any:
    """Peel ``.module`` wrappers (DDP, multi-process trainer chunks, …) to the inner model.

    Seen-set guards against ``.module`` cycles (self-referencing wrapper).
    """
    seen: set[int] = set()
    while hasattr(module, "module") and id(module) not in seen:
        seen.add(id(module))
        module = module.module
    return module


__all__ = [
    "all_reduce",
    "barrier",
    "dp_mean",
    "get_rank",
    "get_world_size",
    "is_initialized",
    "unwrap_module",
]
