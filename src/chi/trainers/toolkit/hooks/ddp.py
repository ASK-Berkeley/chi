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

"""The toolkit's ``DDPHook`` with a configurable gradient bucket size.

``DistributedDataParallel`` reduces gradients in ``bucket_cap_mb`` buckets (torch default
25 MB), sized so the all-reduce of early buckets overlaps the rest of the backward. The
gradient (autograd-EFS) head's compiled chain-rule split hands EVERY gradient to DDP at the
end of its compiled backward, so there is nothing to overlap and the fp32 gradients go out as
many small all-reduces on NCCL's low-latency protocol. Larger buckets turn that into a few
bandwidth-bound collectives. ``bucket_cap_mb`` (``None`` = torch's default) sets it.

``gradient_as_bucket_view=True`` (``DistributedDataParallel``'s zero-copy mode): each parameter's ``.grad`` IS its slice of the
reducer's fp32 bucket instead of a second fp32 copy (memory only). A
null-grad step (``p.grad = None``) makes the reducer re-point ``.grad`` into the bucket on the next
backward.
"""

from __future__ import annotations

from typing import Any

import torch
from nvalchemi.training.hooks import DDPHook


class ChiDDPHook(DDPHook):
    """``DDPHook`` plus ``bucket_cap_mb`` and ``gradient_as_bucket_view`` forwarded to ``DistributedDataParallel``."""

    bucket_cap_mb: int | None = None
    gradient_as_bucket_view: bool = True

    def _build_ddp(
        self,
        model: torch.nn.Module,
        process_group: Any | None,
    ) -> torch.nn.parallel.DistributedDataParallel:
        kwargs: dict[str, Any] = {
            "find_unused_parameters": self._resolve_ddp_flag("find_unused_parameters", default=False),
            "broadcast_buffers": self._resolve_ddp_flag("broadcast_buffers", default=False),
            "static_graph": self.static_graph,
            "gradient_as_bucket_view": bool(self.gradient_as_bucket_view),
        }
        if process_group is not None:
            kwargs["process_group"] = process_group
        if self.bucket_cap_mb is not None:
            kwargs["bucket_cap_mb"] = int(self.bucket_cap_mb)
        device = next(model.parameters()).device
        if device.type == "cuda":
            device_index = 0 if device.index is None else device.index
            kwargs["device_ids"] = [device_index]
            kwargs["output_device"] = device_index
        return torch.nn.parallel.DistributedDataParallel(model, **kwargs)
