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

"""Shard-local EMA shared by both trainers (multi-process trainer + nvalchemi toolkit).

``LocalShardEMA`` keeps an fp32 shadow over the *live per-rank param views* it is
handed — never a copied module. Every op (update, eval swap, checkpoint) is therefore
elementwise over exactly those tensors, avoiding the transient full-model copy an
``AveragedModel`` deepcopy incurs.

"Local shard" describes the FSDP2 / sharded-parameter FSDP case, where each rank's params
really are its own shard and the shadow is shard-sized. It is NOT true of the multi-process trainer's
ZeRO-1 distributed optimizer: there ``param.data`` is a view into a FULL flat param
buffer that every rank materialises via an all-gather, and only the optimizer *state*
is sharded. Callers on that path hand in full params and get a full (replicated)
shadow — which is sound only if they read the params at a point where the buffer is
actually all-gathered. The multi-process trainer does exactly that
(pre-optimizer-step, after confirming the param gather); reading post-step would sample
a buffer that is fresh only inside the local optimizer shard and the per-rank shadows
would drift apart.

The caller supplies the param list (multi-process trainer iterates its model chunks; the toolkit
filters ``model.parameters()`` *after* sharding), so this module stays torch-only and
free of any trainer-specific model shape.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch


class LocalShardEMA:
    """EMA over the exact param tensors this rank holds.

    Args:
        params: The live trainable params to average — already the per-rank
            (sharded) views. The shadow clones them, so pass the FINAL param
            objects (post-sharding); the EMA references them by identity.
        decay: EMA decay in ``(0, 1)``.
        input_dtypes: Optional per-param dtype the EMA reads each param in (``None`` entries = as stored). The
            toolkit passes ``torch.bfloat16`` for the bf16-storage roles of ``bf16-backbone-fp32-residual``: the multi-process trainer
            averages its bf16 MODEL params, i.e. RNE16 of the fp32 masters the toolkit holds. Applied on every path
            that reads the params -- the seed here, ``update`` and ``reset_from_current``. The shadow stays fp32;
            validation swaps it into the live fp32 params.
    """

    # elements per bf16 cast chunk in ``update`` (the transient of the storage-dtype read)
    cast_chunk_numel = 1 << 27

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        decay: float,
        *,
        input_dtypes: Sequence[torch.dtype | None] | None = None,
    ) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1); got {decay}")
        self.decay = float(decay)
        self.params = list(params)
        if input_dtypes is not None and len(input_dtypes) != len(self.params):
            raise ValueError(f"input_dtypes has {len(input_dtypes)} entries for {len(self.params)} params")
        self.input_dtypes: list[torch.dtype | None] = (
            list(input_dtypes) if input_dtypes is not None else [None] * len(self.params)
        )
        self.shadow = [self._read(param, dt).float().clone() for param, dt in zip(self.params, self.input_dtypes)]
        self.num_updates = 0
        self._backup: list[torch.Tensor] | None = None

    @staticmethod
    def _read(param: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
        """The param as the EMA sees it: its storage dtype (``dtype``) when set and different, else as stored."""
        p = param.detach()
        return p.to(dtype) if dtype is not None and p.dtype != dtype else p

    @torch.no_grad()
    def update(self) -> None:
        """``shadow = decay * shadow + (1 - decay) * param`` for every tracked tensor.

        Multi-tensor (``torch._foreach_*``) for the fp32 params on one device -- the same
        two ops as a per-tensor loop, launched once per tensor LIST instead of once per tensor. Params of other
        dtypes / devices keep the per-tensor path.
        """
        one_minus_decay = 1.0 - self.decay
        fast_shadow: list[torch.Tensor] = []
        fast_param: list[torch.Tensor] = []
        cast_shadow: list[torch.Tensor] = []
        cast_param: list[tuple[torch.Tensor, torch.dtype]] = []
        for shadow, param, dtype in zip(self.shadow, self.params, self.input_dtypes, strict=True):
            p = param.detach()
            ok_dtype = (shadow.dtype, torch.bfloat16, torch.float16)
            if p.device == shadow.device and dtype is not None and p.dtype != dtype and dtype in ok_dtype:
                # storage-dtype read of an fp32 master (the toolkit under the policy): cast in chunks below
                cast_shadow.append(shadow)
                cast_param.append((p, dtype))
            elif p.device == shadow.device and p.dtype in ok_dtype and (dtype is None or p.dtype == dtype):
                # bf16 params (multi-process trainer under the bf16-backbone policies) ride the same lists: the mul_ stays
                # on the fp32 fast path and _foreach_add_ takes its C++ per-tensor path for the
                # mixed dtype (in-place fp32 += bf16 promotes into the shadow) -- no Python
                # loop, no fp32 temporaries.
                fast_shadow.append(shadow)
                fast_param.append(p)
            else:
                shadow.mul_(self.decay).add_(self._read(p, dtype).float(), alpha=one_minus_decay)
        if fast_shadow or cast_shadow:
            torch._foreach_mul_(fast_shadow + cast_shadow, self.decay)
        if fast_shadow:
            torch._foreach_add_(fast_shadow, fast_param, alpha=one_minus_decay)
        # The cast params in chunks of ``cast_chunk_numel`` (a per-layer transient, not a model-sized bf16 copy); the
        # add is the same mixed-dtype kernel the multi-process trainer runs on its bf16 params, so the shadows agree bitwise.
        start = 0
        while start < len(cast_shadow):
            end, size = start, 0
            while end < len(cast_shadow) and (
                end == start or size + cast_param[end][0].numel() <= self.cast_chunk_numel
            ):
                size += cast_param[end][0].numel()
                end += 1
            casted = [p.to(dtype) for p, dtype in cast_param[start:end]]
            torch._foreach_add_(cast_shadow[start:end], casted, alpha=one_minus_decay)
            del casted
            start = end
        self.num_updates += 1

    @torch.no_grad()
    def swap_in(self) -> None:
        """Copy the shadow into the live params, stashing a backup to restore.

        The live model temporarily *becomes* the averaged model (EMA-weighted
        validation). Idempotent: a second call without an intervening ``swap_out`` is
        a no-op, so a re-entrant eval can't lose the real weights.
        """
        if self._backup is not None:
            return
        self._backup = [param.detach().clone() for param in self.params]
        for param, shadow in zip(self.params, self.shadow, strict=True):
            param.copy_(shadow.to(dtype=param.dtype, device=param.device))

    @torch.no_grad()
    def swap_out(self) -> None:
        """Restore the real params saved by :meth:`swap_in` (no-op if not swapped)."""
        if self._backup is None:
            return
        for param, value in zip(self.params, self._backup, strict=True):
            param.copy_(value)
        self._backup = None

    @torch.no_grad()
    def reset_from_current(self) -> None:
        """Re-seed the shadow from the live params and zero ``num_updates``.

        Used on resume when the checkpoint carries no EMA state (EMA newly enabled):
        the averaged weights restart from the restored model weights.
        """
        for shadow, param, dtype in zip(self.shadow, self.params, self.input_dtypes, strict=True):
            shadow.copy_(self._read(param, dtype).float())
        self.num_updates = 0

    @contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Run a block with the shadow swapped into the live params, then restore."""
        self.swap_in()
        try:
            yield
        finally:
            self.swap_out()

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": [tensor.detach().cpu() for tensor in self.shadow],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if len(state["shadow"]) != len(self.shadow):
            raise RuntimeError(
                "EMA checkpoint does not match local shard parameter count: "
                f"{len(state['shadow'])} vs {len(self.shadow)}"
            )
        self.num_updates = int(state.get("num_updates", 0))
        for dst, src in zip(self.shadow, state["shadow"], strict=True):
            dst.copy_(src.to(dtype=dst.dtype, device=dst.device))


def remap_shadow_slots(
    shadow: Sequence[torch.Tensor],
    params: Sequence[torch.Tensor],
    names: Sequence[str],
    slot_map: Sequence[int],
    *,
    head_marker: str = ".heads.",
) -> list[torch.Tensor]:
    """Re-slot an EMA shadow saved with K_old head slots for a model with K_new slots.

    Stacked heads keep every slot's weights in one ``(K, ...)`` tensor, so dissolving or
    reordering supervision groups changes ONLY dim 0 of those tensors. ``slot_map[k_new]``
    is the OLD slot index the new slot ``k_new`` inherits. A shadow tensor is re-slotted
    iff its param's name contains ``head_marker``, dim 0 equals ``max(slot_map) + 1`` or
    more, and every other dim already matches; anything else must match exactly.

    Returns a new list (the input is not mutated). Raises on any shape that neither
    matches nor is a legal slot remap, so a drifted ordering cannot slip through.
    """
    if len(shadow) != len(params) or len(params) != len(names):
        raise ValueError(f"shadow/params/names length mismatch: {len(shadow)}/{len(params)}/{len(names)}")
    idx = torch.as_tensor(list(slot_map), dtype=torch.long)
    if idx.numel() == 0 or int(idx.min()) < 0:
        raise ValueError(f"slot_map must be non-empty non-negative indices, got {list(slot_map)}")
    out: list[torch.Tensor] = []
    for i, (sh, p, name) in enumerate(zip(shadow, params, names, strict=True)):
        if tuple(sh.shape) == tuple(p.shape):
            out.append(sh)
            continue
        legal = (
            head_marker in name
            and sh.dim() >= 1
            and p.dim() == sh.dim()
            and tuple(sh.shape[1:]) == tuple(p.shape[1:])
            and p.shape[0] == idx.numel()
            and sh.shape[0] > int(idx.max())
        )
        if not legal:
            raise RuntimeError(
                f"EMA shadow[{i}] {name!r} shape {tuple(sh.shape)} != param shape {tuple(p.shape)} "
                f"and is not a head-slot remap (slot_map={list(slot_map)})"
            )
        out.append(sh.index_select(0, idx.to(sh.device)))
    return out
