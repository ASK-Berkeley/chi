# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A NEW level-of-theory slot on a finished Chi network (the fine-tune's head growth).

The extended model is BUILT from an extended config (the base slots first, in the base order, then the new slot, whose
datasets are added to ``dataset_list``): every per-slot / per-dataset table (normalizer ``mean_table`` / ``rmsd_table``, the
element-reference ``refs_table``, ``dataset_to_slot``, the head masks, the embedding-group map) is then derived by the
existing builders from the new slot's own stats / element references. :func:`transfer_base_state` loads the finished network's
state (``ChiModel.potential.state_dict()`` of its native checkpoint) into it:

* the stacked head parameters ``(K, ...)`` fill slots ``[:K_base]``; the NEW slot keeps its builder init except ``down_W`` /
  ``down_b``, which are zeroed (step 0 predicts the slot's element references only);
* the ``(K, D, ...)`` tables are copied slot-by-slot and dataset-BY-NAME (adding a dataset can shift the id of the later
  ones: ``sorted(dataset_list)``), and ``dataset_embedding`` rows by embedding-group name;
* every other tensor must match in name and shape (strict).

:func:`mask_old_slots` makes the old slots of the stacked head STAY: a hook zeroes their gradient rows (Adam on an exactly
zero gradient leaves the rows bitwise unchanged, and the heads are never weight-decayed, ``no_weight_decay``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


logger = logging.getLogger(__name__)

_SLOT_STACK = ("gate_W", "up_W", "down_W", "down_b")  # BatchedHeadStack parameters, dim 0 = slot
_SLOT_DATASET_TABLES = ("mean_table", "rmsd_table", "refs_table")  # (K, D, ...)
_SLOT_VECTORS = ("coefficients",)  # (K,)


@dataclass
class TransferReport:
    copied: int = 0
    grown_slots: list[str] = field(default_factory=list)
    remapped_tables: list[str] = field(default_factory=list)
    missing_in_base: list[str] = field(default_factory=list)
    unexpected_in_base: list[str] = field(default_factory=list)
    new_slot_zeroed: list[str] = field(default_factory=list)


def _names(cfg: Any) -> list[str]:
    return sorted(str(n) for n in (getattr(cfg, "dataset_list", None) or []))


def group_names(cfg: Any) -> list[str]:
    """Sorted embedding-group names (a dataset without a group is its own group), as the network derives the rows of its
    ``dataset_embedding`` table."""
    groups = getattr(cfg, "dataset_embedding_groups", None) or {}
    return sorted({str(groups.get(d, d)) for d in _names(cfg)})


def _id_map(old: list[str], new: list[str]) -> list[tuple[int, int]]:
    """``[(old_id, new_id)]`` of the names present in both; a base name missing from the new config is an error."""
    pos = {n: i for i, n in enumerate(new)}
    gone = [n for n in old if n not in pos]
    if gone:
        raise ValueError(f"the extended config drops base datasets {gone}")
    return [(i, pos[n]) for i, n in enumerate(old)]


def transfer_base_state(
    model: nn.Module,
    base_state: dict[str, torch.Tensor],
    base_cfg: Any,
    new_cfg: Any,
    *,
    zero_new_slot_output: bool = True,
) -> TransferReport:
    """Load ``base_state`` (a finished network of ``base_cfg``) into ``model`` (the network built from ``new_cfg``; both configs
    are :class:`~nvalchemi_models.models.chi.ChiConfig` records or anything with ``dataset_list`` / ``dataset_embedding_groups``).
    The keys are the network's own (no ``potential.`` prefix): pass ``train_model.potential``. See the module docs."""
    rep = TransferReport()
    ds_map = _id_map(_names(base_cfg), _names(new_cfg))
    grp_map = _id_map(group_names(base_cfg), group_names(new_cfg))
    own = model.state_dict()
    rep.missing_in_base = sorted(k for k in own if k not in base_state)
    # a base with ONE embedding group has no dataset_embedding table; the extended model's is new: zeros, so the old datasets
    # (whose rows would otherwise add a random embedding) predict exactly as before
    for k in [k for k in rep.missing_in_base if k.endswith("dataset_embedding.weight")]:
        with torch.no_grad():
            own[k].zero_()
        rep.missing_in_base.remove(k)
        rep.new_slot_zeroed.append(k)
    rep.unexpected_in_base = sorted(k for k in base_state if k not in own)
    # a persistent key with no base counterpart is an error: the new slot adds NO tensors, only rows
    if rep.missing_in_base or rep.unexpected_in_base:
        raise KeyError(
            f"transfer_base_state: {len(rep.missing_in_base)} keys missing in the base ({rep.missing_in_base[:4]}), "
            f"{len(rep.unexpected_in_base)} unexpected ({rep.unexpected_in_base[:4]})"
        )
    with torch.no_grad():
        for key, dst in own.items():
            if key not in base_state:  # the zeroed dataset_embedding above
                continue
            src = base_state[key].to(dst.device)
            leaf = key.rsplit(".", 1)[-1]
            if src.shape == dst.shape and leaf not in _SLOT_DATASET_TABLES:
                dst.copy_(src.to(dst.dtype))
                rep.copied += 1
                continue
            if leaf in _SLOT_STACK or leaf in _SLOT_VECTORS:
                k = src.shape[0]
                if dst.shape[1:] != src.shape[1:] or dst.shape[0] < k:
                    raise ValueError(f"{key}: base {tuple(src.shape)} does not embed in {tuple(dst.shape)}")
                dst[:k].copy_(src.to(dst.dtype))
                if zero_new_slot_output and leaf in ("down_W", "down_b") and dst.shape[0] > k:
                    dst[k:].zero_()
                    rep.new_slot_zeroed.append(key)
                rep.grown_slots.append(key)
                rep.copied += 1
            elif leaf in _SLOT_DATASET_TABLES:
                k = src.shape[0]
                if dst.shape[0] < k or dst.shape[2:] != src.shape[2:]:
                    raise ValueError(f"{key}: base {tuple(src.shape)} does not embed in {tuple(dst.shape)}")
                for i, j in ds_map:
                    dst[:k, j].copy_(src[:, i].to(dst.dtype))
                rep.remapped_tables.append(key)
                rep.copied += 1
            elif key.endswith("dataset_embedding.weight"):
                for i, j in grp_map:
                    dst[j].copy_(src[i].to(dst.dtype))
                rep.remapped_tables.append(key)
                rep.copied += 1
            else:
                raise ValueError(
                    f"{key}: base shape {tuple(src.shape)} != model shape {tuple(dst.shape)} (no growth rule)"
                )
    return rep


def mask_old_slots(model: nn.Module, n_old_slots: int, *, keep: Iterable[int] = ()) -> list[str]:
    """Zero the gradient rows ``[:n_old_slots]`` of every stacked-head parameter (a tensor hook on ``gate_W`` / ``up_W`` /
    ``down_W`` / ``down_b`` of every head group's ``head`` stack), except the rows ``keep`` (a full fine-tune's own slot). Returns the
    parameter names hooked. The rows then never move: Adam with an exactly zero gradient has a zero update, and the heads carry no
    weight decay. Idempotent per parameter."""
    names: list[str] = []
    for name, p in model.named_parameters():
        if name.rsplit(".", 1)[-1] in _SLOT_STACK and ".head." in f".{name}" and p.ndim >= 2:
            if getattr(p, "_old_slot_mask", None) is not None:
                continue
            mask = torch.ones(p.shape[0], *([1] * (p.ndim - 1)), dtype=p.dtype, device=p.device)
            mask[:n_old_slots] = 0
            for k in keep:
                mask[k] = 1
            p._old_slot_mask = mask  # noqa: SLF001

            def hook(g: torch.Tensor, _p: nn.Parameter = p) -> torch.Tensor:
                return g * _p._old_slot_mask.to(g.device, g.dtype)  # noqa: SLF001

            p.register_hook(hook)
            names.append(name)
    return names


def old_group_rows(base_cfg: Any, new_cfg: Any) -> list[int]:
    """Row indices, in the EXTENDED model's ``dataset_embedding``, of the base model's embedding groups. The rows are the sorted
    group names, so a new group (``r2scan_mad``) can sort in the MIDDLE of the old ones: "the first ``G_base`` rows" is not the old set."""
    new = group_names(new_cfg)
    return [new.index(g) for g in group_names(base_cfg)]


def mask_rows(param: nn.Parameter, rows: list[int]) -> None:
    """Zero the gradient of ``rows`` of ``param`` (a ``(R, ...)`` table such as the dataset-embedding weight): they never move."""
    mask = torch.ones(param.shape[0], *([1] * (param.ndim - 1)), dtype=param.dtype, device=param.device)
    mask[list(rows)] = 0
    param._old_row_mask = mask  # noqa: SLF001
    param.register_hook(lambda g: g * param._old_row_mask.to(g.device, g.dtype))  # noqa: SLF001


def init_new_group_rows(
    model: nn.Module, base_state: dict[str, torch.Tensor], base_cfg: Any, new_cfg: Any, from_group: str
) -> list[int]:
    """Copy the trained base embedding row of group ``from_group`` into every NEW group row (instead of the builder's random init)."""
    base_groups, new_groups = group_names(base_cfg), group_names(new_cfg)
    if from_group not in base_groups:
        raise ValueError(f"embedding_init_from={from_group!r}: not a base embedding group ({base_groups})")
    key = next((k for k in base_state if k.endswith("dataset_embedding.weight")), None)
    if key is None:
        return []
    src = base_state[key][base_groups.index(from_group)]
    rows = [i for i, g in enumerate(new_groups) if g not in base_groups]
    w = dict(model.named_parameters())[key]
    with torch.no_grad():
        for i in rows:
            w[i].copy_(src.to(w.device, w.dtype))
    return rows


def copy_slot_rows(model: nn.Module, src: int, dst: int) -> list[str]:
    """Copy the stacked-head rows of slot ``src`` into slot ``dst`` (``gate_W`` / ``up_W`` / ``down_W`` / ``down_b`` of every head
    stack): the ``new_slot.init_from`` init -- the new level of theory starts from an existing one's head instead of zero.
    Returns the parameter names touched."""
    names: list[str] = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.rsplit(".", 1)[-1] in _SLOT_STACK and ".head." in f".{name}" and p.ndim >= 2:
                p[dst].copy_(p[src])
                names.append(name)
    return names
