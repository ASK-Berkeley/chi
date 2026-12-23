# SPDX-License-Identifier: Apache-2.0
"""``training.hooks.init_from_checkpoint``: a fresh run from the weights of a native Chi checkpoint.

:func:`init_from_checkpoint` loads the checkpoint with ``ChiModel.from_checkpoint`` and copies its ``.potential`` weights into
the training network (``train_model.potential``). The key layout of the two networks is the same: a checkpoint tensor
``model.layers.0...`` lands in ``potential.model.layers.0...`` of the training module.

The head stack's module name comes from the supervision spec (``derive_heads_spec``): a gradient run's network names it
``grad_efs_stack`` while the checkpoint of a gradient twin (or a run built from another spec) names the same stack
``efs_stack``. Every tensor under it has the same suffix and shape, so the keys differ only in the prefix
``heads.<name>.``. :func:`align_head_names` renames a checkpoint's head prefix to the network's when exactly one network head
prefix lacks a match and its key suffixes coincide with the checkpoint prefix's; anything ambiguous is left alone so the
mismatch error still names the keys.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from nvalchemi_models.models.chi import ChiModel

from chi.export.serving_metadata import remember_source


__all__ = ["ConstructionMismatch", "align_head_names", "init_from_checkpoint"]

logger = logging.getLogger(__name__)

_PREFIX = "heads."


def _by_head(keys: Iterable[str]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for k in keys:
        if k.startswith(_PREFIX):
            name, _, rest = k[len(_PREFIX) :].partition(".")
            out.setdefault(name, set()).add(rest)
    return out


def align_head_names(state: Mapping[str, Any], model_keys: Iterable[str]) -> tuple[dict[str, Any], dict[str, str]]:
    """``(state with head prefixes renamed to the network's, {checkpoint head name: network head name})``."""
    src, tgt = _by_head(state), _by_head(model_keys)
    free_src = {s: ks for s, ks in src.items() if s not in tgt}
    free_tgt = {t: ks for t, ks in tgt.items() if t not in src}
    rename: dict[str, str] = {}
    for s, ks in free_src.items():
        match = [t for t, kt in free_tgt.items() if kt == ks and t not in rename.values()]
        if len(match) == 1:
            rename[s] = match[0]
    if not rename:
        return dict(state), {}
    out = {}
    for k, v in state.items():
        if k.startswith(_PREFIX):
            name, _, rest = k[len(_PREFIX) :].partition(".")
            if name in rename:
                k = f"{_PREFIX}{rename[name]}.{rest}"
        out[k] = v
    return out, rename


class ConstructionMismatch(ValueError):
    """``init_from_checkpoint``: the checkpoint's tensors do not fit the run's network (another construction: head slots, datasets,
    dataset-embedding rows or the architecture)."""


def _construction(config: Any, state: Mapping[str, Any]) -> str:
    """``"<n> head slots / <n> datasets / <n> dataset-embedding rows (hidden <h> x <l> layers)"`` of a network config + state."""
    slots = sum(len(spec.get("slots", [])) for spec in (getattr(config, "heads", None) or {}).values())
    emb = state.get("model.embed_tokens.dataset_embedding.weight")
    rows = int(emb.shape[0]) if emb is not None else 0
    return (
        f"{slots} head slots / {len(getattr(config, 'dataset_list', None) or [])} datasets / {rows} dataset-embedding rows "
        f"(hidden {getattr(config, 'hidden_size', '?')} x {getattr(config, 'num_hidden_layers', '?')} layers)"
    )


def init_from_checkpoint(
    train_model: torch.nn.Module,
    path: str,
    *,
    extra_missing_ok: Iterable[str] = (),
    rank: int = 0,
) -> dict[str, str]:
    """Copy the weights of the native Chi checkpoint ``path`` into ``train_model.potential`` (strict up to the non-persistent
    ``dataset_to_group`` buffer and the key prefixes in ``extra_missing_ok``). Returns the renamed head stacks
    (checkpoint name -> network name). Call it before ``prepare_for_training`` and before the bf16 rounding of the masters, which
    keeps an already-rounded checkpoint."""
    source = ChiModel.from_checkpoint(path, device="cpu")
    network = train_model.potential
    # the checkpoint's presets / variants / isolated-atom references travel into every checkpoint this run saves (chi.export.serving_metadata)
    remember_source(train_model, source.potential.config)
    state, renamed = align_head_names(source.potential.state_dict(), network.state_dict().keys())
    own = network.state_dict()
    if any(k in own and tuple(v.shape) != tuple(own[k].shape) for k, v in state.items()):
        raise ConstructionMismatch(
            f"init_from_checkpoint={path}: the checkpoint is built for {_construction(source.potential.config, state)}, this run "
            f"for {_construction(network.config, own)}; init_from_checkpoint takes a checkpoint of the run root's own construction "
            "(for a gradient run, the scripts/graft_direct_to_gradient.py output of a direct model of that root), and a released "
            "model is fine-tuned through scripts/cut_release_slot.py and its 1-slot root"
        )
    if renamed and rank == 0:
        logger.info("init_from_checkpoint: head stacks renamed checkpoint -> network: %s", renamed)
    incompatible = network.load_state_dict(state, strict=False)
    allowed = tuple(extra_missing_ok)
    bad = [k for k in incompatible.missing_keys if "dataset_to_group" not in k and not k.startswith(allowed)] + list(
        incompatible.unexpected_keys
    )
    if bad:
        raise ValueError(f"init_from_checkpoint={path}: state dict mismatch {bad[:8]}")
    del source, state
    if rank == 0:
        logger.info("init_from_checkpoint: weights from %s", path)
    return renamed
