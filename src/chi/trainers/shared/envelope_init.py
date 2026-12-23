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

"""Geometry-envelope initialisation from a JSON of converged values, shared by both trainers (torch-only).

``training.hooks.envelope_init.from`` names a JSON of a run's per-layer cutoff / raw alpha / raw beta (read from
a finished run's logged envelope values): the from-scratch geometry starts at a converged operating point instead of the
scalar init. The multi-process trainer applies it at iteration 0 (``TrainingFeatureManager.maybe_apply_envelope_init``);
the toolkit trainer does too. The values land in the same
envelope modules on both models (the multi-process trainer attention / embedding reuse the HF envelope classes), so the two differ
only in how the layers are reached: :class:`EnvelopeTargets` lists them, :func:`hf_envelope_targets` for the train module / network,
``training_features._mcore_envelope_targets`` for the multi-process trainer's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


__all__ = [
    "EnvelopeTargets",
    "apply_envelope_groups",
    "apply_envelope_init",
    "apply_envelope_state",
    "apply_group_envelopes",
    "copy_into_param",
    "envelope_init_load",
    "envelope_targets",
    "hf_envelope_targets",
    "read_envelope_init",
    "set_envelope_tensors",
]


@dataclass
class EnvelopeTargets:
    """Where the envelopes live: ``layers`` = ``(global 0-based layer index, attention module)``, ``embeddings`` = the
    embedding module(s) holding ``disp_envelope`` / ``embed_group_envelopes`` / ``disp_basis.group_envelopes``."""

    layers: list[tuple[int, Any]] = field(default_factory=list)
    embeddings: list[Any] = field(default_factory=list)


def hf_envelope_targets(model: Any) -> EnvelopeTargets:
    """The envelope modules of a Chi network: ``model.layers[i].self_attn`` and ``model.embed_tokens``.

    ``model`` is the train module (``ChiTrainModel``: the network is its ``potential``), the network itself
    (``ChiForAtomisticsBase``: ``.model`` is the backbone) or the backbone. Without the ``potential`` unwrap a train module has
    no ``.model`` and the targets come out empty, so the init would apply nothing.
    """
    network = getattr(model, "potential", model)
    backbone = getattr(network, "model", network)
    layers = list(getattr(backbone, "layers", None) or [])
    return EnvelopeTargets(
        layers=[(i, getattr(layer, "self_attn", None)) for i, layer in enumerate(layers)],
        embeddings=[e for e in (getattr(backbone, "embed_tokens", None),) if e is not None],
    )


@torch.no_grad()
def copy_into_param(param: torch.Tensor, value: torch.Tensor) -> None:
    """Write ``value`` (global shape) into ``param``, sharded or not.

    Under sharded-parameter FSDP the envelope params are DTensors over a PADDED flat
    buffer, and their local shard shapes do not match what ``distribute_tensor``
    derives from the global shape + placements (rank-local ``[1]`` vs a computed
    ``[0]``), so there is no sound way to slice the incoming values per rank.
    Refuse loudly instead of writing something wrong or crashing inside ``copy_``.
    """
    from torch.distributed.tensor import DTensor

    if isinstance(param, DTensor):
        raise NotImplementedError(
            "training.hooks.envelope_init.from is not supported on sharded (DTensor) parameters: "
            "the envelope parameters are shards of a padded flat buffer, so per-rank slices of the init "
            "values cannot be derived reliably. Launch this run with DP=zero1 or DP=full "
            "(both keep the envelope params as plain tensors), or drop envelope_init."
        )
    param.copy_(value.reshape(param.shape).to(dtype=param.dtype, device=param.device))


@torch.no_grad()
def set_envelope_tensors(
    env: Any,
    cutoff_t: torch.Tensor | None,
    alpha_t: torch.Tensor | None,
    beta_t: torch.Tensor | None,
) -> int:
    """Copy checkpoint envelope values into one ``EnvelopeWithCutoff`` module."""
    applied = 0
    cutoff = getattr(env, "cutoff", None)
    caps = getattr(env, "cutoff_max", None)
    if isinstance(caps, torch.Tensor):
        # Per-head cutoff groups (``HeadGroupEnvelopes``): the layer's scalar init is
        # broadcast to every group as min(seed, cap - cap_margin) -- a group seeded ON its cap
        # (the 30 A layers of a converged seed against a 6 / 12 A cap) would lose its clamp
        # gradient at the first step; alpha / beta likewise unless the config gave explicit
        # per-group inits (``explicit_alpha_beta``).
        g = int(caps.shape[0])
        if cutoff_t is not None and isinstance(cutoff, torch.Tensor):
            margin = float(getattr(env, "cap_margin", 0.0))
            ceiling = (caps.detach().cpu().to(torch.float32) - margin).clamp(min=1.0).to(caps.dtype)
            value = torch.minimum(cutoff_t.reshape(-1).to(caps.dtype)[:1].expand(g), ceiling)
            copy_into_param(cutoff, value)
            applied += 1
        if not bool(getattr(env, "explicit_alpha_beta", False)):
            for raw_name, t in (("raw_alpha_cutoff", alpha_t), ("raw_beta_cutoff", beta_t)):
                raw = getattr(env, raw_name, None)
                if t is not None and isinstance(raw, torch.Tensor):
                    copy_into_param(raw, t.reshape(-1)[:1].expand(g))
                    applied += 1
        return applied
    if cutoff_t is not None and isinstance(cutoff, torch.Tensor):
        copy_into_param(cutoff, cutoff_t)
        applied += 1
    inner = getattr(env, "envelope", None)
    raw_alpha = getattr(inner, "raw_alpha_cutoff", None)
    if alpha_t is not None and isinstance(raw_alpha, torch.Tensor):
        copy_into_param(raw_alpha, alpha_t)
        applied += 1
    raw_beta = getattr(inner, "raw_beta_cutoff", None)
    if beta_t is not None and isinstance(raw_beta, torch.Tensor):
        copy_into_param(raw_beta, beta_t)
        applied += 1
    return applied


def apply_group_envelopes(
    env: Any,
    cutoff_t: torch.Tensor | None,
    alpha_t: torch.Tensor | None,
    beta_t: torch.Tensor | None,
) -> int:
    """Write FULL per-group vectors into one ``HeadGroupEnvelopes`` (dense head groups /
    embedding cutoff groups). Unlike ``set_envelope_tensors`` (which broadcasts a layer SCALAR
    seed to every group under the cap margin), this takes one value per group -- a converged
    snapshot of the same layout -- and only clamps each cutoff to its group's cap."""
    applied = 0
    caps = getattr(env, "cutoff_max", None)
    if not isinstance(caps, torch.Tensor):
        return 0
    g = int(caps.shape[0])
    cutoff = getattr(env, "cutoff", None)
    if cutoff_t is not None and isinstance(cutoff, torch.Tensor) and cutoff_t.numel() == g:
        value = torch.minimum(cutoff_t.reshape(-1).to(caps.dtype), caps.detach().cpu().to(caps.dtype)).clamp(min=1.0)
        copy_into_param(cutoff, value)
        applied += 1
    for raw_name, t in (("raw_alpha_cutoff", alpha_t), ("raw_beta_cutoff", beta_t)):
        raw = getattr(env, raw_name, None)
        if t is not None and isinstance(raw, torch.Tensor) and t.numel() == g:
            copy_into_param(raw, t.reshape(-1).to(raw.dtype))
            applied += 1
    return applied


def apply_envelope_state(targets: EnvelopeTargets, load: dict[str, torch.Tensor]) -> int:
    """Write checkpoint model-state envelope tensors back into the live model.

    Per-layer attention envelopes are stacked under one key, indexed by the
    layer's global ``layer_number``; the disp-embedding envelope lives on the
    first PP stage's embedding.
    """
    cut = load.get("model.decoder.layers.self_attention.envelope.cutoff")
    alp = load.get("model.decoder.layers.self_attention.envelope.envelope.raw_alpha_cutoff")
    bet = load.get("model.decoder.layers.self_attention.envelope.envelope.raw_beta_cutoff")
    applied = 0
    for g, attn in targets.layers:
        env = getattr(attn, "envelope", None) if attn is not None else None
        if env is None and attn is not None:
            env = getattr(attn, "head_envelopes", None)  # per-head cutoff groups
        if env is None:
            continue

        def _row(stack: torch.Tensor | None, idx: int = g) -> torch.Tensor | None:
            return stack[idx] if stack is not None and 0 <= idx < stack.shape[0] else None

        applied += set_envelope_tensors(env, _row(cut), _row(alp), _row(bet))
        # list head groups: the layer's own ``envelope`` is the list group (handled above);
        # ``head_envelopes`` holds the dense groups. ``*.head_groups.*`` stacks are ``(L, G)``.
        hg = getattr(attn, "head_envelopes", None) if attn is not None else None
        if hg is not None and hg is not env:
            applied += apply_group_envelopes(
                hg,
                _row(load.get("model.decoder.layers.self_attention.head_envelopes.cutoff")),
                _row(load.get("model.decoder.layers.self_attention.head_envelopes.raw_alpha_cutoff")),
                _row(load.get("model.decoder.layers.self_attention.head_envelopes.raw_beta_cutoff")),
            )
    for embedding in targets.embeddings:
        disp = getattr(embedding, "disp_envelope", None) if embedding is not None else None
        if disp is not None:
            applied += set_envelope_tensors(
                disp,
                load.get("model.embedding.disp_envelope.cutoff"),
                load.get("model.embedding.disp_envelope.envelope.raw_alpha_cutoff"),
                load.get("model.embedding.disp_envelope.envelope.raw_beta_cutoff"),
            )
        # Embedding cutoff groups (``embed_cutoff_caps``): one ``HeadGroupEnvelopes`` on the embedding.
        eg = getattr(embedding, "embed_group_envelopes", None) if embedding is not None else None
        if eg is not None:
            applied += apply_group_envelopes(
                eg,
                load.get("model.embedding.embed_group_envelopes.cutoff"),
                load.get("model.embedding.embed_group_envelopes.raw_alpha_cutoff"),
                load.get("model.embedding.embed_group_envelopes.raw_beta_cutoff"),
            )
    return applied


def apply_envelope_groups(targets: EnvelopeTargets, head_cutoff: dict, disp_group_cutoff: dict) -> int:
    """Write per-GROUP cutoffs: ``head_envelopes.cutoff[g]`` per layer (``head_cutoff[g][layer]``, g >= 1) and the
    embedding groups' ``disp_basis.group_envelopes.cutoff[g]`` (``disp_group_cutoff[g]``). Values are written as given
    (the modules clamp to their caps in use), so a group transplanted AT its cap stays there, as logged."""
    applied = 0
    for li, attn in targets.layers:
        henv = getattr(attn, "head_envelopes", None) if attn is not None else None
        cutoff = getattr(henv, "cutoff", None)
        if not isinstance(cutoff, torch.Tensor) or not head_cutoff:
            continue
        value = cutoff.detach().clone()
        touched = False
        for g_str, per_layer in head_cutoff.items():
            g = int(g_str)
            if 0 <= g < value.numel() and str(li) in per_layer:
                value[g] = float(per_layer[str(li)])
                touched = True
        if touched:
            copy_into_param(cutoff, value)
            applied += 1
    for embedding in targets.embeddings:
        genv = getattr(getattr(embedding, "disp_basis", None), "group_envelopes", None)
        cutoff = getattr(genv, "cutoff", None)
        if isinstance(cutoff, torch.Tensor) and disp_group_cutoff:
            value = cutoff.detach().clone()
            for g_str, v in disp_group_cutoff.items():
                g = int(g_str)
                if 0 <= g < value.numel():
                    value[g] = float(v)
            copy_into_param(cutoff, value)
            applied += 1
    return applied


def read_envelope_init(src: str | Path) -> dict[str, Any]:
    """The JSON at ``src`` (``training.hooks.envelope_init.from``)."""
    with open(src) as f:
        return json.load(f)


def envelope_init_load(spec: dict[str, Any]) -> tuple[dict[str, torch.Tensor], int]:
    """The JSON as the ``load`` dict of :func:`apply_envelope_state` (stacked per-layer tensors under the multi-process trainer state
    keys) and its layer count. A cutoff-only JSON (a wandb scrape) has no alpha / beta: those keep their init."""
    cutoff, raw_alpha, raw_beta = spec.get("cutoff", {}), spec.get("raw_alpha", {}), spec.get("raw_beta", {})
    n = len(cutoff)

    def _stack(d: dict) -> torch.Tensor | None:
        if not d:
            return None
        return torch.tensor([[float(d[str(i)])] for i in range(n)], dtype=torch.float32)

    load: dict[str, torch.Tensor] = {
        k: t
        for k, t in (
            ("model.decoder.layers.self_attention.envelope.cutoff", _stack(cutoff)),
            ("model.decoder.layers.self_attention.envelope.envelope.raw_alpha_cutoff", _stack(raw_alpha)),
            ("model.decoder.layers.self_attention.envelope.envelope.raw_beta_cutoff", _stack(raw_beta)),
        )
        if t is not None
    }
    disp = spec.get("disp") or {}
    if disp.get("cutoff") is not None:
        load["model.embedding.disp_envelope.cutoff"] = torch.tensor([float(disp["cutoff"])], dtype=torch.float32)
    if spec.get("disp_raw_alpha") is not None:
        load["model.embedding.disp_envelope.envelope.raw_alpha_cutoff"] = torch.tensor(
            [float(spec["disp_raw_alpha"])], dtype=torch.float32
        )
    if spec.get("disp_raw_beta") is not None:
        load["model.embedding.disp_envelope.envelope.raw_beta_cutoff"] = torch.tensor(
            [float(spec["disp_raw_beta"])], dtype=torch.float32
        )
    # Two group schemes coexist: ``head_cutoff`` / ``disp_group_cutoff`` (cutoff-only,
    # per group -> per layer; read from logged values) applied by apply_envelope_groups, and
    # ``head_groups`` / ``embed_groups`` (per-layer per-group cutoff AND raw alpha / beta;
    # read from logged values) applied through the ``load`` dict here. A JSON carries one of them.
    # ``head_groups`` = per-layer per-GROUP vectors for ``head_envelopes``
    # (``{"cutoff": {"<layer>": [g0, g1, ...]}, "raw_alpha": ..., "raw_beta": ...}``); ``embed_groups`` = one vector
    # per field for ``embedding.embed_group_envelopes``.
    hgs = spec.get("head_groups") or {}
    for fld, key in (("cutoff", "cutoff"), ("raw_alpha", "raw_alpha_cutoff"), ("raw_beta", "raw_beta_cutoff")):
        d = hgs.get(fld) or {}
        if d:
            nl = max(int(k) for k in d) + 1
            load[f"model.decoder.layers.self_attention.head_envelopes.{key}"] = torch.tensor(
                [[float(x) for x in d[str(i)]] for i in range(nl)], dtype=torch.float32
            )
    egs = spec.get("embed_groups") or {}
    for fld, key in (("cutoff", "cutoff"), ("raw_alpha", "raw_alpha_cutoff"), ("raw_beta", "raw_beta_cutoff")):
        if egs.get(fld) is not None:
            load[f"model.embedding.embed_group_envelopes.{key}"] = torch.tensor(
                [float(x) for x in egs[fld]], dtype=torch.float32
            )
    return load, n


def apply_envelope_init(spec: dict[str, Any], targets: EnvelopeTargets) -> int:
    """Write the JSON's envelope values into ``targets``; the number of tensors written (0: nothing to apply)."""
    load, n = envelope_init_load(spec)
    if n == 0:
        return 0
    applied = apply_envelope_state(targets, load)
    # Per-head cutoff GROUPS (``head_cutoff``: {group: {layer: cutoff}}, groups >= 1 -- group 0 is the layer's own
    # ``envelope`` on the list path) and embedding cutoff groups (``disp_group_cutoff``: {group: cutoff}). Cutoffs only
    # (what a wandb scrape carries); alpha / beta keep their init.
    applied += apply_envelope_groups(targets, spec.get("head_cutoff") or {}, spec.get("disp_group_cutoff") or {})
    return applied


envelope_targets = hf_envelope_targets
