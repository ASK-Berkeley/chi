# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which parameters get weight decay -- a name/shape rule shared by both trainers.

Names are the train module's (``potential.<network name>``) or the bare network names: every predicate strips the ``potential.``
prefix first (:func:`chi.trainers.shared.param_groups.strip_potential_prefix`), so the anchored final-norm pattern below sees
``model.norm.weight`` either way.

the multi-process trainer's default (and the toolkit's ``AdamWDecayMatrixOnly``) is "decay everything except
1-D tensors and biases": every RMSNorm gain, RBF centre/width and envelope scalar is free,
while the atomic / dataset embedding TABLES (2-D) are decayed. ``WDPolicy`` makes the three
contested groups explicit:

* ``norms``:      ``"none"`` (default, classic), ``"qk"`` (decay the QK-norm gains only -- the
                  Qwen3-Next recipe) or ``"all"`` (every RMSNorm gain, including the Gemma-style
                  sandwich norms, the embedding norms and the final norm).
* ``embeddings``: ``True`` (default, classic: the tables are decayed) or ``False`` (OLMo-2 style:
                  ``atomic_embedding`` / ``dataset_embedding`` tables excluded).
* ``biases``:     ``True`` to decay biases (default ``False``).

Everything else keeps the classic rule: other 1-D tensors (RBF, envelopes, loss coefficients,
normalizer tables are buffers anyway) are never decayed; 2-D+ weights always are.

Name conventions covered (multi-process trainer | HF): ``*.q_layernorm.weight`` | ``*.q_norm.weight``,
``*.k_layernorm.weight`` | ``*.k_norm.weight``, ``*layernorm.weight`` (post_self_attn /
post_mlp / final) | ``*_layernorm.weight`` / ``model.norm.weight``, the TE-fused
``*.layer_norm_weight`` (input / pre-MLP norms folded into linear_qkv / linear_fc1), and the
embedding norms ``embedding.*_norm.weight`` | ``embed_tokens.*_norm.weight``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from chi.trainers.shared.param_groups import strip_potential_prefix


_QK_NORM = re.compile(r"\.(q|k)_(layernorm|norm)\.weight$")
_ANY_NORM = re.compile(r"(layernorm\.weight|layer_norm_weight|_norm\.weight|^model\.norm\.weight|\.norm\.weight)$")
_EMBEDDING_TABLE = re.compile(r"\.(atomic|dataset)_embedding\.weight$")


@dataclass(frozen=True)
class WDPolicy:
    norms: str = "none"  # none | qk | all
    embeddings: bool = True
    biases: bool = False

    def __post_init__(self) -> None:
        if self.norms not in ("none", "qk", "all"):
            raise ValueError(f"WDPolicy.norms must be none|qk|all, got {self.norms!r}")

    @property
    def is_default(self) -> bool:
        return self.norms == "none" and self.embeddings and not self.biases

    @classmethod
    def from_cfg(cls, cfg) -> WDPolicy:
        """Build from a config mapping (``training.optimizer.wd_policy``); None -> default."""
        if cfg is None:
            return cls()
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: getattr(cfg, k, d))
        return cls(
            norms=str(get("norms", "none")),
            embeddings=bool(get("embeddings", True)),
            biases=bool(get("biases", False)),
        )


def is_norm_gain(name: str) -> bool:
    return bool(_ANY_NORM.search(strip_potential_prefix(name)))


def is_qk_norm_gain(name: str) -> bool:
    return bool(_QK_NORM.search(strip_potential_prefix(name)))


def is_embedding_table(name: str) -> bool:
    return bool(_EMBEDDING_TABLE.search(strip_potential_prefix(name)))


def wd_excluded(name: str, ndim: int, policy: WDPolicy) -> bool:
    """True if the parameter must get weight-decay multiplier 0 under ``policy``.

    Mirrors the multi-process trainer's ``get_standard_config_overrides`` (``len(shape)==1 or name.endswith(
    ".bias")`` -> no decay) with the policy's carve-outs. Norm gains and biases are 1-D, so
    they are decided before the generic 1-D rule; embedding tables are 2-D and decided after.
    """
    name = strip_potential_prefix(name)
    if name.endswith(".bias"):
        return not policy.biases
    if is_norm_gain(name):
        if policy.norms == "all":
            return False
        if policy.norms == "qk":
            return not is_qk_norm_gain(name)
        return True
    if ndim <= 1:
        return True
    if is_embedding_table(name):
        return not policy.embeddings
    return False
