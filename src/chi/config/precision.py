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

"""The training precision policies: their names, the per-parameter dtype spec of each, and the ONE refusal function
both models call (``validate_policy``).

Single-sourced because two trainers read the same ``training.precision.policy`` string: the multi-process trainer argv bridge
(``chi.trainers.mcore.configs``) with its model (``chi.trainers.mcore.model.precision``), and the toolkit's
``chi.config.runconfig.make_model_config``. Both import the names from here.

Parameter roles are keyed by HF parameter names only (``BF16_BACKBONE_WHITELIST``). The multi-process trainer twin keeps its own
module-based cast (the multi-process trainer model's ``bfloat16`` ``_BF16_ATTENTION_LINEARS`` / ``_BF16_MLP_LINEARS``);
a test maps every multi-process trainer tensor to its HF pieces with the bridge's pure
mapper (``chi.trainers.mcore.model.hf_to_mcore_weights.mcore_tensors_to_hf``) and pins that cast's RESULT to this spec, so
the names are never kept twice.

Import-light: no multi-process-trainer imports, no transformers, and torch only inside the dtype accessors, because
``chi.config.runconfig`` is torch-free at import time and reads the policy names from here.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import torch


FP32 = "fp32"
FP32_WITH_BF16_ATTN_MLP = "fp32-with-bf16-attn-mlp"
# The bf16 BACKBONE policy: the multi-process trainer ``--bf16`` (bf16 decoder weights, fp32 master weights in the distributed
# optimizer, fp32 grad accumulate / reduce) with Chi's whitelist cast: only the decoder's GEMMs and norms go bf16,
# every Chi-owned tensor (geometry, envelopes, embedding, heads, fp64 tables) keeps its dtype. GEMMs + pre-norms +
# q/k norms bf16; the residual stream, post-norms and final norm stay fp32 (the default policy). The multi-process-trainer-only
# "fp32-with-bf16-attn-mlp-proj" and the whole-stream "bf16-backbone" are not supported (no counterpart in the model package).
BF16_BACKBONE_FP32_RESIDUAL = "bf16-backbone-fp32-residual"
# (The toolkit-only legacy whole-stream autocast policy "bf16" is not supported: it is an unknown policy.)

# Every accepted ``training.precision.policy`` string, in one order (error messages, the multi-process trainer argv bridge).
ALL_POLICIES = (
    FP32,
    FP32_WITH_BF16_ATTN_MLP,
    BF16_BACKBONE_FP32_RESIDUAL,
)
# The policies the Megatron-Core trainer runs (``chi.trainers.mcore.model.build_mcore_model``). None emits ``--bf16`` / ``--fp16``: the
# network keeps fp32 masters and the bf16 backbone is the Bf16Backbone training route. The scoped autocast policy
# ``fp32-with-bf16-attn-mlp`` is the toolkit trainer's autocast context and has no Megatron counterpart.
MCORE_POLICIES = (
    FP32,
    BF16_BACKBONE_FP32_RESIDUAL,
)
# The policies the HF model accepts (``validate_policy(cfg, "hf")``).
HF_POLICIES = frozenset({FP32, FP32_WITH_BF16_ATTN_MLP, BF16_BACKBONE_FP32_RESIDUAL})
BF16_BACKBONE_POLICIES = frozenset({BF16_BACKBONE_FP32_RESIDUAL})


class Role(enum.Enum):
    """What a parameter is to the precision policy (see the policy table below)."""

    GEMM_WEIGHT = "gemm_weight"  # q / k / v / o, the folded radial-gate rows, fc1 (gate, up), fc2 (down)
    PRENORM_GAIN = "prenorm_gain"  # pre-attention / pre-MLP RMSNorm gains (TE fuses them into the next GEMM)
    QK_NORM_GAIN = "qk_norm_gain"  # q / k RMSNorm gains (act on the bf16 GEMM output)
    POST_NORM_GAIN = "post_norm_gain"  # post-attention / post-MLP norms and the final norm (act on the stream)
    READOUT_WEIGHT = "readout_weight"  # the dir-value readout ``dir_value_proj_weight``
    OTHER = "other"  # embedding, envelopes, heads, loss coefficients: fp32 (fp64 tables) on every policy


# HF names per decoder layer, relative to ``model.layers.{i}.``. The multi-process trainer twins (derived by the mapper, never stored):
# q/k/v (+ rad_q/rad_k when folded) -> self_attention.linear_qkv.weight (rows [qkv | gq | gk]); input_layernorm ->
# linear_qkv.layer_norm_weight; q/k_norm -> self_attention.{q,k}_layernorm; o_proj -> linear_proj; gate/up ->
# mlp.linear_fc1; pre_feedforward_layernorm -> linear_fc1.layer_norm_weight; down_proj -> linear_fc2; the post norms
# -> post_self_attn_layernorm / post_mlp_layernorm; dir_value_proj_weight keeps its name.
BF16_BACKBONE_WHITELIST: Mapping[str, Role] = MappingProxyType(
    {
        "self_attn.q_proj.weight": Role.GEMM_WEIGHT,
        "self_attn.k_proj.weight": Role.GEMM_WEIGHT,
        "self_attn.v_proj.weight": Role.GEMM_WEIGHT,
        "self_attn.rad_q.weight": Role.GEMM_WEIGHT,
        "self_attn.rad_k.weight": Role.GEMM_WEIGHT,
        "self_attn.o_proj.weight": Role.GEMM_WEIGHT,
        "mlp.gate_proj.weight": Role.GEMM_WEIGHT,
        "mlp.up_proj.weight": Role.GEMM_WEIGHT,
        "mlp.down_proj.weight": Role.GEMM_WEIGHT,
        "input_layernorm.weight": Role.PRENORM_GAIN,
        "pre_feedforward_layernorm.weight": Role.PRENORM_GAIN,
        "self_attn.q_norm.weight": Role.QK_NORM_GAIN,
        "self_attn.k_norm.weight": Role.QK_NORM_GAIN,
        "post_attention_layernorm.weight": Role.POST_NORM_GAIN,
        "post_feedforward_layernorm.weight": Role.POST_NORM_GAIN,
        "self_attn.dir_value_proj_weight": Role.READOUT_WEIGHT,
    }
)
# The radial-gate projections are GEMM weights because they ride the multi-process trainer's fused QKV GEMM (the gate fold, a constant). ``radial_gate_in_qkv=False`` describes a pre-fold multi-process trainer layout (``rad_q`` / ``rad_k`` their own fp32
# Linear), kept for reading such checkpoints.
GATE_IN_QKV_NAMES = frozenset({"self_attn.rad_q.weight", "self_attn.rad_k.weight"})
# Model-level HF names outside the decoder layers.
MODEL_ROLES: Mapping[str, Role] = MappingProxyType({"model.norm.weight": Role.POST_NORM_GAIN})

_LAYER_NAME = re.compile(r"^model\.layers\.\d+\.(.+)$")


def role_of(hf_name: str, *, radial_gate_in_qkv: bool = True) -> Role:
    """The policy role of one HF parameter name (``Role.OTHER`` for everything off the whitelist)."""
    # names seen from the training module carry the network's attribute prefix (``ChiTrainModel.potential``)
    hf_name = hf_name.removeprefix("potential.")
    if hf_name in MODEL_ROLES:
        return MODEL_ROLES[hf_name]
    match = _LAYER_NAME.match(hf_name)
    if match is None:
        return Role.OTHER
    rest = match.group(1)
    if rest in GATE_IN_QKV_NAMES and not radial_gate_in_qkv:
        return Role.OTHER
    return BF16_BACKBONE_WHITELIST.get(rest, Role.OTHER)


def _torch_dtype(bf16: bool) -> torch.dtype:
    import torch

    return torch.bfloat16 if bf16 else torch.float32


@dataclass(frozen=True)
class PolicySpec:
    """The per-role dtype map of one policy. Buffers (the fp64 normalizer / element-reference tables) are never cast.

    ``bf16_compute`` / ``bf16_wgrad`` are ``None`` for the autocast-island policies (``fp32-with-bf16-attn-mlp*``):
    they cast activations at region boundaries, so the dtype a weight meets is a property of the op, not of the
    parameter. The dir-value readout is listed in neither set: it is bf16 exactly when the policy pins it
    (``readout_bf16``; the precision class decides it elsewhere, ``dir_value_readout.py``).
    """

    name: str
    bf16_storage: frozenset[
        Role
    ]  # roles the multi-process trainer stores in bf16 (multi-process trainer ``--bf16`` + the whitelist cast)
    bf16_compute: frozenset[Role] | None  # roles whose forward operand is RNE16(fp32 master)
    bf16_wgrad: frozenset[Role] | None  # roles whose weight gradient is computed against the bf16 value
    residual_dtype: str  # the residual stream between decoder layers ("float32" / "bfloat16")
    readout_bf16: bool  # the policy pins the dir-value readout GEMM to bf16, whatever TF32 says
    ema_input: str = "storage"  # the EMA averages the multi-process trainer storage dtype: RNE16 for bf16 roles

    @property
    def bf16_backbone(self) -> bool:
        return self.name in BF16_BACKBONE_POLICIES

    def mcore_storage_dtype(self, role: Role) -> torch.dtype:
        """The dtype the multi-process trainer stores a parameter of this role in (fp32 masters live in the optimizer)."""
        return _torch_dtype(role in self.bf16_storage)

    def compute_dtype(self, role: Role) -> torch.dtype:
        """The dtype the forward GEMM / norm meets this role's weight in."""
        if role is Role.READOUT_WEIGHT:
            return _torch_dtype(self.readout_bf16)
        if self.bf16_compute is None:
            raise ValueError(f"precision policy {self.name!r} has no per-role compute map (autocast islands)")
        return _torch_dtype(role in self.bf16_compute)

    def wgrad_fp32(self, role: Role) -> bool:
        """Whether this role's weight gradient is fp32 end to end (False: bf16-rounded, then accumulated in fp32)."""
        if role is Role.READOUT_WEIGHT:
            return not self.readout_bf16
        if self.bf16_wgrad is None:
            raise ValueError(f"precision policy {self.name!r} has no per-role weight-gradient map (autocast islands)")
        return role not in self.bf16_wgrad


_BACKBONE_COMPUTE = frozenset({Role.GEMM_WEIGHT, Role.PRENORM_GAIN, Role.QK_NORM_GAIN})
# GEMM weight gradients stay fp32 (TE's fused wgrad: bf16 operands, fp32 accumulate and result); the gains are
# applied as bf16 values, so their gradients are bf16-rounded.
_BACKBONE_BF16_WGRAD = frozenset({Role.PRENORM_GAIN, Role.QK_NORM_GAIN})

POLICY_SPECS: Mapping[str, PolicySpec] = MappingProxyType(
    {
        FP32: PolicySpec(FP32, frozenset(), frozenset(), frozenset(), "float32", readout_bf16=False),
        FP32_WITH_BF16_ATTN_MLP: PolicySpec(
            FP32_WITH_BF16_ATTN_MLP, frozenset(), None, None, "float32", readout_bf16=False
        ),
        BF16_BACKBONE_FP32_RESIDUAL: PolicySpec(
            BF16_BACKBONE_FP32_RESIDUAL,
            _BACKBONE_COMPUTE,
            _BACKBONE_COMPUTE,
            _BACKBONE_BF16_WGRAD,
            "float32",
            readout_bf16=True,
        ),
    }
)


def policy_spec(policy: str) -> PolicySpec:
    """The ``PolicySpec`` of a policy name (the legacy toolkit ``bf16`` hook has none)."""
    try:
        return POLICY_SPECS[policy]
    except KeyError:
        raise ValueError(
            f"precision policy {policy!r} has no per-parameter spec; one of {sorted(POLICY_SPECS)}"
        ) from None


def ema_input_dtypes(
    names: Sequence[str], policy: str, *, radial_gate_in_qkv: bool = True
) -> list[torch.dtype | None]:
    """The dtype the EMA reads each named HF parameter in (``None`` = as stored, fp32): the multi-process trainer STORAGE dtype of its
    role -- ``torch.bfloat16`` for the bf16-storage roles, so the toolkit averages RNE16 of its fp32
    masters exactly as the multi-process trainer averages its bf16 model params. Policies without a spec (the legacy toolkit ``bf16``
    autocast) read everything as stored."""
    spec = POLICY_SPECS.get(policy)
    if spec is None or spec.ema_input != "storage":
        return [None] * len(names)
    bf16 = _torch_dtype(True)
    out: list[torch.dtype | None] = []
    for name in names:
        dtype = spec.mcore_storage_dtype(role_of(name, radial_gate_in_qkv=radial_gate_in_qkv))
        out.append(dtype if dtype == bf16 else None)
    return out


def _field(cfg: Any, name: str, default: Any) -> Any:
    """``cfg.name`` on a config object, ``cfg[name]`` on a mapping (``DictConfig``), ``default`` when absent."""
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _hf_layout_problems(cfg: Any) -> list[str]:
    """The HF port implements exactly one layout: the list path with head cutoff groups and the folded gate."""
    problems = []
    if _field(cfg, "head_cutoff_caps", None) is None:
        problems.append(
            "head_cutoff_caps: only the list layout (the image list with head cutoff groups) is ported; every "
            "other attention path would feed a bf16 activation to an fp32 o_proj"
        )
    return problems


def validate_policy(cfg: Any, model: str, *, policy: str | None = None) -> None:
    """The ONE refusal function of the precision policies; both models call it. Raises ``ValueError``.

    Args:
        cfg: the model config -- an ``ChiConfig`` (``model="hf"``) or the run config's ``model:`` block
            (``model="mcore"``, the argv bridge).
        model: ``"hf"`` or ``"mcore"``.
        policy: the policy name; ``None`` reads ``cfg.precision_policy`` (default ``fp32``). The multi-process trainer bridge passes
            ``training.precision.policy``, which the ``model:`` block does not carry.

    Every policy must be one ``model`` runs. in the multi-process trainer the bf16-backbone policies refuse the local (non-TE) spec
    (the local spec has no fused pre-norm): its standalone pre-norms would be cast to bf16 and fed the fp32 residual stream. On HF they accept
    only the list layout (head cutoff groups).
    """
    if model not in ("hf", "mcore"):
        raise ValueError(f"validate_policy: model must be 'hf' or 'mcore', got {model!r}")
    if policy is None:
        policy = _field(cfg, "precision_policy", FP32) or FP32
    accepted = HF_POLICIES if model == "hf" else MCORE_POLICIES
    if model == "mcore" and policy not in accepted:
        raise ValueError(
            f"training.precision.policy={policy!r} is not run by the Megatron-Core trainer: it runs fp32 "
            "(training.precision.policy=fp32) or the bf16 backbone (model.routes.bf16_backbone: true)"
            + (
                "; fp32-with-bf16-attn-mlp is the toolkit trainer's scoped autocast policy (chi.trainers.toolkit)."
                if policy == FP32_WITH_BF16_ATTN_MLP
                else "."
            )
        )
    if policy not in accepted:
        raise ValueError(
            f"precision policy {policy!r} is not accepted by the {model} model; expected one of {sorted(accepted)}."
        )
    if policy not in BF16_BACKBONE_POLICIES:
        return
    # both trainers run the same network (the multi-process trainer wraps the model package's training network)
    problems = _hf_layout_problems(cfg)
    if problems:
        raise ValueError(f"precision policy {policy!r} on the {model} model does not support: " + "; ".join(problems))


__all__ = [
    "ALL_POLICIES",
    "ema_input_dtypes",
    "BF16_BACKBONE_FP32_RESIDUAL",
    "BF16_BACKBONE_POLICIES",
    "BF16_BACKBONE_WHITELIST",
    "FP32",
    "FP32_WITH_BF16_ATTN_MLP",
    "GATE_IN_QKV_NAMES",
    "HF_POLICIES",
    "MCORE_POLICIES",
    "MODEL_ROLES",
    "POLICY_SPECS",
    "PolicySpec",
    "Role",
    "policy_spec",
    "role_of",
    "validate_policy",
]
