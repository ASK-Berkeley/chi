# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""WDPolicy: which parameters are excluded from weight decay, by name and rank."""

import pytest

from chi.trainers.shared.wd_policy import WDPolicy, wd_excluded


MCORE = {
    "decoder.layers.3.self_attention.q_layernorm.weight": 1,
    "decoder.layers.3.self_attention.k_layernorm.weight": 1,
    "decoder.layers.3.self_attention.linear_qkv.layer_norm_weight": 1,  # fused input norm
    "decoder.layers.3.mlp.linear_fc1.layer_norm_weight": 1,  # fused pre-MLP norm
    "decoder.layers.3.self_attention.post_self_attn_layernorm.weight": 1,
    "decoder.layers.3.mlp.post_mlp_layernorm.weight": 1,
    "decoder.final_layernorm.weight": 1,
    "embedding.atomic_norm.weight": 1,
    "embedding.disp_norm.weight": 1,
    "embedding.atomic_embedding.weight": 2,
    "embedding.dataset_embedding.weight": 2,
    "embedding.charge_embedding.weight": 2,
    "embedding.charge_embedding.bias": 1,
    "embedding.disp_basis.rbf.log_width": 1,
    "embedding.disp_envelope.cutoff": 1,
    "decoder.layers.3.self_attention.linear_qkv.weight": 2,
    "decoder.layers.3.mlp.linear_fc1.weight": 2,
    "heads.efs_stack.head.gate_W": 3,
    "heads.efs_stack.head.down_b": 2,
}
HF = {
    "model.layers.3.self_attn.q_norm.weight": 1,
    "model.layers.3.self_attn.k_norm.weight": 1,
    "model.layers.3.input_layernorm.weight": 1,
    "model.layers.3.post_attention_layernorm.weight": 1,
    "model.layers.3.pre_feedforward_layernorm.weight": 1,
    "model.layers.3.post_feedforward_layernorm.weight": 1,
    "model.norm.weight": 1,
    "model.embed_tokens.atomic_norm.weight": 1,
    "model.embed_tokens.atomic_embedding.weight": 2,
    "model.embed_tokens.dataset_embedding.weight": 2,
    "model.layers.3.self_attn.q_proj.weight": 2,
}


def _excluded(policy, names):
    return {n for n, d in names.items() if wd_excluded(n, d, policy)}


def test_default_matches_megatron_classic_rule():
    p = WDPolicy()
    assert p.is_default
    for names in (MCORE, HF):
        ex = _excluded(p, names)
        assert ex == {n for n, d in names.items() if d == 1 or n.endswith(".bias")}
        # the classic rule decays the embedding tables and the head bias table (2-D)
        assert not any(n.endswith("_embedding.weight") and d == 2 and n in ex for n, d in names.items())


def test_qk_only_decays_exactly_the_qk_gains():
    p = WDPolicy(norms="qk")
    for names in (MCORE, HF):
        ex = _excluded(p, names)
        decayed_norms = {n for n in names if n not in ex and names[n] == 1}
        assert decayed_norms == {
            n for n in names if ".q_layernorm." in n or ".k_layernorm." in n or ".q_norm." in n or ".k_norm." in n
        }


def test_all_norms_decayed_but_rbf_envelope_bias_not():
    p = WDPolicy(norms="all")
    ex = _excluded(p, MCORE)
    assert "decoder.layers.3.self_attention.linear_qkv.layer_norm_weight" not in ex
    assert "decoder.layers.3.mlp.post_mlp_layernorm.weight" not in ex
    assert "decoder.final_layernorm.weight" not in ex
    assert "embedding.disp_norm.weight" not in ex
    assert "embedding.disp_basis.rbf.log_width" in ex
    assert "embedding.disp_envelope.cutoff" in ex
    assert "embedding.charge_embedding.bias" in ex
    ex_hf = _excluded(p, HF)
    assert "model.norm.weight" not in ex_hf and "model.layers.3.input_layernorm.weight" not in ex_hf


def test_embeddings_false_excludes_only_the_two_tables():
    p = WDPolicy(embeddings=False)
    ex = _excluded(p, MCORE)
    assert "embedding.atomic_embedding.weight" in ex and "embedding.dataset_embedding.weight" in ex
    assert "embedding.charge_embedding.weight" not in ex  # a (H, 1) linear, not a lookup table
    assert "decoder.layers.3.mlp.linear_fc1.weight" not in ex and "heads.efs_stack.head.gate_W" not in ex


def test_biases_true_decays_biases():
    assert not wd_excluded("embedding.charge_embedding.bias", 1, WDPolicy(biases=True))
    assert wd_excluded("embedding.charge_embedding.bias", 1, WDPolicy())


def test_from_cfg_and_validation():
    assert WDPolicy.from_cfg(None).is_default
    p = WDPolicy.from_cfg({"norms": "all", "embeddings": False})
    assert p.norms == "all" and p.embeddings is False and p.biases is False
    with pytest.raises(ValueError):
        WDPolicy(norms="qkv")
