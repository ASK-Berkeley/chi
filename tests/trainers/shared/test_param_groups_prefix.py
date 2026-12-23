# SPDX-License-Identifier: Apache-2.0
"""Parameter-name matching under the train module's ``potential.`` prefix (hand-built name lists, no model build)."""

from __future__ import annotations

import pytest

from chi.trainers.shared.param_groups import (
    ENVELOPE_PARAM_GLOBS,
    is_envelope_param,
    is_head_param,
    strip_potential_prefix,
)
from chi.trainers.shared.wd_policy import (
    WDPolicy,
    is_embedding_table,
    is_norm_gain,
    is_qk_norm_gain,
    wd_excluded,
)


# (bare network name, ndim) as the package names them (``_network.py``, ``_heads/stacked.py``)
NETWORK_PARAMS = [
    ("model.embed_tokens.atomic_embedding.weight", 2),
    ("model.embed_tokens.dataset_embedding.weight", 2),
    ("model.embed_tokens.disp_envelope.cutoff", 1),
    ("model.embed_tokens.disp_envelope.envelope.raw_alpha_cutoff", 1),
    ("model.embed_tokens.disp_envelope.envelope.raw_beta_cutoff", 1),
    ("model.embed_tokens.embed_group_envelopes.cutoff", 1),
    ("model.embed_tokens.embed_group_envelopes.raw_alpha_cutoff", 1),
    ("model.embed_tokens.disp_basis.group_envelopes.raw_beta_cutoff", 1),
    ("model.layers.0.self_attn.envelope.cutoff", 1),
    ("model.layers.0.self_attn.envelope.envelope.raw_alpha_cutoff", 1),
    ("model.layers.0.self_attn.head_envelopes.cutoff", 1),
    ("model.layers.0.self_attn.head_envelopes.raw_beta_cutoff", 1),
    ("model.layers.0.self_attn.q_norm.weight", 1),
    ("model.layers.0.self_attn.k_norm.weight", 1),
    ("model.layers.0.self_attn.q_proj.weight", 2),
    ("model.layers.0.input_layernorm.weight", 1),
    ("model.layers.0.post_attention_layernorm.weight", 1),
    ("model.norm.weight", 1),
    ("heads.omol.gate_W", 3),
    ("heads.omol.down_b", 2),
]
GROUP_LOSS_PARAMS = [("group_losses.omol.coef", 1)]


def _prefixed(name: str) -> str:
    return "potential." + name


@pytest.mark.parametrize("name", ["model.norm.weight", "heads.a.gate_W"])
def test_strip_potential_prefix(name):
    assert strip_potential_prefix(_prefixed(name)) == name
    assert strip_potential_prefix(name) == name
    assert strip_potential_prefix("potential.potential.x") == "potential.x"  # one level only


@pytest.mark.parametrize("prefixed", [False, True])
def test_envelope_globs_select_exactly_the_envelope_params(prefixed):
    assert ENVELOPE_PARAM_GLOBS == ("*.cutoff", "*.raw_alpha_cutoff", "*.raw_beta_cutoff")
    envelope = {n for n, _ in NETWORK_PARAMS if n.endswith(("cutoff", "raw_alpha_cutoff", "raw_beta_cutoff"))}
    assert len(envelope) == 10
    for name, _ in NETWORK_PARAMS + GROUP_LOSS_PARAMS:
        full = _prefixed(name) if prefixed else name
        assert is_envelope_param(full) == (name in envelope), full


@pytest.mark.parametrize("prefixed", [False, True])
def test_head_group_only_matches_the_head_stacks(prefixed):
    for name, _ in NETWORK_PARAMS + GROUP_LOSS_PARAMS:
        full = _prefixed(name) if prefixed else name
        assert is_head_param(full) == name.startswith("heads."), full


@pytest.mark.parametrize("prefixed", [False, True])
def test_name_predicates(prefixed):
    def f(n):
        return _prefixed(n) if prefixed else n

    assert is_qk_norm_gain(f("model.layers.3.self_attn.q_norm.weight"))
    assert is_qk_norm_gain(f("model.layers.3.self_attn.k_norm.weight"))
    assert not is_qk_norm_gain(f("model.norm.weight"))
    # the anchored ``^model\.norm\.weight`` alternative must still see the final norm behind the prefix
    for n in ("model.norm.weight", "model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_norm.weight"):
        assert is_norm_gain(f(n)), n
    assert not is_norm_gain(f("model.layers.0.self_attn.q_proj.weight"))
    assert is_embedding_table(f("model.embed_tokens.atomic_embedding.weight"))
    assert is_embedding_table(f("model.embed_tokens.dataset_embedding.weight"))
    assert not is_embedding_table(f("model.layers.0.self_attn.q_proj.weight"))


@pytest.mark.parametrize(
    ("policy", "excluded"),
    [
        (WDPolicy(), {"model.norm.weight", "model.layers.0.self_attn.q_norm.weight"}),
        (WDPolicy(norms="qk"), {"model.norm.weight"}),
        (WDPolicy(norms="all"), set()),
    ],
)
def test_wd_excluded_norm_policies_agree_for_both_namings(policy, excluded):
    norm_names = [
        "model.norm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.input_layernorm.weight",
    ]
    for name in norm_names:
        want = name in excluded or (policy.norms == "none") or (policy.norms == "qk" and "q_norm" not in name)
        for full in (name, _prefixed(name)):
            assert wd_excluded(full, 1, policy) == want, (policy, full)


@pytest.mark.parametrize("prefixed", [False, True])
def test_wd_excluded_embeddings_and_matrices(prefixed):
    def f(n):
        return _prefixed(n) if prefixed else n

    emb = f("model.embed_tokens.atomic_embedding.weight")
    assert not wd_excluded(emb, 2, WDPolicy())
    assert wd_excluded(emb, 2, WDPolicy(embeddings=False))
    assert not wd_excluded(f("model.layers.0.self_attn.q_proj.weight"), 2, WDPolicy())
    assert not wd_excluded(f("heads.omol.down_b"), 2, WDPolicy())  # a 2-D head bias tensor is a matrix
    assert wd_excluded(f("model.layers.0.self_attn.envelope.cutoff"), 1, WDPolicy())
    assert wd_excluded(f("model.some.bias"), 1, WDPolicy())
    assert not wd_excluded(f("model.some.bias"), 1, WDPolicy(biases=True))
