# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``envelope_init`` on the list layer: the per-layer scalar seeds the list envelope, the
``head_groups`` stacks seed the dense ``head_envelopes`` per group (clamped to the caps only), and
``embed_groups`` seeds the embedding cutoff groups."""

import pytest
import torch
from torch import nn


pytest.importorskip("nvalchemi_models")

from nvalchemi_models.models.chi._network import EnvelopeWithCutoff, HeadGroupEnvelopes  # noqa: E402

from chi.trainers.mcore.training_features import _apply_envelope_state  # noqa: E402
from chi.trainers.shared.envelope_init import apply_group_envelopes as _apply_group_envelopes  # noqa: E402


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.envelope = EnvelopeWithCutoff(
            learnable_cutoff_init=5.0,
            envelope_alpha_init=7.5,
            envelope_beta_init=5.0,
            cutoff_max=6.0,
        )
        self.head_envelopes = HeadGroupEnvelopes([6.0, 30.0], [5.0, 5.0], [7.5, 7.5], [5.0, 5.0], cap_margin=1.0)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()


class _Network(nn.Module):
    """The attributes the envelope targets read: ``model.layers[i].self_attn`` and ``model.embed_tokens``."""

    def __init__(self, layers=2):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer() for _ in range(layers)])
        self.model.embed_tokens = nn.Module()
        self.model.embed_tokens.disp_envelope = None
        self.model.embed_tokens.embed_group_envelopes = HeadGroupEnvelopes(
            [6.0, 30.0], [5.0, 5.0], [7.5, 7.5], [5.0, 5.0], cap_margin=1.0
        )


class _Model(nn.Module):
    """Megatron's container stand-in: ``iter_networks`` reads ``.potential``."""

    def __init__(self, layers=2):
        super().__init__()
        self.potential = _Network(layers)


def test_group_envelopes_take_full_vectors_clamped_to_caps():
    env = HeadGroupEnvelopes([6.0, 30.0], [5.0, 5.0], [7.5, 7.5], [5.0, 5.0])
    n = _apply_group_envelopes(env, torch.tensor([5.9, 31.0]), torch.tensor([1.5, 2.5]), torch.tensor([0.5, 0.7]))
    assert n == 3
    assert torch.allclose(env.cutoff, torch.tensor([5.9, 30.0]))  # the dense group may sit ON its cap
    assert torch.allclose(env.raw_alpha_cutoff, torch.tensor([1.5, 2.5]))
    assert torch.allclose(env.raw_beta_cutoff, torch.tensor([0.5, 0.7]))
    # a wrong-length vector is ignored, not broadcast
    assert _apply_group_envelopes(env, torch.tensor([3.0]), None, None) == 0


def test_layer_seeds_list_envelope_dense_groups_and_embedding_groups():
    model = _Model(layers=2)
    load = {
        "model.decoder.layers.self_attention.envelope.cutoff": torch.tensor([[5.3], [6.0]]),
        "model.decoder.layers.self_attention.envelope.envelope.raw_alpha_cutoff": torch.tensor([[7.1], [7.2]]),
        "model.decoder.layers.self_attention.envelope.envelope.raw_beta_cutoff": torch.tensor([[4.1], [4.2]]),
        "model.decoder.layers.self_attention.head_envelopes.cutoff": torch.tensor([[5.3, 12.8], [6.0, 30.0]]),
        "model.decoder.layers.self_attention.head_envelopes.raw_alpha_cutoff": torch.tensor([[7.1, 8.9], [7.2, 9.0]]),
        "model.decoder.layers.self_attention.head_envelopes.raw_beta_cutoff": torch.tensor([[4.1, 3.0], [4.2, 3.1]]),
        "model.embedding.embed_group_envelopes.cutoff": torch.tensor([3.72, 4.73]),
        "model.embedding.embed_group_envelopes.raw_alpha_cutoff": torch.tensor([3.8, 4.7]),
        "model.embedding.embed_group_envelopes.raw_beta_cutoff": torch.tensor([2.9, 3.2]),
    }
    applied = _apply_envelope_state(model, load)
    assert applied == 2 * 3 + 2 * 3 + 3
    l0, l1 = model.potential.model.layers
    assert torch.allclose(l0.self_attn.envelope.cutoff, torch.tensor([5.3]))
    assert torch.allclose(l1.self_attn.envelope.cutoff, torch.tensor([6.0]))
    assert torch.allclose(l0.self_attn.head_envelopes.cutoff, torch.tensor([5.3, 12.8]))
    assert torch.allclose(l1.self_attn.head_envelopes.cutoff, torch.tensor([6.0, 30.0]))
    assert torch.allclose(l1.self_attn.head_envelopes.raw_alpha_cutoff, torch.tensor([7.2, 9.0]))
    assert torch.allclose(model.potential.model.embed_tokens.embed_group_envelopes.cutoff, torch.tensor([3.72, 4.73]))
    assert torch.allclose(
        model.potential.model.embed_tokens.embed_group_envelopes.raw_beta_cutoff, torch.tensor([2.9, 3.2])
    )


def test_without_group_sections_the_old_behaviour_holds():
    model = _Model(layers=1)
    before = model.potential.model.layers[0].self_attn.head_envelopes.cutoff.clone()
    applied = _apply_envelope_state(
        model, {"model.decoder.layers.self_attention.envelope.cutoff": torch.tensor([[5.5]])}
    )
    assert applied == 1
    assert torch.allclose(model.potential.model.layers[0].self_attn.head_envelopes.cutoff, before)
