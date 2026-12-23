# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``training.hooks.envelope_init`` on a head-cutoff-group layer seeds ``min(seed, cap - margin)``.

A group seeded ON its cap (a converged 30 A layer against a 6 / 12 A cap) has no clamp
gradient once one step pushes the raw value past the cap, so the seed keeps
the envelope's ``cap_margin`` (1 A in the network) below it. The envelope is a stand-in with the attributes the init reads
(the network's own class is private to the model package).
"""

import torch
from torch import nn

from chi.trainers.shared.envelope_init import set_envelope_tensors as _set_envelope_tensors


class HeadGroupEnvelopes(nn.Module):
    """Per-head cutoff groups: ``cutoff`` / ``raw_alpha_cutoff`` / ``raw_beta_cutoff`` parameters, the ``cutoff_max`` caps and ``cap_margin``."""

    def __init__(self, caps, cutoff, raw_alpha, raw_beta, *, cap_margin):
        super().__init__()
        self.cutoff_max = torch.tensor(caps)
        self.cutoff = nn.Parameter(torch.tensor(cutoff))
        self.raw_alpha_cutoff = nn.Parameter(torch.tensor(raw_alpha))
        self.raw_beta_cutoff = nn.Parameter(torch.tensor(raw_beta))
        self.cap_margin = cap_margin


def _env(margin):
    return HeadGroupEnvelopes([6.0, 12.0, 30.0], [5.0, 11.0, 29.0], [7.5] * 3, [5.0] * 3, cap_margin=margin)


def test_seed_stays_below_the_caps():
    env = _env(1.0)
    n = _set_envelope_tensors(env, torch.tensor([30.0]), torch.tensor([2.0]), torch.tensor([1.0]))
    assert n == 3
    assert env.cutoff.tolist() == [5.0, 11.0, 29.0]
    assert env.raw_alpha_cutoff.tolist() == [2.0] * 3 and env.raw_beta_cutoff.tolist() == [1.0] * 3
    # a seed below every ceiling is taken as is
    _set_envelope_tensors(env, torch.tensor([3.9]), None, None)
    assert torch.allclose(env.cutoff, torch.full((3,), 3.9))
    # a seed between the ceilings clips only the narrow groups
    _set_envelope_tensors(env, torch.tensor([10.3]), None, None)
    assert torch.allclose(env.cutoff, torch.tensor([5.0, 10.3, 10.3]))


def test_zero_margin_is_the_old_rule():
    env = _env(0.0)
    _set_envelope_tensors(env, torch.tensor([30.0]), None, None)
    assert env.cutoff.tolist() == [6.0, 12.0, 30.0]


def test_margin_never_pushes_below_the_one_angstrom_clamp():
    env = HeadGroupEnvelopes([1.5, 6.0], [1.0, 5.0], [7.5] * 2, [5.0] * 2, cap_margin=1.0)
    _set_envelope_tensors(env, torch.tensor([30.0]), None, None)
    assert env.cutoff.tolist() == [1.0, 5.0]
