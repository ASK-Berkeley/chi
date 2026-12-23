# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The training step's profiler stage ranges: ``chi::forward_and_loss`` (``chi_training_fn``, forward + energy backward + loss)
and ``chi::energy_backward`` (the gradient head's force / stress autograd), so a trace splits into forward / force double backward
/ optimizer. Without an active profiler they are no-ops: the losses are bitwise the same."""

from __future__ import annotations

import torch
from nvalchemi.data import AtomicData
from torch.profiler import ProfilerActivity, profile

from chi.trainers.toolkit.training_fn import chi_training_fn
from tests.conftest import make_tiny_gradient_heads, make_tiny_train_model, pack_synthetic_samples, set_seed


def _batch():
    gen = torch.Generator().manual_seed(0)
    samples = []
    for n in (5, 4):
        d = AtomicData(
            positions=torch.rand((n, 3), generator=gen) * 4.0,
            atomic_numbers=torch.randint(1, 20, (n,), generator=gen),
            cell=torch.eye(3).unsqueeze(0) * 6.0,
            pbc=torch.ones(1, 3, dtype=torch.bool),
            charge=torch.zeros(1, 1),
            spin=torch.zeros(1, 1),
            energy=torch.randn(1, 1, generator=gen),
            forces=torch.randn(n, 3, generator=gen),
        )
        d.add_system_property("dataset_id", torch.zeros(1, 1, dtype=torch.long))
        samples.append(d)
    return pack_synthetic_samples(samples, max_atoms_per_pack=16, fixed_num_packs=1)


def test_training_step_emits_the_stage_ranges_and_they_are_no_ops():
    set_seed(0)
    model = make_tiny_train_model(heads=make_tiny_gradient_heads(with_stress=False), direct_forces=False)
    model.train()
    batch = _batch()
    plain = {k: v.detach().clone() for k, v in chi_training_fn(model, batch).items()}
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        traced = chi_training_fn(model, batch)
    names = {e.name for e in prof.events()}
    assert "chi::forward_and_loss" in names, sorted(n for n in names if n.startswith("chi"))
    assert "chi::energy_backward" in names, sorted(n for n in names if n.startswith("chi"))
    assert plain.keys() == traced.keys()
    for k in plain:
        assert torch.equal(plain[k], traced[k].detach()), k
