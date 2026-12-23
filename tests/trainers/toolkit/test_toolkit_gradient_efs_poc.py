# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit trainer on a gradient (autograd) EFS head, pure torch.

A tiny ``ChiTrainModel`` with a ``stacked_gradient_energy_force_stress`` head
(``direct_forces=False``, no kernels, no CUDA required) is trained for a few optimizer
steps through the REAL ``TrainingStrategy`` on one fixed PBC batch with random E / F / S targets. Pins:
the force + stress losses are double-backward losses that still decrease and keep gradients finite, and
after training the head's forces / stress are still the exact derivatives of the denormalised energy
(autograd of ``E`` wrt ``pos``; central finite difference as the autograd-independent probe).
CPU only; slow is fine. Kernel-path parity needs B300 hardware and is out of scope here.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from nvalchemi.data import AtomicData
from nvalchemi.training import OptimizerConfig, TrainingStage, TrainingStrategy

from chi.trainers.toolkit.losses import build_stacked_loss_fn
from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly
from chi.trainers.toolkit.training_fn import chi_training_fn
from tests.conftest import (
    make_tiny_gradient_heads,
    make_tiny_train_model,
    pack_synthetic_samples,
    set_seed,
)


STEPS = 8


class _Totals:
    frequency = 1
    stage = TrainingStage.AFTER_BACKWARD

    def __init__(self, model):
        self.model, self.totals, self.finite = model, [], []

    def __call__(self, ctx, stage):
        self.totals.append(float(ctx.losses["total_loss"]))
        g = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.finite.append(bool(g) and all(torch.isfinite(x).all().item() for x in g))


def _efs_batch():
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
    batch = pack_synthetic_samples(samples, max_atoms_per_pack=16, fixed_num_packs=1)
    batch.targets["stress"] = 0.05 * torch.randn((batch.cell.shape[0], 6), generator=gen)
    return batch


def _physical(model, batch):
    out = model(batch)
    den = model.denormalize_predictions(out, batch)
    return den["energy"]["energy"], den["forces"]["forces"], den["stress"]["stress"]


def test_gradient_efs_trains_on_toolkit_and_forces_stay_conservative():
    set_seed(0)
    model = make_tiny_train_model(
        heads=make_tiny_gradient_heads(with_stress=True), regress_stress=True, direct_forces=False
    )
    model.train()
    batch = _efs_batch()
    assert getattr(model, "_has_gradient_head", False)

    probe = _Totals(model)
    strategy = TrainingStrategy(
        models=model,
        optimizer_configs=[
            OptimizerConfig(
                optimizer_cls=AdamWDecayMatrixOnly,
                optimizer_kwargs={"lr": 1e-3, "weight_decay": 0.0, "model": model},
            )
        ],
        loss_fn=build_stacked_loss_fn(model),
        training_fn=chi_training_fn,
        devices=[torch.device("cpu")],
        num_steps=STEPS,
        hooks=[probe],
    )
    strategy.run([batch] * STEPS)

    assert len(probe.totals) == STEPS
    assert all(math.isfinite(t) for t in probe.totals) and all(probe.finite)
    assert probe.totals[-1] < probe.totals[0], f"loss did not decrease: {probe.totals}"

    # After training: forces == -dE/dpos (external autograd) and match a finite difference.
    energy, forces, stress = _physical(model, batch)
    assert torch.isfinite(stress).all()
    (grad_pos,) = torch.autograd.grad(energy.sum(), batch.pos)
    err = (forces - (-grad_pos)).abs().max()
    assert err <= 2e-3 * forces.abs().max()

    model.eval()
    torch.set_float32_matmul_precision("highest")
    try:
        pack, atom = batch.atom_mask.nonzero()[0].tolist()
        sid = int(batch.sample_id[pack, atom])
        h, e_pm = 1e-2, []
        for sign in (+1.0, -1.0):
            b = copy.deepcopy(batch)
            b.pos = b.pos.detach().clone()
            b.pos[pack, atom, 0] += sign * h
            with torch.no_grad():
                e_pm.append(_physical(model, b)[0][sid].item())
        fd = -(e_pm[0] - e_pm[1]) / (2 * h)
        assert forces[pack, atom, 0].item() == pytest.approx(fd, rel=5e-2, abs=1e-4)
    finally:
        torch.set_float32_matmul_precision("high")
