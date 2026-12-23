# SPDX-License-Identifier: Apache-2.0
"""LoRA on the Chi gradient-force training network (CPU, tiny): a zero ``B`` leaves the predictions bitwise unchanged, the forces stay
``-dE/dx`` (central finite difference) with a live adapter, the rank dropout acts in training mode only, the trainable set is the adapters (count, targets), and the double backward of the force
loss reaches A / B while every frozen parameter stays bitwise."""

from __future__ import annotations

import copy

import pytest
import torch
from nvalchemi_models.models.chi.training import (
    LoRAConfig,
    apply_lora,
    freeze_except,
    lora_modules,
    trainable_parameter_count,
)

from tests.finetune._tiny import gradient_heads, slot, synthetic_batch, tiny_config, tiny_train_model


def _model():
    return tiny_train_model(tiny_config(gradient_heads([slot("t", "ds", mean=0.5, std=2.0)]), ["ds"]), seed=0).eval()


def _predict(tm, batch):
    den = tm.denormalize_predictions(tm(batch), batch)
    return den["t_energy"]["energy"].detach().clone(), den["t_forces"]["forces"].detach().clone()


def _randomise_b(network, scale=0.05):
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in lora_modules(network).values():
            p.B.copy_(torch.randn(p.B.shape, generator=g) * scale)


def test_a_zero_b_adapter_is_bitwise_the_base_network():
    tm = _model()
    batch = synthetic_batch(0, "ds")
    e0, f0 = _predict(tm, batch)
    report = apply_lora(tm.potential, LoRAConfig(rank=4, alpha=8.0), seed=1)
    assert report.modules
    assert all(float(p.B.abs().max()) == 0.0 for p in lora_modules(tm.potential).values())
    e1, f1 = _predict(tm, batch)
    assert torch.equal(e0, e1) and torch.equal(f0, f1)


def test_forces_match_a_central_finite_difference_with_a_live_adapter():
    tm = _model()
    apply_lora(tm.potential, LoRAConfig(rank=4, alpha=8.0), seed=1)
    _randomise_b(tm.potential)
    assert any(float(p.B.abs().max()) > 0 for p in lora_modules(tm.potential).values())
    torch.set_float32_matmul_precision("highest")
    batch = synthetic_batch(0, "ds", sizes=(5,))
    with torch.no_grad():
        _, forces = _predict(tm, batch)
    pack, atom = (batch.atom_mask.nonzero()[0]).tolist()
    sid = int(batch.sample_id[pack, atom])
    h, energies = 1e-3, []
    for sign in (+1.0, -1.0):
        shifted = copy.deepcopy(batch)
        shifted.pos = shifted.pos.detach().clone()
        shifted.pos[pack, atom, 0] += sign * h
        with torch.no_grad():
            e, _ = _predict(tm, shifted)
        energies.append(e[sid])
    fd = -(energies[0] - energies[1]).item() / (2 * h)
    assert forces[pack, atom, 0].item() == pytest.approx(fd, rel=5e-2, abs=1e-5)


def test_rank_dropout_acts_in_training_mode_only():
    tm = _model()
    apply_lora(tm.potential, LoRAConfig(rank=4, alpha=8.0, dropout=0.5), seed=1)
    _randomise_b(tm.potential)
    batch = synthetic_batch(0, "ds")
    tm.eval()
    e0, f0 = _predict(tm, batch)
    e1, f1 = _predict(tm, batch)
    assert torch.equal(e0, e1) and torch.equal(f0, f1)
    # train mode: the Bernoulli mask over the rank components is drawn per access, so two merged weights differ
    lw = next(iter(lora_modules(tm.potential).values()))
    weight = torch.zeros(lw.B.shape[0], lw.A.shape[1])
    lw.train()
    torch.manual_seed(0)
    draws = [lw(weight) for _ in range(8)]
    assert any(not torch.equal(draws[0], d) for d in draws[1:])
    lw.eval()
    assert torch.equal(lw(weight), lw(weight))


def test_the_trainable_set_is_the_adapters():
    tm = _model()
    base_total = sum(p.numel() for p in tm.potential.parameters())
    cfg = LoRAConfig(rank=4, alpha=8.0)
    rep = apply_lora(tm.potential, cfg, seed=1)
    freeze_except(tm.potential)
    mods = dict(tm.potential.named_modules())
    expect = sum(cfg.rank * (mods[n].weight.shape[0] + mods[n].weight.shape[1]) for n in rep.modules)
    assert trainable_parameter_count(tm.potential) == expect == rep.n_lora_params
    assert len(rep.modules) == len(cfg.targets) * tm.potential.config.num_hidden_layers
    assert all(m.rsplit(".", 1)[-1] in cfg.targets for m in rep.modules)
    # the adapters are the only addition: the base weights moved under parametrizations.weight.original
    assert sum(p.numel() for p in tm.potential.parameters()) == base_total + rep.n_lora_params


def test_the_double_backward_reaches_the_adapters_and_frozen_parameters_stay():
    tm = _model()
    apply_lora(tm.potential, LoRAConfig(rank=4, alpha=8.0), seed=1)
    freeze_except(tm.potential)
    tm.train()
    before = {n: p.detach().clone() for n, p in tm.named_parameters() if not p.requires_grad}
    g = torch.Generator().manual_seed(
        11
    )  # labels for the slot's two tasks: an energy + force loss (the force term is a double backward)
    batch = synthetic_batch(
        0,
        "ds",
        targets={"t_energy": torch.randn(2, generator=g), "t_forces": 0.1 * torch.randn(1, 16, 3, generator=g)},
    )
    opt = torch.optim.AdamW([p for p in tm.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        sum(
            tm(batch, mode="train")["loss"].values()
        ).backward()  # energy + force loss: the force term is a double backward
        opt.step()
    mods = lora_modules(tm.potential)
    assert all(p.B.grad is not None and torch.isfinite(p.B.grad).all() for p in mods.values())
    assert any(float(p.B.abs().max()) > 0 for p in mods.values())  # B moved off zero
    for n, p in tm.named_parameters():
        if n in before:
            assert torch.equal(p, before[n]), f"frozen parameter moved: {n}"
