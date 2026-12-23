# SPDX-License-Identifier: Apache-2.0
"""The toolkit trains DIRECT heads: a CPU smoke through the real ``TrainingStrategy``, plus the route and sharding guards.

A tiny ``ChiTrainModel`` with direct stacked energy / force heads is driven for a few optimizer steps (chi's loss bridge,
training_fn and ``AdamWDecayMatrixOnly``) over one packed batch. ``training_routes`` refuses gradient heads on CUDA without the
list-attention kernels; ``_sharding_mode`` rejects a mistyped mode. (The EMA, checkpoint and update hooks have their own tests
under ``tests/trainers/toolkit/hooks``.)
"""

from __future__ import annotations

import math

import pytest
import torch
from nvalchemi.data import AtomicData
from nvalchemi.training import OptimizerConfig, TrainingStrategy
from omegaconf import OmegaConf

from chi.config.runconfig import ROUTE_DEFAULTS
from chi.trainers.toolkit.losses import build_stacked_loss_fn
from chi.trainers.toolkit.main import _sharding_mode
from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly
from chi.trainers.toolkit.routes import training_routes
from chi.trainers.toolkit.training_fn import chi_training_fn
from tests.conftest import make_tiny_train_model, pack_synthetic_samples, set_seed


STEPS = 3


class _Losses:
    """``chi_training_fn`` that keeps every step's ``loss/<task>`` values."""

    def __init__(self) -> None:
        self.steps: list[dict[str, float]] = []

    def __call__(self, model, batch):
        out = chi_training_fn(model, batch)
        self.steps.append({k: float(v.detach()) for k, v in out.items()})
        return out


def _batch():
    gen = torch.Generator().manual_seed(0)
    samples = []
    for n in (5, 4):  # a crystal-sized and a smaller sample, one pack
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


def test_tiny_direct_heads_train_on_the_toolkit():
    set_seed(0)
    model = make_tiny_train_model().train()
    assert not getattr(model, "_has_gradient_head", False)  # direct heads
    batch = _batch()
    recorder = _Losses()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    strategy = TrainingStrategy(
        models=model,
        optimizer_configs=[
            OptimizerConfig(
                optimizer_cls=AdamWDecayMatrixOnly,
                optimizer_kwargs={"lr": 1e-3, "weight_decay": 0.0, "model": model},
            )
        ],
        loss_fn=build_stacked_loss_fn(model),
        training_fn=recorder,
        devices=[torch.device("cpu")],
        num_steps=STEPS,
    )
    strategy.run([batch] * STEPS)

    assert strategy.step_count == STEPS
    assert len(recorder.steps) == STEPS
    assert all(math.isfinite(v) for step in recorder.steps for v in step.values())
    assert any(k.startswith("loss/") and "energy" in k for k in recorder.steps[0])
    moved = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach(), before[n])]
    assert moved, "no parameter moved over the toolkit steps"


def test_gradient_heads_need_the_list_kernels_to_train_on_cuda():
    """Gradient heads in TRAIN mode on CUDA with ``model.routes.fused_list_attention: off`` are refused; CPU, direct heads and the
    kernel line pass (the routes are built only, no CUDA is touched)."""
    eager = {"routes": {**ROUTE_DEFAULTS, "fused_list_attention": "off"}}
    kernels = {"routes": dict(ROUTE_DEFAULTS)}
    with pytest.raises(ValueError, match="model.routes.fused_list_attention"):
        training_routes(eager, direct_forces=False, device="cuda")
    training_routes(eager, direct_forces=False, device="cpu")
    training_routes(eager, direct_forces=True, device="cuda")
    training_routes(kernels, direct_forces=False, device="cuda")


def test_a_mistyped_sharding_mode_raises():
    assert _sharding_mode(OmegaConf.create({"toolkit": {"sharding": "zero1"}})) == "zero1"
    assert _sharding_mode(OmegaConf.create({})) == "ddp"
    with pytest.raises(ValueError, match="Unknown training.toolkit.sharding"):
        _sharding_mode(OmegaConf.create({"toolkit": {"sharding": "zero-1"}}))
