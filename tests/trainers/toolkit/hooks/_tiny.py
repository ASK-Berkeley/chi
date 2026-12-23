# SPDX-License-Identifier: Apache-2.0
"""A tiny ChiTrainModel-like module, optimizer and fake strategy for the checkpoint tests (CPU only)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from chi.trainers.shared.param_groups import DECAY, ENVELOPE, GROUP_KEY, NO_DECAY


class TinyPotential(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.lin1 = nn.Linear(4, 3)
        self.lin2 = nn.Linear(3, 2)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g)
        self.register_buffer("table", torch.randn(2, generator=g, dtype=torch.float64))


class TinyTrainModel(nn.Module):
    """``.potential`` plus loss tensors under ``group_losses``, like ChiTrainModel."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.potential = TinyPotential(seed)
        self.group_losses = nn.ModuleDict({"energy": nn.Module()})
        self.group_losses["energy"].register_buffer("coef", torch.tensor([1.0 + seed, 2.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.potential.lin2(torch.tanh(self.potential.lin1(x))).square().mean()


def make_optimizer(
    model: nn.Module,
    *,
    weight_decay: float = 0.1,
    lin2_weight_kind: str = ENVELOPE,
    lr: float = 1e-2,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    """Three kinds of groups in named-parameter order: decay (lin1), then lin2.weight, then lin2.bias (no_decay)."""
    p = dict(model.named_parameters())
    spec = [
        (DECAY, [p["potential.lin1.weight"], p["potential.lin1.bias"]], weight_decay),
        (lin2_weight_kind, [p["potential.lin2.weight"]], 0.0),
        (NO_DECAY, [p["potential.lin2.bias"]], 0.0),
    ]
    groups = [{"params": ps, "weight_decay": wd, GROUP_KEY: kind} for kind, ps, wd in spec]
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: 1.0 / (1 + s)] * len(groups))
    return opt, sched


def train_steps(model: nn.Module, opt: Any, sched: Any, n: int, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x = torch.randn(5, 4, generator=g)
        opt.zero_grad()
        model(x).backward()
        opt.step()
        sched.step()


class FakeEMA:
    def __init__(self, model: nn.Module) -> None:
        self.shadow = [p.detach().clone() for _, p in model.potential.named_parameters()]
        self.num_updates = 0
        self.reset_calls = 0

    def reset_from_current(self) -> None:
        self.reset_calls += 1


def make_ctx(model: nn.Module, opt: Any, sched: Any, *, step: int, hooks: list[Any] | None = None) -> SimpleNamespace:
    strategy = SimpleNamespace(
        models={"main": model},
        hooks=list(hooks or []),
        step_count=step,
        batch_count=step * 2,
        epoch_count=0,
        epoch_step_count=0,
    )
    strategy.register_hook = strategy.hooks.append
    return SimpleNamespace(
        step_count=step,
        batch_count=step * 2,
        epoch=0,
        optimizers=[opt],
        lr_schedulers=[sched],
        models=strategy.models,
        workflow=strategy,
    )


class FakeConfig:
    def to_dict(self) -> dict[str, Any]:
        return {"name": "tiny"}
