# SPDX-License-Identifier: Apache-2.0
"""Shared builders of the real-``TrainingStrategy`` tests (CPU): a tiny Chi training network, a fixed overfit batch, a
minimal run config, and the assembly of the strategy out of the parts ``chi.trainers.toolkit.main`` wires together."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from nvalchemi.data import AtomicData
from nvalchemi.training import OptimizerConfig, TrainingStrategy
from omegaconf import OmegaConf

from chi.config.runconfig import ROUTE_DEFAULTS
from chi.trainers.toolkit.hooks import build_hooks
from chi.trainers.toolkit.losses import build_stacked_loss_fn
from chi.trainers.toolkit.main import _prepare_network
from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly, toolkit_optimizer_setup
from chi.trainers.toolkit.training_fn import chi_training_fn
from tests.conftest import make_tiny_train_model, pack_synthetic_samples, set_seed


def tiny_batch(natoms: Sequence[int] = (5, 4, 3), *, seed: int = 0):
    """One packed batch with NONZERO random energy / force targets (zero targets make a loss decrease trivial)."""
    g = torch.Generator().manual_seed(seed)
    samples = []
    for n in natoms:
        d = AtomicData(
            positions=torch.rand((n, 3), generator=g) * 4.0,
            atomic_numbers=torch.randint(1, 20, (n,), generator=g),
            cell=torch.eye(3).unsqueeze(0) * 10.0,
            pbc=torch.zeros(1, 3, dtype=torch.bool),
            charge=torch.zeros(1, 1),
            spin=torch.zeros(1, 1),
            energy=torch.randn(1, 1, generator=g),
            forces=torch.randn(n, 3, generator=g),
        )
        d.add_system_property("dataset_id", torch.zeros(1, 1, dtype=torch.long))
        samples.append(d)
    return pack_synthetic_samples(samples, max_atoms_per_pack=16, fixed_num_packs=2)


def tiny_model(seed: int = 0):
    """A tiny randomly initialised ``ChiTrainModel`` with direct stacked energy / force heads."""
    set_seed(seed)
    return make_tiny_train_model()


def run_config(
    save_dir: Path | str,
    *,
    steps: int,
    lr: float = 1e-3,
    save_interval: int = 0,
    clip_grad: float = 1.0,
    ema_decay: float | None = None,
    spike: dict[str, Any] | None = None,
    optimizer: dict[str, Any] | None = None,
):
    """The ``training:`` block the assembly reads (constant LR unless ``optimizer`` overrides), as an OmegaConf node."""
    hooks: dict[str, Any] = {}
    if ema_decay is not None:
        hooks["ema"] = {"enabled": True, "decay": ema_decay}
    if spike is not None:
        hooks["grad_spike_skip"] = {"enabled": True, **spike}
    training = {
        "optimizer": {"lr": lr, "weight_decay": 0.0, "lr_decay_style": "constant", "clip_grad": clip_grad, **(optimizer or {})},
        "schedule": {"train_iters": steps, "log_interval": 1},
        "batch": {"global_batch_size": 1},
        "hooks": hooks,
        "checkpoint": {"save": str(save_dir), "save_interval": save_interval},
        "logging": {},
    }  # fmt: skip
    return OmegaConf.create({"training": training, "job": {"run_name": "tiny"}, "cluster": {}})


def assemble(
    model: Any,
    run_cfg: Any,
    *,
    hooks: list[Any] | None = None,
    extra_hooks: Sequence[Any] = (),
    training_fn: Any = chi_training_fn,
) -> TrainingStrategy:
    """The real strategy, built as ``main`` builds it: the training routes, ``toolkit_optimizer_setup``'s optimizer and LR
    lambdas on ``AdamWDecayMatrixOnly``, the identity stacked-loss bridge, and the hook list of ``build_hooks``.

    ``hooks`` replaces the ``build_hooks`` list (tests that pin one hook's behaviour name their hooks); ``extra_hooks`` are
    appended to it (registered last, after the checkpoint hook).
    """
    # the tiny network is the dense-attention layout, which the bf16 backbone route does not cover: the shipped roots' default is off here
    _prepare_network(model, {"routes": {**ROUTE_DEFAULTS, "bf16_backbone": False}}, "cpu", 0, eval_only=False)
    setup = toolkit_optimizer_setup(model, run_cfg.training)
    loss_fn = build_stacked_loss_fn(model)
    if hooks is None:
        hooks = build_hooks(run_cfg, model, None, loss_fn=loss_fn, device="cpu")
    return TrainingStrategy(
        models=model,
        optimizer_configs=[
            OptimizerConfig(
                optimizer_cls=AdamWDecayMatrixOnly,
                optimizer_kwargs=setup["optimizer_kwargs"],
                scheduler_cls=torch.optim.lr_scheduler.LambdaLR,
                scheduler_kwargs={"lr_lambda": setup["lr_lambdas"]},
            )
        ],
        loss_fn=loss_fn,
        training_fn=training_fn,
        devices=[torch.device("cpu")],
        num_steps=setup["train_iters"],
        hooks=[*hooks, *extra_hooks],
    )
