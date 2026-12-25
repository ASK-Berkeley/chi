# SPDX-License-Identifier: Apache-2.0
"""The bf16 backbone follows the model layout: a dense-attention root resolves it to false and trains; an explicit true on that
layout is refused when the model config is built."""

from __future__ import annotations

import logging
import math

import pytest
import torch
from nvalchemi.training import OptimizerConfig, TrainingStrategy

from chi.config.precision import FP32
from chi.config.runconfig import make_model_config
from chi.trainers.toolkit.losses import build_stacked_loss_fn
from chi.trainers.toolkit.main import _prepare_network
from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly
from tests.config import resolve_fixture
from tests.conftest import make_tiny_train_model, set_seed
from tests.trainers.toolkit.test_toolkit_direct_tiny import _batch, _Losses


def test_a_dense_root_resolves_without_the_bf16_backbone_and_takes_a_cpu_step(caplog):
    fields = make_model_config(resolve_fixture("tiny_dense"))
    assert fields["head_cutoff_caps"] is None
    assert fields["routes"]["bf16_backbone"] is False
    assert fields["precision_policy"] == FP32

    set_seed(0)
    model = make_tiny_train_model().train()  # the tiny network is the dense layout too
    assert model.config.head_cutoff_caps is None
    with caplog.at_level(logging.INFO, logger="chi.trainers.toolkit.main"):
        _prepare_network(model, {"routes": fields["routes"]}, "cpu", 0, eval_only=False)
    assert any("model.routes:" in m and "bf16_backbone=False" in m for m in caplog.messages)
    recorder = _Losses()
    strategy = TrainingStrategy(
        models=model,
        optimizer_configs=[
            OptimizerConfig(
                optimizer_cls=AdamWDecayMatrixOnly, optimizer_kwargs={"lr": 1e-3, "weight_decay": 0.0, "model": model}
            )
        ],
        loss_fn=build_stacked_loss_fn(model),
        training_fn=recorder,
        devices=[torch.device("cpu")],
        num_steps=1,
    )
    strategy.run([_batch()])
    assert strategy.step_count == 1
    assert recorder.steps and all(math.isfinite(v) for v in recorder.steps[0].values())


def test_an_explicit_bf16_backbone_on_a_dense_root_is_refused():
    cfg = resolve_fixture("tiny_dense", ["model.routes.bf16_backbone=true"])
    with pytest.raises(
        ValueError, match=r"model.routes.bf16_backbone: true needs the fused list attention layout.*head_cutoff_caps"
    ):
        make_model_config(cfg)
