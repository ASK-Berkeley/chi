# SPDX-License-Identifier: Apache-2.0
"""A fine-tune on the default class resolves the CUDA-graphed force vjp off (the compiled force vjp stays on); an explicit
``force_vjp_cuda_graph: true`` with fine-tuning is refused."""

from __future__ import annotations

import pytest

from chi.config.runconfig import make_model_config, validate_trainer_knobs
from tests.config import resolve_fixture


def test_a_finetune_root_resolves_the_force_vjp_graph_off():
    cfg = resolve_fixture("gradft_finetune")
    routes = make_model_config(cfg)["routes"]
    assert routes["compiled_force_vjp"] is True
    assert routes["force_vjp_cuda_graph"] is False
    validate_trainer_knobs(cfg, "toolkit")


def test_an_explicit_force_vjp_graph_with_finetune_is_refused():
    with pytest.raises(ValueError, match="training.finetune with the CUDA-graphed force vjp"):
        validate_trainer_knobs(
            resolve_fixture("gradft_finetune", ["model.routes.force_vjp_cuda_graph=true"]), "toolkit"
        )
