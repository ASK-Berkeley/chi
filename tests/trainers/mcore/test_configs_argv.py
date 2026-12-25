# SPDX-License-Identifier: Apache-2.0
"""``to_megatron_argv`` on a composed run config: precision and parallelism refusals.

Megatron runs fp32 for every policy (the bf16 backbone is the network's own training route), so the argv never carries
``--bf16`` / ``--fp16``; the per-layer CUDA graphs and every non-data-parallel layout are refused at the bridge. Composition
only resolves YAML (no dataset, no GPU, no Megatron).
"""

from __future__ import annotations

import pytest

from chi.config.runconfig import clear_active_run_config
from chi.trainers.mcore.configs import to_megatron_argv
from tests.config import resolve_root


# the Megatron per-layer CUDA graphs are refused (the network has no Megatron TransformerBlock to capture)
NO_GRAPHS = "training.hooks.cuda_graphs.impl=none"


@pytest.fixture(autouse=True)
def _clear_active_config():
    clear_active_run_config()
    yield
    clear_active_run_config()


def test_backbone_policy_emits_neither_bf16_nor_fp16():
    cfg = resolve_root("commonchem", [NO_GRAPHS, "model.routes.bf16_backbone=true"])
    argv = to_megatron_argv(cfg)
    assert "--bf16" not in argv and "--fp16" not in argv
    assert argv[argv.index("--num-layers") + 1] == str(cfg.model.num_hidden_layers)


def test_fp32_policy_emits_neither_bf16_nor_fp16():
    argv = to_megatron_argv(
        resolve_root("commonchem", [NO_GRAPHS, "training.precision.policy=fp32", "model.routes.bf16_backbone=false"])
    )
    assert "--bf16" not in argv and "--fp16" not in argv


def test_megatron_cuda_graphs_are_refused():
    cfg = resolve_root("commonchem", ["training.hooks.cuda_graphs.impl=local"])
    with pytest.raises(ValueError, match="cuda_graphs"):
        to_megatron_argv(cfg)


def test_tensor_parallel_is_refused():
    cfg = resolve_root("commonchem", [NO_GRAPHS, "training.parallel.tensor_model_parallel_size=2"], world_size=2)
    with pytest.raises(ValueError, match="data parallel only"):
        to_megatron_argv(cfg)


def test_scoped_autocast_policy_is_refused_on_megatron_at_the_argv_build():
    """``fp32-with-bf16-attn-mlp`` is the toolkit trainer's autocast context: the Megatron bridge refuses it before any model build,
    naming the two policies Megatron runs; the toolkit side (``validate_policy(..., "hf")``) accepts it."""
    from chi.config.precision import FP32_WITH_BF16_ATTN_MLP, validate_policy

    cfg = resolve_root(
        "commonchem",
        [NO_GRAPHS, f"training.precision.policy={FP32_WITH_BF16_ATTN_MLP}", "model.routes.bf16_backbone=false"],
    )
    with pytest.raises(ValueError, match=r"bf16_backbone: true\).*toolkit trainer"):
        to_megatron_argv(cfg)
    validate_policy(cfg.model, "hf", policy=FP32_WITH_BF16_ATTN_MLP)
