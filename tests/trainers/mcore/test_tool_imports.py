# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Megatron trainer's modules import, and the private symbols the tools reach for exist.

The export and restart tools import trainer internals (``model_provider``, ``_iter_model_chunks``,
``_iter_trainable_params``, ``to_megatron_argv``, ``build_mcore_model``, ``native_state_dict``). A trainer cleanup
that renames or drops one of them breaks those tools only when they next run; this imports every ``chi.trainers.mcore``
module and checks the symbols, so the break shows here.

Needs Megatron; skipped elsewhere.
"""

from __future__ import annotations

import importlib

import pytest


pytest.importorskip("megatron.training")

MODULES = (
    "async_step",
    "configs",
    "distill",
    "mcore_logging",
    "mcore_patches",
    "model",
    "multi_student_model",
    "pretrain",
    "profiling",
    "resume_utils",
    "stream",
    "training_features",
    "val_weights",
)

SYMBOLS = {
    "configs": ("to_megatron_argv",),
    "mcore_patches": ("patch_skip_prebuilt_dataset_helpers",),
    "model": ("McoreChiModel", "build_mcore_model", "native_state_dict", "load_native_state_dict"),
    "pretrain": ("model_provider",),
    "training_features": ("_iter_model_chunks", "_iter_trainable_params", "TrainingFeatureManager"),
    "mcore_logging": ("iter_networks", "network_attention_layers"),
}


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"chi.trainers.mcore.{name}")


@pytest.mark.parametrize("name", sorted(SYMBOLS))
def test_tool_symbols_exist(name):
    module = importlib.import_module(f"chi.trainers.mcore.{name}")
    missing = [s for s in SYMBOLS[name] if not hasattr(module, s)]
    assert not missing, f"chi.trainers.mcore.{name} lost {missing}"
