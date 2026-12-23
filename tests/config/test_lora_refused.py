# SPDX-License-Identifier: Apache-2.0
"""LoRA fine-tuning saves adapter-only checkpoints (``chi.export.finetune_variant`` serves them): a full save is refused at config load."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from chi.config.runconfig import validate_trainer_knobs


def _cfg(*, enabled: bool, lora: bool | None, save_mode: str | None = None):
    ft = {"enabled": enabled}
    if lora is not None:
        ft["lora"] = {"enabled": lora, "rank": 16}
    if save_mode is not None:
        ft["save_mode"] = save_mode
    return OmegaConf.create({"training": {"finetune": ft}})


def test_a_lora_fine_tune_with_a_full_save_is_refused():
    with pytest.raises(ValueError, match="needs training.finetune.save_mode=adapter"):
        validate_trainer_knobs(_cfg(enabled=True, lora=True, save_mode="full"), "toolkit")


@pytest.mark.parametrize("save_mode", [None, "adapter"])
def test_a_lora_fine_tune_with_adapter_saves_passes(save_mode):
    validate_trainer_knobs(_cfg(enabled=True, lora=True, save_mode=save_mode), "toolkit")


@pytest.mark.parametrize("enabled,lora", [(True, False), (True, None), (False, True), (False, None)])
def test_a_fine_tune_without_lora_or_a_disabled_fine_tune_passes(enabled, lora):
    validate_trainer_knobs(_cfg(enabled=enabled, lora=lora, save_mode="full"), "toolkit")


def test_the_default_config_has_lora_off():
    default = OmegaConf.load("configs/chi/training/default.yaml")
    assert default.finetune.lora.enabled is False


def test_a_fine_tune_with_the_cuda_graphed_force_vjp_is_refused():
    cfg = OmegaConf.create(
        {
            "training": {"finetune": {"enabled": True, "lora": {"enabled": False}}},
            "model": {"routes": {"compiled_force_vjp": True, "force_vjp_cuda_graph": True}},
        }
    )
    with pytest.raises(ValueError, match="force_vjp_cuda_graph=false"):
        validate_trainer_knobs(cfg, "toolkit")
    cfg.model.routes.force_vjp_cuda_graph = False
    validate_trainer_knobs(cfg, "toolkit")
