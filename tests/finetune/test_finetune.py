# SPDX-License-Identifier: Apache-2.0
"""``training.finetune`` (:mod:`chi.finetune.finetune`): a native checkpoint of a finished network grows by a new slot in the extended
train module, LoRA + the freeze leave only the adapters, the new head rows and the new embedding row trainable, and the settings
read the config block."""

from __future__ import annotations

import pytest
import torch
from nvalchemi_models.models.chi import ChiModel
from nvalchemi_models.models.chi.training import LoRAConfig
from omegaconf import OmegaConf

from chi.finetune.finetune import FinetuneSettings, _trimmed_ls, apply_finetune, slot_count
from tests.finetune._tiny import gradient_heads, slot, tiny_config, tiny_network, tiny_train_model


def _save_base(tmp_path):
    # the base names its embedding group as the extended config does (one group: no dataset-embedding table in the base)
    cfg = tiny_config(
        gradient_heads([slot("old", "ds_b", mean=1.5, std=2.0)]), ["ds_b"], dataset_embedding_groups={"ds_b": "pbe"}
    )
    net = tiny_network(cfg, seed=0)
    served = ChiModel(cfg, device="cpu")
    served.potential.load_state_dict(net.state_dict())
    path = tmp_path / "base.safetensors"
    served.save_checkpoint(path)
    return str(path), net.state_dict()


def _extended():
    heads = gradient_heads([slot("old", "ds_b", mean=1.5, std=2.0), slot("new", "ds_a", mean=-3.0, std=0.5)])
    return tiny_train_model(
        tiny_config(heads, ["ds_b", "ds_a"], dataset_embedding_groups={"ds_b": "pbe", "ds_a": "r2scan"}), seed=5
    )


def test_settings_from_the_config_block():
    block = OmegaConf.create(
        {
            "base": {"checkpoint": "/c"},
            "lora": {"enabled": True, "rank": 4},
            "new_slot": {"name": "r2scan", "init_from": "old"},
        }
    )
    s = FinetuneSettings.from_cfg(block)
    assert s.base_checkpoint == "/c" and s.lora.rank == 4 and s.init_from == "old" and s.freeze_backbone
    with pytest.raises(ValueError, match="base.checkpoint"):
        FinetuneSettings.from_cfg(OmegaConf.create({"base": {}}))


def test_apply_finetune_grows_the_slot_and_trains_only_the_new_rows(tmp_path):
    path, base_state = _save_base(tmp_path)
    tm = _extended()
    settings = FinetuneSettings(base_checkpoint=path, lora=LoRAConfig(rank=2, alpha=4.0), init_from="old")
    info = apply_finetune(tm, tm.config, settings)
    assert info["n_base_slots"] == 1 and info["n_new_slots"] == 1 and info["init_from_slots"] == {1: 0}
    head = tm.potential.heads["grad_stack"].head
    assert torch.equal(head.down_W[0], base_state["heads.grad_stack.head.down_W"][0])
    assert torch.equal(head.down_W[1], head.down_W[0])  # init_from copies the old slot's rows
    # trainable: the LoRA factors (``<linear>.parametrizations.weight.<i>.A / B``), the head stacks, the new embedding row
    trainable = {n for n, p in tm.named_parameters() if p.requires_grad}
    assert trainable and all(
        (".parametrizations." in n) or (".heads." in f".{n}") or ("dataset_embedding" in n) for n in trainable
    ), trainable
    assert info["trainable"] < sum(p.numel() for p in tm.parameters())
    assert slot_count(tm.config.heads) == 2


def test_a_run_config_without_a_new_slot_is_refused(tmp_path):
    path, _ = _save_base(tmp_path)
    tm = tiny_train_model(tiny_config(gradient_heads([slot("old", "ds_b")]), ["ds_b"]))
    with pytest.raises(ValueError, match="head slots"):
        apply_finetune(tm, tm.config, FinetuneSettings(base_checkpoint=path, lora=None))


def test_trimmed_least_squares_recovers_the_references():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 4, (64, 5), generator=g).to(torch.int16)
    ref = torch.tensor([0.0, -1.5, 2.0, -0.25, 3.0], dtype=torch.float64)
    n = x.double().sum(1)
    y = x.double() @ ref
    got, keep, sigma = _trimmed_ls(x, y, n)
    assert torch.allclose(got, ref, atol=1e-8) and bool(keep.all()) and sigma < 1e-8


def test_the_adapter_record_is_a_plain_weights_only_loadable_dict(tmp_path):
    from chi.finetune.finetune import adapter_checkpoint_info

    path, _ = _save_base(tmp_path)
    rec = adapter_checkpoint_info(FinetuneSettings(base_checkpoint=path, lora=LoRAConfig(rank=2, alpha=4.0)))
    assert rec["base_checkpoint"] == path and len(rec["base_checkpoint_sha256"]) == 64 and rec["lora"]["rank"] == 2
    torch.save({"adapter_only": rec}, tmp_path / "s.pt")
    assert torch.load(tmp_path / "s.pt", weights_only=True)["adapter_only"] == rec
