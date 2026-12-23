# SPDX-License-Identifier: Apache-2.0
"""Dry start of a new-slot fine-tune: base checkpoint -> extended train module -> ``apply_finetune`` (head copy, embedding-row init, LoRA,
masks) -> the trainer's own optimizer setup (head-lr group, LR lambdas) -> ONE training step. The settings fields and the optimizer
group tags are only exercised together here; this walks the same path as a launched run on a tiny network."""

from __future__ import annotations

import torch
from nvalchemi_models.models.chi import ChiModel
from nvalchemi_models.models.chi.training import LoRAConfig
from omegaconf import OmegaConf

from chi.finetune.finetune import FinetuneSettings, apply_finetune
from chi.trainers.toolkit.optim import HEAD, AdamWDecayMatrixOnly, group_kinds, toolkit_optimizer_setup
from tests.finetune._tiny import (
    gradient_heads,
    slot,
    synthetic_batch,
    tiny_config,
    tiny_network,
    tiny_train_model,
)


def _old_slot() -> dict:
    """The base's one slot, owning both of its datasets."""
    s = slot("old", "ds_b")
    s["datasets"] = ["ds_b", "ds_c"]
    s["energy_normalizer"]["dataset_stats"]["ds_c"] = {"mean": 0.0, "std": 1.0}
    return s


def _save_base(tmp_path) -> str:
    # one embedding group has no dataset-embedding table: two groups give the base a trained table
    cfg = tiny_config(
        gradient_heads([_old_slot()]),
        ["ds_b", "ds_c"],
        dataset_embedding_groups={"ds_b": "g_b", "ds_c": "g_c"},
    )
    net = tiny_network(cfg, seed=0)
    with torch.no_grad():  # a trained-looking head and embedding (the builder may zero-initialise the output rows)
        head = net.heads["grad_stack"].head
        head.down_W.normal_(0.0, 0.2)
        for name, p in net.named_parameters():
            if name.endswith("dataset_embedding.weight"):
                p.normal_(0.0, 0.5)
    served = ChiModel(cfg, device="cpu")
    served.potential.load_state_dict(net.state_dict())
    path = tmp_path / "base.safetensors"
    served.save_checkpoint(path)
    return str(path)


def _extended():
    heads = gradient_heads([_old_slot(), slot("new", "ds_a")])
    cfg = tiny_config(
        heads,
        ["ds_b", "ds_c", "ds_a"],
        dataset_embedding_groups={"ds_b": "g_b", "ds_c": "g_c", "ds_a": "g_a"},
    )
    return tiny_train_model(cfg, seed=5)


def _training_cfg(head_mult):
    return OmegaConf.create(
        {
            "schedule": {"train_iters": 10},
            "optimizer": {
                "lr": 1e-3,
                "min_lr": 1e-4,
                "weight_decay": 0.1,
                "lr_decay_style": "cosine",
                "lr_warmup_iters": 2,
            },
            "batch": {"global_batch_size": 1},
            "hooks": {"lr_warmup_envelope": None},
            "finetune": {"enabled": True, "head_lr_mult": head_mult},
        }
    )


def _embedding(tm):
    return next(p for n, p in tm.named_parameters() if n.endswith("dataset_embedding.weight"))


def _run(tmp_path, *, lora, head_mult):
    path = _save_base(tmp_path)
    ext = _extended()
    settings = FinetuneSettings(
        base_checkpoint=path,
        lora=LoRAConfig(rank=2, alpha=4.0) if lora else None,
        init_from="old",
        embedding_init_from="g_b",
    )
    info = apply_finetune(ext, ext.config, settings)
    head = ext.potential.heads["grad_stack"].head
    emb = _embedding(ext)
    before = {
        "head": [p.detach().clone() for p in (head.gate_W, head.up_W, head.down_W, head.down_b)],
        "emb": emb.detach().clone(),
    }
    setup = toolkit_optimizer_setup(ext, _training_cfg(head_mult))
    opt = AdamWDecayMatrixOnly([p for p in ext.parameters() if p.requires_grad], **setup["optimizer_kwargs"])
    kinds = group_kinds(opt.param_groups)
    ext.train()
    batch = synthetic_batch(0, "ds_a")  # ds_a sorts first: dataset id 0
    batch.targets.update(
        {
            "new_energy": torch.zeros(batch.num_samples),
            "new_forces": torch.zeros_like(batch.pos),
            "old_energy": torch.full((batch.num_samples,), float("nan")),
            "old_forces": torch.full_like(batch.pos, float("nan")),
        }
    )
    out = ext(batch, mode="train")
    sum(out["loss"].values()).backward()
    opt.step()
    return info, kinds, before, head, emb


def test_dry_start_with_lora_and_a_head_lr_group(tmp_path):
    info, kinds, before, head, emb = _run(tmp_path, lora=True, head_mult=10.0)
    assert HEAD in kinds and info["lora_modules"] > 0 and info["init_from_slots"] == {1: 0}
    # the new slot started as a copy of the old head (down_W non-zero) and then trained; the old slot's rows are bitwise unchanged
    assert float(before["head"][2][1].abs().max()) > 0
    for p0, p1 in zip(before["head"], (head.gate_W, head.up_W, head.down_W, head.down_b), strict=True):
        assert torch.equal(p1[:1], p0[:1])
    assert not torch.equal(head.down_W[1:], before["head"][2][1:])
    # embedding rows are the sorted group names (g_a, g_b, g_c): the NEW row (0) was initialised from g_b's trained row and then
    # trains, the old rows (1, 2) never move
    assert torch.equal(before["emb"][0], before["emb"][1])
    assert torch.equal(emb[1:], before["emb"][1:]) and not torch.equal(emb[0], before["emb"][0])


def test_dry_start_heads_only_without_a_head_lr_group(tmp_path):
    info, kinds, _before, _head, _emb = _run(tmp_path, lora=False, head_mult=1.0)
    assert HEAD not in kinds and "lora_modules" not in info
