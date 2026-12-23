# SPDX-License-Identifier: Apache-2.0
"""A NEW slot on a finished gradient network (:mod:`chi.finetune.new_slot`): the base state loads into the extended network by name
(dataset ids shift: ``ds_a`` sorts before ``ds_b``), every transferred tensor is bitwise the base's, the old slot predicts as before,
the new slot starts at its normalizer only, and training the new slot leaves every old-slot row bitwise unchanged."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from nvalchemi_models.models.chi.training import LoRAConfig, apply_lora, freeze_except

from chi.finetune.new_slot import copy_slot_rows, mask_old_slots, mask_rows, old_group_rows, transfer_base_state
from tests.finetune._tiny import gradient_heads, slot, synthetic_batch, tiny_config, tiny_train_model


def _pair():
    base_cfg = tiny_config(gradient_heads([slot("old", "ds_b", mean=1.5, std=2.0)]), ["ds_b"])
    ext_cfg = tiny_config(
        gradient_heads([slot("old", "ds_b", mean=1.5, std=2.0), slot("new", "ds_a", mean=-3.0, std=0.5)]),
        ["ds_b", "ds_a"],
    )
    return tiny_train_model(base_cfg, seed=0).eval(), tiny_train_model(ext_cfg, seed=5).eval()


def _predict(tm, batch, tag):
    den = tm.denormalize_predictions(tm(batch), batch)
    return den[f"{tag}_energy"]["energy"].detach().clone(), den[f"{tag}_forces"]["forces"].detach().clone()


def test_the_extended_network_grows_by_one_slot_and_holds_the_base_tensors_bitwise():
    base, ext = _pair()
    base_state = base.potential.state_dict()
    rep = transfer_base_state(ext.potential, base_state, base.config, ext.config)
    assert rep.new_slot_zeroed and rep.remapped_tables and rep.grown_slots
    own = ext.potential.state_dict()
    for key, src in base_state.items():
        dst = own[key]
        leaf = key.rsplit(".", 1)[-1]
        if leaf in ("gate_W", "up_W", "down_W", "down_b", "coefficients"):
            assert dst.shape == (src.shape[0] + 1, *src.shape[1:]), key
            assert torch.equal(dst[:1], src), key
        elif leaf in ("mean_table", "rmsd_table", "refs_table"):
            assert dst.shape[0] == src.shape[0] + 1 and dst.shape[1] == src.shape[1] + 1, key
            assert torch.equal(dst[:1, 1], src[:, 0]), key  # ds_b: id 0 in the base, id 1 in the extended network
        else:
            assert dst.shape == src.shape and torch.equal(dst, src.to(dst.dtype)), key
    head = ext.potential.heads["grad_stack"].head
    assert float(head.down_W[1].abs().max()) == 0.0 and float(head.down_b[1].abs().max()) == 0.0


def test_the_old_slot_predicts_as_before():
    base, ext = _pair()
    transfer_base_state(ext.potential, base.potential.state_dict(), base.config, ext.config)
    e0, f0 = _predict(base, synthetic_batch(0, "ds_b"), "old")
    e1, f1 = _predict(ext, synthetic_batch(1, "ds_b"), "old")
    # K vs K + 1 slots may pick another GEMM algorithm: fp32 noise only; a broken transfer is orders of magnitude larger
    de, df = float((e0 - e1).abs().max()), float((f0 - f1).abs().max())
    assert de < 1e-4 and df < 1e-4, f"old slot changed: max |dE| {de:.2e}, max |dF| {df:.2e}"
    e_new, _ = _predict(ext, synthetic_batch(0, "ds_a"), "new")
    assert torch.isfinite(e_new).all()


def test_training_the_new_slot_leaves_the_old_slot_rows_bitwise():
    base, ext = _pair()
    transfer_base_state(ext.potential, base.potential.state_dict(), base.config, ext.config)
    apply_lora(ext.potential, LoRAConfig(rank=2, alpha=4.0), seed=1)
    freeze_except(ext.potential, keep=("heads.grad_stack.head.",))
    assert mask_old_slots(ext.potential, 1)
    ext.train()
    head = ext.potential.heads["grad_stack"].head
    before = {n: p.detach().clone() for n, p in head.named_parameters()}
    batch = synthetic_batch(0, "ds_a")
    batch.targets.update(
        {
            "new_energy": torch.zeros(batch.num_samples),
            "new_forces": torch.zeros_like(batch.pos),
            "old_energy": torch.full((batch.num_samples,), float("nan")),
            "old_forces": torch.full_like(batch.pos, float("nan")),
        }
    )
    opt = torch.optim.AdamW([p for p in ext.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = ext(batch, mode="train")
        sum(out["loss"].values()).backward()
        opt.step()
    for n, p in head.named_parameters():
        assert torch.equal(p[:1], before[n][:1]), f"old slot row moved: {n}"
    assert not torch.equal(head.down_W[1:], before["down_W"][1:])  # the new slot trained


def test_copy_slot_rows_starts_the_new_slot_from_an_existing_head():
    base, ext = _pair()
    transfer_base_state(ext.potential, base.potential.state_dict(), base.config, ext.config)
    head = ext.potential.heads["grad_stack"].head
    assert len(copy_slot_rows(ext.potential, 0, 1)) == 4
    for p in (head.gate_W, head.up_W, head.down_W, head.down_b):
        assert torch.equal(p[1], p[0])
    # the train module's names carry the network prefix; the helpers match on the leaf names, so both work
    assert len(copy_slot_rows(ext, 0, 1)) == 4


def test_old_group_rows_follow_the_sorted_names_not_the_first_rows():
    base = SimpleNamespace(
        dataset_list=["a", "b", "c"], dataset_embedding_groups={"a": "pbe_x", "b": "pbe_y", "c": "rpbe"}
    )
    new = SimpleNamespace(
        dataset_list=["a", "b", "c", "m"],
        dataset_embedding_groups={"a": "pbe_x", "b": "pbe_y", "c": "rpbe", "m": "r2scan_m"},
    )
    # sorted: pbe_x, pbe_y, r2scan_m, rpbe -> the NEW row sits between old ones; the old rows are 0, 1, 3 (not 0, 1, 2)
    assert old_group_rows(base, new) == [0, 1, 3]
    w = torch.nn.Parameter(torch.zeros(4, 3))
    mask_rows(w, old_group_rows(base, new))
    (w.sum() * 1.0).backward()
    assert w.grad[:, 0].tolist() == [0.0, 0.0, 1.0, 0.0]
