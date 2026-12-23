# SPDX-License-Identifier: Apache-2.0
"""The potential-prefix helpers, the layout record, and the multi-process trainer <-> toolkit interchange."""

from __future__ import annotations

import pytest
import torch

from chi.trainers.shared.checkpoint_layout import (
    checkpoint_name,
    join_train_state,
    optimizer_groups_record,
    optimizer_layout_tag,
    split_train_state,
)
from chi.trainers.shared.ckpt_interchange import (
    build_toolkit_state,
    refuse_protected_output,
    toolkit_counters,
    toolkit_state_by_name,
    trainable_named,
    write_toolkit_checkpoint,
)
from chi.trainers.shared.param_groups import ENVELOPE
from tests.trainers.toolkit.hooks._tiny import FakeConfig, TinyTrainModel, make_optimizer, train_steps


def test_checkpoint_name_strips_only_the_potential_prefix():
    assert checkpoint_name("potential.model.layers.0.w") == "model.layers.0.w"
    assert checkpoint_name("group_losses.energy.coef") == "group_losses.energy.coef"
    assert checkpoint_name("potentialx.w") == "potentialx.w"


def test_split_and_join_are_inverse():
    model = TinyTrainModel(0)
    state = model.state_dict()
    potential, other = split_train_state(state)
    assert all(not k.startswith("potential.") for k in potential)
    assert set(other) == {"group_losses.energy.coef"}
    joined = join_train_state(potential, other)
    assert set(joined) == set(state)
    assert all(torch.equal(joined[k], v) for k, v in state.items())


def test_layout_tag():
    assert optimizer_layout_tag(["decay", "no_decay"]) == "decay2"
    assert optimizer_layout_tag(["decay", "no_decay", "head"]) == "decay_nodecay_head"
    assert optimizer_layout_tag(["decay", "no_decay", ENVELOPE]) == "decay_nodecay_env"


def test_groups_record_names_are_checkpoint_names():
    model = TinyTrainModel(0)
    opt, _ = make_optimizer(model)
    record = optimizer_groups_record(opt, model)
    assert [g["kind"] for g in record] == ["decay", ENVELOPE, "no_decay"]
    assert record[0]["names"] == ["lin1.weight", "lin1.bias"]
    assert record[1]["names"] == ["lin2.weight"]


def test_groups_record_none_for_a_foreign_param():
    model = TinyTrainModel(0)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))])
    assert optimizer_groups_record(opt, model) is None


def test_trainable_named_uses_checkpoint_names_and_skips_frozen():
    model = TinyTrainModel(0)
    model.potential.lin2.bias.requires_grad_(False)
    assert [n for n, _ in trainable_named(model)] == ["lin1.weight", "lin1.bias", "lin2.weight"]


def test_toolkit_counters():
    c = toolkit_counters(iteration=7, consumed_packs=96, packs_per_rank_batch=4, world_size=8)
    assert c == {"step_count": 7, "batch_count": 3, "dp_world_size": 8, "epoch_count": 0}
    with pytest.raises(ValueError, match="multiple"):
        toolkit_counters(iteration=1, consumed_packs=10, packs_per_rank_batch=4, world_size=1)
    with pytest.raises(ValueError, match="split"):
        toolkit_counters(iteration=1, consumed_packs=12, packs_per_rank_batch=4, world_size=2)


def _moments(model):
    rng = torch.Generator().manual_seed(5)
    named = trainable_named(model)
    return (
        {n: torch.randn(p.shape, generator=rng) for n, p in named},
        {n: torch.rand(p.shape, generator=rng) for n, p in named},
    )


def test_build_state_and_read_back_by_name():
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    exp_avg, exp_avg_sq = _moments(model)
    shadow = {checkpoint_name(n): torch.randn(p.shape) for n, p in model.potential.named_parameters()}
    state = build_toolkit_state(
        model,
        opt,
        sched,
        exp_avg=exp_avg,
        exp_avg_sq=exp_avg_sq,
        adam_step=11,
        ema_shadow=shadow,
        ema_num_updates=4,
        counters={"step_count": 12, "batch_count": 3, "dp_world_size": 2, "epoch_count": 0},
        chi_config=FakeConfig(),
        provenance={"source": "test"},
    )
    assert state["optimizer_layout"] == "decay_nodecay_env"
    assert set(state["model"]) == set(model.potential.state_dict())
    assert set(state["loss_state"]) == {"group_losses.energy.coef"}
    assert sched.last_epoch == 12
    back = toolkit_state_by_name(state, model)
    for n, _ in trainable_named(model):
        assert torch.equal(back["exp_avg"][n], exp_avg[n])
        assert torch.equal(back["exp_avg_sq"][n], exp_avg_sq[n])
    for n, t in shadow.items():
        assert torch.equal(back["ema_shadow"][n], t)
    assert back["adam_steps"] == [11.0]
    assert back["ema_num_updates"] == 4


def test_build_state_rejects_wrong_moment_names_and_shapes():
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    exp_avg, exp_avg_sq = _moments(model)
    kw = {
        "adam_step": 1,
        "ema_shadow": None,
        "ema_num_updates": 0,
        "counters": {"step_count": 1, "batch_count": 1, "dp_world_size": 1},
        "chi_config": FakeConfig(),
        "provenance": {},
    }
    bad = dict(exp_avg)
    bad.pop("lin1.bias")
    with pytest.raises(KeyError, match="names differ"):
        build_toolkit_state(model, opt, sched, exp_avg=bad, exp_avg_sq=exp_avg_sq, **kw)
    bad = dict(exp_avg)
    bad["lin1.bias"] = torch.zeros(9)
    with pytest.raises(ValueError, match="moment shapes"):
        build_toolkit_state(model, opt, sched, exp_avg=bad, exp_avg_sq=exp_avg_sq, **kw)


def test_build_state_requires_the_trainable_order():
    model = TinyTrainModel(0)
    opt = torch.optim.AdamW(list(reversed(list(model.parameters()))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    exp_avg, exp_avg_sq = _moments(model)
    with pytest.raises(ValueError, match="trainable_named order"):
        build_toolkit_state(
            model,
            opt,
            sched,
            exp_avg=exp_avg,
            exp_avg_sq=exp_avg_sq,
            adam_step=1,
            ema_shadow=None,
            ema_num_updates=0,
            counters={"step_count": 1, "batch_count": 1},
            chi_config=FakeConfig(),
            provenance={},
        )


def test_state_by_name_needs_the_group_record():
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    train_steps(model, opt, sched, 1)
    with pytest.raises(ValueError, match="optimizer_groups"):
        toolkit_state_by_name({"optimizers": [opt.state_dict()], "model": {}}, model)


def test_refuse_protected_output(tmp_path):
    run = tmp_path / "run"
    (run / "sub").mkdir(parents=True)
    with pytest.raises(ValueError, match="protected"):
        refuse_protected_output(run / "sub", [run])
    refuse_protected_output(tmp_path / "fresh", [run])
    megatron = tmp_path / "mg" / "iter_0000001"
    megatron.mkdir(parents=True)
    (megatron / "common.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="other trainer"):
        refuse_protected_output(tmp_path / "mg", [])


def test_write_toolkit_checkpoint_marker_last(tmp_path):
    path = write_toolkit_checkpoint(tmp_path, {"step_count": 5, "x": torch.ones(1)})
    assert path == tmp_path / "iter_0000005" / "state.pt"
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "5\n"
    assert not (tmp_path / "iter_0000005" / "state.pt.tmp").exists()
