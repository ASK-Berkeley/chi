# SPDX-License-Identifier: Apache-2.0
"""The optimizer half of the resume tests: the ``[decay, no-decay, (head,) envelope]`` group layout that checkpoints
record and migrate between, as built by the plain and the ZeRO-1 optimizer under the weight-decay policy.

The checkpoint half (weight-decay mismatch at resume, layout migration by name) is in
``tests/trainers/toolkit/hooks/test_checkpoint_hook.py``; the group rules themselves are also pinned in ``tests/trainers/toolkit/test_optim.py``
(``test_envelope_group``, ``test_legacy_rule_keeps_the_old_head_exemption``). What is added here: the same layout from the
ZeRO-1 optimizer (a world-size-1 gloo group), the head-vs-legacy contrast the migration rests on, the head-lr group, and
the layout composed with the per-group LR schedule of a real optimizer."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf


pytest.importorskip("nvalchemi")

from chi.trainers.shared.param_groups import (  # noqa: E402
    DECAY,
    ENVELOPE,
    GROUP_KEY,
    NO_DECAY,
    EnvelopeSchedule,
    StepCurve,
    is_envelope_param,
    is_head_param,
)
from chi.trainers.shared.wd_policy import WDPolicy  # noqa: E402
from chi.trainers.toolkit.optim import (  # noqa: E402
    HEAD,
    AdamWDecayMatrixOnly,
    TEFormulaAdamW,
    ZeRO1AdamWDecayMatrixOnly,
    build_lr_lambdas,
    group_kinds,
    legacy_decay2_param_groups,
    matrix_decay_param_groups,
    optimizer_layout_tag,
)


POLICY = WDPolicy(norms="qk", embeddings=False)
ENV = EnvelopeSchedule(
    StepCurve(warmup_iters=4, decay_start_iters=4, decay_end_iters=20, min_lr_ratio=0.01), 1e-3, 1e-5
)
OPT_CFG = {"lr": 5e-4, "min_lr": 1e-5, "lr_warmup_iters": 2, "lr_decay_iters": 30, "lr_decay_style": "cosine"}


@pytest.fixture(scope="module")
def gloo_pg(tmp_path_factory):
    """World-size-1 gloo group owned by this module (the ZeRO-1 optimizer needs one)."""
    if torch.distributed.is_initialized():
        yield
        return
    init_file = tmp_path_factory.mktemp("layout_pg") / "pg"
    torch.distributed.init_process_group("gloo", init_method=f"file://{init_file}", world_size=1, rank=0)
    yield
    torch.distributed.destroy_process_group()


@pytest.fixture(scope="module")
def tiny_model():
    from tests.conftest import make_tiny_train_model

    torch.manual_seed(0)
    model = make_tiny_train_model()
    assert any(is_envelope_param(n) for n, _ in model.named_parameters())
    return model


def _names(model):
    return {id(p): n for n, p in model.named_parameters()}


def _plain(model, wd=0.01, *, zero=False, **kw):
    cls = ZeRO1AdamWDecayMatrixOnly if zero else AdamWDecayMatrixOnly
    return cls(model.parameters(), lr=5e-4, weight_decay=wd, model=model, wd_policy=POLICY, envelope_lr=1e-3, **kw)


def _step(opt, model):
    for p in model.parameters():
        p.grad = torch.full_like(p, 1e-3)
    opt.step()


@pytest.mark.parametrize("zero", [False, True], ids=["plain", "zero1"])
def test_three_group_layout_under_the_policy(tiny_model, gloo_pg, zero):
    model = tiny_model
    opt = _plain(model, 0.01, zero=zero)
    assert group_kinds(opt.param_groups) == [DECAY, NO_DECAY, ENVELOPE]
    assert optimizer_layout_tag(group_kinds(opt.param_groups)) == "decay_nodecay_env"
    assert [g["weight_decay"] for g in opt.param_groups] == [0.01, 0.0, 0.0]
    assert [g["lr"] for g in opt.param_groups] == [5e-4, 5e-4, 1e-3]
    names = _names(model)
    env_names = {names[id(p)] for g in opt.param_groups[2:] for p in g["params"]}
    assert env_names == {n for n in names.values() if is_envelope_param(n)}
    # every trainable parameter sits in exactly one group
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(seen) == len(set(seen)) == len(names)
    if zero:
        inner = opt.optim
        assert isinstance(inner, TEFormulaAdamW)
        assert [g["weight_decay"] for g in inner.param_groups] == [0.01, 0.0, 0.0]
        assert group_kinds(inner.param_groups) == [DECAY, NO_DECAY, ENVELOPE]


def test_zero1_steps_like_the_plain_optimizer(tiny_model, gloo_pg):
    """On one rank the partitioned optimizer is the plain one: the same parameters after two steps."""
    torch.manual_seed(0)
    from tests.conftest import make_tiny_train_model

    a, b = make_tiny_train_model(), make_tiny_train_model()
    b.load_state_dict(a.state_dict())
    oa, ob = _plain(a, 0.01), _plain(b, 0.01, zero=True)
    for _ in range(2):
        _step(oa, a)
        _step(ob, b)
    for (name, pa), pb in zip(a.named_parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0, msg=name)


def test_heads_decay_in_the_new_layout_and_not_in_the_legacy_one(tiny_model):
    """The premise of the layout migration: under the policy the stacked-head weights are in the decay group, while the
    two-group rule exempted them (and the groups of both rules carry their kind)."""
    model = tiny_model
    new = matrix_decay_param_groups(
        model.parameters(), weight_decay=0.01, model=model, wd_policy=POLICY, envelope_lr=1e-3
    )
    old = legacy_decay2_param_groups(model.parameters(), weight_decay=0.01, model=model, wd_policy=POLICY)
    assert [g[GROUP_KEY] for g in new] == [DECAY, NO_DECAY, ENVELOPE]
    assert [g[GROUP_KEY] for g in old] == [DECAY, NO_DECAY]
    names = _names(model)
    heads = [p for p in model.parameters() if is_head_param(names[id(p)]) and p.ndim >= 2]
    assert heads
    new_decay = {id(p) for p in new[0]["params"]}
    old_decay = {id(p) for p in old[0]["params"]}
    assert all(id(p) in new_decay for p in heads)
    assert not any(id(p) in old_decay for p in heads)


def test_head_lr_group(tiny_model):
    """``head_lr``: the head stacks leave decay / no-decay for their own undecayed group at that LR (before the envelope's)."""
    model = tiny_model
    opt = AdamWDecayMatrixOnly(
        model.parameters(), lr=5e-4, weight_decay=0.01, model=model, wd_policy=POLICY, envelope_lr=1e-3, head_lr=2e-4
    )
    assert group_kinds(opt.param_groups) == [DECAY, NO_DECAY, HEAD, ENVELOPE]
    assert optimizer_layout_tag(group_kinds(opt.param_groups)) == "decay_nodecay_env"
    head = opt.param_groups[2]
    assert head["lr"] == 2e-4 and head["weight_decay"] == 0.0
    names = _names(model)
    assert {names[id(p)] for p in head["params"]} == {n for n in names.values() if is_head_param(n)}
    for g in (opt.param_groups[0], opt.param_groups[1], opt.param_groups[3]):
        assert not any(is_head_param(names[id(p)]) for p in g["params"])
    only_head = AdamWDecayMatrixOnly(
        model.parameters(), lr=5e-4, weight_decay=0.01, model=model, wd_policy=POLICY, head_lr=2e-4
    )
    assert optimizer_layout_tag(group_kinds(only_head.param_groups)) == "decay_nodecay_head"
    with pytest.raises(ValueError, match="head_lr"):
        AdamWDecayMatrixOnly(
            model.parameters(), lr=5e-4, weight_decay=0.01, model=model, wd_policy=POLICY, head_lr=0.0
        )


def test_schedule_composes_with_the_layout(tiny_model):
    """``LambdaLR`` over the three kinds: base LRs follow the groups, the envelope group follows its own curve, and a
    step moves every group's LR to its factor."""
    model = tiny_model
    opt = _plain(model, 0.01)
    kinds = group_kinds(opt.param_groups)
    fns = build_lr_lambdas(OmegaConf.create(OPT_CFG), 30, kinds, envelope=ENV)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=fns)
    assert sched.base_lrs == pytest.approx([5e-4, 5e-4, 1e-3])
    for _ in range(3):
        _step(opt, model)
        sched.step()
    assert sched.last_epoch == 3
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-4 * fns[0](3))
    assert opt.param_groups[1]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
    assert opt.param_groups[2]["lr"] == pytest.approx(1e-3 * fns[2](3))
    assert fns[2](3) != fns[0](3)
