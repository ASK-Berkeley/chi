# SPDX-License-Identifier: Apache-2.0
"""CheckpointHook save -> restore_strategy_state -> deferred restore, on a tiny train model (CPU)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("nvalchemi")

from nvalchemi.training._stages import TrainingStage  # noqa: E402

from chi.trainers.shared.ckpt_interchange import (  # noqa: E402
    build_toolkit_state,
    trainable_named,
    write_toolkit_checkpoint,
)
from chi.trainers.shared.param_groups import DECAY, ENVELOPE, GROUP_KEY, NO_DECAY  # noqa: E402
from chi.trainers.toolkit.hooks.checkpoint import (  # noqa: E402
    CheckpointHook,
    _load_optimizer_state,
    latest_checkpoint_step,
    restore_strategy_state,
)
from tests.trainers.toolkit.hooks._tiny import (  # noqa: E402
    FakeConfig,
    FakeEMA,
    TinyPotential,
    TinyTrainModel,
    make_ctx,
    make_optimizer,
    train_steps,
)


BEFORE = TrainingStage.BEFORE_TRAINING


def _saved_run(tmp_path, *, steps=3, with_ema=True, **hook_kwargs):
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    train_steps(model, opt, sched, steps)
    chi_model = SimpleNamespace(potential=TinyPotential(99))
    ema = FakeEMA(model)
    ema.num_updates = 7
    for t in ema.shadow:
        t.add_(0.5)
    ema_hook = SimpleNamespace(ema=ema) if with_ema else None
    hook = CheckpointHook(
        tmp_path, step_interval=2, chi_config=FakeConfig(), chi_model=chi_model, ema_hook=ema_hook, **hook_kwargs
    )
    ctx = make_ctx(model, opt, sched, step=steps, hooks=[hook])
    assert hook.save_now(ctx, steps)
    return model, opt, sched, chi_model, ema, hook


def _fresh(seed=5, **opt_kwargs):
    model = TinyTrainModel(seed)
    opt, sched = make_optimizer(model, **opt_kwargs)
    chi_model = SimpleNamespace(potential=TinyPotential(77))
    ema = FakeEMA(model)
    ctx = make_ctx(model, opt, sched, step=0)
    return model, opt, sched, chi_model, ema, ctx


def _resume(tmp_path, ctx, chi_model, ema, **kwargs):
    state = restore_strategy_state(
        ctx.workflow, tmp_path, chi_model=chi_model, ema_hook=SimpleNamespace(ema=ema), **kwargs
    )
    deferred = ctx.workflow.hooks[-1]
    deferred(ctx, BEFORE)
    return state


def test_save_resume_roundtrip_is_bitwise(tmp_path):
    model, opt, sched, _, ema, _ = _saved_run(tmp_path)
    model2, opt2, sched2, chi2, ema2, ctx2 = _fresh()
    state = _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)

    assert state["step_count"] == 3 and state["batch_count"] == 6 and not state["warm_start"]
    assert state["dp_world_size"] == 1
    assert ctx2.workflow.epoch_step_count == 0
    for k, v in model.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v), k
    # the chi model carries the restored network too
    for k, v in model.potential.state_dict().items():
        assert torch.equal(chi2.potential.state_dict()[k], v), k
    for p, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(opt.state[p][key], opt2.state[p2][key]), key
    for g, g2 in zip(opt.param_groups, opt2.param_groups, strict=True):
        assert g[GROUP_KEY] == g2[GROUP_KEY] and g["weight_decay"] == g2["weight_decay"]
        assert g["lr"] == g2["lr"]
    assert sched2.last_epoch == sched.last_epoch
    for a, b in zip(ema.shadow, ema2.shadow, strict=True):
        assert torch.equal(a, b)
    assert ema2.num_updates == 7 and ema2.reset_calls == 0


def test_resumed_training_continues_identically(tmp_path):
    model, opt, sched, *_ = _saved_run(tmp_path)
    model2, opt2, sched2, chi2, ema2, ctx2 = _fresh()
    _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)
    train_steps(model, opt, sched, 2, seed=9)
    train_steps(model2, opt2, sched2, 2, seed=9)
    for k, v in model.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v), k


def test_file_layout_prefix_handling(tmp_path):
    _, _, _, chi_model, _, _ = _saved_run(tmp_path)
    state = torch.load(tmp_path / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)
    assert set(state["model"]) == set(TinyPotential(0).state_dict())
    assert set(state["loss_state"]) == {"group_losses.energy.coef"}
    groups = state["optimizer_groups"][0]
    assert [g["kind"] for g in groups] == [DECAY, ENVELOPE, NO_DECAY]
    assert [n for g in groups for n in g["names"]] == ["lin1.weight", "lin1.bias", "lin2.weight", "lin2.bias"]
    assert state["optimizer_layout"] == "decay_nodecay_env"
    assert state["chi_config"] == {"name": "tiny"}
    assert state["dp_world_size"] == 1 and state["step_count"] == 3
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "3\n"
    assert latest_checkpoint_step(tmp_path) == 3
    # the save went through chi_model.potential
    assert torch.equal(chi_model.potential.lin1.weight, state["model"]["lin1.weight"])


def test_cadence_and_end_of_training_save(tmp_path):
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    train_steps(model, opt, sched, 1)
    hook = CheckpointHook(tmp_path, step_interval=2, chi_config=FakeConfig())
    ctx = make_ctx(model, opt, sched, step=0)
    hook(ctx, TrainingStage.AFTER_BATCH)  # step 0: nothing
    ctx.step_count = 1
    hook(ctx, TrainingStage.AFTER_BATCH)  # off cadence
    assert latest_checkpoint_step(tmp_path) is None
    ctx.step_count = 2
    hook(ctx, TrainingStage.AFTER_BATCH)
    assert latest_checkpoint_step(tmp_path) == 2
    ctx.step_count = 3
    hook(ctx, TrainingStage.AFTER_BATCH)
    assert latest_checkpoint_step(tmp_path) == 2
    hook(ctx, TrainingStage.AFTER_TRAINING)  # the tail step the cadence missed
    assert latest_checkpoint_step(tmp_path) == 3
    assert not hook.save_now(ctx, 3)


def test_hook_argument_validation(tmp_path):
    with pytest.raises(ValueError, match="step_interval"):
        CheckpointHook(tmp_path, step_interval=0)
    with pytest.raises(ValueError, match="keep_last_n"):
        CheckpointHook(tmp_path, step_interval=1, keep_last_n=0)
    with pytest.raises(ValueError, match="keep_every_n_iters"):
        CheckpointHook(tmp_path, step_interval=1, keep_every_n_iters=0)


def test_retention_runs_after_the_save(tmp_path):
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    train_steps(model, opt, sched, 1)
    hook = CheckpointHook(tmp_path, step_interval=1, keep_last_n=2)
    ctx = make_ctx(model, opt, sched, step=1)
    for step in (1, 2, 3, 4):
        hook.save_now(ctx, step)
    assert sorted(p.name for p in tmp_path.glob("iter_*")) == ["iter_0000003", "iter_0000004"]
    assert latest_checkpoint_step(tmp_path) == 4


def test_restore_resets_ema_when_the_checkpoint_has_none(tmp_path):
    _saved_run(tmp_path, with_ema=False)
    _, _, _, chi2, ema2, ctx2 = _fresh()
    _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)
    assert ema2.reset_calls == 1


def test_restore_seeds_the_hook_fired_at_memo(tmp_path):
    _saved_run(tmp_path)
    model2, opt2, sched2, chi2, ema2, _ = _fresh()
    live_hook = CheckpointHook(tmp_path, step_interval=2)
    ctx2 = make_ctx(model2, opt2, sched2, step=0, hooks=[live_hook])
    restore_strategy_state(ctx2.workflow, tmp_path, chi_model=chi2)
    assert live_hook._last_saved_step == 3


def test_megatron_iter_dir_is_refused_on_restore_and_save(tmp_path):
    model, opt, sched, *_ = _saved_run(tmp_path)
    (tmp_path / "iter_0000003" / "common.pt").write_bytes(b"x")
    _, _, _, chi2, _, ctx2 = _fresh()
    with pytest.raises(ValueError, match="checkpoint of the Megatron-Core trainer"):
        restore_strategy_state(ctx2.workflow, tmp_path, chi_model=chi2)
    hook = CheckpointHook(tmp_path, step_interval=1)
    with pytest.raises(RuntimeError, match="refusing to save"):
        hook.save_now(make_ctx(model, opt, sched, step=4), 4)
    with pytest.raises(FileNotFoundError):
        restore_strategy_state(ctx2.workflow, tmp_path / "nowhere")


def _write_warm_seed(tmp_path, model, **extra):
    chi = TinyPotential(0)
    chi.load_state_dict(model.potential.state_dict())
    state = {
        "step_count": 0,
        "batch_count": 0,
        "model": chi.state_dict(),
        "loss_state": {"group_losses.energy.coef": model.group_losses["energy"].coef.clone()},
        "optimizers": [],
        "schedulers": [],
        **extra,
    }
    write_toolkit_checkpoint(tmp_path, state)


@pytest.mark.parametrize("marker", [True, False])
def test_warm_start_restores_weights_only(tmp_path, marker):
    seed = TinyTrainModel(3)
    _write_warm_seed(tmp_path, seed, **({"warm_start": True} if marker else {}))
    model2, opt2, _, chi2, ema2, ctx2 = _fresh()
    state = _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)
    assert state["warm_start"] is True
    for k, v in seed.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v), k
    assert not any(opt2.state[p] for p in model2.parameters())  # fresh Adam state
    assert ema2.reset_calls == 1


def test_full_resume_without_adam_state_is_refused(tmp_path):
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)  # never stepped: the saved optimizer holds no per-parameter state
    hook = CheckpointHook(tmp_path, step_interval=1)
    hook.save_now(make_ctx(model, opt, sched, step=1), 1)
    _, _, _, chi2, ema2, ctx2 = _fresh()
    with pytest.raises(RuntimeError, match="strict optimizer restore"):
        _resume(tmp_path, ctx2, chi2, ema2)


def test_full_resume_with_a_different_optimizer_count_is_refused(tmp_path):
    _saved_run(tmp_path)
    _, opt2, sched2, chi2, ema2, ctx2 = _fresh()
    ctx2.optimizers.append(opt2)
    ctx2.lr_schedulers.append(sched2)
    with pytest.raises(ValueError, match="restores every optimizer"):
        _resume(tmp_path, ctx2, chi2, ema2)


def test_weight_decay_mismatch_raises_unless_overridden(tmp_path):
    _saved_run(tmp_path)  # saved with weight_decay 0.1 on the decay group
    _, _, _, chi2, ema2, ctx2 = _fresh()
    with pytest.raises(ValueError, match="weight decay at resume"):
        _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.3)
    model3, opt3, _, chi3, ema3, ctx3 = _fresh()
    _resume(tmp_path, ctx3, chi3, ema3, weight_decay=0.3, override_opt_param_scheduler=True)
    assert opt3.param_groups[0]["weight_decay"] == 0.3
    assert opt3.param_groups[1]["weight_decay"] == 0.0


def test_lr_discount_applies(tmp_path):
    _, opt, sched, *_ = _saved_run(tmp_path)
    _, opt2, sched2, chi2, ema2, ctx2 = _fresh()
    _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1, lr_discount_factor=0.5)
    assert sched2.base_lrs == [0.5 * b for b in sched.base_lrs]
    assert opt2.param_groups[0]["lr"] == pytest.approx(0.5 * opt.param_groups[0]["lr"])


def test_layout_migration_remaps_state_by_name(tmp_path):
    """The live optimizer puts lin2.weight in the no-decay group instead of its own envelope group."""
    model, opt, *_ = _saved_run(tmp_path)
    state = torch.load(tmp_path / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)

    model2 = TinyTrainModel(5)
    p = dict(model2.named_parameters())
    groups = [
        {"params": [p["potential.lin2.bias"], p["potential.lin1.weight"]], "weight_decay": 0.0, GROUP_KEY: NO_DECAY},
        {"params": [p["potential.lin1.bias"], p["potential.lin2.weight"]], "weight_decay": 0.1, GROUP_KEY: DECAY},
    ]
    opt2 = torch.optim.AdamW(groups, lr=1e-2)
    saved_layout = state["optimizer_groups"][0]
    returned = _load_optimizer_state(opt2, state["optimizers"][0], model2, saved_layout=saved_layout)
    assert returned == saved_layout
    old = dict(model.named_parameters())
    for name, param in p.items():
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(opt2.state[param][key], opt.state[old[name]][key]), (name, key)
    # hyper-parameters follow the group KIND, and the kinds survive the load
    assert [g[GROUP_KEY] for g in opt2.param_groups] == [NO_DECAY, DECAY]
    assert [g["weight_decay"] for g in opt2.param_groups] == [0.0, 0.1]


def test_layout_migration_keeps_fresh_moments_for_a_new_parameter(tmp_path):
    _saved_run(tmp_path)
    state = torch.load(tmp_path / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)
    # drop one parameter from the saved record, as if the checkpoint predates it
    record = state["optimizer_groups"][0]
    record[2]["names"] = []
    opt_state = state["optimizers"][0]
    opt_state["param_groups"][2]["params"] = []
    opt_state["state"].pop(3)
    model2 = TinyTrainModel(5)
    opt2, _ = make_optimizer(model2)
    _load_optimizer_state(opt2, opt_state, model2, saved_layout=record)
    assert not opt2.state[model2.potential.lin2.bias]
    assert opt2.state[model2.potential.lin1.weight]


def test_unrecorded_layout_loads_positionally_only_when_sizes_match(tmp_path):
    model, opt, *_ = _saved_run(tmp_path)
    state = torch.load(tmp_path / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)
    model2 = TinyTrainModel(5)
    opt2, _ = make_optimizer(model2)
    assert _load_optimizer_state(opt2, state["optimizers"][0], model2, saved_layout=None) is None
    assert opt2.state[model2.potential.lin1.weight]
    opt3 = torch.optim.AdamW(model2.parameters())
    with pytest.raises(ValueError, match="group sizes"):
        _load_optimizer_state(opt3, state["optimizers"][0], model2, saved_layout=None)


def test_adapter_only_checkpoint_holds_trainable_tensors_and_resumes_over_the_base(tmp_path):
    model = TinyTrainModel(0)
    model.potential.lin1.weight.requires_grad_(False)
    model.potential.lin1.bias.requires_grad_(False)
    p = dict(model.named_parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p["potential.lin2.weight"]], "weight_decay": 0.1, GROUP_KEY: DECAY},
            {"params": [p["potential.lin2.bias"]], "weight_decay": 0.0, GROUP_KEY: NO_DECAY},
        ],
        lr=1e-2,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: 1.0] * 2)
    train_steps(model, opt, sched, 2)
    adapter = {"base_checkpoint": "base"}
    hook = CheckpointHook(tmp_path, step_interval=1, adapter_only=adapter)
    hook.save_now(make_ctx(model, opt, sched, step=2), 2)
    state = torch.load(tmp_path / "iter_0000002" / "state.pt", map_location="cpu", weights_only=True)
    assert set(state["model"]) == {"lin2.weight", "lin2.bias"}
    assert state["loss_state"] == {}
    assert state["adapter_only"] == adapter

    # resume: the frozen base weights (same seed) are already there
    model2 = TinyTrainModel(0)
    model2.potential.lin1.weight.requires_grad_(False)
    model2.potential.lin1.bias.requires_grad_(False)
    p2 = dict(model2.named_parameters())
    opt2 = torch.optim.AdamW(
        [
            {"params": [p2["potential.lin2.weight"]], "weight_decay": 0.1, GROUP_KEY: DECAY},
            {"params": [p2["potential.lin2.bias"]], "weight_decay": 0.0, GROUP_KEY: NO_DECAY},
        ],
        lr=1e-2,
    )
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, [lambda s: 1.0] * 2)
    model2.potential.lin2.weight.data.zero_()
    ctx2 = make_ctx(model2, opt2, sched2, step=0)
    restore_strategy_state(ctx2.workflow, tmp_path, weight_decay=0.1)
    ctx2.workflow.hooks[-1](ctx2, BEFORE)
    assert torch.equal(model2.potential.lin2.weight, model.potential.lin2.weight)
    assert opt2.state[p2["potential.lin2.weight"]]["exp_avg"].abs().sum() > 0


def test_adapter_checkpoint_with_a_key_the_model_lacks_is_refused(tmp_path):
    state = {
        "step_count": 1,
        "batch_count": 1,
        "model": {"lin9.weight": torch.zeros(1)},
        "optimizers": [{}],
        "schedulers": [{}],
        "adapter_only": {"base_checkpoint": "base"},
    }
    write_toolkit_checkpoint(tmp_path, state)
    _, _, _, _, _, ctx = _fresh()
    with pytest.raises(KeyError, match="keys the model lacks"):
        restore_strategy_state(ctx.workflow, tmp_path)


def test_converter_state_resumes_through_the_hook(tmp_path):
    """A state built by the multi-process trainer -> toolkit converter loads through the same strict restore."""
    src = TinyTrainModel(4)
    opt, sched = make_optimizer(src)
    rng = torch.Generator().manual_seed(2)
    named = trainable_named(src)
    exp_avg = {n: torch.randn(q.shape, generator=rng) for n, q in named}
    exp_avg_sq = {n: torch.rand(q.shape, generator=rng) for n, q in named}
    state = build_toolkit_state(
        src,
        opt,
        sched,
        exp_avg=exp_avg,
        exp_avg_sq=exp_avg_sq,
        adam_step=5,
        ema_shadow=None,
        ema_num_updates=0,
        counters={"step_count": 6, "batch_count": 2, "dp_world_size": 1, "epoch_count": 0},
        chi_config=FakeConfig(),
        provenance={},
    )
    write_toolkit_checkpoint(tmp_path, state)
    model2, opt2, sched2, chi2, ema2, ctx2 = _fresh()
    restored = _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)
    assert restored["step_count"] == 6
    for k, v in src.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v), k
    for (n, q), (_, q2) in zip(named, trainable_named(model2), strict=True):
        assert torch.equal(opt2.state[q2]["exp_avg"], exp_avg[n]), n
        assert float(opt2.state[q2]["step"]) == 5.0
    assert ema2.reset_calls == 1


class LocalShardEMAHook:
    """Stand-in found by class name, as the trainer's restore does."""

    def __init__(self, ema) -> None:
        self.ema = ema


def test_restore_without_chi_model_and_ema_hook_finds_the_ema_by_class_name(tmp_path):
    model, opt, _, _, ema, _ = _saved_run(tmp_path)
    model2, opt2, _, _, ema2, ctx2 = _fresh()
    ctx2.workflow.hooks.append(LocalShardEMAHook(ema2))
    state = restore_strategy_state(ctx2.workflow, tmp_path, weight_decay=0.1)
    ctx2.workflow.hooks[-1](ctx2, BEFORE)
    assert state["step_count"] == 3
    for k, v in model.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v), k
    for p, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.equal(opt.state[p]["exp_avg"], opt2.state[p2]["exp_avg"])
    for a, b in zip(ema.shadow, ema2.shadow, strict=True):
        assert torch.equal(a, b)
    assert ema2.num_updates == 7


class _TwoStudents(torch.nn.Module):
    """The multi-student composite: every student under ``students.<name>.``."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.students = torch.nn.ModuleDict({"a": TinyTrainModel(seed), "b": TinyTrainModel(seed + 10)})

    def forward(self, x):
        return sum(s(x) for s in self.students.values())


def _student_optimizer(model):
    params = list(model.named_parameters())
    groups = [
        {"params": [p for n, p in params if p.ndim > 1], "weight_decay": 0.1, GROUP_KEY: DECAY},
        {"params": [p for n, p in params if p.ndim <= 1], "weight_decay": 0.0, GROUP_KEY: NO_DECAY},
    ]
    opt = torch.optim.AdamW(groups, lr=1e-2)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: 1.0] * len(groups))


def test_dict_chi_model_save_restore_roundtrip(tmp_path):
    model = _TwoStudents(0)
    opt, sched = _student_optimizer(model)
    train_steps(model, opt, sched, 3)
    chi_model = {n: SimpleNamespace(potential=TinyPotential(99), config=FakeConfig()) for n in model.students}
    hook = CheckpointHook(
        tmp_path, step_interval=2, chi_config={n: FakeConfig() for n in chi_model}, chi_model=chi_model
    )
    assert hook.save_now(make_ctx(model, opt, sched, step=3), 3)

    state = torch.load(tmp_path / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)
    assert set(state["model"]) == {"a", "b"}
    assert set(state["model"]["a"]) == set(TinyPotential(0).state_dict())
    assert set(state["loss_state"]) == {f"students.{n}.group_losses.energy.coef" for n in "ab"}
    assert set(state["chi_config"]) == {"a", "b"}
    for n, holder in chi_model.items():  # the save went through each student's chi model
        assert torch.equal(holder.potential.lin1.weight, model.students[n].potential.lin1.weight)

    model2 = _TwoStudents(5)
    opt2, sched2 = _student_optimizer(model2)
    chi2 = {n: SimpleNamespace(potential=TinyPotential(77)) for n in model2.students}
    ctx2 = make_ctx(model2, opt2, sched2, step=0)
    restore_strategy_state(ctx2.workflow, tmp_path, chi_model=chi2, weight_decay=0.1)
    ctx2.workflow.hooks[-1](ctx2, BEFORE)
    for k, v in model.state_dict().items():
        assert torch.equal(model2.state_dict()[k], v), k
    for n, holder in chi2.items():
        for k, v in model.students[n].potential.state_dict().items():
            assert torch.equal(holder.potential.state_dict()[k], v), (n, k)
    for p, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.equal(opt.state[p]["exp_avg_sq"], opt2.state[p2]["exp_avg_sq"])


def test_hook_state_names_are_classname_with_per_class_index():
    from chi.trainers.toolkit.hooks.checkpoint import _named_stateful_hooks
    from chi.trainers.toolkit.hooks.update import GradAccumulationHook

    a0, a1 = GradAccumulationHook(2), GradAccumulationHook(4)

    class _Orchestrator:
        def iter_hooks(self):
            return iter([a0])

    assert _named_stateful_hooks([_Orchestrator(), a1, object()]) == {
        "GradAccumulationHook_0": a0,
        "GradAccumulationHook_1": a1,
    }


def test_restore_warns_and_continues_on_hook_state_without_a_live_hook(tmp_path, caplog):
    from chi.trainers.toolkit.hooks.update import GradAccumulationHook

    accum = GradAccumulationHook(4)
    accum.load_state_dict({"microbatch": 3})
    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    train_steps(model, opt, sched, 1)
    hook = CheckpointHook(tmp_path, step_interval=2, chi_config=FakeConfig())
    assert hook.save_now(make_ctx(model, opt, sched, step=1, hooks=[accum, hook]), 1)

    _, _, _, chi2, ema2, ctx2 = _fresh()
    with caplog.at_level(logging.WARNING):
        state = _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)
    assert any(
        "has no live hook" in r.getMessage() and "GradAccumulationHook_0" in r.getMessage() for r in caplog.records
    )
    assert state["step_count"] == 1 and ctx2.workflow.step_count == 1


def test_resume_does_not_overwrite_the_checkpoint_at_the_restored_step(tmp_path):
    model, opt, sched, *_ = _saved_run(tmp_path)  # iter_3
    path = tmp_path / "iter_0000003" / "state.pt"
    before = path.read_bytes()
    _, _, _, chi2, ema2, ctx2 = _fresh()
    hook = CheckpointHook(tmp_path, step_interval=3, chi_config=FakeConfig(), chi_model=chi2)
    ctx2.workflow.hooks.append(hook)
    _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1)
    # grad accumulation parks step_count on the restored save multiple: the first resumed batch must not resave it
    ctx2.step_count = 3
    hook(ctx2, TrainingStage.AFTER_BATCH)
    assert path.read_bytes() == before
    ctx2.step_count = 6
    hook(ctx2, TrainingStage.AFTER_BATCH)
    assert latest_checkpoint_step(tmp_path) == 6


def test_lr_discount_survives_later_scheduler_steps(tmp_path):
    _saved_run(tmp_path)
    _, opt2, sched2, chi2, ema2, ctx2 = _fresh()
    _resume(tmp_path, ctx2, chi2, ema2, weight_decay=0.1, lr_discount_factor=0.5)
    halved = list(sched2.base_lrs)
    for _ in range(2):  # a LambdaLR recomputes every lr from base_lrs, so the discount must live there
        opt2.step()
        sched2.step()
        assert sched2.base_lrs == halved
        for g, base, fn in zip(opt2.param_groups, halved, sched2.lr_lambdas, strict=True):
            assert g["lr"] == pytest.approx(base * fn(sched2.last_epoch))


def test_adapter_only_save_with_a_serving_model_lacking_the_adapter_slots(tmp_path):
    # the fine-tune structure (adapters, parametrized weights) lives on the TRAIN network only: the serving model's potential has
    # no slot for it, so an adapter-only save must not route the train state through it (a strict load would refuse the keys)
    model = TinyTrainModel(0)
    model.potential.lin1.weight.requires_grad_(False)
    model.potential.lin1.bias.requires_grad_(False)
    model.potential.lin2.bias.requires_grad_(False)
    model.potential.register_parameter("adapter_A", torch.nn.Parameter(torch.ones(2, 3)))
    p = dict(model.named_parameters())
    opt = torch.optim.AdamW(
        [{"params": [p["potential.lin2.weight"], p["potential.adapter_A"]], "weight_decay": 0.0, GROUP_KEY: NO_DECAY}],
        lr=1e-2,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: 1.0])
    train_steps(model, opt, sched, 1)
    serving = SimpleNamespace(potential=TinyTrainModel(0).potential)  # no adapter_A
    hook = CheckpointHook(tmp_path, step_interval=1, chi_model=serving, adapter_only={"base_checkpoint": "base"})
    hook.save_now(make_ctx(model, opt, sched, step=1), 1)
    state = torch.load(tmp_path / "iter_0000001" / "state.pt", map_location="cpu", weights_only=True)
    assert set(state["model"]) == {"lin2.weight", "adapter_A"}
    assert torch.equal(state["model"]["adapter_A"], model.potential.adapter_A.detach().cpu())


def test_hook_state_names_of_the_shipped_hook_classes_are_pinned():
    """Resumed hook state is keyed ``{ClassName}_{i}``: renaming one of these classes would silently drop its state
    (logged only as "no live hook"), so a rename must fail here."""
    from chi.trainers.toolkit.hooks import (
        CheckpointHook,
        ChiDDPHook,
        EMAUpdateHook,
        FirstStepGradCheckHook,
        GradAccumulationHook,
        GradClipHook,
        GradLossSpikeSkipHook,
        LocalShardEMAHook,
    )
    from chi.trainers.toolkit.hooks.checkpoint import _named_stateful_hooks

    assert [c.__name__ for c in (GradAccumulationHook, GradLossSpikeSkipHook, LocalShardEMAHook, EMAUpdateHook)] == [
        "GradAccumulationHook",
        "GradLossSpikeSkipHook",
        "LocalShardEMAHook",
        "EMAUpdateHook",
    ]
    stateful = {
        c.__name__
        for c in (
            ChiDDPHook,
            CheckpointHook,
            EMAUpdateHook,
            FirstStepGradCheckHook,
            GradAccumulationHook,
            GradClipHook,
            GradLossSpikeSkipHook,
            LocalShardEMAHook,
        )
        if hasattr(c, "state_dict") and hasattr(c, "load_state_dict")
    }
    assert stateful == {"GradAccumulationHook", "GradLossSpikeSkipHook"}
    accum, spike = GradAccumulationHook(2), GradLossSpikeSkipHook(SimpleNamespace())
    assert set(_named_stateful_hooks([accum, spike])) == {"GradAccumulationHook_0", "GradLossSpikeSkipHook_0"}
