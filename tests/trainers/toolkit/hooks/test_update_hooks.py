# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests of the training-update hooks: accumulation gating, clipping, spike skipping, the first-step check."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi")

from nvalchemi.training._stages import TrainingStage  # noqa: E402

from chi.trainers.toolkit.hooks.update import (  # noqa: E402
    ConsoleLogHook,
    FirstStepGradCheckHook,
    GradAccumulationHook,
    GradClipHook,
    GradLossSpikeSkipHook,
)


def _ctx(params, *, loss=None, step=0, optimizer=None, **extra):
    opt = optimizer if optimizer is not None else torch.optim.SGD(params, lr=0.1)
    return SimpleNamespace(optimizers=[opt], loss=loss, step_count=step, batch_count=step, models={}, **extra)


def _param(*grad):
    p = torch.nn.Parameter(torch.zeros(len(grad)))
    p.grad = torch.tensor(grad, dtype=torch.float32)
    return p


# -- accumulation ------------------------------------------------------------------------------------------------


def test_accumulation_rejects_nonpositive_steps():
    with pytest.raises(ValueError):
        GradAccumulationHook(0)


def test_accumulation_gates_zero_grad_and_optimizer_step_over_a_window():
    hook = GradAccumulationHook(3)
    ctx = _ctx([_param(1.0)], loss=torch.tensor(6.0))
    zero_grad, step = [], []
    for _ in range(6):
        zero_grad.append(hook(ctx, TrainingStage.BEFORE_BATCH, False)[0])
        step.append(hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)[0])
    assert zero_grad == [True, False, False, True, False, False]
    assert step == [False, False, True, False, False, True]


def test_accumulation_scales_the_loss_for_backward_only_when_accumulating():
    ctx = _ctx([_param(1.0)], loss=torch.tensor(6.0))
    ok, loss = GradAccumulationHook(3)(ctx, TrainingStage.DO_BACKWARD, False)
    assert ok and float(loss) == pytest.approx(2.0)
    _, loss = GradAccumulationHook(1)(ctx, TrainingStage.DO_BACKWARD, False)
    assert float(loss) == pytest.approx(6.0)


def test_accumulation_toggles_ddp_grad_sync_on_the_final_microbatch_only():
    class FakeDDP(torch.nn.parallel.DistributedDataParallel):
        def __init__(self):  # no process group: only the attribute is under test
            torch.nn.Module.__init__(self)
            self.require_backward_grad_sync = True

    hook = GradAccumulationHook(2)
    ddp = FakeDDP()
    ctx = _ctx([_param(1.0)], loss=torch.tensor(1.0))
    ctx.models = {"main": ddp}
    hook(ctx, TrainingStage.BEFORE_BATCH, False)
    assert ddp.require_backward_grad_sync is False
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    hook(ctx, TrainingStage.BEFORE_BATCH, False)
    assert ddp.require_backward_grad_sync is True


def _microbatch(hook, model, opt, x, y):
    """One microbatch through the hook's stage protocol; returns whether the optimizer step was allowed."""
    ctx = SimpleNamespace(optimizers=[opt], models={"main": model}, loss=None, step_count=0)
    if hook(ctx, TrainingStage.BEFORE_BATCH, False)[0]:
        opt.zero_grad()
    ctx.loss = torch.nn.functional.mse_loss(model(x), y)
    hook(ctx, TrainingStage.DO_BACKWARD, False)[1].backward()
    return hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)[0]


def _regression(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 5, generator=g), torch.randn(n, 1, generator=g)


def _mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))


@pytest.mark.parametrize("steps", [2, 4])
def test_accumulated_microbatches_match_the_full_batch_gradient(steps):
    import copy

    x, y = _regression(steps * 3, 0)
    ref, acc = _mlp(), None
    acc = copy.deepcopy(ref)
    torch.nn.functional.mse_loss(ref(x), y).backward()
    hook, opt = GradAccumulationHook(steps), torch.optim.SGD(acc.parameters(), lr=0.1)
    for i in range(steps):
        sl = slice(3 * i, 3 * i + 3)
        assert _microbatch(hook, acc, opt, x[sl], y[sl]) is (i == steps - 1)
    for a, b in zip(ref.parameters(), acc.parameters(), strict=True):
        torch.testing.assert_close(b.grad, a.grad, rtol=1e-4, atol=1e-5)


def test_second_window_gradients_do_not_leak_from_the_first():
    import copy

    model, hook = _mlp(), GradAccumulationHook(2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x1, y1 = _regression(6, 1)
    for i in range(2):
        sl = slice(3 * i, 3 * i + 3)
        if _microbatch(hook, model, opt, x1[sl], y1[sl]):
            opt.step()
    x2, y2 = _regression(6, 2)
    ref = copy.deepcopy(model)
    torch.nn.functional.mse_loss(ref(x2), y2).backward()
    for i in range(2):
        sl = slice(3 * i, 3 * i + 3)
        _microbatch(hook, model, opt, x2[sl], y2[sl])
    for a, b in zip(ref.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(b.grad, a.grad, rtol=1e-4, atol=1e-5)


def test_accumulation_state_roundtrip():
    hook = GradAccumulationHook(4)
    ctx = _ctx([_param(1.0)], loss=torch.tensor(1.0))
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    other = GradAccumulationHook(4)
    other.load_state_dict(hook.state_dict())
    assert other.state_dict() == {"microbatch": 2}


# -- first-step check --------------------------------------------------------------------------------------------


def test_first_step_check_names_parameters_without_gradient_and_runs_once():
    with_grad, without = _param(1.0), torch.nn.Parameter(torch.zeros(1))
    hook = FirstStepGradCheckHook({id(without): "heads.w"})
    ctx = _ctx([with_grad, without], loss=torch.tensor(0.0))
    assert hook(ctx, TrainingStage.BEFORE_BATCH, False)[0] is True
    with pytest.raises(RuntimeError, match=r"1 of 2 trainable parameters.*heads\.w"):
        hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)  # already done: silent


def test_first_step_check_passes_when_every_parameter_has_a_gradient():
    ctx = _ctx([_param(1.0), _param(2.0)], loss=torch.tensor(0.0))
    assert FirstStepGradCheckHook()(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)[0] is True


# -- clipping ----------------------------------------------------------------------------------------------------


def test_clip_rejects_nonpositive_norm():
    with pytest.raises(ValueError):
        GradClipHook(0.0)


def test_clip_scales_to_max_norm_and_records_the_pre_clip_norm():
    p = _param(3.0, 4.0)  # norm 5
    hook = GradClipHook(1.0)
    hook(_ctx([p], loss=torch.tensor(0.0)), TrainingStage.DO_OPTIMIZER_STEP, False)
    assert hook.last_grad_norm == pytest.approx(5.0)
    assert float(torch.linalg.vector_norm(p.grad)) == pytest.approx(1.0, abs=1e-5)


def test_clip_leaves_small_gradients_and_vetoed_microbatches_alone():
    p = _param(0.3, 0.4)
    hook = GradClipHook(1.0)
    hook(_ctx([p], loss=torch.tensor(0.0)), TrainingStage.DO_OPTIMIZER_STEP, True)  # will_skip
    assert hook.last_grad_norm is None
    hook(_ctx([p], loss=torch.tensor(0.0)), TrainingStage.DO_OPTIMIZER_STEP, False)
    assert hook.last_grad_norm == pytest.approx(0.5)
    assert p.grad.tolist() == pytest.approx([0.3, 0.4])


@pytest.mark.parametrize(
    ("name", "bucket"),
    [
        ("potential.model.embed_tokens.weight", "embedding"),
        ("potential.model.layers.3.self_attn.q_proj.weight", "attention"),
        ("potential.model.layers.3.mlp.up_proj.weight", "mlp"),
        ("potential.heads.energy.weight", "heads"),
        ("potential.model.embed_group_envelopes.cutoff", "envelopes"),
        ("group_losses.coef", "other"),
    ],
)
def test_module_bucket_handles_the_potential_prefix(name, bucket):
    assert GradClipHook._module_bucket(name) == bucket


def test_clip_diagnostics_log_per_module_norms(caplog):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.potential = torch.nn.ModuleDict({"heads": torch.nn.ModuleDict({"e": torch.nn.Linear(2, 1)})})

    net = Net()
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    ctx = _ctx(list(net.parameters()), loss=torch.tensor(0.0))
    ctx.models = {"main": net}
    hook = GradClipHook(100.0, diag_interval=1)
    with caplog.at_level(logging.INFO, logger="chi.trainers.toolkit.hooks.update"):
        hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    assert any("grad_norm_by_module" in r.getMessage() and "heads=" in r.getMessage() for r in caplog.records)


# -- spike skip --------------------------------------------------------------------------------------------------


class FakeSkipper:
    """Skips when the grad norm exceeds ``limit`` or the step is in ``force_skip_at``."""

    def __init__(self, limit=10.0, max_consecutive=2, force_skip_at=()):
        self.history = torch.zeros(4)
        self.consecutive = torch.zeros(())
        self.last_mean = torch.zeros(())
        self.limit = limit
        self.max_consecutive = max_consecutive
        self.force_skip_at = frozenset(force_skip_at)
        self.losses_seen = []

    def check(self, grad_norm, loss, step):
        self.losses_seen.append(None if loss is None else float(loss))
        flag = (grad_norm.reshape(1) > self.limit) | torch.tensor([step in self.force_skip_at])
        self.consecutive = (self.consecutive + 1) * flag.float().reshape(())
        return flag

    def state_dict(self):
        return {"consecutive": float(self.consecutive)}

    def load_state_dict(self, state):
        self.consecutive = torch.tensor(state["consecutive"])


def _clip_then_skip(skipper, grads, step, *, use_loss_arm=False, loss=1.0, hook=None, clip=None):
    p = _param(*grads)
    clip = clip or GradClipHook(1e9)
    hook = hook or GradLossSpikeSkipHook(skipper, grad_norm_source=clip, use_loss_arm=use_loss_arm)
    ctx = _ctx([p], loss=torch.tensor(loss), step=step)
    clip(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    return p, hook


def test_spike_skip_host_gated_nulls_gradients_and_counts():
    skipper = FakeSkipper(limit=10.0)
    p, hook = _clip_then_skip(skipper, (30.0, 40.0), step=0)
    assert p.grad is None
    assert hook.skipped_total == 1 and hook.skipped_last is True
    p, hook2 = _clip_then_skip(skipper, (0.1, 0.1), step=1)
    assert p.grad is not None and hook2.skipped_total == 0 and hook2.skipped_last is False


def test_spike_skip_forced_step_and_consecutive_limit_raise():
    skipper = FakeSkipper(limit=1e9, max_consecutive=2, force_skip_at={0, 1})
    clip = GradClipHook(1e9)
    hook = GradLossSpikeSkipHook(skipper, grad_norm_source=clip)
    _clip_then_skip(skipper, (1.0,), 0, hook=hook, clip=clip)
    with pytest.raises(RuntimeError, match="consecutive spikes"):
        _clip_then_skip(skipper, (1.0,), 1, hook=hook, clip=clip)


def test_spike_skip_ignores_vetoed_microbatches_and_other_stages():
    skipper = FakeSkipper(limit=0.0)
    hook = GradLossSpikeSkipHook(skipper)
    p = _param(5.0)
    ctx = _ctx([p], loss=torch.tensor(1.0))
    hook(ctx, TrainingStage.BEFORE_BATCH, False)
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, True)
    assert p.grad is not None and hook.skipped_total == 0


def test_spike_skip_loss_arm_uses_the_window_mean():
    skipper = FakeSkipper(limit=1e9)
    hook = GradLossSpikeSkipHook(skipper, use_loss_arm=True)
    p = _param(1.0)
    ctx = _ctx([p], loss=torch.tensor(2.0))
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, True)  # a vetoed microbatch still contributes its loss
    ctx.loss = torch.tensor(4.0)
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    assert skipper.losses_seen == [pytest.approx(3.0)]


def test_spike_skip_device_gated_sets_flag_and_reports_one_step_late():
    class FlagOptimizer(torch.optim.SGD):
        flags = []

        def set_skip_flag(self, flag):
            self.flags.append(bool(flag.item()))

    skipper = FakeSkipper(limit=10.0)
    p = _param(30.0, 40.0)
    opt = FlagOptimizer([p], lr=0.1)
    clip = GradClipHook(1e9)
    hook = GradLossSpikeSkipHook(skipper, grad_norm_source=clip)
    ctx = _ctx([p], loss=torch.tensor(1.0), optimizer=opt)
    clip(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    hook(ctx, TrainingStage.DO_OPTIMIZER_STEP, False)
    assert FlagOptimizer.flags == [True]
    assert p.grad is not None  # device-gated: gradients stay, the optimizer kernel no-ops
    assert hook.skipped_total == 1


def test_spike_skip_state_roundtrip():
    skipper = FakeSkipper()
    hook = GradLossSpikeSkipHook(skipper)
    skipper.consecutive = torch.tensor(1.0)
    state = hook.state_dict()
    skipper.consecutive = torch.tensor(0.0)
    hook.load_state_dict(state)
    assert float(skipper.consecutive) == 1.0


# -- console log -------------------------------------------------------------------------------------------------


def test_console_log_line_and_interval(caplog):
    p = _param(1.0)
    clip = GradClipHook(10.0)
    clip.last_grad_norm = 2.5
    hook = ConsoleLogHook(log_interval=2, grad_clip_hook=clip)
    ctx = _ctx([p], step=1)
    ctx.losses = {"total_loss": torch.tensor(1.5), "per_component_unweighted": {"energy": torch.tensor(0.5)}}
    with caplog.at_level(logging.INFO, logger="chi.trainers.toolkit.hooks.update"):
        ctx.batch_count = 1
        hook(ctx, TrainingStage.AFTER_BATCH)
        assert not caplog.records
        ctx.batch_count = 2
        hook(ctx, TrainingStage.AFTER_BATCH)
    msg = caplog.records[-1].getMessage()
    assert "loss=1.5" in msg and "energy=0.5" in msg and "grad_norm=2.5" in msg and "lr=1.000e-01" in msg


def test_console_log_silent_off_rank_zero(caplog):
    hook = ConsoleLogHook(rank=1)
    ctx = _ctx([_param(1.0)])
    ctx.losses = {}
    with caplog.at_level(logging.INFO, logger="chi.trainers.toolkit.hooks.update"):
        hook(ctx, TrainingStage.AFTER_BATCH)
    assert not caplog.records
