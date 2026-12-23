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

"""End-to-end cases of the assembled toolkit ``TrainingStrategy`` (CPU, a tiny real Chi network).

The strategy is assembled from the parts ``chi.trainers.toolkit.main`` wires up (see ``_strategy_tiny.assemble``): the training routes,
``toolkit_optimizer_setup``, the identity ``ChiTaskLoss`` bridge, ``chi_training_fn`` and the hooks of ``build_hooks``. The data
stream is a plain list of packed batches. Four groups of cases:

* three optimizer steps: the toolkit-composed loss equals the sum of the model's task losses, the loss falls on a fixed
  batch, gradients stay finite, a bare ``GradClipHook`` is folded into the update orchestrator;
* a forced spike skip is a null-grad step (params, Adam moments and Adam step unchanged; scheduler, step count and EMA advance);
* a direct-heads run with the config-driven hooks (EMA, clip, spike skip, checkpoint) trains and saves;
* the checkpoint hook saves the end-of-run step, and the wall-time save hook stops the run at a non-interval step, which
  ``restore_strategy_state`` then resumes from.

Also pins the route-level refusal of gradient heads on CUDA without the list-attention kernels.
"""

from __future__ import annotations

import math

import pytest
import torch
from nvalchemi.training import TrainingStage
from nvalchemi.training.hooks import TrainingUpdateOrchestrator

from chi.trainers.shared.features import DeviceGradSpikeSkipper
from chi.trainers.toolkit.hooks import (
    CheckpointHook,
    GradClipHook,
    GradLossSpikeSkipHook,
    LocalShardEMAHook,
    WallTimeSaveDone,
    WallTimeSaveHook,
    latest_checkpoint_step,
    restore_strategy_state,
)
from chi.trainers.toolkit.main import _resume_global_batch_offset
from chi.trainers.toolkit.routes import training_routes
from chi.trainers.toolkit.training_fn import chi_training_fn
from tests.trainers.toolkit._strategy_tiny import assemble, run_config, tiny_batch, tiny_model


STEPS = 3


class _LossAndGradProbe:
    """AFTER_BACKWARD hook: the composed-loss dict is in ``ctx.losses`` and the gradients are populated (backward done, step
    not yet run), the one place to see both the toolkit total and the raw pre-clip gradients."""

    frequency = 1
    stage = TrainingStage.AFTER_BACKWARD

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.total_losses: list[float] = []
        self.per_component: list[dict[str, float]] = []
        self.grads_finite: list[bool] = []

    def __call__(self, ctx, stage) -> None:
        losses = ctx.losses
        self.total_losses.append(float(losses["total_loss"]))
        self.per_component.append({k: float(v) for k, v in losses["per_component_unweighted"].items()})
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.grads_finite.append(bool(grads) and all(torch.isfinite(g).all().item() for g in grads))


def _capturing_training_fn(record: list[dict[str, torch.Tensor]]):
    """The real ``chi_training_fn`` plus a capture of its output (the model's task losses under ``loss/<task>``), to compare
    with the toolkit-side composed total without re-running the forward."""

    def training_fn(model, batch) -> dict[str, torch.Tensor]:
        out = chi_training_fn(model, batch)
        record.append({k: v.detach().clone() for k, v in out.items()})
        return out

    return training_fn


def test_strategy_three_steps_identity_bridge_and_loss_decrease(tmp_path):
    """3 real optimizer steps: identity bridge, loss decrease, finite gradients, the clip hook folded into the orchestrator."""
    model = tiny_model()
    batch = tiny_batch()
    cfg = run_config(tmp_path, steps=STEPS, lr=1e-4)  # 1e-2 overshoots the fixed batch under the default init
    clip_hook = GradClipHook(1.0)
    probe = _LossAndGradProbe(model)
    task_losses: list[dict[str, torch.Tensor]] = []
    strategy = assemble(model, cfg, hooks=[clip_hook, probe], training_fn=_capturing_training_fn(task_losses))
    # the bare GradClipHook is folded into the toolkit's update orchestrator
    assert any(isinstance(h, TrainingUpdateOrchestrator) for h in strategy.hooks), (
        "bare TrainingUpdateHook was not folded into a TrainingUpdateOrchestrator"
    )

    strategy.run([batch] * STEPS)

    assert strategy.step_count == STEPS
    assert strategy.batch_count == STEPS
    assert len(task_losses) == STEPS
    assert len(probe.total_losses) == STEPS
    # the bridge keys are the tiny model's two stacked tasks, verbatim
    assert set(task_losses[0]) == {"loss/energy", "loss/forces"}

    # identity bridge: the toolkit-composed total is the sum of the model's task losses on every batch, and each component
    # surfaces unweighted (unit weights, no normalisation)
    for step_tasks, total, per_comp in zip(task_losses, probe.total_losses, probe.per_component):
        model_side = sorted(float(v) for v in step_tasks.values())
        assert all(math.isfinite(v) for v in model_side)
        assert total == pytest.approx(sum(model_side), rel=1e-6)
        assert sorted(per_comp.values()) == pytest.approx(model_side, rel=1e-6)

    # overfit: the loss on the fixed batch falls from the first step to the third
    assert probe.total_losses[2] < probe.total_losses[0], (
        f"loss did not decrease over {STEPS} steps: {probe.total_losses}"
    )
    # finite gradients on every backward, and a finite pre-clip norm seen by the real clip hook at the last step
    assert all(probe.grads_finite), f"non-finite grads: {probe.grads_finite}"
    assert clip_hook.last_grad_norm is not None
    assert math.isfinite(clip_hook.last_grad_norm)


class _StepProbe:
    """AFTER_BATCH hook: params, Adam state, LRs, step count and EMA update count after every batch."""

    frequency = 1
    stage = TrainingStage.AFTER_BATCH

    def __init__(self, model, ema_hook) -> None:
        self.model, self.ema_hook = model, ema_hook
        self.rows: list[dict] = []

    def __call__(self, ctx, stage) -> None:
        opt = ctx.optimizers[0]
        # The device-gated optimizer keeps ``state["step"]`` as steps ATTEMPTED and the skip count on the device;
        # ``_flush_skips`` folds it into the host counter, which is what ``state_dict()`` (every checkpoint) does. The raw
        # counter would show the attempt count, not the optimizer's effective step.
        flush = getattr(opt, "_flush_skips", None)
        if flush is not None:
            flush()
        state = {
            n: {k: v.clone() for k, v in opt.state[p].items()}
            for n, p in self.model.named_parameters()
            if opt.state[p]
        }
        self.rows.append(
            {
                "params": {n: p.detach().clone() for n, p in self.model.named_parameters()},
                "state": state,
                "lrs": [g["lr"] for g in opt.param_groups],
                "step_count": int(ctx.step_count),
                "ema_updates": self.ema_hook.num_updates,
            }
        )


def test_forced_skip_is_a_null_grad_step(tmp_path):
    """A skip at step k (``force_skip_at``) leaves the params, the Adam moments and the Adam step unchanged, while the LR
    scheduler, ``step_count`` and the pre-step EMA advance (the async skip semantics of the reference trainer).

    The optimizer's Adam step does not advance on a skip, while ``step_count`` / the LR schedule / the EMA do. The device-gated
    optimizer holds ``state["step"]`` as steps attempted plus a device skip count and reconciles them lazily, so the probe
    reconciles before reading, as a checkpoint does."""
    model = tiny_model()
    batch = tiny_batch()
    cfg = run_config(
        tmp_path,
        steps=10,
        lr=1e-2,
        optimizer={"lr_warmup_iters": 4, "lr_decay_style": "linear", "min_lr": 1e-3},
    )
    clip = GradClipHook(1.0)
    skipper = DeviceGradSpikeSkipper(
        window=100, factor=10.0, skip_steps=0, max_consecutive=3, device="cpu", force_skip_at=[1]
    )
    spike = GradLossSpikeSkipHook(skipper, grad_norm_source=clip)
    ema = LocalShardEMAHook(decay=0.9, precision_policy="fp32")
    probe = _StepProbe(model, ema)
    strategy = assemble(model, cfg, hooks=[clip, spike, ema, ema.update_hook, probe])
    strategy.num_steps = 3

    strategy.run([batch] * 3)

    assert spike.skipped_total == 1
    r0, r1, r2 = probe.rows
    assert [r["step_count"] for r in probe.rows] == [1, 2, 3]  # the skipped step counts as an iteration
    assert [r["ema_updates"] for r in probe.rows] == [1, 2, 3]  # and the EMA advances on it
    assert r0["lrs"] != r1["lrs"] != r2["lrs"]  # the scheduler advances through the skip
    for n in r0["params"]:
        assert torch.equal(r1["params"][n], r0["params"][n]), n  # params unchanged by the skipped step
    assert r1["state"].keys() == r0["state"].keys()
    for n, st in r0["state"].items():
        for k, v in st.items():
            assert torch.equal(r1["state"][n][k], v), (n, k)  # moments AND the Adam step unchanged
    moved = [n for n in r1["params"] if not torch.equal(r2["params"][n], r1["params"][n])]
    assert moved  # and the next step trains
    assert all(int(st["step"]) == 2 for st in r2["state"].values())  # two real Adam steps in three iterations


def test_direct_heads_train_with_the_config_driven_hooks(tmp_path):
    """A tiny direct-heads network trains for 3 steps under the hook list ``build_hooks`` makes from the run config (EMA,
    clip, spike skip, checkpoint) and saves its end-of-run checkpoint."""
    model = tiny_model()
    assert model.config.direct_forces
    batch = tiny_batch()
    cfg = run_config(
        tmp_path,
        steps=STEPS,
        save_interval=STEPS,
        ema_decay=0.9,
        spike={"window": 100, "factor": 10.0, "skip_steps": 0, "max_consecutive": 3},
    )
    losses: list[dict[str, torch.Tensor]] = []
    strategy = assemble(model, cfg, training_fn=_capturing_training_fn(losses))
    kinds = {type(h) for h in strategy.hooks}
    # the orchestrator folds the update hooks (clip, spike skip, EMA update); the stage-None hooks stay as built
    assert {LocalShardEMAHook, CheckpointHook} <= kinds
    assert TrainingUpdateOrchestrator in kinds
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    strategy.run([batch] * STEPS)

    assert strategy.step_count == STEPS
    assert len(losses) == STEPS
    assert all(math.isfinite(float(v)) for step in losses for v in step.values())
    assert any("energy" in k for k in losses[0])
    moved = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach(), before[n])]
    assert moved, "no parameter moved over the toolkit steps"
    saved = torch.load(tmp_path / f"iter_{STEPS:07d}" / "state.pt", map_location="cpu", weights_only=True)
    assert saved["step_count"] == STEPS and saved["batch_count"] == STEPS
    assert "ema_shadow" in saved and saved["ema_num_updates"] == STEPS
    assert saved["optimizer_layout"] in ("decay2", "decay_nodecay_env")


def test_real_strategy_run_saves_end_of_training_checkpoint(tmp_path):
    """Through the real strategy: the registry dispatches the checkpoint hook (``stage=None``) at both stages, and ``run()``
    ends with the final, off-cadence step persisted."""
    model = tiny_model()
    batch = tiny_batch()
    cfg = run_config(tmp_path, steps=STEPS, save_interval=2)
    strategy = assemble(model, cfg)
    assert any(isinstance(h, CheckpointHook) for h in strategy.hooks)

    strategy.run([batch] * STEPS)

    assert (tmp_path / "iter_0000002" / "state.pt").is_file()  # the cadence save
    assert (tmp_path / "iter_0000003" / "state.pt").is_file()  # the end-of-run save
    assert latest_checkpoint_step(tmp_path) == STEPS
    saved = torch.load(tmp_path / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)
    assert saved["step_count"] == STEPS and saved["batch_count"] == STEPS


class _Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_real_strategy_stops_on_wall_save_and_resumes_from_it(tmp_path):
    """The wall-time hook fires inside a real run, saves at a non-interval step through the checkpoint hook and stops the run;
    ``restore_strategy_state`` then resumes the counters, the data offset and the run from that step."""
    steps = 50
    cfg = run_config(tmp_path, steps=steps, save_interval=100, ema_decay=0.9)  # no interval save inside this run
    model = tiny_model()
    batch = tiny_batch()
    # The job ends at 650 s with a 300 s margin, so the hook fires at the first check (every 3 steps) whose clock is >= 350 s;
    # the clock reads 50 s per optimizer step.
    clock = _Clock(0.0)
    steps_seen: list[int] = []

    class _Tick:
        frequency = 1
        stage = TrainingStage.AFTER_BATCH

        def __call__(self, ctx, stage):
            steps_seen.append(ctx.step_count)
            clock.t = 50.0 * ctx.step_count

    strategy = assemble(model, cfg, extra_hooks=[_Tick()])
    ckpt = next(h for h in strategy.hooks if isinstance(h, CheckpointHook))
    wall = WallTimeSaveHook(ckpt, margin_s=300.0, end_epoch_fn=lambda: 650.0, clock=clock, check_every=3)
    strategy.register_hook(wall)  # after the checkpoint hook, as build_hooks orders it

    with pytest.raises(WallTimeSaveDone) as stop:
        strategy.run([batch] * steps)
    # step 6: clock 300 -> 350 s left; step 9: clock 450 -> 200 s left <= 300: fires at 9
    assert stop.value.args == (9,) and steps_seen[-1] == 9
    assert latest_checkpoint_step(tmp_path) == 9
    saved = torch.load(tmp_path / "iter_0000009" / "state.pt", map_location="cpu", weights_only=True)
    assert saved["step_count"] == 9 and saved["batch_count"] == 9 and saved["dp_world_size"] == 1
    assert saved["ema_num_updates"] == 9

    # resume: the restored counters and the data offset (batch_count x dp_world_size) are those of step 9
    fresh = tiny_model(seed=1)
    strategy2 = assemble(fresh, cfg)
    state = restore_strategy_state(strategy2, tmp_path)
    assert int(state["step_count"]) == 9 and strategy2.step_count == 9 and strategy2.batch_count == 9
    assert _resume_global_batch_offset(state, 1) == 9
    strategy2.num_steps = 12
    strategy2.run([batch] * steps)
    assert strategy2.step_count == 12 and strategy2.batch_count == 12


def test_gradient_heads_need_the_list_kernels_to_train_on_cuda():
    """Gradient heads on CUDA with ``model.routes.fused_list_attention: off`` are refused by the route list (no GPU is needed to
    ask); CPU, direct heads and the kernel line pass."""
    eager = {"routes": {"fused_list_attention": "off"}}
    kernels = {"routes": {"fused_list_attention": "auto"}}
    with pytest.raises(ValueError, match="list-attention kernels"):
        training_routes(eager, direct_forces=False, device="cuda")
    training_routes(eager, direct_forces=False, device="cpu")
    training_routes(eager, direct_forces=True, device="cuda")
    routes = training_routes(kernels, direct_forces=False, device="cuda")
    assert any(type(r).__name__ == "FusedListAttention" and getattr(r, "mode", "kernel") == "kernel" for r in routes)
