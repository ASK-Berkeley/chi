# SPDX-License-Identifier: Apache-2.0
"""ZeRO-1 checkpoint save -> resume at world size 2 (gloo, CPU): per-rank optimizer slices and the consolidated option."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from nvalchemi.training._stages import TrainingStage  # noqa: E402
from torch.distributed.optim import ZeroRedundancyOptimizer  # noqa: E402

from chi.trainers.shared.param_groups import DECAY, ENVELOPE, GROUP_KEY, NO_DECAY  # noqa: E402
from chi.trainers.toolkit.hooks.checkpoint import (  # noqa: E402
    ZERO1_SLICES,
    CheckpointHook,
    _zero1_local_state_dict,
    latest_checkpoint_step,
    restore_strategy_state,
)
from tests.trainers.toolkit.hooks._tiny import TinyTrainModel, make_ctx  # noqa: E402


WORLD = 2

pytestmark = pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()), reason="torch.distributed with gloo is unavailable"
)


def _zero_optimizer(model):
    p = dict(model.named_parameters())
    spec = [
        (DECAY, [p["potential.lin1.weight"], p["potential.lin1.bias"]], 0.1),
        (ENVELOPE, [p["potential.lin2.weight"]], 0.0),
        (NO_DECAY, [p["potential.lin2.bias"]], 0.0),
    ]
    groups = [{"params": ps, "weight_decay": wd, GROUP_KEY: kind} for kind, ps, wd in spec]
    opt = ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW, lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: 1.0 / (1 + s)] * len(groups))
    return opt, sched


def _dp_steps(model, opt, sched, n, rank, seed):
    """Data-parallel steps: each rank its own batch, the gradients averaged by hand."""
    g = torch.Generator().manual_seed(seed * 100 + rank)
    for _ in range(n):
        opt.zero_grad()
        model(torch.randn(5, 4, generator=g)).backward()
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad /= dist.get_world_size()
        opt.step()
        sched.step()


def _same_local_state(a, b):
    assert set(a["state"]) == set(b["state"])
    for idx, entry in a["state"].items():
        for key, value in entry.items():
            other = b["state"][idx][key]
            assert torch.equal(torch.as_tensor(value), torch.as_tensor(other)), (idx, key)


def _worker(rank, init_file, save_dir, slices):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        model = TinyTrainModel(0)
        opt, sched = _zero_optimizer(model)
        _dp_steps(model, opt, sched, 3, rank, seed=1)
        ctx = make_ctx(model, opt, sched, step=3)
        hook = CheckpointHook(save_dir, step_interval=2, rank=rank, zero1_slices=slices)
        assert hook.save_now(ctx, 3)
        iter_dir = Path(save_dir) / "iter_0000003"
        assert (iter_dir / f"optim_rank{rank:05d}.pt").is_file() == slices
        ref_state = {k: v.clone() for k, v in model.state_dict().items()}
        ref_local = _zero1_local_state_dict(opt)

        model2 = TinyTrainModel(5)
        opt2, sched2 = _zero_optimizer(model2)
        ctx2 = make_ctx(model2, opt2, sched2, step=0)
        state = restore_strategy_state(ctx2.workflow, save_dir)
        ctx2.workflow.hooks[-1](ctx2, TrainingStage.BEFORE_TRAINING)
        assert state["step_count"] == 3 and state["dp_world_size"] == WORLD and not state["warm_start"]
        for k, v in ref_state.items():
            assert torch.equal(model2.state_dict()[k], v), k
        _same_local_state(ref_local, _zero1_local_state_dict(opt2))
        assert sched2.last_epoch == sched.last_epoch

        # the resumed run continues exactly as the original
        _dp_steps(model, opt, sched, 2, rank, seed=9)
        _dp_steps(model2, opt2, sched2, 2, rank, seed=9)
        for k, v in model.state_dict().items():
            assert torch.equal(model2.state_dict()[k], v), k
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("slices", [True, False])
def test_zero1_save_resume_roundtrip_world_2(tmp_path, slices):
    init_file = tempfile.mktemp(dir=tmp_path)
    mp.spawn(_worker, args=(init_file, str(tmp_path / "ckpt"), slices), nprocs=WORLD, join=True)
    state = torch.load(tmp_path / "ckpt" / "iter_0000003" / "state.pt", map_location="cpu", weights_only=True)
    assert latest_checkpoint_step(tmp_path / "ckpt") == 3
    assert (state.get("optimizer_format") == ZERO1_SLICES) == slices
    assert bool(state["optimizers"]) == (not slices)
    slice_files = sorted(p.name for p in (tmp_path / "ckpt" / "iter_0000003").glob("optim_rank*.pt"))
    assert slice_files == ([f"optim_rank{r:05d}.pt" for r in range(WORLD)] if slices else [])


def test_slice_checkpoint_refuses_another_world_size(tmp_path):
    from tests.trainers.toolkit.hooks._tiny import make_optimizer, train_steps

    model = TinyTrainModel(0)
    opt, sched = make_optimizer(model)
    train_steps(model, opt, sched, 2)
    CheckpointHook(tmp_path, step_interval=1).save_now(make_ctx(model, opt, sched, step=2), 2)
    path = tmp_path / "iter_0000002" / "state.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    state.update(optimizer_format=ZERO1_SLICES, dp_world_size=WORLD)
    torch.save(state, path)
    model2 = TinyTrainModel(1)
    opt2, sched2 = make_optimizer(model2)
    with pytest.raises(ValueError, match="world size"):
        restore_strategy_state(make_ctx(model2, opt2, sched2, step=0).workflow, tmp_path)


def test_mixed_optimizers_are_refused():
    from chi.trainers.toolkit.hooks.checkpoint import _all_zero_optimizers

    class Z:
        def consolidate_state_dict(self, to=0):
            pass

    assert _all_zero_optimizers([Z(), Z()]) and not _all_zero_optimizers([object()]) and not _all_zero_optimizers([])
    with pytest.raises(ValueError, match="mixed"):
        _all_zero_optimizers([Z(), object()])
