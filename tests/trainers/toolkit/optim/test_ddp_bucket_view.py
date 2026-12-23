# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ChiDDPHook`` builds DDP with ``gradient_as_bucket_view=True`` (one fp32 gradient copy instead of two). A null-grad
step (every ``p.grad = None``, no optimizer step -- the toolkit's skip) makes the reducer re-point ``.grad`` into its
bucket on the next backward; this pins, on 2 gloo ranks, that a normal step, a null-grad step and another normal step
leave the parameters and Adam moments BITWISE equal to the same sequence on a no-view DDP model."""

from __future__ import annotations

import traceback

import pytest
import torch


pytest.importorskip("nvalchemi")

from chi.trainers.toolkit.hooks.ddp import ChiDDPHook  # noqa: E402
from tests._dist import init_gloo, spawn_ranks  # noqa: E402


class _Hook(ChiDDPHook):
    def _resolve_ddp_flag(self, name, default):
        return default


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(16, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 3)
    )


def _run(ddp: torch.nn.parallel.DistributedDataParallel, rank: int) -> list[torch.Tensor]:
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-2, weight_decay=0.01)
    g = torch.Generator().manual_seed(100 + rank)
    for step in range(3):
        x, y = torch.randn(32, 16, generator=g), torch.randn(32, 3, generator=g)
        loss = torch.nn.functional.mse_loss(ddp(x), y)
        loss.backward()
        if step == 1:  # the null-grad step: gradients dropped, no update
            for p in ddp.parameters():
                p.grad = None
            continue
        opt.step()
        opt.zero_grad(set_to_none=True)
    moments = [t for p in ddp.parameters() for t in (opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])]
    return [p.detach().clone() for p in ddp.parameters()] + [m.clone() for m in moments]


def _worker(rank: int, world: int, init_method: str, results) -> None:
    import torch.distributed as dist

    # file rendezvous (tests/_dist.py): no port to race for
    init_gloo(rank, world, init_method)
    torch.set_num_threads(1)
    try:
        # built without the toolkit hook's validation: only ``_build_ddp`` is under test
        hook = _Hook.model_construct(static_graph=False)
        assert hook.gradient_as_bucket_view is True
        view = hook._build_ddp(_model(), None)
        assert view.gradient_as_bucket_view is True
        plain = torch.nn.parallel.DistributedDataParallel(_model(), gradient_as_bucket_view=False)
        got, ref = _run(view, rank), _run(plain, rank)
        assert len(got) == len(ref)
        bad = [i for i, (a, b) in enumerate(zip(got, ref, strict=True)) if not torch.equal(a, b)]
        assert not bad, f"tensors {bad} differ between the bucket-view and the no-view run"
        # the grads are populated again after the null-grad step (the reducer re-pointed them)
        x = torch.randn(4, 16)
        view(x).sum().backward()
        assert all(p.grad is not None for p in view.parameters())
        results[rank] = "ok"
    except Exception:  # noqa: BLE001 -- reported to the parent
        results[rank] = traceback.format_exc()
    finally:
        dist.destroy_process_group()


def test_null_grad_step_with_bucket_views_equals_no_view_bitwise():
    spawn_ranks(_worker, 2)
