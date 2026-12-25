# SPDX-License-Identifier: Apache-2.0
"""The compiled device-gated optimizer step gives bitwise-equal results in separate processes (data-parallel replicas).

Each process compiles its own gated update. With per-process kernel autotuning the processes could pick different kernel
configurations for the same input and drift apart in the last bits; the step compiles with one fixed configuration, so
every process must produce the same parameters and Adam moments, bit for bit.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the gated step compiles on CUDA only")

WORLD = 4
STEPS = 5
# a model-like parameter set: two gated chunks of square, rectangular and vector tensors
SHAPES = [(768, 768), (3072, 768), (768, 3072), (768,), (3072,), (64, 768), (768, 64), (1, 768)] * 10


def _replica(rank: int, out_dir: str) -> None:
    from chi.trainers.toolkit.optim import TEFormulaAdamW

    dev = torch.device("cuda", rank % torch.cuda.device_count())
    torch.cuda.set_device(dev)
    g = torch.Generator().manual_seed(0)  # the same parameters and gradients on every replica
    params = [torch.nn.Parameter((torch.randn(s, generator=g) * 0.02).to(dev)) for s in SHAPES]
    grads = [[(torch.randn(s, generator=g) * 1e-3).to(dev) for s in SHAPES] for _ in range(STEPS)]
    opt = TEFormulaAdamW(params, lr=1e-3, weight_decay=0.01)
    for step_grads in grads:
        for p, gr in zip(params, step_grads, strict=True):
            p.grad = gr
        opt.set_skip_flag(torch.zeros(1, device=dev))  # the device-gated path, not skipped
        opt.step()
    torch.cuda.synchronize()
    state = {f"p{i}": p.detach().cpu() for i, p in enumerate(params)}
    for i, p in enumerate(params):
        state[f"m{i}"] = opt.state[p]["exp_avg"].cpu()
        state[f"v{i}"] = opt.state[p]["exp_avg_sq"].cpu()
    torch.save(state, os.path.join(out_dir, f"rank{rank}.pt"))


def test_gated_step_is_bitwise_equal_across_processes():
    with tempfile.TemporaryDirectory(prefix="gated_replicas_") as out:
        mp.start_processes(_replica, args=(out,), nprocs=WORLD, join=True, start_method="spawn")
        ref = torch.load(os.path.join(out, "rank0.pt"), weights_only=True)
        for r in range(1, WORLD):
            got = torch.load(os.path.join(out, f"rank{r}.pt"), weights_only=True)
            differ = [k for k in ref if not torch.equal(ref[k], got[k])]
            assert not differ, f"replica {r} differs from replica 0 in {len(differ)} tensors, first {differ[0]}"
