# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device-gated spike skip: a skipped step leaves params, Adam moments and the Adam step count BITWISE unchanged
(NaN gradients included), the next step equals a run that never saw the skip, and the hook's counters / the
max_consecutive raise work through the one-step-late host view."""

from __future__ import annotations

import copy
import shutil
from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("nvalchemi")

from nvalchemi.training._stages import TrainingStage  # noqa: E402

from chi.trainers.shared.features import DeviceGradSpikeSkipper  # noqa: E402
from chi.trainers.toolkit.hooks.update import GradClipHook, GradLossSpikeSkipHook  # noqa: E402
from chi.trainers.toolkit.optim import TEFormulaAdamW  # noqa: E402


STAGE = TrainingStage.DO_OPTIMIZER_STEP
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _params(device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter((torch.randn(*s, generator=g) * 0.02).to(device)) for s in [(8, 6), (5,), (3, 4)]]


def _grads(ps, seed, scale=1e-3, nan=False):
    g = torch.Generator().manual_seed(100 + seed)
    for p in ps:
        p.grad = (torch.randn(p.shape, generator=g) * scale).to(p.device)
        if nan:
            p.grad.view(-1)[0] = float("nan")


def _opt(ps, **kw):
    return TEFormulaAdamW(
        [{"params": ps[:2], "weight_decay": 0.01}, {"params": ps[2:], "weight_decay": 0.0}], lr=1e-3, **kw
    )


def _snap(opt):
    return {
        "p": [p.detach().clone() for g in opt.param_groups for p in g["params"]],
        "s": [{k: v.detach().clone() for k, v in opt.state[p].items()} for g in opt.param_groups for p in g["params"]],
    }


def _same(a, b):
    assert all(torch.equal(x, y) for x, y in zip(a["p"], b["p"], strict=True))
    for sa, sb in zip(a["s"], b["s"], strict=True):
        assert sa.keys() == sb.keys()
        assert all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def _gated_step(opt, skip):
    dev = opt.param_groups[0]["params"][0].device
    opt.set_skip_flag(torch.tensor([1.0 if skip else 0.0], device=dev))
    opt.step()


@pytest.mark.parametrize("device", DEVICES)
def test_skip_step_leaves_params_and_state_bitwise_and_next_step_matches(device):
    a, b = _params(device), _params(device)
    oa, ob = _opt(a), _opt(b)
    for i in (0, 1):  # warm both
        _grads(a, i), _grads(b, i)
        _gated_step(oa, False), _gated_step(ob, False)
    before = _snap(oa)
    _grads(a, 2, nan=True)  # a NaN gradient on the skipped step: must not leak
    _gated_step(oa, True)
    oa._flush_skips()
    _same(before, _snap(oa))  # params, exp_avg, exp_avg_sq AND step: bitwise
    assert all(float(oa.state[p]["step"]) == 2.0 for p in a)
    for i in (3, 4):  # a continues, b never saw the skip
        _grads(a, i), _grads(b, i)
        _gated_step(oa, False), _gated_step(ob, False)
    oa._flush_skips(), ob._flush_skips()
    _same(_snap(oa), _snap(ob))
    assert all(float(oa.state[p]["step"]) == 4.0 for p in a)


@pytest.mark.parametrize("device", DEVICES)
def test_gated_update_matches_the_foreach_update(device):
    a, b = _params(device), _params(device)
    oa, ob = _opt(a), _opt(b)
    for i in range(5):
        _grads(a, i), _grads(b, i)
        _gated_step(oa, False)
        ob.step()
    for pa, pb in zip(a, b, strict=True):
        torch.testing.assert_close(pa, pb, rtol=2e-6, atol=1e-9)
        torch.testing.assert_close(oa.state[pa]["exp_avg_sq"], ob.state[pb]["exp_avg_sq"], rtol=2e-6, atol=1e-12)


def test_state_dict_carries_the_effective_step():
    a = _params("cpu")
    o = _opt(a)
    for i, skip in enumerate([False, True, False]):
        _grads(a, i)
        _gated_step(o, skip)
    sd = o.state_dict()  # flushes: the saved step is the effective one (2 of 3 steps ran)
    assert all(float(v["step"]) == 2.0 for v in sd["state"].values())
    fresh = _opt(_params("cpu"))
    fresh.load_state_dict(copy.deepcopy(sd))
    assert all(float(fresh.state[p]["step"]) == 2.0 for p in fresh.param_groups[0]["params"])


def _hook_ctx(opt, step):
    return SimpleNamespace(optimizers=[opt], loss=torch.tensor(1.0), step_count=step, batch=None)


def _hook(**kw):
    sk = DeviceGradSpikeSkipper(
        window=2, factor=1e9, skip_steps=0, max_consecutive=kw.pop("max_consecutive", 10), device="cpu", **kw
    )
    clip = GradClipHook(max_norm=1.0e9)
    return clip, GradLossSpikeSkipHook(sk, grad_norm_source=clip)


def _run_step(clip, hook, opt, ps, step, nan=False):
    _grads(ps, step, nan=nan)
    ctx = _hook_ctx(opt, step)
    clip(ctx, STAGE, False)
    hook(ctx, STAGE, False)
    opt.step()


def test_forced_skip_is_a_noop_step_and_counters_are_right():
    ps = _params("cpu")
    opt = _opt(ps)
    clip, hook = _hook(force_skip_at=[2])
    for step in (0, 1):
        _run_step(clip, hook, opt, ps, step)
    before = _snap(opt)
    _run_step(clip, hook, opt, ps, 2)  # forced skip
    opt._flush_skips()
    _same(before, _snap(opt))
    assert hook.skipped_total == 1 and hook.skipped_last is True
    assert int(hook.skipper.consecutive) == 1
    assert int(hook.skipper.count) == 2  # the forced spike never entered the history
    _run_step(clip, hook, opt, ps, 3)
    assert hook.skipped_total == 1 and hook.skipped_last is False
    assert int(hook.skipper.consecutive) == 0
    assert all(g is not None for g in (p.grad for p in ps))  # gradients are not nulled on the gated path


def test_nonfinite_gradient_skips_without_touching_the_params():
    ps = _params("cpu")
    opt = _opt(ps)
    clip, hook = _hook()
    _run_step(clip, hook, opt, ps, 0)
    before = _snap(opt)
    _run_step(clip, hook, opt, ps, 1, nan=True)
    opt._flush_skips()
    _same(before, _snap(opt))
    assert hook.skipped_total == 1


def test_max_consecutive_raises_one_step_late():
    ps = _params("cpu")
    opt = _opt(ps)
    clip, hook = _hook(max_consecutive=2, force_skip_at=[1, 2])
    _run_step(clip, hook, opt, ps, 0)
    _run_step(clip, hook, opt, ps, 1)
    _run_step(clip, hook, opt, ps, 2)  # step 2 is the 2nd consecutive skip: read by the NEXT hook call
    with pytest.raises(RuntimeError, match="consecutive"):
        _run_step(clip, hook, opt, ps, 3)


def _can_compile() -> bool:
    """The compiled gated update needs CUDA, torch.compile and a host C++ compiler (Inductor builds a wrapper)."""
    return (
        torch.cuda.is_available()
        and hasattr(torch, "compile")
        and any(shutil.which(c) for c in ("g++", "c++", "clang++"))
    )


@pytest.mark.skipif(
    not _can_compile(), reason="the compiled gated update needs CUDA, torch.compile and a C++ compiler"
)
def test_compiled_gated_update_on_bucket_views_is_bitwise_eager_and_compiles_once_per_chunk():
    """DDP bucket-view gradients sit at different storage offsets: the ``dynamic=False`` compiled update must be bitwise
    the automatic-dynamic compiled one, and compile once per distinct offset layout instead of recompiling
    ~4x per chunk."""
    import types

    from torch._dynamo.utils import counters

    from chi.trainers.toolkit.optim import _gated_update

    def old_style():  # the compile with automatic dynamic shapes / offsets
        own = types.FunctionType(_gated_update.__code__.replace(), _gated_update.__globals__, "_gated_update")
        return torch.compile(own, options={"triton.autotune_pointwise": False})  # the same kernel choice as _gated_fn

    dev = torch.device("cuda")
    shapes = [(64, 8), (5,), (33, 7), (1,), (16, 16), (3, 5, 2)] * 3
    c = torch.tensor([1e-3, 0.01, 0.9, 0.1, 0.999, 0.001, 1e-8], device=dev)
    bc = torch.tensor([0.1, 0.01], device=dev)
    flag = torch.zeros(1, device=dev)

    def state(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        ps = [torch.randn(s, device=dev, generator=g) for s in shapes]
        ms = [torch.randn(s, device=dev, generator=g) * 0.1 for s in shapes]
        vs = [torch.rand(s, device=dev, generator=g) * 0.1 for s in shapes]
        return ps, ms, vs

    def views(step):
        g = torch.Generator(device=dev).manual_seed(step)
        flat = torch.randn(sum(torch.Size(s).numel() for s in shapes) + 3, device=dev, generator=g)
        out, off = [], 1 if step % 2 else 0  # offset 0 and offset >= 1 grads both occur
        for s in shapes:
            n = torch.Size(s).numel()
            out.append(flat[off : off + n].view(s))
            off += n
        return out

    torch._dynamo.reset()
    ref = state(0)
    old = old_style()
    for step in range(5):
        old(ref[0], ref[1], ref[2], views(step), c, bc, flag)
    opt = TEFormulaAdamW([torch.nn.Parameter(torch.zeros(1, device=dev))])
    fn = opt._gated_fn((0, 0), dev)
    torch._dynamo.reset()
    counters.clear()
    got = state(0)
    for step in range(5):
        fn(got[0], got[1], got[2], views(step), c, bc, flag)
    assert all(torch.equal(a, b) for x, y in zip(ref, got, strict=True) for a, b in zip(x, y, strict=True))
    # one compile for the offset-0 layout, one for the offset-1 layout (the two layouts above): never more
    assert counters["stats"]["unique_graphs"] <= 2
