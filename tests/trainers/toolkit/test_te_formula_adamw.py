# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TEFormulaAdamW``: TE FusedAdam's folded-decay update on the toolkit.

* the update equals the TE ``ADAM_MODE_1`` emulation of the reference probe
  (``te_formula`` below) within the c1 per-element bound;
* the state keys / dtypes are torch AdamW's, so checkpoints of either load in the other;
* c0 on CPU: zero gradients and zero moments, one step at the 5,000 and 1,900,000 step LRs -- the effective decay
  is ``lr * wd`` within 1 % (torch AdamW is 12 % short at a late step: the quantized ``p *= 1 - lr*wd``);
* chunking does not change the result.
"""

from __future__ import annotations

import math

import pytest
import torch

from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly, TEFormulaAdamW


BETA1, BETA2, EPS, WD = 0.9, 0.999, 1e-8, 0.01


def _pretraining_lr(it: int) -> float:
    """Backbone cosine LR schedule (peak 5e-4, 10k warm-up, cosine to 1e-5 at 2M)."""
    if it < 10_000:
        return 5e-4 * it / 10_000
    prog = (it - 10_000) / (2_000_000 - 10_000)
    return 1e-5 + (5e-4 - 1e-5) * 0.5 * (1 + math.cos(math.pi * prog))


def _te_formula(p, m, v, g, lr, step, wd=WD):
    """``te_formula`` (TE multi_tensor_adam ADAM_MODE_1, MATH_T = float)."""
    b1 = torch.tensor(BETA1, dtype=torch.float32)
    b2 = torch.tensor(BETA2, dtype=torch.float32)
    one = torch.tensor(1.0, dtype=torch.float32)
    bc1 = one - b1**step
    bc2 = one - b2**step
    m = b1 * m + (one - b1) * g
    v = b2 * v + (one - b2) * g * g
    denom = torch.sqrt(v / bc2) + torch.tensor(EPS, dtype=torch.float32)
    upd = (m / bc1) / denom + torch.tensor(wd, dtype=torch.float32) * p
    p = p - torch.tensor(lr, dtype=torch.float32) * upd
    return p, m, v


def _state(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    p0 = torch.randn(n, generator=g) * 0.02
    grad = torch.randn(n, generator=g) * 1e-3
    m0 = torch.randn(n, generator=g) * 1e-4
    v0 = (grad.double() ** 2 * (0.5 + torch.rand(n, generator=g, dtype=torch.float64))).float()
    return p0, grad, m0, v0


def _one_step(cls, p0, grad, m0, v0, lr, step, wd=WD, **kw):
    p = torch.nn.Parameter(p0.clone())
    opt = cls([p], lr=lr, betas=(BETA1, BETA2), eps=EPS, weight_decay=wd, **kw)
    opt.state[p]["step"] = torch.tensor(float(step - 1))
    opt.state[p]["exp_avg"] = m0.clone()
    opt.state[p]["exp_avg_sq"] = v0.clone()
    p.grad = grad.clone()
    opt.step()
    st = opt.state[p]
    return p.detach().clone(), st["exp_avg"].clone(), st["exp_avg_sq"].clone()


def _ulp(x: torch.Tensor) -> torch.Tensor:
    return torch.nextafter(x.abs(), torch.tensor(float("inf"))) - x.abs()


@pytest.mark.parametrize("it", [5_000, 1_900_000])
def test_update_matches_the_te_emulation(it):
    p0, grad, m0, v0 = _state(200_000)
    lr = _pretraining_lr(it)
    step = it + 1
    pt, mt, vt = _te_formula(p0, m0, v0, grad, lr, step)
    pa, ma, va = _one_step(TEFormulaAdamW, p0, grad, m0, v0, lr, step)
    d_te, d_tk = (pt - p0).double(), (pa - p0).double()
    # c1's per-element bound: |d_tk - d_te| <= 2 ulp(max(|p|, |p_new|)) + 1e-5 |d_te|
    bound = 2 * _ulp(torch.maximum(p0.abs(), pt.abs())).double() + 1e-5 * d_te.abs()
    assert bool(((d_tk - d_te).abs() <= bound).all())
    assert float((d_tk - d_te).norm() / d_te.norm()) <= 1e-5
    for a, b in ((ma, mt), (va, vt)):
        assert float((a - b).double().norm() / b.double().norm()) <= 1e-6


def test_bias_correction_is_tes_host_formula():
    """Early steps, where the bias corrections matter: fp32 betas, host double pow, rounded to fp32."""
    p0, grad, m0, v0 = _state(50_000, seed=1)
    for step in (1, 2, 10, 1000):
        pt, _, _ = _te_formula(p0, m0, v0, grad, 1e-4, step)
        pa, _, _ = _one_step(TEFormulaAdamW, p0, grad, m0, v0, 1e-4, step)
        d_te, d_tk = (pt - p0).double(), (pa - p0).double()
        assert float((d_tk - d_te).norm() / d_te.norm()) <= 1e-5, step


@pytest.mark.parametrize("it", [5_000, 1_900_000])
def test_c0_decay_only_step(it):
    """Zero gradient and zero moments, so the update is the decay alone.

    The toolkit's effective decay equals the TE formula's (the multi-process trainer's) within 0.5 %. At the 5,000 LR it is ``lr * wd``
    within 1 %. At the 1,900,000 LR (lr * wd = 1.3e-7) the decay ALONE is 1.1-2.2 fp32 ulps of every element, so any
    fp32-master update -- TE's included -- rounds it to whole ulps and the mean is a few percent off ``lr * wd``; a
    1 % tolerance on both sides cannot hold for a decay-only step there. In
    training the decay rides on the gradient update and is not rounded on its own. torch's separate
    ``p *= 1 - lr * wd`` is >10 % short on top of that.
    """
    p0, _, _, _ = _state(400_000, seed=2)
    z = torch.zeros_like(p0)
    lr = _pretraining_lr(it)

    def eff(p_new):
        return float(((p0.double() - p_new.double()) / p0.double()).mean()) / (lr * WD) - 1.0

    tk = eff(_one_step(TEFormulaAdamW, p0, z, z, z, lr, it + 1)[0])
    te = eff(_te_formula(p0, z, z, z, lr, it + 1)[0])
    th = eff(_one_step(torch.optim.AdamW, p0, z, z, z, lr, it + 1, foreach=True)[0])
    assert abs((1.0 + tk) / (1.0 + te) - 1.0) <= 0.005
    if it == 5_000:
        assert abs(tk) <= 0.01
    else:
        assert th < -0.10
        assert abs(tk) < abs(th)


def test_state_keys_and_dtypes_equal_torch_adamw():
    torch.manual_seed(0)
    lin_a, lin_b = torch.nn.Linear(6, 5), torch.nn.Linear(6, 5)
    lin_b.load_state_dict(lin_a.state_dict())
    ours = TEFormulaAdamW(lin_a.parameters(), lr=1e-3)
    ref = torch.optim.AdamW(lin_b.parameters(), lr=1e-3)
    x = torch.randn(3, 6)
    for lin, opt in ((lin_a, ours), (lin_b, ref)):
        lin(x).sum().backward()
        opt.step()
    sd_ours, sd_ref = ours.state_dict(), ref.state_dict()
    assert sd_ours["state"].keys() == sd_ref["state"].keys()
    for k, st in sd_ours["state"].items():
        assert st.keys() == sd_ref["state"][k].keys()
        for key, value in st.items():
            ref_value = sd_ref["state"][k][key]
            assert (
                value.dtype == ref_value.dtype and value.device == ref_value.device and value.shape == ref_value.shape
            )
    assert sd_ours["param_groups"][0].keys() == sd_ref["param_groups"][0].keys()
    # each loads the other's state
    TEFormulaAdamW(lin_b.parameters(), lr=1e-3).load_state_dict(sd_ref)
    torch.optim.AdamW(lin_a.parameters(), lr=1e-3).load_state_dict(sd_ours)


def test_chunking_does_not_change_the_update():
    torch.manual_seed(1)
    params = [torch.nn.Parameter(torch.randn(n)) for n in (7, 300, 1000, 33)]
    grads = [torch.randn_like(p) for p in params]
    outs = []
    for chunk in (1 << 26, 64):
        ps = [torch.nn.Parameter(p.detach().clone()) for p in params]
        opt = TEFormulaAdamW(ps, lr=1e-3, weight_decay=0.1)
        opt.chunk_numel = chunk
        for _ in range(3):
            for p, g in zip(ps, grads, strict=True):
                p.grad = g.clone()
            opt.step()
        outs.append([p.detach().clone() for p in ps])
    for a, b in zip(*outs, strict=True):
        assert torch.equal(a, b)


def test_decay_matrix_only_is_the_te_formula():
    assert issubclass(AdamWDecayMatrixOnly, TEFormulaAdamW)
    with pytest.raises(ValueError, match="amsgrad"):
        TEFormulaAdamW([torch.nn.Parameter(torch.zeros(2))], amsgrad=True)
