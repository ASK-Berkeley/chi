# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``_trimmed_ls``: the element-reference fit survives the energy outliers of a noisy label store (|E| ~ 1e6 eV on a few frames)."""

from __future__ import annotations

import torch

from chi.finetune.finetune import _trimmed_ls


def test_recovers_references_despite_absurd_outlier_frames():
    g = torch.Generator().manual_seed(0)
    n_el, n_fr = 6, 4000
    x = torch.randint(0, 5, (n_fr, n_el), generator=g).to(torch.int16)
    x[:, 0] += 1  # every frame has atoms
    ref_true = torch.tensor([-3.0, -5.5, -7.0, -2.0, -9.0, -4.5], dtype=torch.float64)
    n = x.sum(1).double()
    y = x.double() @ ref_true + 0.05 * n * torch.randn(n_fr, generator=g, dtype=torch.float64)
    bad = torch.randperm(n_fr, generator=g)[:40]
    y[bad] += 1.0e6 * torch.randn(40, generator=g, dtype=torch.float64)  # 1 % absurd frames
    plain = torch.linalg.lstsq(x.double(), y.unsqueeze(1)).solution.squeeze(1)
    ref, keep, sigma = _trimmed_ls(x, y, n, iters=4)
    assert float((ref - ref_true).abs().max()) < 0.02
    assert float((plain - ref_true).abs().max()) > 10.0  # the untrimmed fit is destroyed by the outliers
    assert not bool(keep[bad].any()) and float(keep.float().mean()) > 0.97
    assert 0.03 < sigma < 0.08


def test_default_fit_is_exact_for_all_electron_scale_references_with_rare_elements():
    """Heavy elements with ~1e6 eV references, some present in only a handful of frames. A ridge relative to the mean diagonal
    shrinks those references by whole eV; the default SVD least squares recovers them."""
    g = torch.Generator().manual_seed(1)
    n_el, n_fr = 40, 3000
    x = torch.zeros(n_fr, n_el, dtype=torch.int16)
    x[:, :6] = torch.randint(0, 4, (n_fr, 6), generator=g).to(torch.int16)
    for z in (20, 31, 38):  # rare heavy elements: 3-5 frames each
        rows = torch.randperm(n_fr, generator=g)[:4]
        x[rows, z] = torch.randint(1, 3, (4,), generator=g).to(torch.int16)
    x[:, 0] += 1
    ref_true = torch.zeros(n_el, dtype=torch.float64)
    ref_true[:6] = -torch.linspace(3.0, 8.0, 6, dtype=torch.float64)
    ref_true[[20, 31, 38]] = torch.tensor([-1.6e5, -5.1e5, -1.0e6], dtype=torch.float64)
    n = x.sum(1).double()
    y = x.double() @ ref_true + 0.02 * n * torch.randn(n_fr, generator=g, dtype=torch.float64)
    ref, keep, _ = _trimmed_ls(x, y, n)
    assert bool(keep.all())
    assert float((ref[[20, 31, 38]] - ref_true[[20, 31, 38]]).abs().max()) < 0.5
