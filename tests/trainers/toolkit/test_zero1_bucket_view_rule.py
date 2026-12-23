# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""zero1 + toolkit compile forces ZeRO-1's ``parameters_as_bucket_view`` off (bucket-view parameters sit at rank-dependent offsets and a
compiled step can fail with ``misaligned address``). Every other combination keeps the optimizer kwargs untouched."""

from __future__ import annotations

import pytest

from chi.trainers.toolkit.optim import zero1_bucket_view_kwargs


@pytest.mark.parametrize(
    ("zero1", "compiled", "off"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_bucket_view_off_only_for_compiled_zero1(zero1, compiled, off):
    base = {"lr": 1e-3}
    kw, forced = zero1_bucket_view_kwargs(base, zero1=zero1, compiled=compiled)
    assert forced is off
    assert kw.get("parameters_as_bucket_view", "unset") == (False if off else "unset")
    assert kw["lr"] == 1e-3 and "parameters_as_bucket_view" not in base
