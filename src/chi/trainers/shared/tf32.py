# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""The one TF32 switch, shared by both trainers and the HF model.

By default the trainer entrypoints call ``torch.set_float32_matmul_precision("high")`` (TF32 tensor-core math on); building a
model leaves the process' TF32 state alone. ``training.precision.tf32=false``
turns that off for a true-fp32 run — which is more than a torch flag, because
Transformer Engine picks its own cuBLAS compute type and ignores
``torch.backends.cuda.matmul.allow_tf32``. The only switch TE honors is the
driver-level ``NVIDIA_TF32_OVERRIDE=0``, which cuBLAS reads when it creates its
handle, so :func:`apply_tf32` sets the env var alongside the torch flags and must
run before the process' first CUDA GEMM.

Torch-only entry points can't see the run config, so they call
:func:`apply_tf32_from_env` and inherit whatever the trainer already decided.

Precision policy: TF32 is NOT a precision class. The two classes are the default bf16 line and
the high-precision line (``chi.config.runconfig.HIGH_PRECISION_LINEAR_IMPLS``); the high-precision line runs with TF32 off
and the remaining fp32 cuBLAS GEMMs on the bf16x9 emulation (``CUBLAS_EMULATE_SINGLE_PRECISION=1``,
:func:`apply_cublas_fp32_emulation`, ``training.precision.cublas_emulate_fp32``). ``training.precision.tf32`` stays a
switch only for the bf16-line pre-training root, whose fp32 remainder trains on TF32.
"""

from __future__ import annotations

import os

import torch


TF32_ENV = "NVIDIA_TF32_OVERRIDE"
# cuBLAS's fp32 GEMMs on the bf16x9 emulation (Blackwell): read when a cuBLAS handle is created, like TF32_ENV
CUBLAS_EMULATION_ENV = "CUBLAS_EMULATE_SINGLE_PRECISION"


def tf32_disabled_in_env() -> bool:
    """True when the driver-level TF32 kill switch is set in this process."""
    return os.environ.get(TF32_ENV, "").strip() == "0"


def apply_tf32(enabled: bool) -> bool:
    """Turn TF32 fp32-matmul math on (``"high"``) or off (true fp32).

    Disabling also exports ``NVIDIA_TF32_OVERRIDE=0`` so TE/cuBLAS follow, and so
    any model built later in this process sees it. Returns the effective state,
    which stays off if the environment already disabled it.
    """
    if not enabled:
        os.environ[TF32_ENV] = "0"
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return False
    if tf32_disabled_in_env():
        # The driver override wins over anything set here; don't pretend otherwise.
        return False
    torch.set_float32_matmul_precision("high")
    return True


def apply_tf32_from_env() -> bool:
    """Apply the TF32 setting the environment already carries. Returns its state."""
    return apply_tf32(not tf32_disabled_in_env())


def apply_cublas_fp32_emulation(enabled: bool) -> bool:
    """Export ``CUBLAS_EMULATE_SINGLE_PRECISION=1`` (cuBLAS fp32 GEMMs on the bf16x9 emulation) when ``enabled``.

    Like ``NVIDIA_TF32_OVERRIDE`` it is read when cuBLAS creates its handle, so it must run before the process' first
    CUDA GEMM (the trainers call it next to :func:`apply_tf32`). ``False`` leaves the environment as it is (a launcher
    may still export it). Returns whether the emulation is requested in this process."""
    if enabled:
        os.environ[CUBLAS_EMULATION_ENV] = "1"
    return os.environ.get(CUBLAS_EMULATION_ENV, "").strip() == "1"


def apply_inference_fp32(emulate: bool = True) -> bool:
    """The inference paths' fp32 policy (every GEMM not on a bf16x3 / six-term kernel runs fp32-accurate, never TF32): TF32 off
    (``NVIDIA_TF32_OVERRIDE=0`` + torch's flags) and, with ``emulate``, cuBLAS's bf16x9
    fp32 emulation -- the trainers' settings (:func:`apply_tf32` / :func:`apply_cublas_fp32_emulation`). Process-wide; both env variables
    are read when cuBLAS creates its handle (the first GEMM of the process), so a GEMM before this call keeps that handle's mode.
    Returns whether the emulation is on."""
    apply_tf32(False)
    return apply_cublas_fp32_emulation(emulate)
