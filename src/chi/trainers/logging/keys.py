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

"""Shared wandb key formats for Chi cutoff/envelope logging.

Single source of truth so every trainer generation (fairchem, multi-process, toolkit)
emits byte-identical keys and runs overlay on the same charts. Stdlib-only:
importable from any trainer path without torch, the multi-process trainer, or nvalchemi.
"""

from __future__ import annotations


# Key groups (segment before "/", one wandb panel group each) for envelope scalars.
CUTOFF_GROUP = "cutoff"
ENVELOPE_ALPHA_GROUP = "envelope_alpha"
ENVELOPE_BETA_GROUP = "envelope_beta"

# wandb media key for the per-layer cutoff/α/β figure.
CUTOFF_FIGURE_KEY = "cutoffs_by_layer"


def layer_key(group: str, layer: int | str) -> str:
    """``{group}/layer_{layer}`` — per-decoder-layer envelope scalar."""
    return f"{group}/layer_{layer}"


def disp_embedding_key(group: str) -> str:
    """``{group}/disp_embedding`` — displacement-embedding envelope scalar."""
    return f"{group}/disp_embedding"


__all__ = [
    "CUTOFF_FIGURE_KEY",
    "CUTOFF_GROUP",
    "ENVELOPE_ALPHA_GROUP",
    "ENVELOPE_BETA_GROUP",
    "disp_embedding_key",
    "layer_key",
]
