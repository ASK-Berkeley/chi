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

"""Reader-agnostic sample transforms for the toolkit data path.

Transforms operate on the field dict emitted by a ``Reader`` *before*
``AtomicData`` construction, so they are storage-backend independent.
"""

from __future__ import annotations

from typing import Protocol

import torch


__all__ = [
    "DictTransform",
    "rotation_transform",
]


class DictTransform(Protocol):
    """A reader-agnostic sample transform.

    Callers pass a per-worker ``generator`` so randomness is reproducible and
    decorrelated across workers rather than drawn from the global RNG.
    """

    def __call__(
        self,
        data_dict: dict[str, torch.Tensor],
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]: ...


def _random_rotation_matrix(generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniform random 3x3 rotation (QR of a Gaussian matrix, det fixed to +1)."""
    a = torch.randn(3, 3, generator=generator)
    q, r = torch.linalg.qr(a)
    # Make the decomposition unique / sign-stable, then enforce a proper rotation.
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def rotation_transform(
    data_dict: dict[str, torch.Tensor],
    *,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Random global rotation augmentation (positions, forces, cell, stress).

    Energy is invariant; positions / forces / cell rotate by ``R``; the rank-2
    stress rotates as ``R @ stress @ R.T``. In-place on the dict; returns it.
    """
    rot = _random_rotation_matrix(generator).to(dtype=data_dict["positions"].dtype)
    rot_t = rot.T

    data_dict["positions"] = data_dict["positions"] @ rot_t
    if "forces" in data_dict:
        data_dict["forces"] = data_dict["forces"] @ rot_t
    if "cell" in data_dict:
        cell = data_dict["cell"]
        data_dict["cell"] = (cell.reshape(3, 3) @ rot_t).reshape(cell.shape)
    if "stress" in data_dict:
        # Rank-2 Cauchy stress transforms as R σ Rᵀ; else rotated positions/forces
        # would pair with an unrotated stress.
        stress = data_dict["stress"]
        data_dict["stress"] = (rot @ stress.reshape(3, 3) @ rot_t).reshape(stress.shape)
    return data_dict
