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

"""Field conventions shared by the Chi dataset readers.

:class:`~chi.data.zarr_reader.ZarrReader` and the Arrow reference reader of the
converter (not part of this package) emit the same canonical field dict, so the
cell/stress conventions live here and neither reader owns them.
"""

from __future__ import annotations

import numpy as np
import torch


__all__ = ["canonicalize_cell", "niggli_reduce_cell", "regularize_cell", "voigt6_to_3x3"]


def niggli_reduce_cell(cell: np.ndarray, eps_factor: float = 1e-5, max_iter: int = 10000) -> np.ndarray:
    """Niggli-reduced basis of the lattice spanned by the rows of ``cell`` (3x3).

    Krivy & Gruber (1976) with the epsilon tolerances of Grosse-Kunstleve, Sauter &
    Adams (2004), applied directly to the lattice vectors (the metric ``A, B, C,
    xi, eta, zeta`` is recomputed from the vectors at every step, so there is no
    separate transformation bookkeeping to get wrong). Pure numpy: the data path
    runs in both the uv environment (no ASE) and the container (an ASE without
    ``niggli_reduce_cell``), so the reduction cannot depend on either.

    Output spans the same lattice (integer unimodular transform of the input),
    satisfies the Niggli conditions ``A <= B <= C``, ``|xi| <= B``, ``|eta| <= A``,
    ``|zeta| <= A`` with all-positive or all-non-positive ``xi, eta, zeta``, and is
    right-handed (the whole basis is negated if needed, which preserves the Niggli
    form). Lattice symmetry leaves the usual residual ambiguity (a cubic cell has 48
    equivalent Niggli settings); rotation augmentation covers that class.
    """
    a, b, c = (np.array(v, dtype=np.float64) for v in np.asarray(cell, dtype=np.float64).reshape(3, 3))
    vol = abs(float(np.linalg.det(np.stack([a, b, c]))))
    eps = eps_factor * vol ** (1.0 / 3.0)

    def metric():
        return a @ a, b @ b, c @ c, 2.0 * (b @ c), 2.0 * (a @ c), 2.0 * (a @ b)

    def sgn(x: float) -> int:  # sign with the epsilon/2 dead band (step 3/4)
        if x > 0.5 * eps:
            return 1
        if x < -0.5 * eps:
            return -1
        return 0

    for _ in range(max_iter):
        A, B, C, xi, eta, zeta = metric()
        # step 1: order a, b
        if B + eps < A or (abs(A - B) <= eps and abs(xi) > abs(eta) + eps):
            a, b, c = -b, -a, -c  # swap a<->b; negating all three keeps det and the products
            continue
        # step 2: order b, c
        if C + eps < B or (abs(B - C) <= eps and abs(eta) > abs(zeta) + eps):
            a, b, c = -a, -c, -b
            continue
        # steps 3/4: signs of xi, eta, zeta -> all positive (type I) or all non-positive (type II)
        l, m, n = sgn(xi), sgn(eta), sgn(zeta)
        if l * m * n == 1:
            i, j, k = l, m, n
        else:
            i, j, k = 1, 1, 1
            r = None
            if any(s != -1 for s in (l, m, n)):
                for idx, s in enumerate((l, m, n)):
                    if s == 1:
                        if idx == 0:
                            i = -1
                        elif idx == 1:
                            j = -1
                        else:
                            k = -1
                    elif s == 0:
                        r = idx
                if i * j * k == -1 and r is not None:
                    if r == 0:
                        i = -1
                    elif r == 1:
                        j = -1
                    else:
                        k = -1
        if (i, j, k) != (1, 1, 1):
            a, b, c = a * i, b * j, c * k
            A, B, C, xi, eta, zeta = metric()
        # step 5
        if (
            abs(xi) > B + eps
            or (abs(xi - B) <= eps and 2.0 * eta < zeta - eps)
            or (abs(xi + B) <= eps and zeta < -eps)
        ):
            c = c - np.sign(xi) * b
            continue
        # step 6
        if (
            abs(eta) > A + eps
            or (abs(eta - A) <= eps and 2.0 * xi < zeta - eps)
            or (abs(eta + A) <= eps and zeta < -eps)
        ):
            c = c - np.sign(eta) * a
            continue
        # step 7
        if (
            abs(zeta) > A + eps
            or (abs(zeta - A) <= eps and 2.0 * xi < eta - eps)
            or (abs(zeta + A) <= eps and eta < -eps)
        ):
            b = b - np.sign(zeta) * a
            continue
        # step 8
        s = xi + eta + zeta + A + B
        if s < -eps or (abs(s) <= eps and 2.0 * (A + eta) + zeta > eps):
            c = a + b + c
            continue
        break
    else:  # pragma: no cover - the algorithm terminates; guard against a degenerate input
        return np.asarray(cell, dtype=np.float64).reshape(3, 3).copy()
    out = np.stack([a, b, c])
    if np.linalg.det(out) < 0.0:
        out = -out  # negating the whole basis keeps lengths and pair products (Niggli form)
    return out


def canonicalize_cell(cell: torch.Tensor, pbc: torch.Tensor) -> torch.Tensor:
    """Niggli-reduce a fully periodic cell to a setting-independent basis.

    A crystal written with permuted, sign-flipped or sheared lattice vectors would
    otherwise be a different input to any basis-dependent model. The Niggli
    cell is a property of the LATTICE, so every setting of one lattice maps to the
    same basis, up to the lattice's own point-group symmetry -- which rotation
    augmentation already covers. Cartesian positions, forces and stress are
    untouched (a basis change is not a coordinate change); only ``cell`` moves.

    Partially periodic cells are returned as-is: a reduced basis vector that
    mixes a periodic axis into the non-periodic one would no longer be a
    periodicity direction. Input/outputs are ``(1, 3, 3)``.
    """
    pbc = pbc.reshape(3).to(torch.bool)
    if not bool(pbc.all()):
        return cell.reshape(1, 3, 3)
    c64 = cell.reshape(3, 3).to(torch.float64).cpu().numpy()
    rcell = niggli_reduce_cell(c64)
    return torch.from_numpy(np.ascontiguousarray(rcell)).to(cell.dtype).reshape(1, 3, 3)


def regularize_cell(
    cell: torch.Tensor, pbc: torch.Tensor, *, canonical: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make molecule/singular (zero-volume) cells safe for inverse-based geometry:
    collapse to non-periodic and give each non-periodic axis a 300 A basis vector.

    ``canonical=True`` additionally Niggli-reduces fully periodic cells
    (:func:`canonicalize_cell`) BEFORE the 300 A fill, so molecules and slabs are
    unaffected and the periodic sub-lattice of a slab keeps its stored setting.
    """
    cell = cell.reshape(1, 3, 3).to(torch.float32)
    pbc = pbc.reshape(1, 3).to(torch.bool)
    if torch.linalg.det(cell).abs() < 1e-6:
        pbc = torch.zeros(1, 3, dtype=torch.bool)
    if canonical and bool(pbc.all()):
        cell = canonicalize_cell(cell, pbc).to(torch.float32)
    if (~pbc).any():
        eye_300 = torch.eye(3, dtype=cell.dtype).unsqueeze(0) * 300.0
        pbc_mask = pbc.to(cell.dtype).view(1, 3, 1)
        cell = cell * pbc_mask + eye_300 * (1.0 - pbc_mask)
    return cell, pbc


def voigt6_to_3x3(voigt: torch.Tensor) -> torch.Tensor:
    """Expand a Voigt-6 stress ``[xx, yy, zz, yz, xz, xy]`` to symmetric ``(1, 3, 3)``."""
    s1, s2, s3, s4, s5, s6 = voigt.reshape(6).unbind()
    return torch.stack(
        [
            torch.stack([s1, s6, s5]),
            torch.stack([s6, s2, s4]),
            torch.stack([s5, s4, s3]),
        ]
    ).reshape(1, 3, 3)
