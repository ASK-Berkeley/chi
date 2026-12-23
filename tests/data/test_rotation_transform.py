# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``chi.data.transforms.rotation_transform``: the train-collate rotation augmentation (CPU).

One random proper rotation ``R`` per sample: positions, forces and the cell rows rotate as vectors, the rank-2 stress
as ``R sigma R^T``, everything else (energy, atomic numbers) is untouched; the draw is reproducible per generator.
"""

from __future__ import annotations

import torch

from chi.data.transforms import _random_rotation_matrix, rotation_transform


def _sample(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    stress = torch.randn(3, 3, generator=g, dtype=torch.float64)
    return {
        "positions": torch.randn(7, 3, generator=g, dtype=torch.float64),
        "forces": torch.randn(7, 3, generator=g, dtype=torch.float64),
        "cell": torch.randn(1, 3, 3, generator=g, dtype=torch.float64),
        "stress": (stress + stress.T).reshape(1, 3, 3),
        "energy": torch.tensor([-3.25], dtype=torch.float64),
        "atomic_numbers": torch.arange(1, 8),
    }


def test_rotation_is_proper_and_reproducible():
    r1 = _random_rotation_matrix(torch.Generator().manual_seed(3))
    r2 = _random_rotation_matrix(torch.Generator().manual_seed(3))
    assert torch.equal(r1, r2)
    torch.testing.assert_close(r1 @ r1.T, torch.eye(3), atol=1e-6, rtol=0)
    assert abs(float(torch.det(r1)) - 1.0) < 1e-5
    assert not torch.allclose(r1, _random_rotation_matrix(torch.Generator().manual_seed(4)))


def test_fields_transform_as_their_rank():
    ref = _sample()
    out = rotation_transform({k: v.clone() for k, v in ref.items()}, generator=torch.Generator().manual_seed(11))
    rot = _random_rotation_matrix(torch.Generator().manual_seed(11)).to(torch.float64)
    torch.testing.assert_close(out["positions"], ref["positions"] @ rot.T)
    torch.testing.assert_close(out["forces"], ref["forces"] @ rot.T)
    torch.testing.assert_close(out["cell"], (ref["cell"].reshape(3, 3) @ rot.T).reshape(1, 3, 3))
    torch.testing.assert_close(out["stress"], (rot @ ref["stress"].reshape(3, 3) @ rot.T).reshape(1, 3, 3))
    assert torch.equal(out["energy"], ref["energy"]) and torch.equal(out["atomic_numbers"], ref["atomic_numbers"])
    # invariants (to the fp32 orthogonality of the drawn R): interatomic distances, |F|, the stress trace, the volume
    tol = {"rtol": 1e-5, "atol": 1e-5}
    torch.testing.assert_close(
        torch.cdist(out["positions"], out["positions"]), torch.cdist(ref["positions"], ref["positions"]), **tol
    )
    torch.testing.assert_close(out["forces"].norm(dim=-1), ref["forces"].norm(dim=-1), **tol)
    torch.testing.assert_close(out["stress"].reshape(3, 3).trace(), ref["stress"].reshape(3, 3).trace(), **tol)
    torch.testing.assert_close(torch.det(out["cell"][0]), torch.det(ref["cell"][0]), **tol)


def test_optional_fields_may_be_absent():
    d = {"positions": torch.randn(3, 3)}
    out = rotation_transform(d, generator=torch.Generator().manual_seed(0))
    assert set(out) == {"positions"}
