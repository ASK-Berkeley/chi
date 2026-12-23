# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-LoT eval diagnostics (chi.trainers.logging.eval_diagnostics)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chi.trainers.logging.eval_diagnostics import (
    EvalDiagnostics,
    _bbox_diameter,
    _err_vs_property_panel,
    _property_bins,
)


def test_property_bins_discrete_one_bin_per_value():
    # Few distinct values (charge/spin-like) -> one bin per value, not quantiles.
    prop = np.array([-1.0, 0.0, 1.0, 0.0, 1.0])
    out = _property_bins(prop, bins=8)
    assert out is not None
    centers, idx = out
    assert centers.tolist() == [-1.0, 0.0, 1.0]
    assert idx.tolist() == [0, 1, 2, 1, 2]


def test_property_bins_continuous_quantile():
    prop = np.arange(100.0)
    centers, idx = _property_bins(prop, bins=4)
    assert len(centers) == 4  # 4 quantile bins over a continuous spread
    assert np.all(np.diff(centers) > 0)
    assert idx.min() == 0 and idx.max() == 3


def test_property_bins_constant_returns_none():
    # Constant property (e.g. spin=1 for a non-OMol LoT) -> skipped, no single bar.
    assert _property_bins(np.full(5, 1.0), bins=8) is None
    assert _property_bins(np.array([np.nan, np.nan]), bins=8) is None


def test_err_vs_property_panel_skips_constant_property():
    # natoms varies -> a panel; spin constant -> None (so charge/spin only show
    # for LoTs that vary them).
    cols = {
        "natoms": np.array([2.0, 2.0, 5.0, 5.0]),
        "spin": np.ones(4),
        "forces_mae": np.array([0.1, 0.2, 0.3, 0.4]),
        "energy_mae_per_atom": np.array([0.01, 0.02, 0.03, 0.04]),
    }
    assert _err_vs_property_panel(cols, "natoms", bins=8) is not None
    assert _err_vs_property_panel(cols, "spin", bins=8) is None


def test_bbox_diameter_per_system():
    # 1 pack, 4 atoms, 2 systems: s0={0,1}, s1={2,3}; last atom is padding.
    pos = torch.tensor([[0.0, 0, 0], [2.0, 0, 0], [0.0, 0, 0], [0.0, 0, 4.0], [9.0, 9, 9]], dtype=torch.float32)
    sid = torch.tensor([0, 0, 1, 1, 0])  # padding atom maps to 0 but is masked off
    amask = torch.tensor([True, True, True, True, False])
    diam = _bbox_diameter(pos, sid, amask, s=2)
    assert torch.allclose(diam, torch.tensor([2.0, 4.0]), atol=1e-5)


def _fake_model(etask: str, ftask: str, denorm: dict):
    head = SimpleNamespace(energy_tasks=(etask,), forces_tasks=(ftask,))
    inner = SimpleNamespace(heads={"h": head})
    return SimpleNamespace(model=inner, denormalize_predictions=lambda predictions, batch: denorm)


def _fake_batch(etask: str, ftask: str):
    # 1 pack, 4 atoms, 2 systems (s0={atoms 0,1}, s1={atoms 2,3}); all free.
    sample_id = torch.tensor([[0, 0, 1, 1]])
    atom_mask = torch.ones(1, 4, dtype=torch.bool)
    pos = torch.tensor([[[0.0, 0, 0], [2.0, 0, 0], [0.0, 0, 0], [0.0, 0, 4.0]]])
    return SimpleNamespace(
        num_samples=2,
        sample_id=sample_id,
        atom_mask=atom_mask,
        fixed=torch.zeros(1, 4, dtype=torch.bool),
        pos=pos,
        sample_mask=torch.ones(2, dtype=torch.bool),
        natoms=torch.tensor([2, 2]),
        cell=torch.eye(3).repeat(2, 1, 1) * 2.0,  # vol = 8 each
        charge=torch.zeros(2),
        spin=torch.ones(2),
        targets={
            etask: torch.tensor([[8.0], [20.0]]),
            ftask: torch.tensor([[[1.0, 0, 0], [-1.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0]]]),
        },
    )


def test_record_gather_computes_per_lot_momentum_and_errors():
    etask, ftask = "lot_energy", "lot_forces"
    denorm = {
        etask: {"energy": torch.tensor([[10.0], [20.0]])},
        # s0 forces match target (err 0, net 0); s1 forces sum to (0,2,0), err 1/atom.
        ftask: {"forces": torch.tensor([[[1.0, 0, 0], [-1.0, 0, 0], [0.0, 1.0, 0], [0.0, 1.0, 0]]])},
    }
    diag = EvalDiagnostics(enabled=True, bins=4)
    diag.record(_fake_model(etask, ftask, denorm), {}, _fake_batch(etask, ftask))
    merged = diag.gather(dist_ok=False)

    assert set(merged) == {"lot"}  # "_forces" suffix stripped
    cols = merged["lot"]
    assert np.allclose(cols["net_force_norm"], [0.0, 2.0])
    assert np.allclose(cols["net_force_norm_per_atom"], [0.0, 1.0])
    assert np.allclose(cols["forces_mae"], [0.0, 1.0])
    assert np.allclose(cols["energy_mae_per_atom"], [1.0, 0.0])  # |10-8|/2, |20-20|/2
    assert np.allclose(cols["natoms"], [2.0, 2.0])
    assert np.allclose(cols["diameter"], [2.0, 4.0])
    assert np.allclose(cols["cell_volume"], [8.0, 8.0])
    # gather resets the accumulator.
    assert diag.gather(dist_ok=False) == {}


def test_record_disabled_is_noop():
    etask, ftask = "lot_energy", "lot_forces"
    denorm = {etask: {"energy": torch.zeros(2, 1)}, ftask: {"forces": torch.zeros(1, 4, 3)}}
    diag = EvalDiagnostics(enabled=False, bins=4)
    diag.record(_fake_model(etask, ftask, denorm), {}, _fake_batch(etask, ftask))
    assert diag.gather(dist_ok=False) == {}


def test_log_with_fake_writer_emits_net_force_scalars():
    etask, ftask = "lot_energy", "lot_forces"
    denorm = {
        etask: {"energy": torch.tensor([[10.0], [20.0]])},
        ftask: {"forces": torch.tensor([[[1.0, 0, 0], [-1.0, 0, 0], [0.0, 1.0, 0], [0.0, 1.0, 0]]])},
    }
    diag = EvalDiagnostics(enabled=True, bins=4)
    diag.record(_fake_model(etask, ftask, denorm), {}, _fake_batch(etask, ftask))
    merged = diag.gather(dist_ok=False)

    logged: dict = {}

    class _Writer:
        def log(self, metrics, step):  # mirrors wandb writer.log(dict, step)
            logged.update(metrics if isinstance(metrics, dict) else {})

    diag.log(merged, _Writer(), iteration=100)
    # Momentum scalars land under val/net_force_norm[/_per_atom]/<lot> regardless of
    # whether matplotlib is available for the figures.
    assert logged.get("val/net_force_norm/lot") == pytest.approx(1.0)  # mean(0, 2)
    assert logged.get("val/net_force_norm_per_atom/lot") == pytest.approx(0.5)  # mean(0, 1)
