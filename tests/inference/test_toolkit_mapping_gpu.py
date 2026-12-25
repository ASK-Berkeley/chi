# SPDX-License-Identifier: Apache-2.0
"""``ChiToolkitModel`` on a GPU with a native checkpoint (``--chi-checkpoint``): the batch's cell and positions are written into one kept
mapping, a moving cell costs no more than the prediction itself, and the results equal the fresh-mapping path."""

from __future__ import annotations

import numpy as np
import pytest
import torch


pytest.importorskip("nvalchemi")
pytest.importorskip("nvalchemi_models")
pytest.importorskip("ase")

from nvalchemi.data import AtomicData, Batch  # noqa: E402

from chi.inference.ase_calculator import atoms_to_system  # noqa: E402
from chi.inference.potential import ChiPotential, systems_to_mapping  # noqa: E402
from chi.inference.toolkit import ChiToolkitModel  # noqa: E402

from .test_ase_calculator_gpu import _median_ms, _silicon  # noqa: E402


@pytest.fixture(scope="module")
def potential(chi_checkpoint):
    return ChiPotential.from_checkpoint(chi_checkpoint, preset="omat-pbe", high_precision=True)


def _batch(atoms, device) -> Batch:
    data = AtomicData(
        positions=torch.as_tensor(atoms.get_positions(), dtype=torch.float32),
        atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long),
        cell=torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32).reshape(1, 3, 3),
        pbc=torch.as_tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool).reshape(1, 3),
    )
    return Batch.from_data_list([data], device=device)


def _strain_in_place(batch: Batch, base_pos: torch.Tensor, base_cell: torch.Tensor, e: float) -> None:
    """What a variable-cell integrator does: the cell and the positions scale together, in place."""
    batch.cell.copy_(base_cell * (1.0 + e))
    batch.positions.copy_(base_pos * (1.0 + e))


def test_a_moving_cell_through_the_wrapper_costs_the_prediction_not_a_rebind(potential):
    batch = _batch(_silicon(6), potential.device)  # 1728 atoms
    base_pos, base_cell = batch.positions.clone(), batch.cell.clone()
    wrapper = ChiToolkitModel(potential)
    system = atoms_to_system(_silicon(6))
    mapping = systems_to_mapping([system], potential.dataset_names, potential.device)
    efs = ("energy", "forces", "stress")
    with torch.no_grad():
        for _ in range(3):  # warm: compile, first bind, graph capture
            potential.predict(mapping, efs)
            wrapper(batch)
        reused = _median_ms(lambda: potential.predict(mapping, efs), 10)
        steps = iter(range(1, 1000))

        def step():
            _strain_in_place(batch, base_pos, base_cell, 1e-4 * next(steps))
            wrapper(batch)

        moving = _median_ms(step, 10)
    assert moving < 3 * reused + 10.0, (
        f"a wrapper step with a moving cell takes {moving:.1f} ms, a reused prediction {reused:.1f} ms"
    )


def test_the_wrapper_with_a_kept_mapping_gives_the_fresh_mapping_result(potential):
    """The kept mapping against a fresh one on 64-atom Si, five strained cells, high-precision class (the fixture's class), the bars of
    ``test_ase_calculator_gpu.test_the_reused_mapping_gives_the_fresh_mapping_result``: the repeat floor measured on unchanged chi main
    73750d5 (two calls of the SAME input already differ, fresh against fresh, reused against reused, reused against fresh alike: forces
    4.0e-7 eV/A, stress 2.8e-9 eV/A^3, energy 0) times 5: forces 2e-6, stress 2e-8, energy equal."""
    atoms = _silicon(2)
    batch = _batch(atoms, potential.device)
    base_pos, base_cell = batch.positions.clone(), batch.cell.clone()
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad():
        for step in range(5):
            e = 0.003 * step
            _strain_in_place(batch, base_pos, base_cell, e)
            kept = wrapper(batch)
            twin = _batch(atoms, potential.device)  # a new batch with the same values: the fresh-mapping path
            twin.positions.copy_(batch.positions)
            twin.cell.copy_(batch.cell)
            fresh = ChiToolkitModel(potential)(twin)
            assert torch.equal(kept["energy"], fresh["energy"]), step
            df = float((kept["forces"] - fresh["forces"]).abs().max())
            ds = float((kept["stress"] - fresh["stress"]).abs().max())
            assert df <= 2e-6, f"step {step}: forces differ by {df:.3e} eV/A (repeat floor 4e-7)"
            assert ds <= 2e-8, f"step {step}: stress differs by {ds:.3e} eV/A^3 (repeat floor 3e-9)"
