# SPDX-License-Identifier: Apache-2.0
"""``ChiCalculator`` on a GPU with a native checkpoint (``--chi-checkpoint``): a moving cell costs no more than the prediction itself.

The model binds the caller's cell tensor; a new cell tensor every call makes it rebind its plan (about 0.2 s per call at any size), so
the step time of an ASE loop with a moving cell is compared with the time of ``predict`` on one reused mapping (a ratio, not an
absolute time), and the energies and forces with the fresh-mapping path."""

from __future__ import annotations

import statistics
import time

import numpy as np
import pytest
import torch


pytest.importorskip("nvalchemi_models")
ase = pytest.importorskip("ase")

from chi.inference.ase_calculator import ChiCalculator, atoms_to_system  # noqa: E402
from chi.inference.potential import ChiPotential, systems_to_mapping  # noqa: E402


def _silicon(k: int, strain: float = 0.0):
    a = 5.43 * (1.0 + strain)
    basis = np.array(
        [
            [0, 0, 0],
            [0, 0.5, 0.5],
            [0.5, 0, 0.5],
            [0.5, 0.5, 0],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ]
    )
    ijk = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = ((ijk[:, None, :] + basis[None]) * a).reshape(-1, 3)
    return ase.Atoms("Si" * len(pos), positions=pos, cell=np.eye(3) * a * k, pbc=True)


def _median_ms(fn, n: int) -> float:
    fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


@pytest.fixture(scope="module")
def potential(chi_checkpoint):
    return ChiPotential.from_checkpoint(chi_checkpoint, preset="omat-pbe", high_precision=True)


def test_a_moving_cell_costs_the_prediction_not_a_rebind(potential):
    atoms = _silicon(6)  # 1728 atoms
    atoms.calc = ChiCalculator(potential)
    system = atoms_to_system(atoms)
    mapping = systems_to_mapping([system], potential.dataset_names, potential.device)
    for _ in range(3):  # warm: compile, first bind
        potential.predict(mapping, ("energy", "forces", "stress"))
        atoms.get_potential_energy()
    reused = _median_ms(lambda: potential.predict(mapping, ("energy", "forces", "stress")), 10)
    steps = iter(range(1, 1000))

    def step():
        e = 1e-4 * next(steps)
        atoms.set_cell(np.eye(3) * 5.43 * 6 * (1 + e), scale_atoms=True)
        atoms.calc.results = {}  # an ASE step: the structure changed
        atoms.get_forces()

    moving = _median_ms(step, 10)
    assert moving < 3 * reused, f"a step with a moving cell takes {moving:.1f} ms, a reused prediction {reused:.1f} ms"


def test_the_reused_mapping_gives_the_fresh_mapping_result(potential):
    """The reused mapping against a fresh one on 64-atom Si, five strained cells, high-precision class (the fixture's class).

    The bar is the repeat floor measured on UNCHANGED chi main 73750d5 (exec_01makhzq33e5rbawqh03ym33vj, GB300, torch 2.15.0+cu132,
    models b75ae5c), times 5: two calls of the SAME input already differ (atomics in the kernels), whether they use fresh mappings
    (FF), one reused mapping twice (RR) or a reused mapping against a fresh one (RF). Worst over the five cells and N = 64, 512,
    50m-cons / 1.5b-cons high class: forces 4.0e-7 eV/A (FF 3.8e-7, RR 3.8e-7, RF 3.7e-7), stress 2.8e-9 eV/A^3, energy 0 in all
    three. So: forces 2e-6, stress 2e-8, energy equal."""
    atoms = _silicon(2)
    atoms.calc = ChiCalculator(potential)
    for step in range(5):
        atoms.set_cell(np.eye(3) * 5.43 * 2 * (1 + 0.003 * step), scale_atoms=True)
        fresh = _silicon(2, 0.003 * step)
        fresh.calc = ChiCalculator(potential)
        assert atoms.get_potential_energy() == fresh.get_potential_energy(), step
        df = float(np.abs(atoms.get_forces() - fresh.get_forces()).max())
        ds = float(np.abs(atoms.get_stress() - fresh.get_stress()).max())
        assert df <= 2e-6, f"step {step}: forces differ by {df:.3e} eV/A (repeat floor 4e-7)"
        assert ds <= 2e-8, f"step {step}: stress differs by {ds:.3e} eV/A^3 (repeat floor 3e-9)"
