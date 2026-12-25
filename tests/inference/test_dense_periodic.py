# SPDX-License-Identifier: Apache-2.0
"""Periodic systems on the molecular presets (``dense_periodic``), on a native checkpoint (``--chi-checkpoint``, CUDA).

``plain`` refuses a periodic system on a preset with the dense head group; ``image_sum`` serves it. In a box wider than the dense
cutoff plus the molecule, no periodic image is in range, so the image sum gives the energy and forces of the isolated molecule.
"""

from __future__ import annotations

import time

import numpy as np
import pytest


ase = pytest.importorskip("ase")

from ase.build import molecule  # noqa: E402

from chi.inference.ase_calculator import ChiCalculator  # noqa: E402
from chi.inference.potential import ChiPotential  # noqa: E402


BOX = 40.0  # Angstrom: wider than the 30 Angstrom dense cutoff plus the molecule
MOLECULAR_PRESETS = ("omol", "omol_nodisp", "opoly")
# |E(periodic, image_sum) - E(molecule)| and max |dF| in (eV, eV/Angstrom), by (backend, high_precision). Measured on the small
# release model (GB300, three presets, CUDA 13 DSL libraries): cute default class <= 2.3e-4 / 1.4e-3, high precision
# <= 1.4e-7 / 7e-7 cute and 0 / 0 torch, default class torch 0 / 0.
TOL = {
    ("cute", False): (5e-4, 3e-3),
    ("cute", True): (1e-5, 1e-5),
    ("torch", True): (1e-5, 1e-5),
    ("torch", False): (0.0, 0.0),
}


def _load(path, preset, **kw) -> ChiPotential:
    try:
        return ChiPotential.from_checkpoint(path, preset=preset, **kw)
    except ValueError as exc:
        if "preset" in str(exc):
            pytest.skip(f"{preset} is not a preset of this checkpoint")
        raise


def _water(pbc: bool):
    atoms = molecule("H2O")
    atoms.center(vacuum=BOX / 2)
    atoms.set_cell([BOX, BOX, BOX])
    atoms.center()
    atoms.pbc = pbc
    atoms.info.update(charge=0, spin=1)
    return atoms


@pytest.mark.parametrize("preset", MOLECULAR_PRESETS)
@pytest.mark.parametrize("backend", ["cute", "torch"])
@pytest.mark.parametrize("high_precision", [False, True], ids=["default", "high_precision"])
def test_periodic_molecule(chi_checkpoint, preset, backend, high_precision):
    plain = _load(chi_checkpoint, preset, backend=backend, high_precision=high_precision, dense_periodic="plain")
    periodic = _water(True)
    periodic.calc = ChiCalculator(plain)
    with pytest.raises(ValueError, match="image_sum"):
        periodic.get_potential_energy()

    pot = _load(chi_checkpoint, preset, backend=backend, high_precision=high_precision, dense_periodic="image_sum")
    assert pot.dense_periodic == "image_sum"
    t0 = time.perf_counter()
    periodic = _water(True)
    periodic.calc = ChiCalculator(pot)
    e_p, f_p = periodic.get_potential_energy(), periodic.get_forces()
    s_p = periodic.get_stress() if "stress" in pot.outputs else np.zeros(6)
    elapsed = time.perf_counter() - t0
    isolated = _water(False)
    isolated.calc = ChiCalculator(pot)
    e_m, f_m = isolated.get_potential_energy(), isolated.get_forces()

    de, df = abs(e_p - e_m), float(np.abs(f_p - f_m).max())
    print(
        f"DENSE_PERIODIC preset={preset} backend={backend} high_precision={high_precision} "
        f"E_periodic={e_p:.6f} E_molecule={e_m:.6f} dE={de:.3e} max_dF={df:.3e} max|F|={np.abs(f_p).max():.3e} "
        f"max|stress|={np.abs(s_p).max():.3e} first_call_s={elapsed:.2f}"
    )
    assert np.isfinite(e_p) and np.isfinite(f_p).all() and np.isfinite(s_p).all()
    tol_e, tol_f = TOL[(backend, high_precision)]
    assert de <= tol_e and df <= tol_f
