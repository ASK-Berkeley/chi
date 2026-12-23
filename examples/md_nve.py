# SPDX-License-Identifier: Apache-2.0
"""Constant-energy (NVE) molecular dynamics with a Chi model, and the drift of the total energy.

    python examples/md_nve.py --checkpoint chi-0-50m-cons/model.safetensors
    python examples/md_nve.py --checkpoint ... --driver ase --system ethanol --steps 1000

Systems:
- ``si64``: 64-atom silicon crystal (2 x 2 x 2 cubic cells), with the ``omat-pbe`` preset.
- ``ethanol``: ethanol molecule, with the ``omol`` preset.

Both start from Maxwell-Boltzmann velocities at ``--temperature`` (fixed seed) and take ``--steps`` velocity-Verlet steps of
``--dt`` fs.

Drivers:
- ``toolkit`` (default): ``nvalchemi.dynamics.NVE`` through :class:`~chi.inference.toolkit.ChiToolkitModel`. The toolkit takes
  ``dt`` in fs and velocities in ASE's unit (Angstrom per 10.1805 fs), so the ASE velocities are copied unscaled.
- ``ase``: ASE VelocityVerlet through :class:`~chi.inference.ase_calculator.ChiCalculator`.

Conservative (gradient-head) models are served in the high-precision class. The default class's energy is not smooth on
the scale of one MD step, and the run drifts.

Prints one line:
``RESULT md_nve system=.. preset=.. driver=.. steps=.. dt=..fs drift=.. eV/atom/ps``.
The drift is (E_tot[end] - E_tot[0]) / N / t. The line also gives the largest |E_tot - E_tot[0]| / N seen during the run
(ASE driver; the toolkit driver checks only the end points) and the wall time.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np


SYSTEMS = {"si64": "omat-pbe", "ethanol": "omol"}


def build_system(name: str):
    from ase.build import bulk, molecule

    if name == "si64":
        return bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
    if name == "ethanol":
        atoms = molecule("CH3CH2OH")
        atoms.info.update(charge=0, spin=1)  # spin = multiplicity (singlet)
        return atoms
    raise ValueError(f"unknown system {name!r}; choose one of {sorted(SYSTEMS)}")


def initial_velocities(atoms, temperature_k: float, seed: int):
    """Maxwell-Boltzmann velocities (ASE units) at ``temperature_k``, centre-of-mass motion removed."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    a = atoms.copy()
    MaxwellBoltzmannDistribution(a, temperature_K=temperature_k, rng=np.random.default_rng(seed))
    Stationary(a)
    return a.get_velocities()


def run_ase(potential, atoms, velocities, *, dt_fs: float, steps: int) -> dict:
    from ase import units
    from ase.md.verlet import VelocityVerlet

    from chi.inference.ase_calculator import ChiCalculator

    a = atoms.copy()
    a.set_velocities(velocities)
    a.calc = ChiCalculator(potential)
    totals = [a.get_potential_energy() + a.get_kinetic_energy()]
    md = VelocityVerlet(a, timestep=dt_fs * units.fs, logfile=None)
    md.attach(lambda: totals.append(a.get_potential_energy() + a.get_kinetic_energy()), interval=1)
    t0 = time.perf_counter()
    md.run(steps)
    wall = time.perf_counter() - t0
    return {
        "e_start": totals[0],
        "e_end": totals[-1],
        "max_dev": max(abs(e - totals[0]) for e in totals),
        "wall": wall,
    }


def run_toolkit(potential, atoms, velocities, *, dt_fs: float, steps: int) -> dict:
    import torch
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics import NVE

    from chi.inference.toolkit import ChiToolkitModel

    model = ChiToolkitModel(potential)
    model.model_config.active_outputs = {"energy", "forces"}
    data = AtomicData(
        positions=torch.as_tensor(atoms.get_positions(), dtype=torch.float32),
        atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long),
        cell=torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32).reshape(1, 3, 3),
        pbc=torch.as_tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool).reshape(1, 3),
    )
    data.use_default_masses()
    data.use_default_velocities()
    batch = Batch.from_data_list([data], device=potential.device)
    batch.velocities.copy_(torch.as_tensor(velocities, dtype=batch.velocities.dtype, device=potential.device))

    def total_energy() -> float:
        e_pot = float(model(batch)["energy"].reshape(-1)[0])
        masses = batch.atomic_masses.reshape(-1, 1).double()
        e_kin = 0.5 * float((masses * batch.velocities.double() ** 2).sum())  # amu * (A / ASE time)^2 = eV
        return e_pot + e_kin

    with torch.no_grad():
        e_start = total_energy()
        t0 = time.perf_counter()
        NVE(model, dt=dt_fs).run(batch, n_steps=steps)
        torch.cuda.synchronize(potential.device)
        wall = time.perf_counter() - t0
        e_end = total_energy()
    return {"e_start": e_start, "e_end": e_end, "max_dev": None, "wall": wall}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="native Chi checkpoint (model.safetensors)")
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="si64")
    ap.add_argument("--preset", default=None, help="model preset (default: the system's, see the module docstring)")
    ap.add_argument("--driver", choices=("toolkit", "ase"), default="toolkit")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--dt", type=float, default=0.5, help="time step (fs)")
    ap.add_argument("--temperature", type=float, default=300.0, help="initial temperature (K)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from chi.inference.potential import ChiPotential

    preset = args.preset or SYSTEMS[args.system]
    atoms = build_system(args.system)
    velocities = initial_velocities(atoms, args.temperature, args.seed)
    potential = ChiPotential.from_checkpoint(args.checkpoint, device=args.device, preset=preset, high_precision=True)
    run = run_ase if args.driver == "ase" else run_toolkit
    r = run(potential, atoms, velocities, dt_fs=args.dt, steps=args.steps)
    n = len(atoms)
    t_ps = args.steps * args.dt * 1e-3
    drift = (r["e_end"] - r["e_start"]) / n / t_ps
    dev = "" if r["max_dev"] is None else f" max_dev={r['max_dev'] / n:.2e} eV/atom"
    print(
        f"RESULT md_nve system={args.system} preset={preset} driver={args.driver} steps={args.steps} dt={args.dt}fs "
        f"drift={drift:.3e} eV/atom/ps{dev} E_tot0={r['e_start']:.5f} eV wall={r['wall']:.1f}s",
        flush=True,
    )
    return 0 if np.isfinite(drift) else 1


if __name__ == "__main__":
    sys.exit(main())
