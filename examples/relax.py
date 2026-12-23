# SPDX-License-Identifier: Apache-2.0
"""Relax a structure with a Chi model.

    python examples/relax.py --checkpoint chi-0-50m-cons/model.safetensors
    python examples/relax.py --checkpoint ... --system ethanol
    python examples/relax.py --checkpoint ... --system si-vacancy --relax-cell
    python examples/relax.py --checkpoint ... --driver toolkit

Systems:
- ``si-vacancy``: a 63-atom silicon crystal (2 x 2 x 2 cubic cells, one atom removed, rattled), with the ``omat-pbe`` preset.
- ``ethanol``: a rattled ethanol molecule, with the ``omol`` preset.

Drivers:
- ``ase`` (default): ASE FIRE through :class:`~chi.inference.ase_calculator.ChiCalculator`. With ``--relax-cell`` it relaxes
  the cell too (FrechetCellFilter, periodic systems only).
- ``toolkit``: the FIRE optimizer of ``nvalchemi.dynamics`` through :class:`~chi.inference.toolkit.ChiToolkitModel`, positions
  only.

The model is served in the high-precision class: the default class's force noise (~1e-3 eV/Angstrom) is of the order of
a tight ``fmax``. Prints one line:
``RESULT relax system=.. preset=.. driver=.. converged=.. steps=.. fmax=.. eV/A E0=.. E=.. eV``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


SYSTEMS = {"si-vacancy": "omat-pbe", "ethanol": "omol"}


def build_system(name: str, *, rattle: float = 0.05, seed: int = 3):
    """The ``ase.Atoms`` of one example system (rattled by ``rattle`` Angstrom, Gaussian, fixed seed)."""
    from ase.build import bulk, molecule

    if name == "si-vacancy":
        atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
        del atoms[0]
    elif name == "ethanol":
        atoms = molecule("CH3CH2OH")
        atoms.info.update(charge=0, spin=1)  # spin = multiplicity (singlet)
    else:
        raise ValueError(f"unknown system {name!r}; choose one of {sorted(SYSTEMS)}")
    atoms.rattle(stdev=rattle, seed=seed)
    return atoms


def max_force(forces) -> float:
    """Largest per-atom force norm (eV/Angstrom), the quantity ASE's ``fmax`` tests."""
    f = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
    return float(np.sqrt((f * f).sum(axis=1)).max())


def relax_ase(potential, atoms, *, fmax: float, steps: int, relax_cell: bool) -> dict:
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    from chi.inference.ase_calculator import ChiCalculator

    atoms = atoms.copy()
    atoms.calc = ChiCalculator(potential)
    e0 = atoms.get_potential_energy()
    target = FrechetCellFilter(atoms) if relax_cell else atoms
    opt = FIRE(target, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return {
        "converged": converged,
        "steps": int(opt.get_number_of_steps()),
        "fmax": max_force(atoms.get_forces()),
        "e0": e0,
        "e": atoms.get_potential_energy(),
        "atoms": atoms,
    }


def relax_toolkit(potential, atoms, *, fmax: float, steps: int, chunk: int = 10) -> dict:
    """Toolkit FIRE in chunks of ``chunk`` steps, stopping at the first chunk whose end state has ``max |F| <= fmax``."""
    import torch
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics import FIRE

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
    # no charge / spin given: the wrapper runs a neutral singlet, which is what both example systems are
    batch = Batch.from_data_list([data], device=potential.device)

    def evaluate():
        out = model(batch)
        return float(out["energy"].reshape(-1)[0]), max_force(out["forces"].double().cpu().numpy())

    with torch.no_grad():
        e0, f = evaluate()
        e = e0
        dyn = FIRE(model, dt=0.1)
        done = 0
        while f > fmax and done < steps:
            n = min(chunk, steps - done)
            dyn.run(batch, n_steps=n)
            done += n
            e, f = evaluate()
    return {"converged": f <= fmax, "steps": done, "fmax": f, "e0": e0, "e": e}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="native Chi checkpoint (model.safetensors)")
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="si-vacancy")
    ap.add_argument("--preset", default=None, help="model preset (default: the system's, see the module docstring)")
    ap.add_argument("--driver", choices=("ase", "toolkit"), default="ase")
    ap.add_argument("--fmax", type=float, default=0.01, help="convergence threshold on max |F| (eV/Angstrom)")
    ap.add_argument("--steps", type=int, default=500, help="maximum optimizer steps")
    ap.add_argument("--relax-cell", action="store_true", help="relax the cell too (ASE driver, periodic systems)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from chi.inference.potential import ChiPotential

    preset = args.preset or SYSTEMS[args.system]
    atoms = build_system(args.system)
    if args.relax_cell and (args.driver != "ase" or not atoms.pbc.all()):
        ap.error("--relax-cell needs --driver ase and a periodic system")
    potential = ChiPotential.from_checkpoint(args.checkpoint, device=args.device, preset=preset, high_precision=True)
    if args.driver == "ase":
        r = relax_ase(potential, atoms, fmax=args.fmax, steps=args.steps, relax_cell=args.relax_cell)
    else:
        r = relax_toolkit(potential, atoms, fmax=args.fmax, steps=args.steps)
    print(
        f"RESULT relax system={args.system} preset={preset} driver={args.driver}"
        f"{' cell=relaxed' if args.relax_cell else ''} converged={'yes' if r['converged'] else 'no'} "
        f"steps={r['steps']} fmax={r['fmax']:.4f} eV/A E0={r['e0']:.5f} E={r['e']:.5f} eV",
        flush=True,
    )
    return 0 if r["converged"] else 1


if __name__ == "__main__":
    sys.exit(main())
