# Examples

The scripts in `examples/` load a native Chi checkpoint (`model.safetensors`) and run one task each. Each ends with a single
`RESULT ...` line.

They serve the model in the high-precision class (`high_precision=True`).

## Relaxation

```bash
python examples/relax.py --checkpoint chi-0-50m-cons/model.safetensors                  # Si crystal with a vacancy, ASE FIRE
python examples/relax.py --checkpoint ... --system ethanol                              # a molecule (omol preset)
python examples/relax.py --checkpoint ... --relax-cell                                  # positions and cell (FrechetCellFilter)
python examples/relax.py --checkpoint ... --driver toolkit                              # nvalchemi.dynamics FIRE
```

The ASE route in a few lines:

```python
from ase.build import bulk
from ase.optimize import FIRE

from chi.inference.ase_calculator import ChiCalculator
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", high_precision=True)
atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
atoms.rattle(0.05, seed=3)
atoms.calc = ChiCalculator(potential)
FIRE(atoms).run(fmax=0.01)
```

- A preset selects the level of theory, for example `omat-pbe` (PBE, inorganic materials) or `omol` (ωB97M-V, molecules).
  An unknown or missing preset raises an error that lists the presets the checkpoint carries.
- For molecules, charge and spin come from `atoms.info["charge"]` and `atoms.info["spin"]`. `spin` is the spin
  multiplicity (1 = singlet).

## Molecular dynamics (NVE)

```bash
python examples/md_nve.py --checkpoint ...                               # Si64, 300 K, 0.5 fs, nvalchemi.dynamics NVE
python examples/md_nve.py --checkpoint ... --driver ase --steps 1000     # ASE VelocityVerlet
python examples/md_nve.py --checkpoint ... --system ethanol
```

The result line reports the total-energy drift in eV/atom/ps. The nvalchemi-toolkit integrators take `dt` in fs and
velocities in ASE's unit (Å per 10.1805 fs), so velocities from ASE are copied over unscaled.

```python
from nvalchemi.dynamics import NVE

from chi.inference.toolkit import ChiToolkitModel

model = ChiToolkitModel(potential)          # potential as above, high_precision=True
NVE(model, dt=0.5).run(batch, n_steps=1000)  # batch: an nvalchemi.data.Batch with positions, cell, pbc, masses, velocities
```

## One system on several GPUs (domain decomposition)

```bash
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint ...                         # NaCl, 512 atoms
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint ... --system si --repeat 8  # Si, 4096 atoms
```

How the work is split:
- Each GPU owns a contiguous block of the (space-filling-curve sorted) atoms, in 128-atom tiles.
- It evaluates them with a halo of its neighbours' atoms through `nvalchemi_models.models.chi.domain_decomposition`.
- The energy is the system's; each rank gets the forces of its own atoms.

The example gathers the forces and compares energy, forces and stress with a single-GPU evaluation of the same system. Pass
`--no-reference` for systems that do not fit on one GPU.

Limits:
- one process per GPU (NCCL);
- every rank needs at least one tile;
- unsupported cases (architecture, memory, atoms per rank for a conservative model) raise a typed error on every rank.
