# Relaxation

Load the potential with `high_precision=True`; bf16 force noise prevents convergence to tight `fmax` thresholds.

## nvalchemi-toolkit

`FIRE`, `FIRE2`, and `LBFGS` from `nvalchemi.dynamics` all accept `ChiToolkitModel` (`LBFGS` takes no `dt`). Initialize masses and velocities on each `AtomicData` (`use_default_masses()`, `use_default_velocities()`) and step inside `torch.no_grad()`, checking `max |F|` between chunks (`relax_toolkit` in `examples/relax.py`):

```bash
python examples/relax.py --checkpoint model.safetensors --driver toolkit
```

## ASE

Attach `ChiCalculator(potential)` to `atoms` and run any ASE optimizer. Wrap periodic structures in `FrechetCellFilter` to relax cell vectors alongside atomic positions:

```python
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

from chi.inference.ase_calculator import ChiCalculator
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", high_precision=True)
atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
atoms.rattle(0.05, seed=3)
atoms.calc = ChiCalculator(potential)
FIRE(FrechetCellFilter(atoms)).run(fmax=0.01)
```

## Example CLI (`examples/relax.py`)

```bash
python examples/relax.py --checkpoint model.safetensors                   # 63-atom Si vacancy (omat-pbe), ASE FIRE
python examples/relax.py --checkpoint model.safetensors --system ethanol  # ethanol molecule (omol)
python examples/relax.py --checkpoint model.safetensors --relax-cell      # positions + cell (ASE FrechetCellFilter)
```

Prints a single `RESULT relax ...` summary line and exits with `0` if `max |F| <= --fmax` (default `0.01` eV/Å within `--steps 500`), or `1` otherwise. Full flag list: `python examples/relax.py --help`.
