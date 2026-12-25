# Quick start

## nvalchemi-toolkit

```python
from ase.build import bulk
from nvalchemi.data import AtomicData, Batch

from chi.inference.potential import ChiPotential
from chi.inference.toolkit import ChiToolkitModel

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe")
model = ChiToolkitModel(potential)

atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
batch = Batch.from_data_list([AtomicData.from_atoms(atoms)], device=potential.device)

out = model(batch)
print(out["energy"], out["forces"], out["stress"])  # eV, eV/Å, eV/Å³
```

Relaxation and molecular dynamics:

```python
from nvalchemi.dynamics import FIRE, NVTLangevin

FIRE(model, dt=0.1).run(batch, n_steps=100)  # load with high_precision=True for tight fmax

nvt = NVTLangevin(model, dt=1.0, temperature=300.0, friction=0.01)  # fs, K, 1/fs
nvt.run(batch, n_steps=2000)
```

- Supported drivers: `FIRE`, `FIRE2`, `LBFGS`, `NVE`, `NVTLangevin`, `NPT`. `NVE` starts from `batch.velocities` (zero unless initialized; see `examples/md_nve.py`).
- Charge and spin: `AtomicData.from_atoms` reads `atoms.info["charge"]`; set spin multiplicity (`2S + 1`) via `data.spin = torch.tensor([[2.0]])`.
- Pass `ChiToolkitModel(potential, check_finite=True)` to raise on non-finite positions or cells.
- Pass `backend="torch"` to `ChiPotential.from_checkpoint` to run plain PyTorch instead of the CuTe kernels.
- Call `potential.select_preset(name)` to switch presets without reloading weights.

## ASE

`ChiCalculator` is an ASE calculator:

```python
from ase.build import bulk

from chi.inference.ase_calculator import ChiCalculator
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", high_precision=True)
atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
atoms.calc = ChiCalculator(potential)
print(atoms.get_potential_energy(), atoms.get_forces()[0])
```

Set molecular charge and spin multiplicity (`2S + 1`) via `atoms.info["charge"]` and `atoms.info["spin"]`.

See also: [](../simulations/index.md), [](models-presets.md), [](precision.md).
