# Molecular dynamics

Integrators in `nvalchemi.dynamics` (`NVTLangevin`, `NPT`, `NVE`) run directly on `ChiToolkitModel` under `torch.no_grad()`.

## Units and initial state

| Quantity | Unit |
|---|---|
| Time step `dt` | fs |
| Temperature | K |
| Friction | 1/fs |
| Velocities | ASE internal units (Å per `10.1805` fs; copy `atoms.get_velocities()` unscaled) |

Populate masses with `data.use_default_masses()` and initialize velocities (`data.use_default_velocities()` zeros them; for thermal velocities use ASE `MaxwellBoltzmannDistribution` + `Stationary` as in `examples/md_nve.py`).

## NVT and NPT

The default precision class (`high_precision=False`) is sufficient for thermostatted dynamics:

```python
from nvalchemi.dynamics import NVTLangevin

nvt = NVTLangevin(model, dt=1.0, temperature=300.0, friction=0.01)
nvt.run(batch, n_steps=2000)
```

`NPT(model, dt, temperature, pressure, barostat_time, thermostat_time)` (with optional `pressure_coupling` and `chain_length`) requires `"stress"` in `model.model_config.active_outputs` (enabled by default) and runs even if initial velocities are zero.

## NVE

Use `high_precision=True` for energy conservation and set nonzero initial velocities on `batch.velocities` before stepping:

```python
from nvalchemi.dynamics import NVE

from chi.inference.toolkit import ChiToolkitModel

model = ChiToolkitModel(potential, check_finite=True)  # potential loaded with high_precision=True
NVE(model, dt=0.5).run(batch, n_steps=1000)
```

Passing `check_finite=True` stops diverged trajectories immediately with a `ValueError`.

## Example CLI (`examples/md_nve.py`)

```bash
python examples/md_nve.py --checkpoint model.safetensors                         # 64-atom Si, toolkit NVE
python examples/md_nve.py --checkpoint model.safetensors --driver ase --steps 1000  # ASE VelocityVerlet
python examples/md_nve.py --checkpoint model.safetensors --system ethanol        # ethanol (omol)
```

Prints `RESULT md_nve ... drift=... eV/atom/ps` and exits `0` when the total-energy drift is finite. Full flag list: `python examples/md_nve.py --help`.
