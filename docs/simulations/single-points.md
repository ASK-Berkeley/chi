# Single points and batches

## nvalchemi-toolkit

```python
potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe")
model = ChiToolkitModel(potential)
out = model(batch)  # energy [B, 1], forces [N, 3], stress [B, 3, 3]
```

`ChiToolkitModel(potential, *, check_finite=False)` (`src/chi/inference/toolkit.py`) wraps `ChiPotential` as an `nvalchemi-toolkit` model. Combine multiple structures with `Batch.from_data_list([...])`; inputs are moved to `potential.device`.

### Batch inputs

| Field | Unit / shape | Default |
|---|---|---|
| `positions` | Å, `[N, 3]` | required |
| `atomic_numbers` | `[N]` | required |
| `cell` | Å, `[B, 3, 3]` | zeros |
| `pbc` | `[B, 3]` bool | all `False` |
| `charge` | `e` | `0` |
| `spin` | spin multiplicity `2S + 1` (`>= 1`) | `1` (singlet) |
| `dataset_id` | index into `potential.dataset_names` | served preset's default |

### Outputs

| Key | Shape | dtype | Unit |
|---|---|---|---|
| `energy` | `[B, 1]` | `float64` | eV |
| `forces` | `[N, 3]` | `batch.positions.dtype` | eV/Å |
| `stress` | `[B, 3, 3]` | `float32` | eV/Å³ (full 3×3, tensile positive) |

- `stress` is included only when `"stress" in potential.outputs`.
- Restrict computed outputs via `model.model_config.active_outputs = {"energy", "forces"}`.
- Forces and stress come directly from the model's backward kernels rather than PyTorch autograd on the energy output.

### Runtime options

- `ChiToolkitModel(potential, check_finite=True)` checks that positions and cells are finite on every call (one device reduction per step; off by default because non-finite atoms otherwise return silently).
- `ChiPotential.from_checkpoint(..., backend="torch")` runs the PyTorch reference path instead of the CuTe kernels (`backend="cute"` is the default; `potential.backend` is that string).
- `potential.select_preset("r2scan-matpes")` switches the active preset without reloading weights.
- `ChiPotential.from_checkpoint(..., dataset="<name>")` sets the default dataset for format-1 checkpoints (raw training exports without presets) that contain multiple datasets; single-dataset format-1 checkpoints need neither `preset=` nor `dataset=`.

## Direct `ChiPotential` API

To evaluate structures without `nvalchemi-toolkit`, build a mapping from `SystemInput` instances (`src/chi/inference/potential.py`):

```python
import torch
from chi.inference.potential import SystemInput, systems_to_mapping

water = SystemInput(
    atomic_numbers=torch.tensor([8, 1, 1]),
    positions=torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
    cell=torch.eye(3) * 20.0,
    pbc=torch.tensor([False, False, False]),
    multiplicity=1,
)
systems = [water]
mapping = systems_to_mapping(systems, potential.dataset_names, potential.device)
out = potential.predict(mapping, outputs=("energy", "forces"))
```

`SystemInput.multiplicity` is the spin multiplicity `2S + 1` (default `1`, integer `>= 1`), the same as `atoms.info["spin"]` and `data.spin`. `systems_to_mapping` validates finite coordinates and cells automatically.

## ASE

`ChiCalculator(potential, *, dataset=None, charge=None, multiplicity=None, **kwargs)` (`src/chi/inference/ase_calculator.py`) exposes `energy`, `free_energy`, `forces` (`float64`, eV/Å), and (for 3D-periodic cells on models with a stress head) `stress` in ASE Voigt order (`[xx, yy, zz, yz, xz, xy]`, eV/Å³, tensile positive). Calling `get_stress()` on non-periodic or slab geometries raises `PropertyNotImplementedError`.

Charge and spin multiplicity (`2S + 1`) are read from `atoms.info["charge"]` and `atoms.info["spin"]`, falling back to the constructor defaults (`0` and `1`). Non-finite coordinates or cells always raise `ValueError`.

## System size

`ChiPotential.predict` handles arbitrarily large structures on a single GPU without extra setup, including mixed-size batches (outputs are returned in input order, and charge, spin, and dispersion settings apply at every size).

When a structure or packed batch exceeds the single-call limit (`131,072` atoms) or hits a single-call GPU memory limit, `LargeSystemServer` (`src/chi/inference/large_system.py`) switches automatically to single-rank domain decomposition:

- **Process group:** The first large evaluation initializes a 1-rank `torch.distributed` group (`cpu:gloo,cuda:nccl`) and reuses it across calls. Call `potential.release_memory()` before initializing `torch.distributed` yourself.
- **Backend and periodicity above `131,072` atoms:** Requires `backend="cute"` on CUDA. Molecular presets (`omol`, `opoly`, ...) accept only non-periodic inputs (`pbc` all `False`), and materials presets (`omat-pbe`, ...) accept only 3D-periodic cells (`pbc` all `True`); partially periodic slabs are not supported above `131,072` atoms.
- **Capacity errors:** Structures that exceed single-GPU memory fail up front with `LargeSystemRefused` (a `ValueError` with `.code`; see [](errors.md)), indicating whether to switch to a direct-force model, reduce atom count, or split across GPUs ([](multi-gpu.md)).
