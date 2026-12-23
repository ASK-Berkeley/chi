# χ₀

> [!WARNING]
> Early release for visibility. We are happy to work with the community to address any bugs or feature requests.

χ₀ (Chi) is a graph-free transformer interatomic potential for molecules, catalysts and materials. 

- Paper: [χ₀: Empirical Laws Guide Atomistic Modeling at Scale](https://arxiv.org/abs/2612.35451)
- Project page: <https://ask-berkeley.github.io/chi>
- Model code and kernels: [nvalchemi-models](https://github.com/NVIDIA/nvalchemi-models) (`nvalchemi_models.models.chi`)

## Install

Requires Python 3.13, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and a CUDA 13 driver.

```bash
uv sync --extra cu13
```

Megatron-Core trainer (optional): [docs/mcore.md](docs/mcore.md).

## Models

Hugging Face: [nvidia/alchemi](https://huggingface.co/collections/nvidia/alchemi).

| Model | Hugging Face name | Forces |
|---|---|---|
| Chi-0 | `chi-0-1.5b-cons` | energy gradient (conservative) |
| Chi-0-L | `chi-0-500m-cons` | energy gradient (conservative) |
| Chi-0-M | `chi-0-150m-cons` | energy gradient (conservative) |
| Chi-0-S | `chi-0-50m-cons` | energy gradient (conservative) |
| Chi-0 direct | `chi-0-1.5b-direct` | direct output |

## Quick start

With [nvalchemi-toolkit](https://github.com/NVIDIA/nvalchemi-toolkit):

```python
from ase.build import bulk
from nvalchemi.data import AtomicData, Batch

from chi.inference.potential import ChiPotential
from chi.inference.toolkit import ChiToolkitModel

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe")
model = ChiToolkitModel(potential)

atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))  # any ASE Atoms
batch = Batch.from_data_list([AtomicData.from_atoms(atoms)], device=potential.device)

out = model(batch)
print(out["energy"], out["forces"], out["stress"])  # eV, eV/Å, eV/Å³
```

Relaxation and MD:

```python
from nvalchemi.dynamics import FIRE, NVTLangevin

FIRE(model, dt=0.1).run(batch, n_steps=100)  # relax; load with high_precision=True for a tight fmax

nvt = NVTLangevin(model, dt=1.0, temperature=300.0, friction=0.01)  # fs, K, 1/fs
nvt.run(batch, n_steps=2000)
```

- Supported: `FIRE`, `FIRE2`, `LBFGS`, `NVE`, `NVTLangevin`, `NPT`. NVE and NPT need initial velocities
  (`examples/md_nve.py`).
- Charge: `atoms.info["charge"]`. Spin multiplicity: `data.spin = torch.tensor([[2.0]])`.
- `ChiToolkitModel(potential, check_finite=True)` raises on non-finite positions.
- `optimized=False` runs the torch implementation instead of the CuTe kernels.
- `potential.select_preset(name)` switches the preset.

### ASE

Slower than the toolkit.

```python
from ase.build import bulk

from chi.inference.ase_calculator import ChiCalculator
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", high_precision=True)
atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
atoms.calc = ChiCalculator(potential)
print(atoms.get_potential_energy(), atoms.get_forces()[0])
```

Charge and spin multiplicity: `atoms.info["charge"]`, `atoms.info["spin"]`.

## Presets

| Preset | Level of theory | Trained on | Systems |
|---|---|---|---|
| `omat-pbe`, `omat-pbe-u` | PBE, PBE+U (VASP; raw totals, no MP2020 corrections) | OMat24 | periodic |
| `salex-pbe`, `salex-pbe-u` | PBE, PBE+U (VASP; raw totals, no MP2020 corrections) | sAlex | periodic |
| `r2scan-matpes` | r2SCAN (VASP) | MatPES | periodic |
| `r2scan-mad` | r2SCAN (FHI-aims) | MAD-1.6 | periodic |
| `oc20`, `oc25` | RPBE (VASP) | OC20, OC25 | periodic |
| `oc22` | PBE (VASP) | OC22 | periodic |
| `odac` | PBE (VASP) | ODAC25 | periodic |
| `omc` | PBE (VASP) | OMC25 | periodic |
| `omol` | ωB97M-V/def2-TZVPD | OMol25 | molecules |
| `omol_nodisp` | ωB97M-D4rev without its D4rev term (energies not comparable with `omol`) | OMol25 | molecules |
| `opoly` | ωB97M-V/def2-TZVPD | OPoly26 | molecules |

- `Chi-0 direct` has `oc20`, `oc22`, `oc25`, `odac`, `omat-pbe`, `omc`, `opoly`, `salex-pbe`.
- `omol`, `omol_nodisp`, `opoly` and `r2scan-mad` return total electronic energies; the others use their
  dataset's reference energies.
- `oc25`, `odac`, `omc` (D3) and `omol_nodisp` (D4rev) exclude the dispersion term.

## Precision

| | default (`high_precision=False`) | `high_precision=True` |
|---|---|---|
| Use for | single points, screening, NVT / NPT molecular dynamics | relaxation to a tight `fmax`, energy-conserving (NVE) MD, finite differences |
| Numerics | bf16 | fp32 |

The released models load in the default class.

## Examples

See [docs/examples.md](docs/examples.md).

```bash
python examples/relax.py --checkpoint model.safetensors --driver toolkit   # Si crystal with a vacancy, toolkit FIRE
python examples/md_nve.py --checkpoint model.safetensors                   # Si64 NVE (toolkit), energy drift
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint model.safetensors   # one system on 4 GPUs
```

## Training

| Task | Config (`configs/chi/`) | Guide |
|---|---|---|
| LoRA fine-tuning of a released model | written by `scripts/cut_release_slot.py` | [docs/training.md](docs/training.md#lora-fine-tuning-of-a-released-model) |
| A new level of theory on a finished model | `training.finetune.new_slot` | [docs/training.md](docs/training.md#a-new-level-of-theory) |
| Pre-training (direct forces) | `commonchem.yaml` | [docs/training.md](docs/training.md#pre-training) |
| Gradient fine-tuning (conservative forces) | `commonchem_gradft.yaml`, `commonchem_gradft_high_precision.yaml` | [docs/training.md](docs/training.md#gradient-fine-tuning) |
| Distillation into smaller students | `commonchem_distill_*.yaml` | [docs/training.md](docs/training.md#distillation) |
| Pre-training with Megatron-Core | `mcore` extra | [docs/mcore.md](docs/mcore.md) |

Set the dataset root and the run directory in `configs/chi/cluster/<name>.yaml` (copy `example.yaml`) and pass
`cluster=<name>`, or pass them directly:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster.data_path_full=/path/to/zarr/datasets cluster.run_dir=/path/to/runs
```

Export a run to a model file: `scripts/export_checkpoint.py` ([docs/checkpoints.md](docs/checkpoints.md)).

## Coming soon

- Full fine-tuning of a released model with the backbone trainable.
- The dispersion add-back (see [Presets](#presets)).

## Test

```bash
python -m pytest tests   # tests that need a GPU skip without one
```

Coding agents: [AGENTS.md](AGENTS.md). Development: [docs/development.md](docs/development.md).

## Citation

```bibtex
@misc{qu2026chi0,
  title={$\chi_0$: Empirical Laws Guide Atomistic Modeling at Scale},
  author={Eric Qu and Tobias Kreiman and Kelvin Lee and Atul Thakur and Yutong Bai and Aditi S. Krishnapriyan},
  year={2026},
  eprint={2612.35451},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.35451}
}
```

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
