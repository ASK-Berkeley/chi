# AGENTS.md

How to use this repository: a task-by-task guide for coding agents helping a user run χ₀ (Chi). For changing the code
itself, see [docs/development.md](docs/development.md).

## What you are working with

- χ₀ is a machine-learning interatomic potential: given atoms (positions, elements, cell, periodicity) it returns energy
  (eV), forces (eV/Å) and stress (eV/Å³).
- One model file serves several **presets**; a preset is a level of theory (table in [README.md](README.md#presets)).
- A model serves in one of two **precision classes**. The default class is fast: use it for single points, screening
  and NVT / NPT molecular dynamics. `high_precision=True` is for relaxation to a tight `fmax`, energy-conserving (NVE) MD
  and finite differences.
- The default way to run it is **nvalchemi-toolkit** (everything on the GPU). An ASE calculator exists for ASE workflows
  and is slower.

## Before anything else

| Check | How |
|---|---|
| Environment | `uv sync --extra cu13` from the repository root (Python 3.13, CUDA 13 driver, an NVIDIA GPU) |
| A model file | one `model.safetensors`, downloaded from the model collection ([README.md](README.md#models)) |
| The right preset | periodic system: `omat-pbe`, `r2scan-matpes`, `oc20`, ...; molecule: `omol`, `opoly`; an unknown name raises an error listing the valid ones |
| It works | `python examples/relax.py --checkpoint model.safetensors --driver toolkit` ends with one `RESULT` line |

## Tasks

### Energy, forces and stress of a structure

Load the potential once, wrap it, call it on a batch. Full snippet: [README.md](README.md#quick-start).

```python
potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe")  # default class: fast single points
model = ChiToolkitModel(potential)
out = model(batch)   # out["energy"] [B, 1], out["forces"] [N, 3], out["stress"] [B, 3, 3]
```

- Several structures go in one `Batch.from_data_list([...])`.
- Build the batch with `Batch.from_data_list([AtomicData.from_atoms(atoms)], device=potential.device)` from any ASE
  `Atoms`.
- A molecule: `pbc` all False, preset `omol`. `from_atoms` reads `atoms.info["charge"]` but not the spin: set
  `data.spin = torch.tensor([[multiplicity]])` on the data when the system is not a singlet.
- To restrict the outputs: `model.model_config.active_outputs = {"energy", "forces"}`.

### Relax a structure

- Toolkit (default): `FIRE(model, dt=0.1).run(batch, n_steps=...)` from `nvalchemi.dynamics`; `FIRE2` and `LBFGS` work the
  same way. Run in chunks and stop when the largest force norm is below your threshold (`examples/relax.py`,
  `relax_toolkit`).
- ASE: `atoms.calc = ChiCalculator(potential)`, then any ASE optimizer; wrap in `FrechetCellFilter` to relax the cell
  (`python examples/relax.py --checkpoint ... --relax-cell`).
- Use `high_precision=True`. The default class is too noisy to converge a tight `fmax`.

### Molecular dynamics

- NVT / NPT: `NVTLangevin(model, dt=1.0, temperature=300.0, friction=0.01).run(batch, n_steps=...)` (fs, K, 1/fs); `NPT`
  takes the same model. NPT needs initial velocities, as NVE does below. The default precision class is enough.
- NVE: `NVE(model, dt=0.5).run(batch, n_steps=...)`; `dt` is in fs. Load with `high_precision=True` for energy
  conservation, and set initial velocities first (`examples/md_nve.py`: ASE `MaxwellBoltzmannDistribution`, then
  `AtomicData(..., velocities=...)`); the default velocities are zero.
- Velocities are in ASE's unit (Å per 10.1805 fs): velocities taken from ASE are copied unscaled.
- Hydrogen-rich molecules need a smaller step: 0.25 fs for long NVE runs ([docs/examples.md](docs/examples.md)).
- Check energy conservation with `python examples/md_nve.py --checkpoint ... --steps 1000`; its `RESULT` line reports the
  drift in eV/atom/ps.
- For a long trajectory, pass `ChiToolkitModel(potential, check_finite=True)` so a blown-up step raises instead of
  returning a wrong answer.

### A system too large for one GPU

`torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint ...` splits one system across GPUs (domain
decomposition). One process per GPU; every rank needs atoms; pass `--no-reference` when the system does not fit on one GPU.

### Use a different level of theory

`potential.select_preset("r2scan-matpes")` switches on a loaded model; no reload. Energies of different presets are not
comparable with each other.

### Fine-tune a released model on your data (LoRA)

1. `python scripts/cut_release_slot.py <released model file> <preset> <out.safetensors> --root-name local_<name>` writes the
   1-slot base and its config root.
2. Train with `training.finetune.lora` on that root.
3. `python scripts/export_finetune_variant.py --adapter <run>/iter_N --out <file> --name <name> ...` writes the model file
   (`--merged`: one standalone file; `--onto-release`: the release plus one new preset).

Details and the refusals you can hit: [docs/training.md](docs/training.md#lora-fine-tuning-of-a-released-model).

### Add a new level of theory to a model

`training.finetune.new_slot` adds an output slot and trains it with the backbone frozen; `training.finetune.fit_refs` fits
the per-element references. Keys: `configs/chi/training/default.yaml`. Export with `scripts/export_finetune_variant.py`.
[docs/training.md](docs/training.md#a-new-level-of-theory).

### Train from scratch

- Set the two site paths first: copy `configs/chi/cluster/example.yaml` to `configs/chi/cluster/<name>.yaml` and select it with
  `cluster=<name>`, or pass `cluster.data_path_full=<Zarr datasets> cluster.run_dir=<runs>`.
- Pre-training (direct forces): `python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> ...`; the one-GPU
  10-step command is in [docs/training.md](docs/training.md#pre-training).
- Conservative forces: convert with `scripts/graft_direct_to_gradient.py`, then train `commonchem_gradft.yaml`, then
  `commonchem_gradft_high_precision.yaml` ([docs/training.md](docs/training.md#gradient-fine-tuning)).
- Several GPUs: `torchrun --nproc-per-node=N -m chi.trainers.toolkit.main -c <root> cluster=<name> ...`. Megatron-Core:
  [docs/mcore.md](docs/mcore.md).
- Resume: `training.checkpoint.load=<checkpoint dir>`.

### Distill into a smaller model

`commonchem_distill_*.yaml` train one or several students against a frozen teacher (`teacher_path`, a native file, default `./teacher_export`; override on the command line).
`scripts/distill_phase2_convert.py` prepares the second phase. [docs/training.md](docs/training.md#distillation).

### Turn a training run into a model file

`python scripts/export_checkpoint.py --ckpt <run checkpoint dir> --out model.safetensors --verify` (EMA weights by default;
`--weights raw` for the optimizer's weights). Megatron-Core runs: `scripts/export_mcore_checkpoint.py`.
[docs/checkpoints.md](docs/checkpoints.md).

## Errors and what they mean

| Message or exception | Cause | Do |
|---|---|---|
| `Missing 'nvalchemi_models.native' metadata` | the file is not a χ₀ model file (for example a training checkpoint) | export the run with `scripts/export_checkpoint.py`, or download a released model |
| `PresetError: unknown preset ...` | the name is not in this file | pick one from the list in the message |
| `DensePeriodicRefused` | a periodic structure on `omol`, `omol_nodisp` or `opoly` without the periodic image sum | serve with `dense_periodic: image_sum` |
| `CuteDslVersionUnsupported` | `nvidia-cutlass-dsl` is not 4.9.x | `uv sync --extra cu13` |
| training refuses the torch version | torch is not 2.15 | `uv sync --extra cu13` |
| `DispersionUnavailable` (on the first call) | the dispersion add-back is not in this release | construct without `dispersion=` (the default `"none"`) |
| `ConstructionMismatch` | `init_from_checkpoint` got a model built for another config | use a checkpoint built for the same root |
| a config is refused when it loads | unknown `model.routes` / `training.finetune` key, or a fine-tune no export tool writes | follow the alternative the error names |
| training stops with a non-finite loss or gradient | the non-finite guard | lower the learning rate; check the new data |

## Rules for an agent

- Do not edit or overwrite a released `model.safetensors`; exports write new files.
- Do not change `uv.lock` by hand, or `NOTICE` and `.licenses/`.
- Quote numbers only with their setup (model, preset, precision class, system, device).
- Prefer the commands in `README.md`, `docs/` and `examples/` over inventing new ones; they are the tested paths.
