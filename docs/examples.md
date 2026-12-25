# Examples

Runnable scripts in `examples/` load an exported `model.safetensors` checkpoint in high precision (`high_precision=True`) and print a single `RESULT ...` line on completion. Each script prints its flags with `--help`.

## Geometry relaxation (`examples/relax.py`)

```bash
python examples/relax.py --checkpoint chi-0-50m-cons/model.safetensors   # 63-atom Si vacancy (omat-pbe), ASE FIRE
python examples/relax.py --checkpoint ... --system ethanol               # rattled ethanol (omol)
python examples/relax.py --checkpoint ... --relax-cell                   # positions + cell (ASE FrechetCellFilter)
python examples/relax.py --checkpoint ... --driver toolkit               # GPU FIRE via nvalchemi.dynamics
```

Exits `0` when `max |F| <= --fmax` (default `0.01` eV/Å). Details: [](simulations/relaxation.md).

## Constant-energy MD (`examples/md_nve.py`)

```bash
python examples/md_nve.py --checkpoint ...                               # 64-atom Si, 300 K, dt=0.5 fs, toolkit NVE
python examples/md_nve.py --checkpoint ... --driver ase --steps 1000     # ASE VelocityVerlet
python examples/md_nve.py --checkpoint ... --system ethanol
```

Initializes Maxwell-Boltzmann velocities with center-of-mass motion removed and reports total-energy drift in `eV/atom/ps`. Details: [](simulations/md.md).

## Multi-GPU domain decomposition (`examples/dd.py`)

```bash
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint ...                         # NaCl, 512 atoms
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint ... --system si --repeat 8  # Si, 4096 atoms
```

Sorts atoms along a 3D Morton curve, partitions 128-atom tiles across NCCL ranks, and checks energy, force, and stress parity against a single-GPU evaluation on rank 0 (pass `--no-reference` when the system exceeds single-GPU memory). Details: [](simulations/multi-gpu.md).
