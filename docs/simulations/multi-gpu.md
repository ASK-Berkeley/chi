# Multi-GPU domain decomposition

`nvalchemi_models.models.chi.domain_decomposition` splits a single large structure across multiple GPUs over NCCL (`examples/dd.py`). Structures that fit on a single GPU are handled automatically by `ChiPotential` without `torchrun` ([single points](single-points.md)).

```bash
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint model.safetensors                         # NaCl, 512 atoms
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint model.safetensors --system si --repeat 8  # Si, 4096 atoms
```

## Python API

```python
import torch.distributed as dist
from nvalchemi_models.models.chi.domain_decomposition import load_domain_predictor

dist.init_process_group("nccl")  # one process per GPU under torchrun
predictor = load_domain_predictor(potential.model.potential, high_precision=True, device=device)
result = predictor.predict(owned_pos, owned_z, n_total, cell, pbc, dataset_id, want_stress=True)
```

`result` (`DomainResult`) contains the total system `energy` (`float64`, eV, identical on all ranks), `forces` (`eV/Å`) and global atom indices `gids` for the rank's owned atoms, and Voigt-6 `stress` (`eV/Å³` or `None`).

- Global atom indices are partitioned into contiguous blocks of 128-atom tiles (`owned_block` in `examples/dd.py`). Each rank passes its owned slice in ascending global ID order; `cell`, `pbc`, and `dataset_id` must match across ranks.
- `examples/dd.py` spatially sorts atoms along a 3D Morton curve before partitioning to keep halo exchanges compact; predictions do not depend on atom ordering.
- Pass `--no-reference` to `examples/dd.py` when the full structure does not fit on one GPU for parity comparison, and `--open` for non-periodic molecular presets.
- LoRA variant presets (`omol`, `omol_nodisp`, `r2scan-matpes`, `r2scan-mad`) are supported; composition-routed `+U` presets (`omat-pbe-u`, `salex-pbe-u`) are not (pass the underlying PBE or PBE+U dataset directly).
- Calling single-GPU `ChiPotential.predict` above `131,072` atoms from inside a multi-rank process group raises `LargeSystemRefused` (`process_group`); use `load_domain_predictor` (`examples/dd.py`) instead.

## System size

- Single-GPU `ChiPotential` scales up to GPU/host memory limits and raises `LargeSystemRefused` when exceeded ([single points](single-points.md)).
- On conservative (gradient) models, each rank owns at most `131,072` atoms by default (`max_atoms_per_rank_gradient`), giving `N × 131,072` atoms across `N` GPUs; exceeding that limit raises `AtomsPerRankRefused` with the minimum rank count required.

## Requirements

- One process per GPU under `torchrun`, with NCCL and the CuTe kernels (no PyTorch fallback).
- Blackwell (`sm_100`, `sm_103`), Hopper (`sm_90`), or Ampere (`sm_80`) GPUs; tested on Blackwell and Hopper.
- At least one 128-atom tile per rank: `N > 128 * (world - 1)`.
- Stress requires a 3D-periodic cell and a model with a stress output.

Domain-decomposition exceptions are cataloged in [](errors.md); buffer sizes and memory fractions can be tuned via `DomainDecompositionOptions`.
