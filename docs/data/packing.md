# Packing

Collation (`src/chi/data/packing.py` and `adapters.py`) turns the variable-size structures yielded by `MultiToolkitDataset` into a fixed-shape `ChiBatch` ready for CuTe kernels and CUDA graphs.

## `ChiBatch` tensors

With `P = num_packs` (`fixed_num_packs` during training), `A = max_atoms_per_pack`, and `S = max_samples_per_batch`:

| Field | Shape & dtype | Padding / convention |
|---|---|---|
| `atomic_numbers` | `(P, A)` `long` | `0` on padding |
| `pos` | `(P, A, 3)` `float32` | `0.0` on padding |
| `atom_mask`, `fixed` | `(P, A)` `bool` | `atom_mask` is `True` on real atoms; `fixed` is `False` on padding |
| `sample_id`, `batch` | `(P, A)` `long` | Structure index (`-1` on padding) and pack row index `0..P-1` |
| `natoms`, `dataset_id` | `(S,)` `long` | `0` beyond kept structures |
| `sample_mask` | `(S,)` `bool` | `True` only for real, non-dropped structures |
| `cell`, `pbc` | `(S, 3, 3)` `float32`, `(S, 3)` `bool` | Identity matrix and `False` on padding |
| `charge`, `spin` | `(S,)` `float32` | Total charge and spin multiplicity (`0` on padding) |
| `targets` | `dict[str, Tensor]` | Per-task energy `(S,)` `float64`, forces `(P, A, 3)`, Voigt-6 stress `(S, 6)` (`NaN` when unlabeled, padded, or from another slot's dataset) |

Structures are placed into packs using **first-fit-decreasing (FFD)** bin packing (`_first_fit_decreasing_binpack`): sorted by atom count descending and placed into the first pack with remaining capacity `<= A`. `scatter_packed_nodes` maps `(P, A, ...)` tensors back to flat atom order via `meta["packed_to_flat_index"]`.

## Sample filtering and dropping

| Stage | Condition | Behavior |
|---|---|---|
| Reader (`sample_n`) | Index `>= sample_n` | Truncates exposed split length |
| Sampler | `natoms <= 0` or `natoms > max_atoms_per_pack` | Skipped before batching (`natoms > A` counted in `samples_filtered`) |
| `pack_batch` (train + val) | Any non-finite `positions` or `cell` entry | Dropped (`sample_mask=False`, targets `NaN`), warned once, counted in `num_samples_dropped_nonfinite` |
| `pack_batch` (train only) | Max free-atom `\|F\| > data.filters.fmax[dataset]` | Dropped, counted in `num_samples_dropped_fmax` (`50` eV/Å on `omat_*`, `20` eV/Å on `omc`/`odac` in shipped roots) |
| `pack_batch` (`fixed_num_packs` set) | FFD requires more than `fixed_num_packs` packs | Overflow packs dropped with a warning, counted in `num_samples_dropped` (validation leaves `fixed_num_packs=None` so nothing overflows) |

## Target routing and rotation augmentation

- **Target routing (`src/chi/data/adapters.py`):** `toolkit_target_routing` maps each `(property, dataset)` pair to the owning supervision slot's task name (`<slot>_energy`, `<slot>_forces`, `<slot>_stress`), filling non-owning slots with `NaN` so `isfinite` masks isolate each head's loss.
- **SO(3) augmentation (`src/chi/data/transforms.py`):** When `data.train.augment_rotation: true`, `rotation_transform` applies a uniform random proper rotation `R` (`det(R) = +1`, seeded deterministically from `(job.seed, epoch, virtual_index)`) to `positions`, `forces`, `cell` (`cell @ R.T`), and `stress` (`R @ S @ R.T`), independent of worker count or resume offset.
