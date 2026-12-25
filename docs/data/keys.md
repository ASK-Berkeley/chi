# Data keys

Defaults below compare code fallbacks against `configs/chi/data/mixture/{direct_pretrain,gradft}.yaml` (individual root configs override some values).

## `data.loader.*`

| Key | Mixture YAML | Description |
|---|---|---|
| `num_workers` | `${cluster.dataloader_workers}` (`8`; roots set `12`) | PyTorch `DataLoader` worker processes |
| `prefetch_factor` | `2` (roots set `4`) | Batches prefetched per worker (when `num_workers > 0`) |
| `pin_memory`, `persistent_workers` | `true`, `true` | Pin host batch memory; keep workers alive across epochs when `num_workers > 0` |
| `zarr_threads` | `4` | Per-process thread pool size in `src/chi/data/zarr_direct.py` (`<= 1` decodes inline) |
| `zarr_max_open_files` | `256` | LRU shard file-descriptor cap per `DirectArray` |
| `stream_wait_log_interval` | `0` | Log dataloader wait times every `N` batches on rank 0 (`0` = off; toolkit trainer only) |
| `resume_skip_batches` | `0` (unset) | Extra global batches skipped on resume |

## `data.packing.*`

| Key | Mixture YAML | Description |
|---|---|---|
| `max_atoms_per_rank` | `20000` (`19950` in `gradft`) | Atom budget per rank per microbatch |
| `max_atoms_per_pack` | `350` | Pack width `A`; structures with `natoms > A` are filtered out |
| `min_atoms` | `0` | Drop sampler batches below this atom total |
| `fixed_num_packs` | `null` (derived) | Defaults to `max_atoms_per_rank // max_atoms_per_pack + 1`; must equal `training.batch.micro_batch_size` |
| `max_samples_per_batch` | `null` (derived) | Defaults to `max(1, max_atoms_per_rank // max(1, min_atoms))` |
| `index_cache_dir` | `${cluster.run_dir}/sampler_index_cache` | Persistent epoch sampler index directory (`train` only; `null` builds inline) |
| `require_staged_index` | `false` | Fail instead of building inline per rank when `/dev/shm` staging fails ([](sampler.md)) |
| `val_fixed_num_packs` | unset | Dynamic validation pack count when unset (`train` or int on toolkit; Megatron-Core accepts `train` only) |

## Top-level `data.*` keys

| Key | Default | Description |
|---|---|---|
| `data.dataset_order` | required | Canonical list of dataset names (`dataset_id` = index in `sorted(dataset_order)`) |
| `data.catalog`, `data.train`, `data.val` | required | Store catalog and train/val sampling mixtures ([](configs.md)) |
| `data.canonical_cell` | `false` (`true` in roots) | Niggli-reduce 3D-periodic cells at read time (also sets `pbc_canonical_cell` on `ChiConfig`) |
| `data.filters.fmax` | unset | `{dataset: eV/Å}` max free-atom force threshold during training ([](packing.md)) |
| `data.subsample` | unset | `{frac, seed}` fixed subset sampling on training stores ([](mixture.md)) |
| `data.spin_override` | unset | `{dataset: multiplicity}` override (`>= 1`) passed to `ChiConfig` |
| `data.dataset_embedding_groups` | unset | `{dataset: group}` shared dataset embedding table ([](configs.md)) |
| `data.stats`, `data.element_refs` | interpolated | Normalizer constants and 110-element reference vectors |
