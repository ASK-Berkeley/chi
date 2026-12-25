# Config files and the command line

## Directory layout

```text
configs/chi/
  commonchem.yaml                         direct pre-training root
  commonchem_gradft.yaml                  gradient fine-tuning root
  commonchem_gradft_high_precision.yaml   high-precision gradient fine-tuning root (inherits commonchem_gradft)
  commonchem_distill_base.yaml            online distillation base (small, mid, large)
  commonchem_distill_{large,small_mid}.yaml
  commonchem_distill_{large,small_mid}_grad.yaml
  onpolicy_distill.yaml                   on-policy single-system distillation root (used by specialize_student.py)
  cluster/example.yaml
  data/catalog/{direct_pretrain,gradft}.yaml
  data/mixture/{direct_pretrain,gradft}.yaml
  data/stats/commonchemfull_f50_nod3.yaml
  data/element_refs/commonchemfull_nod3.yaml
  data/embedding_groups/commonchemfull.yaml
  envelope_init/envelope_100k.json        JSON file read via training.hooks.envelope_init.from
  model/1.5B_list_gated.yaml
  recipe/lora_r2scan_matpes.yaml          MatPES r2SCAN LoRA + new_slot overlay (+recipe=lora_r2scan_matpes)
  release_slot/reset_dataset_maps.yaml    clears inherited dataset maps in roots cut by cut_release_slot.py
  supervision/commonchemfull_efs_{direct_pretrain,grad}.yaml
  training/{default,gradft}.yaml
```

## Root configs

```{table}
:class: cw-37-29-34

| Root | Inherits / groups | Summary |
|---|---|---|
| `commonchem.yaml` | `training: default`, `model: 1.5B_list_gated`, `data/{catalog,mixture}: direct_pretrain`, `supervision: ..._direct_pretrain` | 1.5B direct-head pre-training with `bf16_backbone: true` (toolkit or Megatron-Core) |
| `commonchem_gradft.yaml` | `training: gradft`, `data/{catalog,mixture}: gradft`, `supervision: ..._grad` | Gradient fine-tuning (`direct_forces: false`, `19,950` atoms/rank, toolkit) |
| `commonchem_gradft_high_precision.yaml` | `commonchem_gradft` | High-precision gradient fine-tuning (`kernel_precision: six_term`, `linear_gemm_impl: bf16w`, `bf16_backbone: false`, `20k` steps) |
| `commonchem_distill_base.yaml` | `training: default`, `data/{catalog,mixture}: gradft`, `supervision: ..._direct_pretrain` | Online hidden-state distillation base defining `small`, `mid`, and `large` direct-head students |
| `commonchem_distill_{large,small_mid}.yaml` | `commonchem_distill_base` | Direct distillation for `large` (`lr=7e-4`) or `small` + `mid` (`lr=1e-3`) |
| `commonchem_distill_{large,small_mid}_grad.yaml` | `commonchem_distill_{large,small_mid}` + `supervision: ..._grad` | Gradient distillation (`direct_forces: false`, frozen envelope, toolkit) |
| `onpolicy_distill.yaml` | `local_student` (the student root `specialize_student.py` writes) | Single-system on-policy MD distillation ([](../training/on-policy-distillation.md)) |
```

## Group directories

```{table}
:class: cw-18-14-68

| Directory | `@package` | Contents |
|---|---|---|
| `cluster/` | `cluster` | Site-specific dataset and output paths ([](#cluster-files-and-site-paths)) |
| `model/` | `model` | Network dimensions, cutoffs, neighbor-list capacities, kernel precision, and `routes` |
| `training/` | `training` | Batching, schedule, optimizer, precision, checkpoints, `finetune`, `distill`, hooks, logging, and trainer blocks |
| `data/catalog/`, `data/mixture/`, `data/stats/`, `data/element_refs/`, `data/embedding_groups/` | `data.*` | Store paths, sampling ratios, normalizer constants, 110-element reference vectors, and shared dataset embeddings ([](../data/configs.md)) |
| `supervision/` | `supervision` | Output head slots, task names, loss functions, normalizers, and element references ([](../data/configs.md)) |
| `recipe/`, `release_slot/` | `_global_` | Reusable task overlays (`+recipe=...`) and dataset-map resets for `cut_release_slot.py` roots |
```

## Composition rules

- Both trainers take `-c <root.yaml>` and call Hydra's `initialize_config_dir` + `compose` (without `@hydra.main`, so Hydra never changes the working directory or Python logging).
- Each group file begins with `# @package <path>` (`cluster`, `model`, `training`, `supervision`, `data`, `data.catalog`, `data.stats`, `data.element_refs`, or `_global_`) to mount its keys into the composed tree.
- Root `defaults:` lists end with `_self_` so keys in the root file override group defaults. Child roots can swap an inherited group with `- override /supervision: commonchemfull_efs_grad`.
- Hydra merges dicts recursively and **replaces lists wholesale** (for example, `commonchem_distill_large.yaml` replaces the 3-entry `distill.students` list from `commonchem_distill_base.yaml`, whereas `release_slot/reset_dataset_maps.yaml` clears inherited dict entries explicitly because `{}` merges as a no-op).
- After composition, `build_resolved_config` (`src/chi/config/runconfig.py`) resolves `${...}` interpolations and derives batch and packing dimensions ([](run-to-model.md)).

## Cluster files and site paths

`configs/chi/cluster/example.yaml` defines the site-specific paths required by every training run:

```{table}
:class: cw-28-24-48

| Key | Default | Description |
|---|---|---|
| `cluster.data_path_full` | `null` | Root directory of the Zarr dataset stores (`${cluster.data_path_full}/<store>` in `data/catalog/*.yaml`). Required. |
| `cluster.run_dir` | `null` | Root directory for run outputs (`<run_dir>/<job.run_name>/<job.timestamp_id>`), checkpoints, W&B logs, and `${cluster.run_dir}/sampler_index_cache`. Required. |
| `cluster.sampler_index_root` | `/dev/shm/sampler_index` | Node-local staging directory for shared epoch sampler indices ([](../data/sampler.md)). Point this at local NVMe if `/dev/shm` is too small. |
| `cluster.dataloader_workers` | `8` | Default interpolated into `data.loader.num_workers` by `data/mixture/*.yaml` (most root configs override `num_workers` directly to `12`). |
| `cluster.data_path` | `${cluster.data_path_full}` | Unused alias kept for backwards compatibility. |
```

### Setup

Copy `configs/chi/cluster/example.yaml` to `configs/chi/cluster/local_<name>.yaml` (`configs/chi/cluster/local*.yaml` is git-ignored), set `data_path_full` and `run_dir`, and select it with `cluster=local_<name>`, or pass both keys directly on the command line:

```bash
chi -c configs/chi/commonchem.yaml cluster.data_path_full=/data/zarr cluster.run_dir=/scratch/runs
```

`check_site_paths` (`src/chi/config/runconfig.py`) runs at startup in both trainers and aborts if either `data_path_full` or `run_dir` is `null` or empty.

## Command line

### Entry points

```bash
# Toolkit trainer (1 GPU or torchrun multi-GPU)
chi -c configs/chi/<name>.yaml [hydra overrides...]
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main -c configs/chi/<name>.yaml [hydra overrides...]

# Megatron-Core trainer (torchrun required)
torchrun --standalone --nproc-per-node=8 -m chi.trainers.mcore.pretrain -c configs/chi/commonchem.yaml [hydra overrides...]
```

Both entry points check PyTorch `2.15.x` (`check_torch_version`), parse `-c` / `--config` with `argparse.parse_known_args`, mount `Path(config).parent` as the Hydra config directory, and pass all remaining arguments straight to `hydra.compose(overrides=...)`.

For Megatron-Core's translation from Hydra keys to Megatron `pretrain()` flags (`to_megatron_argv`), see [](../mcore/config.md). For standalone scripts in `scripts/` and `examples/`, run `python <script> --help`.

### Common Hydra override patterns

```{table}
:class: cw-28-36-36

| Pattern | Example | Purpose |
|---|---|---|
| Set a key | `training.optimizer.lr=3.0e-4` | Override an existing scalar |
| Select a config group | `cluster=<name>` | Load `configs/chi/cluster/<name>.yaml` |
| Clear a key | `training.schedule.train_samples=null` | Required when switching a sample-scheduled root to `train_iters` |
| Add a key the root leaves unset (`+`) | `'+training.finetune.new_slot.stats={ds1:{mean:0.0,std:1.0}}'` | Fails if the key already exists; `++` adds or overrides |
| Add an absent key (`++`) | `++training.checkpoint.save_before_wall_s=420` | Insert or override a key not declared in the root |
| Inline list or dict | `'training.finetune.new_slot.datasets=[ds1,ds2]'` | Quote brackets/braces so the shell does not expand them |
| Override a dataset store | `data.catalog.omol_biomolecules.splits.train.src=/path/train.zarr` | Point a split at a custom Zarr store |
```

### Strict key namespaces

Most sections pass through OmegaConf, but four subtrees reject unknown keys at startup:

- `model.routes` (`ROUTE_BACKENDS`, `ROUTE_MODES`, and `ROUTE_FLAGS` in `src/chi/config/runconfig.py`)
- `training.toolkit` (`sharding`, `ddp_bucket_cap_mb`, `compile_cache_dir`, `pg_timeout_min`, `enable_cudnn_sdp`)
- `training.finetune` (`FINETUNE_KEYS` in `src/chi/config/runconfig.py`)
- `training.hooks.distill` and `training.distill.on_policy` (`src/chi/distill/` and `src/chi/trainers/mcore/distill.py`)
