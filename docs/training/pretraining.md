# Pre-training

Direct-head pre-training runs from `configs/chi/commonchem.yaml` on either the toolkit trainer (`src/chi/trainers/toolkit/main.py`, console script `chi`) or the Megatron-Core trainer (`src/chi/trainers/mcore/pretrain.py`).

## Prerequisites

- Environment synced with `uv sync` (`uv sync --extra mcore` for Megatron-Core; `matplotlib` is optional for diagnostic plots).
- `cluster.data_path_full` and `cluster.run_dir` configured ([](data.md)), with the Zarr stores referenced by `configs/chi/data/catalog/direct_pretrain.yaml`.
- Pre-built sampler index (`scripts/build_sampler_index.py`; see [](../data/sampler.md)) so step 1 loads directly from cache.

## Commands

Single GPU (toolkit trainer):

```bash
chi -c configs/chi/commonchem.yaml cluster=<name>
# equivalent: python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name>
```

Single node, 8 GPUs (toolkit trainer):

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name>
```

Any argument after `-c <root>` is forwarded to Hydra as an override. For example, switching from sample-based to step-based stopping with ZeRO-1 optimizer sharding:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.toolkit.sharding=zero1 training.schedule.train_samples=null training.schedule.train_iters=1000
```

Resume, override the LR schedule on resume, or run validation only ([](resume.md)):

```bash
# Resume
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.checkpoint.load=<checkpoint dir>

# Resume with updated LR schedule
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.checkpoint.load=<checkpoint dir> training.optimizer.lr=3.0e-4 \
    training.hooks.resume.override_opt_param_scheduler=true

# Validation pass only
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.checkpoint.load=<checkpoint dir> training.schedule.eval_only=true
```

Megatron-Core trainer (requires `torchrun`; data-parallel only, ignores `training.toolkit.*`, and does not support `training.finetune`):

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.mcore.pretrain -c configs/chi/commonchem.yaml cluster=<name>
```

## Common config keys

Full key list: [`configs/chi/training/default.yaml`](https://github.com/ASK-Berkeley/chi/blob/main/configs/chi/training/default.yaml).

| Key | Default (`commonchem.yaml`) | Description |
|---|---|---|
| `cluster` | `example` | Cluster config under `configs/chi/cluster/` |
| `job.run_name` | `commonchem` | Output directory is `<cluster.run_dir>/<run_name>/<timestamp_id>` |
| `training.schedule.train_samples` | `3712000000` | Sample budget (set either `train_samples` or `train_iters`, with the other `null`) |
| `training.schedule.train_iters` | `null` | Optimizer step budget |
| `training.schedule.eval_interval` | `2000` | Optimizer steps between validation passes |
| `training.optimizer.lr`, `min_lr` | `5.0e-4`, `1.0e-5` | Peak and floor learning rates |
| `training.checkpoint.load`, `save_interval` | `null`, `2000` | Resume directory and checkpoint frequency (steps) |
| `training.toolkit.sharding` | `ddp` | `ddp` or `zero1` (partitions optimizer state; toolkit trainer only) |
| `training.toolkit.compile_cache_dir` | `null` | Persistent `torch.compile` cache across jobs (toolkit trainer only) |
| `training.batch.num_microbatches` | `1` | Gradient accumulation steps (`> 1` disables the direct-step CUDA graph) |
| `data.packing.max_atoms_per_rank` | `20000` | Atom budget per rank per microbatch |
| `model.routes.bf16_backbone` | `true` | bf16 projections/MLP with fp32 residual stream and fp32 master weights ([](model-routes.md)) |
| `training.precision.tf32` | `false` | TF32 matmuls (forbidden in high-precision configs) |
| `training.hooks.ema.enabled`, `decay` | `true`, `0.999` | fp32 parameter EMA |
| `training.hooks.grad_spike_skip.enabled` | `true` | Skips steps with gradient/loss spikes; aborts after `max_consecutive` (`30`) skips |
| `training.hooks.init_from_checkpoint` | `null` | Warm-start weights from an exported `.safetensors` file (ignored if `checkpoint.load` is set) |

## Common pitfalls

Full config validation messages are cataloged in [](../configuration/refusals.md).

| Error / symptom | Fix |
|---|---|
| `training.schedule sets both train_iters=... and train_samples=...` | `commonchem.yaml` sets `train_samples`; pass `training.schedule.train_samples=null` when overriding `train_iters` |
| `<knob>=<n> is not a multiple of the global batch <g>` | Sample-based schedule counts (`train_samples`, `lr_warmup_samples`, `lr_decay_samples`) must be divisible by `global_batch_size` (`fixed_num_packs * world_size * num_microbatches`) |
| `sample-based LR schedule selected ..., but lr_warmup_iters is also set` | Do not mix `*_iters` and `*_samples` schedule keys; null out the unused family |
| `Capped validation (full_validation=false ...) reads only the unshuffled head of the first val mixture entry` | Set `training.schedule.full_validation=true` when `data.val.sampling.entries` has multiple datasets |
| `Checkpoint was saved at DP world size N but this run has M` | Toolkit checkpoints must resume at the same data-parallel world size (and `sharding=zero1` if saved with ZeRO-1 slices) |
| `Training stopped due to consecutive spikes` / `non-finite predictions` | Inspect learning rate, data filters (`data.filters.fmax`), or kernel routes |
