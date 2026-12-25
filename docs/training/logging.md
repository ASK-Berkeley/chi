# Logging

Both trainers share metric definitions and diagnostic plots (`src/chi/trainers/logging/`). Rank 0 writes to Weights & Biases (`wandb`) and optional JSONL files; `matplotlib` is optional (diagnostic figures are skipped with a one-time notice if absent).

## Commands

```bash
# Enable W&B
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.logging.wandb.enabled=true training.logging.wandb.project=chi training.logging.wandb.run_name=my_run

# Log per-step JSONL and offline validation curve (toolkit trainer, W&B off)
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.logging.jsonl=/path/to/steps.jsonl \
    training.logging.wandb.enabled=false training.logging.val_log.enabled=true

# Continue the same W&B run across resumes (also export WANDB_RUN_ID and WANDB_RESUME in the environment)
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster=<name> \
    training.checkpoint.load=<checkpoint dir> training.logging.wandb.resume_same_run=true
```

## Key settings

| Key | Default (`commonchem.yaml`) | Description |
|---|---|---|
| `training.logging.wandb.enabled`, `project`, `entity` | `true`, `chi`, `null` | W&B toggle and destination (rank 0 only) |
| `training.logging.wandb.run_name` | `null` | Defaults to `job.run_name`; appends `_resume@<iter>` on resume unless `resume_same_run=true` |
| `training.logging.wandb.save_dir` | `null` | Defaults to `<run_output_dir>/wandb` |
| `training.logging.wandb.checkpoint_artifacts` | `false` | Upload W&B `model` artifacts on save (Megatron-Core trainer only) |
| `training.schedule.log_interval` | `20` | Optimizer steps between training log entries |
| `training.hooks.metrics.enabled` | `true` | Compute physical train and validation metrics |
| `training.hooks.metrics.names` | `[mae, rmse]` | Supported: `mae`, `rmse`, `mse`, `per_atom_mae`, `per_atom_mse`, `cosine_similarity`, `magnitude_error` |
| `training.hooks.metrics.per_dataset`, `per_split` | `true`, `false` | Emit per-dataset (`<dataset>/<task>_<metric>`) or per-split (`<dataset>_<split>/...`) keys |
| `training.logging.cutoff_log_interval` | `2000` | Log learned cutoff/envelope scalars and `cutoffs_by_layer` plot (`0` = off; boolean flag on Megatron-Core) |
| `training.logging.eval_diagnostics` | `true` | Log net-force norms and binned error figures on validation |
| `training.logging.jsonl` | `null` | Per-step JSONL output path on rank 0 (`null` = off) |
| `training.logging.val_log.enabled`, `patience` | `false`, `0` | Offline `<save_dir>/val_curve.jsonl` + optional early-stopping patience when W&B is off (toolkit trainer) |
| `training.logging.profile_trace_step` | `100` | Step at which to capture a Chrome profiler trace artifact (`0` = off) |
| `training.hooks.distill.wandb_student_runs` | `true` | Open separate `<prefix>_<student>` W&B runs in multi-student distillation (Megatron-Core only) |

`training/default.yaml` sets `training.logging.wandb.enabled` and `training.hooks.metrics.enabled` to `false`, `training.logging.cutoff_log_interval` to `1000` and `training.schedule.log_interval` to `1`.

## Logged metric families

All series are indexed by optimizer step:

- **Training:** `train/loss`, `train/loss_<task>` (or `train/<student>/loss_<task>`), physical metrics `train/<task>_<metric>` and `train/<dataset>/<task>_<metric>`, `train/lr`, `train/grad_norm`, `train/grad_spike_skipped`, throughput (`train/atoms_per_second`, `train/samples_per_second`, `train/packing_efficiency`), and dropped-sample counters (`train/packing_samples_dropped*`). Megatron-Core additionally logs `train/loss_interval*`, `train/params_norm`, `train/num_zeros`, `train/time_*_ms`, and `train/cuda_*_gb`.
- **Validation:** `val/loss`, `val/<task>`, `val/<task>_<metric>`, `val/<dataset>/<task>_<metric>` (or `val/<dataset>_<split>/...` when `per_split=true`), and net-force conservation metrics `val/net_force_norm/<lot>` and `val/net_force_norm_per_atom/<lot>`.
- **Geometry envelopes & figures:** `cutoff/layer_<i>`, `envelope_alpha/layer_<i>`, `envelope_beta/layer_<i>`, `cutoff/disp_embedding`, plus `matplotlib` figures `cutoffs_by_layer`, `eval_net_force_per_atom`, and binned error plots `eval_err_vs_{natoms,diameter,charge,spin,cell_volume}`.

## Startup stages (`[chi startup]`)

Rank 0 logs elapsed time for each initialization stage (`src/chi/startup.py`, `src/chi/trainers/toolkit/hooks/first_step.py`), finishing with `start-up done in <seconds> s since the trainer started`:

| Stage | Logged details |
|---|---|
| `model build` | Network construction and parameter count |
| `checkpoint load` | Warm-start or resume restore (toolkit trainer) |
| `fine-tune setup` | Base checkpoint load and LoRA / `new_slot` attachment |
| `teacher load` | Distillation teacher initialization |
| `sampler index` | Epoch-index cache hit (`loading from cache <path>`) or build reason (differing cache-key or store metadata fields), followed by batch count and staged `/dev/shm` size |
| `first step` | Total step-1 time split into lazy inner stages (such as an uncached sampler index build), `torch.compile` time, and CuTe kernel / CUDA-graph compilation |

Cold CuTe and Inductor compilation on step 1 (repeated on each new node unless `compile_cache_dir` is shared) can take several minutes, during which stalled ranks periodically log their active stage. If compilation approaches the NCCL watchdog (`training.toolkit.pg_timeout_min`, default `90`), raise `pg_timeout_min` and pre-build the sampler index on a CPU node (`scripts/build_sampler_index.py`; see [](../data/sampler.md)).
