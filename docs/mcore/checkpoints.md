# Checkpoints, resume, EMA, and export

Megatron-Core saves distributed training state in `torch_dist` format alongside a rank-0 EMA sidecar (`src/chi/trainers/mcore/training_features.py`). Use `scripts/export_mcore_checkpoint.py` to export an inference `.safetensors` file.

## Save directory layout

`<save>` defaults to `<run_output_dir>/checkpoints` (`training.checkpoint.save: false` disables saving):

| Path | Contents |
|---|---|
| `iter_XXXXXXX/` | Megatron `torch_dist` shards (model, distributed optimizer, scheduler, args) |
| `latest_checkpointed_iteration.txt` | Latest completed step marker |
| `ema/iter_XXXXXXX/rank_00000.pt` | Atomic fp32 EMA shadow written by rank 0 (identical across DP ranks) |
| `native_iter_XXXXXXX.safetensors` | Default output path of `scripts/export_mcore_checkpoint.py` |

`training.checkpoint.keep_last_n` (and `keep_every_n_iters`) prune older `iter_*` directories after each save while preserving `latest_checkpointed_iteration.txt` and `ema/`.

## Resume

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.mcore.pretrain \
    -c configs/chi/commonchem.yaml cluster=<name> training.checkpoint.load=<save dir>
```

- Model weights, optimizer shards, scheduler, and step counter restore from `iter_XXXXXXX/`, and EMA loads from `ema/iter_XXXXXXX/rank_00000.pt` (if the EMA sidecar is missing or mismatched, EMA reinitializes from current model parameters with a warning).
- The training stream advances by `consumed_train_samples // micro_batch_size` global batches (`resolve_epoch_offset`), plus any `data.loader.resume_skip_batches`.
- `training.hooks.resume.override_opt_param_scheduler=true` rebuilds the LR scheduler from the current config.
- If both `training.checkpoint.load` and `training.hooks.init_from_checkpoint` are set, `load` wins and `init_from_checkpoint` is ignored.
- `training.hooks.envelope_init.from` runs only at step 0 unless `force_on_resume=true`.

## EMA settings

| Key | Default | Effect |
|---|---|---|
| `training.hooks.ema.enabled` | `false` (`true` in `commonchem.yaml`) | Maintain an fp32 EMA of trainable parameters (updated from all-gathered parameters on non-skipped steps) |
| `training.hooks.ema.decay` | `null` | Required when `enabled=true` |
| `training.hooks.ema.disable_eval` | `false` | Evaluate raw training weights during validation instead of EMA weights |

## Exporting to `.safetensors`

```bash
torchrun --standalone --nproc-per-node=1 scripts/export_mcore_checkpoint.py \
    --ckpt <run checkpoint dir> --config configs/chi/commonchem.yaml \
    [--iteration N] [--out model.safetensors] [--override KEY=VALUE ...] [--raw | --ema-only]
```

| Flag | Default | Description |
|---|---|---|
| `--ckpt`, `--config` | required | Checkpoint root directory and the run's Hydra root YAML |
| `--iteration` | `latest_checkpointed_iteration.txt` | Step number to export |
| `--out` | `<ckpt>/native_iter_XXXXXXX.safetensors` | Output `.safetensors` file (also writes `distill_proj.safetensors` beside it for distilled students) |
| `--override KEY=VALUE` | none | Repeatable Hydra overrides matching model architecture changes in the run |
| `--raw` | off | Export raw `torch_dist` training weights without EMA overlay |
| `--ema-only` | off | Build from EMA sidecar tensors without loading `torch_dist` shards (mutually exclusive with `--raw`) |

`write_native` (`src/chi/export/checkpoint.py`) reloads the written `.safetensors` file and verifies bitwise tensor equality.
