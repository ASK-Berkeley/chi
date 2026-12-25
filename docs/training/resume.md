# Resuming a training run

The toolkit trainer (`src/chi/trainers/toolkit/`) writes checkpoints under `<save>/iter_<step>/state.pt` and resumes when `training.checkpoint.load=<save>` is set. For Megatron-Core checkpointing and resume, see [](../mcore/checkpoints.md).

## Commands

```bash
# Save periodically
python -m chi.trainers.toolkit.main -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.checkpoint.save=<save_dir> training.checkpoint.save_interval=2000

# Resume from latest_checkpointed_iteration.txt
python -m chi.trainers.toolkit.main -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.checkpoint.save=<save_dir> training.checkpoint.load=<save_dir>

# Resume with rebuilt LR schedule (or scale LR via lr_discount_factor)
python -m chi.trainers.toolkit.main -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.checkpoint.load=<save_dir> training.hooks.resume.override_opt_param_scheduler=true

# Slurm preemptible segment: save 420 s before wall-time limit and exit 0
python -m chi.trainers.toolkit.main -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.checkpoint.save=<save_dir> training.checkpoint.load=<save_dir> \
    training.checkpoint.save_before_wall_s=420

# Validation only at the restored step
python -m chi.trainers.toolkit.main -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.checkpoint.load=<save_dir> training.schedule.eval_only=true
```

To initialize weights from an exported `.safetensors` checkpoint with fresh optimizer, scheduler, EMA, and step counters (warm start), use `training.hooks.init_from_checkpoint=<path>` instead of `load`.

## Checkpoint layout

```text
<save>/latest_checkpointed_iteration.txt      # written last after a completed save
<save>/iter_0001000/state.pt                  # model, loss, EMA, scheduler, RNG, counters, chi_config
<save>/iter_0001000/optim_rank00000.pt        # per-rank Adam shards when sharding=zero1 and zero1_slices=true
```

`<save>` defaults to `<run_output_dir>/checkpoints` when `training.checkpoint.save` is `null`.

## Resume rules

- **World size:** Toolkit checkpoints must resume at the exact data-parallel world size (`dp_world_size`) that saved them, both for ZeRO-1 rank shards and for exact train-stream offset recovery (`batch_count * dp_world_size`).
- **Replicas:** data-parallel replicas stay bitwise equal, and a checkpoint holds rank 0's state.
- **Optimizer and schedule:** Adam moments migrate across parameter-group reorderings by parameter name, but adding or removing parameters raises an error. Weight decay must match the checkpoint unless `override_opt_param_scheduler=true` (`LambdaLR` schedules only). `lr_discount_factor` multiplies restored learning rates after loading.
- **Data offset:** `data.loader.resume_skip_batches` skips an extra `N` global batches on that resume segment (useful after a bad batch).

## Key settings

| Key | Default (`default.yaml` / `gradft.yaml`) | Description |
|---|---|---|
| `training.checkpoint.save`, `load` | `null`, `null` | Save and resume directories |
| `training.checkpoint.save_interval` | `1000` / `2000` | Steps between saves (`0` disables checkpointing) |
| `training.checkpoint.save_before_wall_s` | unset / `420` | Seconds before Slurm wall limit to save and exit `0` (requires `save_interval > 0`) |
| `training.checkpoint.keep_last_n` | `null` / `5` | Retain newest `N` `iter_*` directories (`null` keeps all; marker iteration is never pruned) |
| `training.checkpoint.keep_every_n_iters` | `null` / `100000` | Milestone interval preserved alongside `keep_last_n` |
| `training.checkpoint.zero1_slices` | `true` | Save per-rank `optim_rank*.pt` files under `zero1` (`false` consolidates into `state.pt`, which also resumes under another `training.toolkit.sharding`) |
| `training.hooks.resume.override_opt_param_scheduler` | `false` / `true` | Rebuild LR scheduler and weight decay from current config |
| `training.hooks.resume.lr_discount_factor` | `1.0` | Post-restore multiplier on group and base learning rates |
| `training.hooks.init_from_checkpoint` | `null` | Weights-only warm start from `.safetensors` (ignored when `load` is also set) |

## Common pitfalls

| Error | Cause and fix |
|---|---|
| `No latest_checkpointed_iteration.txt under <load>` | Point `training.checkpoint.load` at the checkpoint root directory (not `iter_XXXXXXX`) |
| `<dir> is a checkpoint of the other trainer ...` / `refusing to save ...` | Directory contains Megatron `torch_dist` checkpoints; export Megatron runs with `scripts/export_mcore_checkpoint.py` and warm-start via `init_from_checkpoint` |
| `Checkpoint was saved at DP world size <saved> but this run has <now>` | Launch at the saved world size (and pass `training.toolkit.sharding=zero1` for ZeRO-1 slice checkpoints) |
| `weight decay at resume: the checkpoint's ... group has weight_decay=<a>, the config <b>` | Match the saved weight decay or pass `training.hooks.resume.override_opt_param_scheduler=true` |
| `strict optimizer restore: ...` | Model architecture or trainable parameter set changed since the checkpoint was written |
