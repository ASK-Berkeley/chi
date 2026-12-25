# Checkpoints and export

Training checkpoints store full optimizer and RNG state to resume runs (`state.pt` on the toolkit trainer, `torch_dist` on Megatron-Core). Inference requires exporting a training checkpoint to a native `.safetensors` file (`src/chi/export/checkpoint.py`).

Adapter-only checkpoints from `training.finetune` runs are exported with `scripts/export_finetune_variant.py` instead ([](training/export-finetune.md)).

## Exporting to `.safetensors`

**Toolkit trainer (`scripts/export_checkpoint.py`):** exports EMA weights by default (`--weights raw` exports raw weights; `--verify` reloads and checks outputs):

```bash
python scripts/export_checkpoint.py --ckpt <run checkpoint dir | iter_XXXXXXX> --out model.safetensors --verify
```

Multi-student distillation checkpoints write `<out>/<student>/model.safetensors`, `<out>/<student>/distill_proj.safetensors`, and `<out>/students.json`.

**Megatron-Core trainer (`scripts/export_mcore_checkpoint.py`, single GPU):**

```bash
torchrun --standalone --nproc-per-node=1 scripts/export_mcore_checkpoint.py \
    --ckpt <run checkpoint dir> --config configs/chi/commonchem.yaml \
    [--iteration N] [--out model.safetensors] [--override KEY=VALUE ...] [--raw | --ema-only]
```

`--iteration` defaults to `latest_checkpointed_iteration.txt`, and `--out` defaults to `<ckpt>/native_iter_XXXXXXX.safetensors`. Details: [](mcore/checkpoints.md).

## Loading for inference, warm start, or resume

```python
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", device="cuda")
```

```bash
# Full resume (restores weights, Adam state, schedule, EMA, RNG, and stream offset)
python -m chi.trainers.toolkit.main -c configs/chi/<root>.yaml cluster=<name> \
    training.checkpoint.load=<run checkpoint dir>

# Warm start (loads network weights from .safetensors; resets optimizer, schedule, and counters)
python -m chi.trainers.toolkit.main -c configs/chi/<root>.yaml cluster=<name> \
    training.hooks.init_from_checkpoint=model.safetensors
```

Detailed toolkit resume behavior and config keys are in [](training/resume.md).

## Common export errors

| Error | Cause and fix |
|---|---|
| `<iter dir> holds no state.pt: not a toolkit checkpoint` | Pass the toolkit checkpoint root (containing `latest_checkpointed_iteration.txt`) or a specific `iter_XXXXXXX` directory |
| `<dir> is a checkpoint of the other trainer (common.pt / metadata.json)` | Megatron `torch_dist` directory passed to toolkit export/resume; use `scripts/export_mcore_checkpoint.py` |
| `<where> has no EMA shadow ... export it with weights='raw'` | Run had `training.hooks.ema.enabled=false`; pass `--weights raw` |
| `<iter dir> is an adapter-only checkpoint ...` | Checkpoint came from `training.finetune`; export with `scripts/export_finetune_variant.py` |
| `--raw and --ema-only exclude each other` | Pass at most one of `--raw` or `--ema-only` to `export_mcore_checkpoint.py` |
| `init_from_checkpoint=<path>: the checkpoint is built for ...` | Exported `.safetensors` architecture or head slots do not match the target config root ([](training/gradient.md)) |
