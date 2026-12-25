# LoRA fine-tuning of a released model

To adapt an existing preset of a released checkpoint on your own Zarr datasets:

1. `scripts/cut_release_slot.py` (`src/chi/export/release_slot.py`) extracts a single-slot base checkpoint and writes a local Hydra root config.
2. `chi.trainers.toolkit.main` (`src/chi/finetune/finetune.py`) trains LoRA adapters on the frozen base.
3. `scripts/export_finetune_variant.py` ([](export-finetune.md)) packages the adapter into a `.safetensors` model file.

## Prerequisites

- A format-v2 release file (`<release>/model.safetensors`) with a single stacked head group.
- Sealed Zarr `train` and `val` stores ([](../data/format.md)) labeled with energy and forces (plus stress if the preset's slot predicts stress).
- Toolkit trainer (`chi.trainers.mcore` does not support `training.finetune`).
- Generated LoRA roots default to the bf16 backbone (`--precision-class default`), which pre-rounds base backbone weights to bf16 before step 1; pass `--precision-class high` to `cut_release_slot.py` to train in the high-precision class instead, or `--full` for a full-network fine-tune ([](full-finetune.md)).

## Commands

1. Cut the single-slot base and generate `configs/chi/local_*.yaml` (git-ignored):

```bash
python scripts/cut_release_slot.py <release>/model.safetensors omol <out>/omol_slot.safetensors \
    --root-name local_omol_lora --configs configs/chi \
    --train-store /path/to/train.zarr --val-store /path/to/val.zarr
```

The generated root defaults to `3000` steps, `lr=1e-4`, `save_interval=500`, `lora.rank=64`, `lora.alpha=128.0`, and `new_slot.into=<slot>`.

2. Train the adapter:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/local_omol_lora.yaml cluster=<name>
# or multi-GPU:
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main -c configs/chi/local_omol_lora.yaml cluster=<name>
```

Resume an interrupted run with `training.checkpoint.load=<run>/checkpoints`, or seed a fresh run from existing adapter weights only:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/local_omol_lora.yaml cluster=<name> \
    training.finetune.adapter_weights=<run>/checkpoints/iter_0002000 training.finetune.adapter_use_ema=true
```

3. Export to `.safetensors` (standalone merged, variant, or onto-release forms in [](export-finetune.md)):

```bash
python scripts/export_finetune_variant.py --adapter <run>/checkpoints/iter_0003000 \
    --out omol_lora.safetensors --name myomol --onto-release <release>/model.safetensors \
    --cut-preset omol --variant omol_lora --theory omega_b97m_v --preset omol-lora
```

The output is the release file with one more preset, `omol-lora`; every release preset is unchanged. A base cut from a release has no presets of its own, so `--replaces` does not apply to it.

## Key settings (`training.finetune`)

Full key list: [`configs/chi/training/default.yaml`](https://github.com/ASK-Berkeley/chi/blob/main/configs/chi/training/default.yaml). Unknown keys under `training.finetune` raise an error.

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Enable fine-tuning mode |
| `base.checkpoint` | `null` | Base `.safetensors` file (required) |
| `lora.enabled` | `false` (`true` in roots from `cut_release_slot.py`) | Attach LoRA adapters to decoder linear layers |
| `lora.rank`, `lora.alpha` | `16`, `32.0` | Adapter rank (`>= 1`) and scaling numerator (`scale = alpha / rank`) |
| `lora.targets` | `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` | Adapted decoder linear modules |
| `lora.per_target` | `null` | Optional `{target: {rank, alpha}}` overrides for entries in `lora.targets` |
| `lora.dropout` | `0.0` | Rank dropout of the merged delta, in `[0, 1)` |
| `new_slot.into` | `null` | Existing supervision group adapted by LoRA (requires `lora.enabled=true`) |
| `save_mode` | `adapter` | Saves trainable tensors + base path/SHA-256 (`full` is refused with LoRA) |
| `head_lr_mult` | `1.0` | LR multiplier on trainable head parameters |
| `adapter_weights`, `adapter_use_ema` | `null`, `true` | Warm-start trainable adapter tensors from a prior `iter_*` dir |

Base backbone weights and existing head rows stay frozen during LoRA training (to train the full network without LoRA, set `freeze_backbone=false` via `cut_release_slot.py --full`; see [](full-finetune.md)).

## Constraints and errors

| Error | Fix |
|---|---|
| `error: <reason> (presets of this file: ...)` (exit code 2) | `cut_release_slot.py` cannot take that preset from this file; pick one of the listed presets |
| `{path}: give the release checkpoint file itself (<dir>/model.safetensors)` | Pass the `.safetensors` file path to `cut_release_slot.py`, not its parent directory |
| `{path}: not a release file (format_version 2 with presets)` | Format-v1 checkpoints have no presets to cut; pass the file directly to `training.finetune.base.checkpoint` |
| `training.finetune with the CUDA-graphed force vjp ... is not supported` | Leave `model.routes.force_vjp_cuda_graph` unset (`null`) or `false` (`resolve_routes` disables it by default when `training.finetune.enabled=true`) |
| `training.finetune and training.hooks.init_from_checkpoint both set` | Unset `init_from_checkpoint`; `training.finetune.base.checkpoint` already supplies the base weights |
| `... is an adapter-only checkpoint ... export it with scripts/export_finetune_variant.py` | Use `scripts/export_finetune_variant.py` instead of `scripts/export_checkpoint.py` |
