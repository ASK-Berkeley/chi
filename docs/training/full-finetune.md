# Full fine-tuning of a released model

Full fine-tuning (`training.finetune.freeze_backbone=false`) updates the entire network starting from a single preset cut out of a released checkpoint (`scripts/cut_release_slot.py --full`), then exports a standalone single-preset `.safetensors` file (`scripts/export_finetune_variant.py`).

## Prerequisites

- A format-v2 release file (`<release>/model.safetensors`) and sealed Zarr `train` and `val` stores ([](../data/format.md)).
- Toolkit trainer (`chi.trainers.mcore` does not support `training.finetune`).

## Commands

1. Cut a 1-slot base checkpoint and generate `configs/chi/local_<name>.yaml` (`src/chi/export/release_slot.py`):

```bash
python scripts/cut_release_slot.py <release>/model.safetensors <preset> <out>/base.safetensors \
    --full --root-name local_<name> --train-store <train zarr> --val-store <val zarr>
```

2. Train with the generated root (sets a lower default LR than LoRA; tune to your dataset):

```bash
python -m chi.trainers.toolkit.main -c configs/chi/local_<name>.yaml cluster=<name>
```

3. Export a standalone single-preset model (`src/chi/export/finetune_variant.py`):

```bash
python scripts/export_finetune_variant.py --adapter <run dir>/iter_<N> --out <file>.safetensors --name <name>
```

The exported checkpoint keeps the release's size tag in `model_id` and serves one preset (defaulting to the cut preset's name unless `--preset` is passed). To introduce a new level of theory instead of adapting the existing slot, configure `training.finetune.new_slot` as in [](new-theory.md) and pass `--theory` at export time.

## Precision

`cut_release_slot.py --full` defaults to the high-precision class (`bf16_backbone=false`, `six_term` / `bf16w`) so step 0 matches the release weights without rounding. Passing `--precision-class default` switches to `bf16_backbone=true`, which pre-rounds backbone weights to bf16 before step 1 and logs a startup warning (the default behavior for LoRA cuts; see [](lora.md)).

## Errors

| Error | Cause and fix |
|---|---|
| `training.finetune.freeze_backbone=false with training.finetune.lora: ...` | Full fine-tuning and LoRA are mutually exclusive; set `lora.enabled=false` or `freeze_backbone=true` |
| `training.finetune.freeze_backbone=false needs training.finetune.save_mode=adapter` | Keep `save_mode: adapter` (records the base checkpoint metadata used by `export_finetune_variant.py`) |
| `a full fine-tune serves one preset: at most one --preset <name>` | Pass at most one `--preset` flag |
| `a full fine-tune exports a standalone file: --variant / --replaces do not apply` | Omit `--variant`, `--replaces`, and `--onto-release` |
