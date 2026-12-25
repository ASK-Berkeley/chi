# Exporting a fine-tune

`scripts/export_finetune_variant.py` (`src/chi/export/finetune_variant.py`) converts an adapter-only checkpoint (`iter_*/state.pt` from a `training.finetune` run) into an inference `.safetensors` checkpoint on CPU, then reloads and verifies every tensor.

## Export modes

1. **Variant checkpoint (default, neither `--merged` nor `--onto-release`):** keeps base weights intact and stores the new head slot and/or LoRA tensors under `variants[<variant>]`, adding new preset entries. Works for LoRA, head-only `new_slot`, or both. `--replaces` names a preset of the base, so it needs a base file with presets; a run on a base cut by `cut_release_slot.py` exports with `--onto-release` or `--merged` instead.

```bash
# New slot (with or without LoRA)
python scripts/export_finetune_variant.py --adapter <run>/iter_0002000 \
    --out r2scan.safetensors --name myr2scan \
    --variant r2scan_lora --theory r2scan \
    --preset r2scan-matpes:matpes_r2scan,mpaloe --preset r2scan-mad:mad_r2scan

# LoRA on datasets the base already serves (new_slot.into); the base must carry presets (a release file, not a cut)
python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 \
    --out omol_lora.safetensors --name myomol \
    --variant omol_lora --theory omega_b97m_v --replaces omol --preset omol-lora
```

2. **Merged standalone (`--merged`, LoRA required):** folds the LoRA delta directly into the base linear weights and writes a standalone single-preset file. A run with a new slot exports as that slot's preset: pass `--preset <name>` and `--theory`.

```bash
python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 \
    --out tuned.safetensors --merged --name mytuned \
    --preset omol-ft --preset-like <release>/model.safetensors:omol
```

3. **Appended onto a full release (`--onto-release`, LoRA from `cut_release_slot.py` required):** copies the full multi-preset release checkpoint, verifies that the adapter's base matches `--cut-preset` of that release, and registers the adapter as an additional variant preset while verifying that all existing tensors, presets, and variants remain bit-identical (if `--cut-preset` was itself a LoRA variant, the two adapters are composed):

- Adapting the cut preset's own datasets (`new_slot.into`) clones the cut preset's slot, datasets, embedding group, and domain (`--theory` defaults to the cut preset's).
- Adding a new slot (`training.finetune.new_slot`, at most one per variant; see [](new-theory.md)) appends its head rows, datasets, and embedding group to the release, copying domain and charge/spin settings from the cut preset (`--theory` required).

```bash
python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 \
    --out release_plus.safetensors --name mychi \
    --onto-release <release>/model.safetensors --cut-preset omol --variant omol_ft --preset omol-ft
```

4. **Full fine-tune (no mode flag):** checkpoints from `cut_release_slot.py --full` (`freeze_backbone=false`) export as a standalone single-preset file of the updated network ([](full-finetune.md)). `--preset` and `--preset-like` default to the cut preset (or the new slot's name, which requires `--theory`).

```bash
python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 --out tuned.safetensors --name mytuned
```

Pass `--weights raw` to any mode if the training run disabled EMA (`--weights ema` is the default).

## Main CLI flags

Full flag list: `python scripts/export_finetune_variant.py --help`.

| Flag | Default | Description |
|---|---|---|
| `--adapter` | required | Path to `iter_XXXXXXX` directory or `state.pt` |
| `--out` | required | Output `.safetensors` path |
| `--name`, `--version`, `--size` | `--name` required | Builds `<name>-<version>-<size>-<cons\|direct>` (must differ from the base release's `model_id`) |
| `--base` | recorded base path | Override path to the base `.safetensors` file (SHA-256 must still match the training record) |
| `--variant` | none | Variant key (required for default variant and `--onto-release` modes) |
| `--theory` | none | Level-of-theory label (required for default variant mode and for a full fine-tune of a new slot) |
| `--preset` | none | `name` or `name:ds1,ds2` (repeatable; one per embedding group when a new slot spans multiple groups) |
| `--replaces` | none | Base preset replaced by a `new_slot.into` LoRA variant |
| `--domain`, `--charge-spin` | `periodic`, off | Metadata for new-slot presets (`periodic` \| `molecule`, and whether charge/spin inputs are accepted) |
| `--merged`, `--preset-like` | off, none | Fold LoRA into weights; `--preset-like <release.safetensors>:<preset>` copies preset metadata |
| `--onto-release`, `--cut-preset` | none, none | Append a LoRA adapter trained on a `cut_release_slot.py` base back onto the full release file; both are required together with `--variant` and one `--preset` |
| `--weights` | `ema` | `ema` or `raw` |

## Common pitfalls

| Error | Cause and fix |
|---|---|
| `model_id '...' is the base release's` | Choose a distinct `--name` (matching `[a-z][a-z0-9]*`) or `--version` |
| `base checkpoint ... is not the file the adapter was trained on (sha256 differs)` | Pass the exact base `.safetensors` file used during training |
| `the run trained no LoRA adapter ...` | `--merged` and `--onto-release` fold LoRA adapters; export head-only `new_slot` runs in the default variant mode |
| `the run adds datasets ... to a base slot (a riding variant): not exported here` | Train new datasets in their own `new_slot` rather than via `new_slot.into` |
| `the new datasets ... sit in N embedding groups ...: name one preset per group` | Pass one `--preset <name>:<ds1>,<ds2>` flag per embedding group, covering each new dataset once |
| `the run adds N head slots ...: one variant owns at most one new slot` | Train and export one new slot per variant |
| `the adapter's base ... is not the cut of preset ... of ...` | `--cut-preset` or `--onto-release` does not match the file and preset the base was cut from |
| `the run adds the head slot ...: its preset needs theory= (--theory)` | Pass `--theory` for a new slot |
| `the run is a full fine-tune ...: --onto-release adds a variant on the base's backbone ...` | Export a full fine-tune without a mode flag ([](full-finetune.md)) |
| `--onto-release needs --cut-preset, --variant and one --preset` | Pass all three |
