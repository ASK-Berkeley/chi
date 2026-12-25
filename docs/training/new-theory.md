# Adding a new level of theory

`training.finetune.new_slot` (`src/chi/finetune/new_slot.py`) adds a new output head slot and supervision group to a finished conservative model while keeping the backbone and existing slots frozen. You can optionally enable LoRA alongside the new slot ([](lora.md)).

## Prerequisites

- A released `model.safetensors`. The run starts from a 1-slot base cut from one of its presets, with a root written for that file (step 1).
- **New** dataset names, not datasets of the release, with sealed Zarr `train` and `val` stores ([](../data/format.md)).
- Per-dataset energy normalizer statistics (`new_slot.stats.<dataset>: {mean, std}`), plus per-element reference energies (`new_slot.element_refs`, or fitted with `fit_refs`).

`new_slot` creates `<name>_energy` (eV), `<name>_forces` (eV/Å), and `<name>_stress` (Voigt-6, NaN when unlabeled; included when `new_slot.stress` is `true` or `null` with `model.regress_stress=true`).

## Commands

1. **Cut the base** from the preset whose backbone and head the new slot starts from, and write its root `configs/chi/local_theory.yaml` ([](lora.md)):

```bash
python scripts/cut_release_slot.py <release>/model.safetensors omat-pbe <out>/pbe_slot.safetensors \
    --root-name local_theory --configs configs/chi
```

2. **Describe the new slot and its data** in `configs/chi/recipe/my_theory.yaml`. The generated root trains a LoRA on the cut preset's own data; this file replaces that with the new slot (head only: `lora.enabled: false`; set it to `true` to train a LoRA as well). With more than one validation dataset, set `full_validation: true`; each evaluation (every 500 steps) then reads every val split once:

```yaml
# @package _global_
data:
  catalog:
    my_ds_a: {splits: {train: {src: /path/to/a_train.zarr}, val: {src: /path/to/a_val.zarr}}}
    my_ds_b: {splits: {train: {src: /path/to/b_train.zarr}, val: {src: /path/to/b_val.zarr}}}
  train:
    sampling: {type: explicit, entries: [{dataset: my_ds_a, split: train, weight: 1}, {dataset: my_ds_b, split: train, weight: 1}]}
  val:
    sampling: {type: explicit, entries: [{dataset: my_ds_a, split: val, weight: 1}, {dataset: my_ds_b, split: val, weight: 1}]}
training:
  schedule: {full_validation: true}
  finetune:
    lora: {enabled: false}
    new_slot:
      into: null
      name: my_theory
      datasets: [my_ds_a, my_ds_b]
      periodic: true
      init_from: pbe
      stats: {my_ds_a: {mean: 0.0, std: 1.0}, my_ds_b: {mean: 0.0, std: 1.0}}
```

3. **Fit per-element reference energies** (skip if you have them). Least squares over `fit_refs.max_frames` train frames; writes `<run>/refs/refs_<dataset>.json` and exits:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/local_theory.yaml +recipe=my_theory cluster=<name> \
    training.finetune.fit_refs.out=<run>/refs
```

Then add them to `my_theory.yaml` under `new_slot`:

```yaml
      element_refs: {my_ds_a: <run>/refs/refs_my_ds_a.json, my_ds_b: <run>/refs/refs_my_ds_b.json}
```

4. **Train the new slot**:

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main -c configs/chi/local_theory.yaml \
    +recipe=my_theory cluster=<name> training.checkpoint.save=<run>/train
```

5. **Export** ([](export-finetune.md)). `--size` is the size of the release the base was cut from (`50m`, `150m`, `500m` or `1.5b`):

```bash
python scripts/export_finetune_variant.py --adapter <run>/train/iter_0003000 --out my_theory.safetensors \
    --name mytheory --variant my_theory --theory "<your level of theory>" --preset my-theory:my_ds_a,my_ds_b --size 50m
```

Load it with `ChiPotential.from_checkpoint("my_theory.safetensors", preset="my-theory")`. [](lora-r2scan.md) is a worked example with LoRA on MatPES r2SCAN.

## `training.finetune.new_slot` keys

| Key | Default | Description |
|---|---|---|
| `name` | `null` | New slot and supervision group name (required unless `into` is set) |
| `datasets` | `[]` | New dataset names assigned to this slot |
| `stats` | `{}` | Required `{<dataset>: {mean, std}}` energy normalizer (`arcsinh_atom` by default) |
| `element_refs` | `{}` | `{<dataset>: [floats] \| path.json}` (`110` elements or `{Z: eV}` dict) |
| `periodic` | `false` | `true` disables the dense 30 Å attention head group for these datasets |
| `stress` | `null` | Include a stress task (`null` inherits `model.regress_stress`) |
| `stress_cfg.coefficient` | `0.01` | Loss coefficient of the stress task |
| `embedding_group` | `null` | Dataset embedding group name or `{dataset: group}` map (defaults to `name`) |
| `embedding_init_from` | `null` | Copy initial dataset embedding row from an existing base embedding group |
| `init_from` | `null` | Copy initial head weights from an existing base supervision group (`null` zero-initializes) |
| `ref_groups` | `{}` | `{group: [datasets]}` to pool datasets into a shared fitted element-reference vector |
| `extra_slots` | `[]` | Top-level `training.finetune.extra_slots` list for adding multiple slots at once (note: `export_finetune_variant.py` exports at most one new slot per variant) |

## Common pitfalls

| Error | Cause and fix |
|---|---|
| `finetune new_slot datasets [...] are already in data.dataset_order` | Give new datasets distinct names instead of reusing base dataset names |
| `the extended config drops base datasets [...]` | Keep the base config's `data.dataset_order` intact; `extend_run_config_for_finetune` appends new names automatically |
| `<where>: element <Z> is outside the model's element table (0..N-1)` | A `{Z: eV}` key in `new_slot.element_refs` is not a valid atomic number of the model |
| `fit_element_refs: a new slot still has element references` | Omit `new_slot.element_refs` while running `fit_refs` |
| `fit_element_refs: no frames of <dataset> in the first N train frames` | Add every new dataset to `data.train.sampling.entries` or increase `fit_refs.max_frames` |
| `energy transform='arcsinh' ... is not additive over sub-systems` | Use `arcsinh_atom` (default) or `linear` for `new_slot.energy.transform` |
