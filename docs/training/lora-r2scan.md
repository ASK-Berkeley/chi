# r2SCAN LoRA fine-tune

Released checkpoints already include `r2scan-matpes`. This walkthrough reproduces that workflow (`configs/chi/recipe/lora_r2scan_matpes.yaml`) by adding a new `r2scan` head slot and a rank-16 LoRA adapter to a released model on MatPES r2SCAN, exporting the result as `r2scan-matpes-repro` so it stays distinct from the shipped preset.

Requirements: 4 GPUs and a released conservative `model.safetensors`.

## 1. Data

Download the MatPES 2025.2 r2SCAN splits (`materialyze/matpes`, tag `v2025.2`) and convert them to sealed Zarr stores:

```bash
for s in train valid test; do
  curl -LO https://huggingface.co/datasets/materialyze/matpes/resolve/v2025.2/MatPES-R2SCAN-2025.2-$s.jsonl
done

python scripts/convert_matpes_r2scan.py --train MatPES-R2SCAN-2025.2-train.jsonl \
    --valid MatPES-R2SCAN-2025.2-valid.jsonl --test MatPES-R2SCAN-2025.2-test.jsonl \
    --out-dir <data>/MatPES --workers 8
```

`convert_matpes_r2scan.py` writes `<data>/MatPES/matpes_{train,valid,test}_r2scan_2025_2`. Pass `<data>` as `cluster.data_path_full` when launching training.

## 2. Cut the base

```bash
python scripts/cut_release_slot.py <release>/model.safetensors omat-pbe <out>/pbe_slot.safetensors \
    --root-name local_r2scan --configs configs/chi --free-datasets matpes_r2scan
```

This extracts the `omat-pbe` slot into `<out>/pbe_slot.safetensors` and writes `configs/chi/local_r2scan.yaml` with the release model's dimensions. Because the release metadata already lists `matpes_r2scan`, `--free-datasets matpes_r2scan` drops that name from `data.dataset_order` so `new_slot` can register it cleanly.

## 3. Train

```bash
torchrun --standalone --nproc-per-node=4 -m chi.trainers.toolkit.main -c configs/chi/local_r2scan.yaml \
    +recipe=lora_r2scan_matpes cluster.data_path_full=<data> cluster.run_dir=<runs> \
    training.checkpoint.save=<runs>/r2scan
```

Key settings in `configs/chi/recipe/lora_r2scan_matpes.yaml`:

- LoRA `rank=16`, `alpha=32` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- New `r2scan` head slot initialized from `pbe`, with dataset embedding initialized from `pbe_omat`.
- Cosine LR `1e-4` → `1e-6` over `5,000` steps (`100` warmup steps, `head_lr_mult=5.0`), `4 × 2,500` atoms per step, EMA decay `0.999`, checkpointing every `500` steps.

The recipe bundles element references fitted for the `50m` and `1.5b` models; override `training.finetune.new_slot.element_refs.matpes_r2scan` with a `{Z: eV}` JSON path to supply custom references.

## 4. Export

```bash
python scripts/export_finetune_variant.py --adapter <runs>/r2scan/iter_0005000 --out <out>/r2scan.safetensors \
    --name <name> --variant r2scan --theory "r2SCAN, VASP (MatPES)" \
    --preset r2scan-matpes-repro:matpes_r2scan --size 50m
```

Exports EMA weights by default (`--weights raw` exports raw optimizer weights). Set `--size` (`50m`, `150m`, `500m`, or `1.5b`) to match the source release checkpoint.

## 5. Run

```python
from ase.build import bulk
from nvalchemi.data import AtomicData, Batch

from chi.inference.potential import ChiPotential
from chi.inference.toolkit import ChiToolkitModel

potential = ChiPotential.from_checkpoint("<out>/r2scan.safetensors", preset="r2scan-matpes-repro")
model = ChiToolkitModel(potential)

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
batch = Batch.from_data_list([AtomicData.from_atoms(atoms)], device=potential.device)
out = model(batch)
print(out["energy"], out["forces"], out["stress"])  # eV, eV/A, eV/A^3
```

To evaluate the shipped preset on the original release file instead, pass `preset="r2scan-matpes"`.
