# Checkpoints and export

A native checkpoint is one `model.safetensors` file. It holds the weights, the construction (architecture, datasets, output
slots, normalisation tables) and the serving settings (precision class, preset, the decoder's GEMM). Load it with
`ChiPotential.from_checkpoint` or `nvalchemi_models.models.chi.ChiModel.from_checkpoint`.

A training run's checkpoint becomes a native file with `scripts/export_checkpoint.py`:

```bash
python scripts/export_checkpoint.py --ckpt <run checkpoint dir> --out model.safetensors --verify
```

It writes the run's EMA weights (`--weights raw`: the optimizer's last weights); a distillation run's `--out` is a directory
with one file per student. `--verify` rebuilds each written file from the file alone and checks that it gives the
checkpoint's energies and forces exactly, on one CPU thread. A Megatron-Core checkpoint exports with `scripts/export_mcore_checkpoint.py`, a
`training.finetune` run with `scripts/export_finetune_variant.py`.

The serving settings travel with the file: a model rebuilt from its configuration alone serves with default settings and
can give different numbers. To rebuild a model, keep the file's record:

```python
from nvalchemi_models.models.chi import ChiModel

model = ChiModel.from_checkpoint("model.safetensors")
rebuilt = ChiModel.from_construction(model.export_construction())
rebuilt.load_state_dict(model.state_dict())
```
