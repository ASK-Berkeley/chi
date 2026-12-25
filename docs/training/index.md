# Training

All training runs read Zarr datasets and require `cluster.data_path_full` and `cluster.run_dir` to be configured first ([](data.md)).

## Workflows

- **From scratch (conservative model):** pre-train direct heads (`commonchem.yaml`) → convert heads with `scripts/graft_direct_to_gradient.py` → gradient fine-tuning in the default precision class (`commonchem_gradft.yaml`) → export with `scripts/export_checkpoint.py` → high-precision gradient fine-tuning (`commonchem_gradft_high_precision.yaml`) → export `model.safetensors`.
- **Fine-tuning on custom data:** cut a single-slot base from a release file (`scripts/cut_release_slot.py`) for LoRA adaptation ([](lora.md), [](lora-r2scan.md)) or full fine-tuning ([](full-finetune.md)), or add a new output head to a finished gradient checkpoint ([](new-theory.md)), then export with `scripts/export_finetune_variant.py` ([](export-finetune.md)).
- **On-policy distillation (single system):** run student MD from a target structure, label visited frames with a frozen teacher, and export a specialized student checkpoint (`scripts/specialize_student.py`; see [](on-policy-distillation.md)).
- **General distillation:** train one or more smaller direct-head students against a frozen teacher (`commonchem_distill_*.yaml`), convert them to gradient heads with `scripts/distill_direct_to_gradient.py`, and run gradient distillation ([](distillation.md)).

| Root config (`configs/chi/`) | Purpose |
|---|---|
| `commonchem.yaml` | Direct-head pre-training (toolkit or Megatron-Core trainer) |
| `commonchem_gradft.yaml` | Gradient fine-tuning (default bf16 class, toolkit trainer) |
| `commonchem_gradft_high_precision.yaml` | High-precision gradient fine-tuning (high-precision fp32 class, toolkit trainer) |
| `commonchem_distill_*.yaml` | Online hidden-state distillation into `small`, `mid`, and/or `large` students |
| `onpolicy_distill.yaml` | Single-system on-policy MD distillation (invoked by `scripts/specialize_student.py`) |

```{toctree}
:maxdepth: 1

data
pretraining
gradient
distillation
on-policy-distillation
lora
lora-r2scan
full-finetune
new-theory
export-finetune
resume
model-routes
logging
../mcore/index
../checkpoints
```
