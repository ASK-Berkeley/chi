# Repository layout

## Top-level directories

| Path | Contents |
|---|---|
| `src/chi/` | Python package (`chi` CLI calls `chi.trainers.toolkit.main:main`) |
| `configs/chi/` | Hydra root configs (`commonchem*.yaml`, `onpolicy_distill.yaml`) and config groups (`cluster/`, `data/`, `model/`, `supervision/`, `training/`, `recipe/`, `release_slot/`, `envelope_init/`) |
| `scripts/` | CLI utilities (`export_checkpoint.py`, `export_mcore_checkpoint.py`, `export_finetune_variant.py`, `cut_release_slot.py`, `graft_direct_to_gradient.py`, `distill_direct_to_gradient.py`, `specialize_student.py`, `prepare_onpolicy_student.py`, `build_sampler_index.py`, `convert_aselmdb.py`, `convert_matpes_r2scan.py`) and repo tools (`scripts/tools/`) |
| `examples/` | Standalone inference examples (`relax.py`, `md_nve.py`, `dd.py`) |
| `tests/` | Pytest suite mirroring `src/chi/`, plus tiny test configs in `tests/fixtures/` |
| `docs/` | Sphinx documentation source |
| `pyproject.toml`, `uv.lock` | Package metadata, optional extras (`mcore`, plus `cu13` compatibility alias), and locked dependencies |
| `LICENSE`, `NOTICE`, `.licenses/` | Apache-2.0 license and third-party notices |

## `src/chi` subpackages

| Subpackage | Responsibility |
|---|---|
| `chi.inference` | `ChiPotential`, `ChiToolkitModel`, `ChiCalculator`, single-GPU large-system routing (`large_system.py`), and `chi.inference.dispersion` |
| `chi.config` | Hydra config resolution (`runconfig.py`), precision policies, stacked head specs, fine-tune config expansion, PyTorch version guard |
| `chi.data` | Sharded Zarr readers and `zarr_writer`, `MultiToolkitDataset`, `ToolkitBatchSampler`, `/dev/shm` index staging, `ChiBatch` bin packing |
| `chi.trainers.toolkit` | `nvalchemi-toolkit` trainer (`main.py`), losses, ZeRO-1 / DDP optimizers, metrics, and hooks (`checkpoint`, `ema`, `first_step`, W&B / validation logging, wall-time save) |
| `chi.trainers.mcore` | Megatron-Core trainer (`pretrain.py`), `McoreChiModel`, `AsyncStepBoundary`, `TrainingFeatureManager`, `McoreLogger` |
| `chi.trainers.shared`, `chi.trainers.logging`, `chi.startup` | Shared checkpoint pruning, EMA helpers, parameter-group rules, TF32 switches, W&B keys, validation diagnostic plots, and `[chi startup]` stage timers |
| `chi.finetune` | `init_from_checkpoint`, LoRA adapters, full fine-tuning, and `new_slot` head/embedding growth |
| `chi.distill` | Single- and multi-student hidden-state distillation, plus single-system on-policy MD distillation (`on_policy.py`, `student_root.py`) |
| `chi.export` | Native `.safetensors` export, fine-tune variant packaging, and single-slot release cuts |
