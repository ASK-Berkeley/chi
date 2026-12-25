# Distillation

`src/chi/distill/` trains one or more smaller student networks against hidden states from a frozen teacher (`commonchem_distill_*.yaml`), optionally followed by gradient distillation.

## Prerequisites

- A native `.safetensors` teacher checkpoint (`training.hooks.distill.teacher_path`) covering every student dataset directly or via `training.hooks.distill.teacher_dataset_map`. Direct distillation roots pair with a direct-head teacher, and `*_grad` roots pair with a conservative teacher (extra teacher datasets are ignored; missing student datasets fail at startup).
- Site paths configured ([](data.md)).
- Multi-student runs on the toolkit trainer use `training.toolkit.sharding: ddp` (the base and the multi-student roots set it); the single-student `commonchem_distill_large.yaml` sets `zero1`.

## Roots

| Root (`configs/chi/`) | Students | Heads |
|---|---|---|
| `commonchem_distill_base.yaml` | `small`, `mid`, `large` | direct |
| `commonchem_distill_small_mid.yaml` | `small`, `mid` | direct |
| `commonchem_distill_large.yaml` | `large` | direct |
| `commonchem_distill_small_mid_grad.yaml` | `small`, `mid` | conservative (gradient) |
| `commonchem_distill_large_grad.yaml` | `large` | conservative (gradient) |

## Commands

1. **Direct distillation:**

```bash
# Multi-student (small + mid, or base with all 3)
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main \
    -c configs/chi/commonchem_distill_small_mid.yaml cluster=<name> \
    training.hooks.distill.teacher_path=teacher_direct.safetensors

# Single student (large)
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main \
    -c configs/chi/commonchem_distill_large.yaml cluster=<name> \
    training.hooks.distill.teacher_path=teacher_direct.safetensors
```

Under Megatron-Core the same roots run with `chi.trainers.mcore.pretrain` (needs the `mcore` extra; the distill roots set `cuda_graphs.impl: none`):

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.mcore.pretrain \
    -c configs/chi/commonchem_distill_small_mid.yaml cluster=<name> \
    training.hooks.distill.teacher_path=teacher_direct.safetensors
```

2. **Export the direct students and convert them to gradient heads:**

```bash
# Single student writes a file; multi-student writes <direct>/<student>/{model,distill_proj}.safetensors + students.json
python scripts/export_checkpoint.py --ckpt <direct distillation run> --out <direct> --verify

# Convert direct students to gradient twins (also accepts --ckpt <direct distillation run> or small=<file> mid=<file> large=<file>)
# --from needs a directory holding students.json (multi-student run); for a single-student file use:
#   python scripts/distill_direct_to_gradient.py --out <gradient> large=<direct> --verify
python scripts/distill_direct_to_gradient.py --from <direct> --out <gradient> --verify
```

3. **Gradient distillation:**

```bash
# Multi-student: point init_from_checkpoint at the <gradient> directory containing students.json
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main \
    -c configs/chi/commonchem_distill_small_mid_grad.yaml cluster=<name> \
    training.hooks.distill.teacher_path=teacher_cons.safetensors \
    training.hooks.init_from_checkpoint=<gradient>

# Single student: point init_from_checkpoint at the student's model.safetensors file
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main \
    -c configs/chi/commonchem_distill_large_grad.yaml cluster=<name> \
    training.hooks.distill.teacher_path=teacher_cons.safetensors \
    training.hooks.init_from_checkpoint=<gradient>/large/model.safetensors
```

## Key settings (`training.hooks.distill`)

Read by both trainers (`src/chi/distill/`); unknown keys are rejected.

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` (`true` in distill roots) | Enable online hidden-state distillation |
| `teacher_path` | `null` | Native `.safetensors` teacher checkpoint (required when enabled) |
| `coef` | `1.0` | Weight on the hidden-state matching loss (`> 0`) |
| `loss` | `mse` | `mse`, `cosine`, `mse_cosine`, `mse_feat`, or `huber` |
| `proj` | `linear` | Student-to-teacher hidden projection (`linear`, `linear_bias`, or `mlp`) |
| `teacher_dataset_map` | `{}` | `{student_dataset: teacher_dataset}` remap when names differ |
| `teacher_high_precision` | `false` | Run the teacher in the high-precision class instead of bf16 |
| `teacher_targets` | `none` | `forces_stress`: supervise student forces/stress on live teacher outputs (single-student only; requires `teacher_prefetch=false`; toolkit trainer only, refused on Megatron-Core) |
| `students` | `[]` | List of `{name, model}` dicts (`[]` uses the run's top-level `model` block as a single student). `students[].model` may override only `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, and `head_group_sizes`. |
| `wandb_student_runs` | `true` | Open a separate W&B run per student (Megatron-Core trainer only; see [](logging.md)) |

## Common pitfalls

| Error | Cause and fix |
|---|---|
| `multi-student distillation on the toolkit trainer supports training.toolkit.sharding=ddp only` | Set `training.toolkit.sharding: ddp` (or leave the root's value) whenever `distill.students` has more than one entry |
| `knobs the mcore trainer would ignore are set: ['training.hooks.distill.teacher_targets=forces_stress ...']` | `teacher_targets` other than `none` on Megatron-Core; use the toolkit trainer or `teacher_targets: none` |
| `distill: the teacher does not know these student datasets ...` | Map renamed student datasets in `training.hooks.distill.teacher_dataset_map` |
| `teacher_targets=forces_stress runs the teacher's force backward in the step: set teacher_prefetch=false` | Set `training.hooks.distill.teacher_prefetch=false` (and use a single student) |
| `... records {...} but this run configures {...}: the checkpoints would not load` | `distill_meta.json` in the checkpoint directory records a different `proj` or `proj_init`; resume with matching values or save to a new directory |
| `training.distill.teacher_preset is required: the teacher file ... has several presets and no default one (...)` | Output-label distillation (`training.distill.teacher_export`) requires `training.distill.teacher_preset` when the teacher checkpoint has multiple presets |
| `PresetError: preset '...' takes no ...` at the first step | Samples in the training stream violate the selected `teacher_preset` (e.g. nonzero charge/spin on a singlet-only preset) |
| `training.finetune is not combinable with distillation / multi-student training` | Run distillation and LoRA/`new_slot` fine-tuning as separate stages |

Note: output-label distillation (`training.distill.teacher_export`, used by [on-policy distillation](on-policy-distillation.md)) passes teacher total energies in `float32`, whose ULP spacing is `~0.03 eV` around `5e5 eV` (`~1e-4 eV/atom` for a 300-atom OMol molecule) and `~6e-5 eV` around `1e3 eV` (`~4e-7 eV/atom` for a 150-atom crystal).
