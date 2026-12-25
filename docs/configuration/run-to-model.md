# How a run config becomes a model config

`src/chi/config/runconfig.py` turns a composed Hydra `DictConfig` into the model-config dict (`make_model_config`); `src/chi/trainers/toolkit/model_build.py` splits that dict into the `ChiConfig` construction record, `ChiRuntimeOptions`, loss specs, and training routes.

## Resolution pipeline

| Stage | Function | Responsibility |
|---|---|---|
| 1 | `build_resolved_config(cfg, *, world_size=1)` | Runs `OmegaConf.resolve(cfg)`, expands `training.finetune.new_slot` / `extra_slots` (`extend_run_config_for_finetune`), and fills derived packing and batch dimensions. |
| 2 | `check_site_paths`, `validate_trainer_knobs`, `resolve_iteration_schedule`, `resolve_precision_env`, `validate_distill_config` | Enforces site paths, schedule consistency, trainer-specific flags, and TF32 / cuBLAS precision environment variables ([](refusals.md)). |
| 3 | `make_model_config(run_cfg, *, trainer=...)` | Extracts architecture, cutoff, data-filter, head-stack, and route fields from `run_cfg` (identical output for `"toolkit"` and `"mcore"`). |
| 4 | `split_model_config` | Partitions the dict into serialized `ChiConfig` fields, `ChiRuntimeOptions`, loss normalizer/coefficient specs, and trainer options (`routes`). |
| 5 | `training_routes` (`src/chi/trainers/toolkit/routes.py`) | Instantiates `nvalchemi_models.models.chi.training` route objects for `prepare_for_training` ([](../training/model-routes.md)). |

## Derived dimensions

When left `null` in YAML, `_derive_packing_and_batch_dims` computes:

| Key | Formula | Notes |
|---|---|---|
| `data.packing.fixed_num_packs` | `max_atoms_per_rank // max_atoms_per_pack + 1` | `58` packs/rank in `commonchem.yaml` (`20000 // 350 + 1`) and `commonchem_gradft.yaml` (`19950 // 350 + 1`) |
| `data.packing.max_samples_per_batch` | `max(1, max_atoms_per_rank // max(1, min_atoms))` | Upper bound `S` for per-sample tensor padding |
| `training.batch.micro_batch_size` | `fixed_num_packs` | Must equal `fixed_num_packs` if set explicitly |
| `training.batch.global_batch_size` | `micro_batch_size * data_parallel_size * num_microbatches` | `data_parallel_size = world_size // (TP * PP * CP)` |

## Non-trivial `make_model_config` mappings

Most `model.*` keys pass straight through to `ChiConfig` under the same name (see `make_model_config` in `src/chi/config/runconfig.py`). Keys assembled from other sections or transformed along the way:

| Model config field | Source in `run_cfg` |
|---|---|
| `precision_policy` | `"bf16-backbone-fp32-residual"` when `model.routes.bf16_backbone` is `true`, else `training.precision.policy` (`"fp32"` or `"fp32-with-bf16-attn-mlp"`) |
| `dataset_list`, `num_datasets_for_embedding` | `list(data.dataset_order)` and `max(1, len(data.dataset_order))` |
| `dataset_embedding_groups` | `data.dataset_embedding_groups` (`None` if empty) |
| `pbc_canonical_cell` | `bool(data.canonical_cell)` |
| `fmax_filter`, `spin_override` | `data.filters.fmax` and `data.spin_override` (validated against `data.dataset_order`) |
| `head_group_datasets` | Built from `model.head_group_slots` + `supervision.groups[].datasets`, with explicit `model.head_group_datasets` overriding conflicts |
| `heads` | `derive_heads_spec(supervision, regress_stress=model.regress_stress, direct_forces=model.direct_forces)` |
| `max_atoms_per_pack`, `fixed_num_packs`, `max_num_samples_per_batch` | `data.packing.{max_atoms_per_pack,fixed_num_packs,max_samples_per_batch}` |
| `routes` | `resolve_routes(model, finetune=...)` over `route_defaults(...)` for `model.routes.backend` ([](../training/model-routes.md)) |

Note: `model.use_transformer_engine` is unused legacy YAML metadata; `model.use_moe` is checked in the Megatron-Core entry (`trainers/mcore/configs.py`) and `model.dens_sigma` in `validate_distill_config`, both outside `make_model_config`.

## Head stack derivation (`derive_heads_spec`)

`model.direct_forces` and `model.regress_stress` choose a single stacked head group across all `supervision.groups` (one slot per group, in YAML order):

| `direct_forces` | `regress_stress` | Stack name | Head `kind` |
|---|---|---|---|
| `true` | `true` | `efs_stack` | `stacked_direct_energy_force_stress` |
| `true` | `false` | `ef_stack` | `stacked_direct_energy_force` |
| `false` | `true` | `grad_efs_stack` | `stacked_gradient_energy_force_stress` |
| `false` | `false` | `grad_ef_stack` | `stacked_gradient_energy_force` |

Each supervision group contributes `datasets`, `<prop>_task`, `<prop>_coef`, `<prop>_normalizer`, and `energy_element_references`. Supported `loss.kind` values are `per_atom_mae` and `l2_norm` with `loss.reduction: mean`.

## Precision, head kinds, and fine-tune expansion

Implementation details for `src/chi/config/precision.py`, `head_kinds.py`, and `finetune.py`.

### Precision policies (`src/chi/config/precision.py`)

Training precision is controlled jointly by `model.routes.bf16_backbone`, `model.kernel_precision`, `model.linear_gemm_impl`, and `training.precision.*`:

| Class | Config settings | Behavior |
|---|---|---|
| Default (bf16) | `model.kernel_precision: bf16`, `model.linear_gemm_impl: torch`, `model.routes.bf16_backbone: true`, `training.precision.policy: fp32` | Selects `bf16-backbone-fp32-residual`: decoder projections (`q/k/v/o_proj`, `rad_q/k`, `gate/up/down_proj`), pre-norms, QK-norms, and `dir_value_proj_weight` compute in bf16 with fp32 master weights pre-rounded to bf16 (`BF16_BACKBONE_WHITELIST`), while the residual stream, post-norms, embeddings, and output heads stay fp32/fp64. Requires `model.head_cutoff_caps`. |
| High precision | `model.kernel_precision: six_term`, `model.linear_gemm_impl: bf16w`, `model.routes.bf16_backbone: false`, `training.precision.policy: fp32`, `training.precision.tf32: false`, `training.precision.cublas_emulate_fp32: true` | Runs attention on `six_term` kernels, decoder linears on `bf16w`, disables TF32 (`NVIDIA_TF32_OVERRIDE=0`, `highest` matmul precision), and sets `CUBLAS_EMULATE_SINGLE_PRECISION=1`. |
| Autocast islands *(toolkit trainer only)* | `model.routes.bf16_backbone: false`, `training.precision.policy: fp32-with-bf16-attn-mlp` | Trainer-level autocast context around attention/MLP with fp32 storage. The Megatron-Core trainer refuses this policy: it runs fp32 or `model.routes.bf16_backbone: true`. |

Setting `training.precision.policy: bf16-backbone-fp32-residual` directly in YAML is rejected; enable `model.routes.bf16_backbone: true` instead.

### Head kinds and gradient normalizers (`src/chi/config/head_kinds.py`)

- **Direct stacks** (`stacked_direct_energy_force[_stress]`) normalize energy, forces, and stress predictions independently.
- **Gradient stacks** (`stacked_gradient_energy_force[_stress]`) compute physical forces and stress by autograd of the energy. The force and stress loss is L2 in physical units. Force and stress normalizers are omitted in `commonchemfull_efs_grad.yaml`; if provided, `validate_gradient_loss_weight_spec` requires `transform: linear` with `mean: 0.0` and `std > 0`, and the loss does not apply them.
- `slot_owned_dataset_names` determines target routing from a slot's explicit `datasets` list (falling back to the first non-empty normalizer `dataset_stats` map across energy, forces, stress).

### Fine-tune config expansion (`src/chi/config/finetune.py`)

When `training.finetune.enabled` is `true` and `new_slot.datasets` is non-empty, `extend_run_config_for_finetune(cfg)` mutates `cfg` during `build_resolved_config`:

1. Appends each new dataset name to `data.dataset_order` (reusing an existing name raises `ValueError`).
2. Registers `data.dataset_embedding_groups[ds]` (defaulting to the slot name) and, only when `model.head_group_datasets` is already set, `model.head_group_datasets[ds]` (`[0]` when `periodic: true`, else `[0, 1]`).
3. If `new_slot.into` names an existing supervision group, merges the new datasets, `stats`, and `element_refs` into that group; otherwise appends a new supervision group (`<name>_energy` with `per_atom_mae` coef `2.0` and `arcsinh_atom` normalizer, `<name>_forces` with `l2_norm` coef `4.0`, and optional `<name>_stress` with `l2_norm` coef `0.01`).
4. Repeats steps 1–3 for any entries in `training.finetune.extra_slots`.
