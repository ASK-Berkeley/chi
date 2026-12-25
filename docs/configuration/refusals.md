# Validation and refusals

Startup validation in `src/chi/config/` and the trainer entry points rejects conflicting or unsupported combinations before training begins.

## Site paths, batching, and schedules

| Condition | Error prefix / behavior |
|---|---|
| `cluster.data_path_full` or `cluster.run_dir` unset | `the site paths are not set: ... Copy configs/chi/cluster/example.yaml ...` |
| `training.batch.micro_batch_size != data.packing.fixed_num_packs` | `training.batch.micro_batch_size (...) must equal data.packing.fixed_num_packs (...); one pack is one micro-batch sample.` |
| `world_size` not divisible by `TP * PP * CP` | `world_size=... is not divisible by TP*PP*CP=...` |
| Megatron `TP/PP/CP/EP != 1` | `training.parallel: the Chi network trains data parallel only, got {...}` |
| Both `train_iters` and `train_samples` set | `training.schedule sets both train_iters=... and train_samples=...; a run stops on one.` |
| Mixed `*_iters` and `*_samples` LR knobs (or `lr_warmup_fraction` on toolkit) | `sample-based LR schedule selected ..., but lr_warmup_iters is also set` / `lr_warmup_fraction is not supported by the toolkit entrypoint` |
| Sample schedule knob not divisible by `global_batch_size` (toolkit) | `<knob>=<n> is not a multiple of the global batch <g> (packs per optimizer step)` |
| `full_validation: false` with multiple `data.val.sampling.entries` (toolkit) | `Capped validation ... reads only the unshuffled head of the first val mixture entry ... Set training.schedule.full_validation=true` |
| `eval_only: true` without `full_validation` or `eval_iters` | `training.schedule.eval_only needs a validation config` |
| `save_before_wall_s > 0` with `save_interval <= 0` | `training.checkpoint.save_before_wall_s needs training.checkpoint.save_interval > 0.` |

## Precision and routes

| Condition | Error prefix / behavior |
|---|---|
| PyTorch outside `[2.15, 2.16)` | `chi training needs torch >= 2.15, < 2.16` |
| Unknown key or invalid mode in `model.routes` or `training.toolkit` | `unknown model.routes key(s) ...` / `unknown training.toolkit key(s) ...` |
| `training.precision.policy: bf16-backbone-fp32-residual` set directly | `... is replaced by model.routes.bf16_backbone: true` |
| `training.precision.policy: fp32-with-bf16-attn-mlp` on the Megatron-Core trainer | `training.precision.policy='fp32-with-bf16-attn-mlp' is not run by the Megatron-Core trainer: it runs fp32 (training.precision.policy=fp32) or the bf16 backbone (model.routes.bf16_backbone: true); ... is the toolkit trainer's scoped autocast policy` |
| `bf16_backbone: true` without `model.head_cutoff_caps` | `precision policy ... does not support: head_cutoff_caps: only the list layout ... is ported` |
| `bf16_backbone: true` with `model.linear_gemm_impl: bf16w` | `model.routes.bf16_backbone is the default precision class's route; the high-precision class ... trains with model.routes.bf16_backbone=false` |
| `training.precision.tf32: true` on high-precision (`six_term` / `bf16w`) or with `cublas_emulate_fp32: true` | `training.precision.tf32=true on the high-precision line` / `cublas_emulate_fp32=true needs training.precision.tf32=false` |
| Kernel route enabled under `model.routes.backend: torch`, or gradient heads on CUDA with `backend: torch` / `fused_list_attention: "off"` | `... runs a CuTe kernel, and model.routes.backend is torch` / `gradient-force heads train on CUDA only on the list-attention kernels` |
| Megatron-Core with `training.hooks.cuda_graphs.impl != "none"` or `model.use_moe: true` | `Megatron's per-layer CUDA graphs have no layers to capture` / `Mixture-of-Experts is not supported` |

## Supervision, fine-tuning, and distillation

| Condition | Error prefix / behavior |
|---|---|
| Duplicate `task` name, duplicate `property` in a group, or `loss.reduction != "mean"` | Rejected in `derive_heads_spec` (`loss.kind` must be `per_atom_mae` or `l2_norm`) |
| Energy normalizer `transform: arcsinh` (summed, non-extensive) | `... is not supported; use 'arcsinh_atom' or 'linear'.` |
| Non-zero-mean or non-`linear` normalizer on gradient forces/stress | `the <prop> normalizer on a gradient head (direct_forces=false) must be a mean-0 LINEAR σ table` |
| Retired supervision keys (`global_denominator != true`, `detach_backbone_datasets`, `coefficient_by_dataset`, `lowf_*`) | Rejected in `derive_heads_spec` |
| Unknown key in `training.finetune` or `training.hooks.distill` | `unknown training.finetune key(s) ...` / `training.hooks.distill: unknown keys ...` |
| `training.finetune` on Megatron-Core, or combined with `init_from_checkpoint` or distillation | Rejected at startup (`training.finetune` is single-student toolkit-only) |
| `freeze_backbone: false` with `lora.enabled: true` or with `save_mode != "adapter"`, or `new_slot.into` with `freeze_backbone: true` and `lora.enabled: false` | Rejected in `check_finetune_exportable` (`scripts/export_finetune_variant.py` exports LoRA adapters, new slots, or standalone full fine-tunes) |
| `training.finetune` with `force_vjp_cuda_graph: true` | `training.finetune with the CUDA-graphed force vjp ... is not supported: ... Set model.routes.force_vjp_cuda_graph=false` |
| `new_slot.datasets` reuses a name in `data.dataset_order` or lacks `new_slot.stats` | `... are already in data.dataset_order: they need NEW names` / `new_slot.stats lacks the datasets ...` |
| Multi-student distillation with `sharding != "ddp"` (toolkit), or student `model` overrides outside `{hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, head_group_sizes}` | Rejected in `validate_distill_config` / `main.py` |
| `teacher_targets: forces_stress` with multiple students or `teacher_prefetch: true` | Single-student only; requires `teacher_prefetch: false` |

## Data and mixture

| Condition | Error prefix / behavior |
|---|---|
| Mixture entry dataset missing from `data.dataset_order` or `data.catalog`, or split missing `src` | Rejected when building data streams ([](../data/errors.md)) |
| Sampling weight in `(0, 1)` | `MultiToolkitDataset sampling weight < 1 TRUNCATES a store to a prefix ... Keep every explicit weight >= 1` |
| `data.filters.fmax` or `data.spin_override` names an unknown dataset or invalid value | Rejected in `build_resolved_config` (`fmax > 0`, `spin_override >= 1`) |
| `data.dataset_embedding_designated` set | Replaced by `data.dataset_embedding_groups` |

**Logged overrides (non-fatal):** setting both `training.checkpoint.load` and `training.hooks.init_from_checkpoint` logs a notice and ignores `init_from_checkpoint`; setting `training.toolkit.sharding=zero1` at `world_size=1` logs and uses the unsharded optimizer.
