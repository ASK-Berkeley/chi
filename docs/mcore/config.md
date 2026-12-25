# Configuration

`chi.trainers.mcore.configs.to_megatron_argv` translates Hydra settings into Megatron CLI flags, while Chi-specific architecture and kernel settings (`model.*`, `model.routes.*`) are read directly from the active run config (`src/chi/trainers/mcore/model.py`).

## Megatron-only config keys (`configs/chi/training/default.yaml`)

These blocks are read by `chi.trainers.mcore` and ignored by the toolkit trainer:

| Key | Default | Effect |
|---|---|---|
| `training.parallel.{tensor_model,pipeline_model,context,expert_model}_parallel_size` | `1` | Must all remain `1` (Chi trains data-parallel only) |
| `training.distributed.use_distributed_optimizer` | `true` | Emits `--use-distributed-optimizer` |
| `training.distributed.overlap_grad_reduce`, `overlap_param_gather` | `true`, `true` | Emits `--overlap-grad-reduce` and `--overlap-param-gather` |
| `training.backend_options.no_persist_layer_norm` | `true` | Emits `--no-persist-layer-norm` |
| `training.backend_options.gradient_accumulation_fusion` | `false` | `false` emits `--no-gradient-accumulation-fusion` |
| `training.backend_options.disable_bias_linear` | `true` | Emits `--disable-bias-linear` |
| `training.backend_options.check_for_nan_in_loss_and_grad` | `true` | Per-bucket NaN check (syncs host in backward; set `false` to avoid host sync) |
| `training.megatron_extra_argv` | `["--manual-gc", "--manual-gc-interval", "1000", "--rerun-mode", "disabled"]` | Extra flags appended verbatim to Megatron argv |
| `training.hooks.cuda_graphs.impl` | `none` | Must be `none` (Megatron per-layer graphs do not apply to `McoreChiModel`) |
| `training.hooks.lr_warmup_envelope` | unset | Separate LR schedule for geometry-envelope parameters (`peak_lr`, `warmup_iters`, `start_iter`, `decay_start_iters`, `decay_end_iters`, `decay_style`, `min_lr_ratio`) |
| `training.logging.log_params_norm`, `log_num_zeros_in_grad` | `true`, `true` | Emit `--log-params-norm` and `--log-num-zeros-in-grad` when W&B is enabled (set `false` to skip extra per-step norms) |
| `training.logging.tensorboard_dir` | `null` | Emits `--tensorboard-dir` when W&B is enabled |
| `training.logging.wandb.checkpoint_artifacts` | `false` | Upload Megatron W&B model artifacts after each save |

## Hydra-to-Megatron flag mapping (`to_megatron_argv`)

| Area | Hydra keys | Megatron flags |
|---|---|---|
| Architecture | `model.{num_hidden_layers,hidden_size,intermediate_size,num_attention_heads,head_dim,rms_norm_eps}`, `data.packing.max_atoms_per_pack` | `--num-layers`, `--hidden-size`, `--ffn-hidden-size`, `--num-attention-heads`, `--kv-channels`, `--norm-epsilon`, `--seq-length`, `--max-position-embeddings` |
| Batch & workers | `training.batch.{micro_batch_size,global_batch_size}`, `data.loader.num_workers`, `job.seed` | `--micro-batch-size` (`= fixed_num_packs`), `--global-batch-size`, `--num-workers`, `--seed` |
| Schedule | `training.schedule.{train_iters,train_samples,eval_interval,eval_iters,eval_only,log_interval}` | `--train-iters` or `--train-samples`, `--eval-interval`, `--eval-iters`, `--skip-train`, `--log-interval` |
| Optimizer | `training.optimizer.{name,lr,min_lr,weight_decay,clip_grad,lr_decay_style}`, `lr_warmup_{iters,samples,fraction,init}`, `lr_decay_{iters,samples}` | `--optimizer`, `--lr`, `--min-lr`, `--weight-decay`, `--clip-grad`, `--lr-decay-style`, `--lr-warmup-*`, `--lr-decay-*` |
| Checkpoints | `training.checkpoint.{save,load,save_interval,format}`, `training.hooks.resume.override_opt_param_scheduler` | `--save`, `--load`, `--save-interval`, `--ckpt-format`, `--override-opt_param-scheduler` |
| W&B | `training.logging.wandb.*` (`derive_wandb_settings`) | `--wandb-project`, `--wandb-exp-name`, `--wandb-entity`, `--wandb-save-dir` |

Setting any of `train_samples`, `lr_warmup_samples > 0`, or `lr_decay_samples` selects Megatron sample-based scheduling (`--train-samples`); mixing `*_iters` and `*_samples` keys raises an error.
