# Megatron-Core vs. toolkit trainer

Both trainers build the same network (`build_training_potential`), losses (`ChiTrainModel`), Zarr data pipeline (`chi.data`), and Hydra configs. Choose **toolkit** (`chi.trainers.toolkit.main`) for gradient fine-tuning, LoRA / `new_slot` adaptation, single-GPU runs, or step CUDA graphs; choose **Megatron-Core** (`chi.trainers.mcore.pretrain`) when you want Megatron's overlapped distributed optimizer and `torch_dist` checkpointing for large-scale direct-head pre-training or distillation.

## Side-by-side comparison

| Aspect | Megatron-Core (`chi.trainers.mcore`) | Toolkit (`chi.trainers.toolkit`) |
|---|---|---|
| Launch | `torchrun -m chi.trainers.mcore.pretrain -c <root>` | `chi -c <root>` or `torchrun -m chi.trainers.toolkit.main -c <root>` |
| Optimizer | Transformer Engine `FusedAdam(capturable=True)` via `AsyncStepBoundary` (`optimizer.name=adam` required) | `AdamWDecayMatrixOnly` (`ddp`) or `ZeRO1AdamWDecayMatrixOnly` (`zero1`) |
| Sharding | Megatron distributed optimizer with overlapped grad-reduce and param-gather | `training.toolkit.sharding`: `ddp` or `zero1` |
| Fine-tuning (`training.finetune`) | Not supported (refused at startup) | Supported (LoRA, `new_slot`, and full fine-tuning) |
| Precision policies | `fp32`, or `bf16-backbone-fp32-residual` via `model.routes.bf16_backbone: true` | `fp32`, `fp32-with-bf16-attn-mlp`, or `bf16-backbone-fp32-residual` via `bf16_backbone: true` |
| CUDA-graph routes | `direct_step_cuda_graph` and `force_vjp_cuda_graph` omitted | Supported (enabled by default) |
| Checkpoints & export | `torch_dist` + `ema/` sidecar → `scripts/export_mcore_checkpoint.py` | `state.pt` (+ optional `optim_rank*.pt`) → `scripts/export_checkpoint.py` |
| Default weight-decay exclusions | 1D tensors and biases (unless `training.optimizer.wd_policy` is set) | 1D tensors, biases, and `ChiTrainModel.no_weight_decay()` embedding tables |
| Missing CuTe kernel fallback | Raises `KernelUnavailable` (`pretrain.py` does not call `set_torch_fallback_allowed(True)`) | Calls `set_torch_fallback_allowed(True)` (falls back with a one-time warning) |

## Unsupported Megatron features

Chi trains **data-parallel only** as a single stage (`TP = PP = CP = EP = 1`), without Mixture-of-Experts (`model.use_moe=false`), Megatron per-layer CUDA graphs (`training.hooks.cuda_graphs.impl=none`), or Megatron `--bf16` / `--fp16` module casts (`McoreChiModel` manages its own fp32 master weights and fp64 energy tables).

## Moving runs between trainers

`torch_dist` and toolkit `state.pt` directories cannot be loaded directly by the other trainer. To switch trainers (for example, pre-training in Megatron-Core before conservative-force grafting on the toolkit trainer), export to a native `.safetensors` file ([](checkpoints.md)) and pass `training.hooks.init_from_checkpoint=<file>.safetensors` (weights-only warm start).

## Performance tuning notes

- When W&B logging is enabled, `training.logging.log_params_norm` and `training.logging.log_num_zeros_in_grad` default to `true` and add per-step reductions; set both to `false` to eliminate that overhead.
- `training.backend_options.check_for_nan_in_loss_and_grad: true` synchronizes with the host during backward; set it to `false` if you rely solely on `AsyncStepBoundary` spike skipping.
