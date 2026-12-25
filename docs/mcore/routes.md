# Training routes under Megatron

`build_mcore_model` (`src/chi/trainers/mcore/model.py`) builds the same `model.routes` list as the toolkit trainer (`src/chi/trainers/toolkit/routes.py`), with one difference: the two CUDA-graph routes (`ForceVjpCudaGraph` and `DirectStepCudaGraph`) are omitted because they are not validated with Megatron's data-parallel gradient hooks.

See [](../training/model-routes.md) for the full list of `model.routes` keys, allowed modes, and defaults.

## Megatron-specific behavior

- **Skipped graph routes:** `direct_step_cuda_graph` and `force_vjp_cuda_graph` are stripped before `prepare_for_training` and reported on rank 0 as `left out under Megatron (not validated with its gradient hooks)`. Keep `training.hooks.cuda_graphs.impl: none`.
- **bf16 backbone:** `model.routes.bf16_backbone: true` sets the network precision policy to `bf16-backbone-fp32-residual` and pre-rounds fp32 master weights of bf16-stored tensors at model construction (`round_weights_to_bf16_`). Never pass `--bf16` or `--fp16` via `megatron_extra_argv`.
- **Exit counters:** At the end of training, each rank logs fallback counts for `fused_image_lists` and (when `fused_head_gemm` is active) served (`x6_family`, `true_fp32`) and fallback counts:

```text
rank <r>: fused image lists fallbacks: {...}
rank <r>: fused head gemm served: {'x6_family': <n>, 'true_fp32': <n>}, fallbacks: {...}
```

Products that fall back inside a `torch.compile` region are not incremented in `fallbacks()`.
