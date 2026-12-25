# Model routes

`model.routes` (`resolve_routes` in `src/chi/config/runconfig.py`, instantiated by `training_routes` in `src/chi/trainers/toolkit/routes.py`) controls kernel selection, precision policy, `torch.compile`, and CUDA graphs during training. Inference and checkpoint export do not read `model.routes`.

## Backend (`model.routes.backend`)

Most runs leave individual route keys unset (`null`) and select `model.routes.backend`:

- `cute` (default): enables the CuTe kernels and stage-specific defaults below.
- `torch`: disables all CuTe kernel routes and `torch.compile` / CUDA-graph routes (`bf16_backbone` stays enabled). Gradient heads on CUDA reject `backend: torch` because the PyTorch reference materializes dense pair tensors per layer; on CPU, both backends run the PyTorch reference.

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml model.routes.backend=torch
```

Both `chi.trainers.toolkit.main` and `chi.trainers.mcore.pretrain` log the resolved `model.routes` dictionary at startup.

## Stage defaults under `backend: cute`

| Key | Direct pre-training & distillation | Gradient fine-tuning & distillation | High-precision gradient fine-tuning |
|---|---|---|---|
| `fused_list_attention`, `fused_image_lists`, `fused_head_gemm`, `double_backward`, `fused_swiglu` | `auto` | `auto` | `auto` |
| `fused_norms` | `"off"` | `auto` | `auto` |
| `fast_weight_gradient` | `"off"` | `"off"` | `"off"` |
| `bf16_backbone` | `true` | `true` | `false` |
| `compiled_force_vjp` | n/a | `true` | `false` |
| `force_vjp_cuda_graph`, `direct_step_cuda_graph` | `true` | `true` | `true` |

Automatic adjustments:

- `bf16_backbone` covers the list-gated layout only (it needs `model.head_cutoff_caps`); on another layout it defaults to `false`.
- `training.finetune.enabled: true` on gradient heads keeps `compiled_force_vjp: true` and defaults `force_vjp_cuda_graph` to `false`.
- `backend: torch` sets all kernel routes to `"off"` and `compiled_force_vjp`, `force_vjp_cuda_graph`, and `direct_step_cuda_graph` to `false`.

## Per-route overrides

Override individual routes on top of `backend` in YAML or on the command line (quote `"off"` in YAML so it is not parsed as boolean `false`; `null` inherits the backend default):

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml model.routes.fused_swiglu=off
```

| Key | Allowed values | Effect |
|---|---|---|
| `fused_list_attention` | `"off"`, `auto`, `kernel` | CuTe list-attention and layer-0 displacement-moment kernels (required on CUDA for gradient heads) |
| `fused_image_lists` | `"off"`, `auto`, `kernel` | CuTe periodic neighbor-image list builder |
| `fused_head_gemm` | `"off"`, `auto`, `kernel` | CuTe stacked output-head GEMM |
| `double_backward` | `"off"`, `auto`, `kernel`, `reference` | Gradient heads only: list-attention and displacement-moment double backward (`reference` forces PyTorch reference) |
| `fused_norms` | `"off"`, `auto`, `kernel` | Fused RMSNorm kernels |
| `fused_swiglu` | `"off"`, `auto`, `kernel` | Fused MLP SwiGLU kernels |
| `fast_weight_gradient` | `"off"`, `auto`, `kernel` | High-precision class only: fast weight-gradient kernel for `bf16w` decoder linears |
| `bf16_backbone` | `true`, `false` | Selects `bf16-backbone-fp32-residual` (bf16 decoder projections/MLP with fp32 residual stream and fp32 master weights) |
| `compiled_force_vjp` | `true`, `false` | Gradient heads only: `torch.compile` (Inductor) on the force VJP |
| `force_vjp_cuda_graph` | `true`, `false` | Gradient heads with `compiled_force_vjp=true`: CUDA-graphs the compiled head region |
| `direct_step_cuda_graph` | `true`, `false` | Direct heads on CUDA: compiles and CUDA-graphs the full training step |

`auto` uses the CuTe kernel when supported and logs fallbacks; `kernel` raises immediately if the kernel cannot serve the configuration. There is no separate `torch.compile` toggle: setting `direct_step_cuda_graph=false` (direct heads) or `compiled_force_vjp=false` (gradient heads) runs eagerly.

Megatron-Core (`src/chi/trainers/mcore/model.py`) honors the same routes except `force_vjp_cuda_graph` and `direct_step_cuda_graph`, which are omitted and logged at startup ([](../mcore/routes.md)).

## Common refusals

Unknown keys or invalid enum/boolean values under `model.routes` raise `ValueError` listing the allowed set. Other startup checks:

| Error | Cause and fix |
|---|---|
| `model.routes.<key>: <mode> runs a CuTe kernel, and model.routes.backend is torch` | Kernel route set to `auto` or `kernel` alongside `backend: torch`; switch to `backend: cute` or drop the override |
| `gradient-force heads train on CUDA only on the list-attention kernels` | Gradient heads on CUDA with `backend: torch` or `fused_list_attention: "off"`; use `backend: cute` |
| `model.routes.bf16_backbone: true needs the fused list attention layout` | Explicit `bf16_backbone: true` on a model outside the list-gated layout (for example without `head_cutoff_caps`); set `false` or `null` |
| `model.routes.bf16_backbone is the default precision class's route` | `bf16_backbone: true` combined with `model.linear_gemm_impl: bf16w`; set `false` or `null` |
| `training.finetune with the CUDA-graphed force vjp ... is not supported` | Explicit `force_vjp_cuda_graph: true` under `training.finetune`; set `false` or `null` |
| `training.precision.policy=bf16-backbone-fp32-residual is replaced by model.routes.bf16_backbone: true` | Enable `model.routes.bf16_backbone: true` instead of setting the policy string directly |
| `... (mode='kernel') ...` / `...Refused` | Route forced to `kernel` on an unsupported shape or GPU; switch to `auto` |
