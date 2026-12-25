# Gradient fine-tuning

Conservative-force models compute forces and stress by differentiating the predicted energy (`model.direct_forces=false`). To produce a conservative model from a pre-trained direct model, convert its output heads with `scripts/graft_direct_to_gradient.py` and train in two phases on the toolkit trainer (`src/chi/trainers/toolkit/main.py`):

1. **Gradient fine-tuning (`commonchem_gradft.yaml`):** default bf16 precision class (`1,000,000` steps at `lr=1e-4`).
2. **High-precision gradient fine-tuning (`commonchem_gradft_high_precision.yaml`):** high-precision fp32/`six_term` class (`20,000` steps at `lr=1e-6`).

For adapting an already-released conservative checkpoint with LoRA or adding a new level of theory (`training.finetune`), see [](lora.md), [](new-theory.md), and [](export-finetune.md).

## Prerequisites

- Toolkit trainer on CUDA (gradient heads require the CuTe list-attention kernels; `backend: torch` and `fused_list_attention: "off"` are rejected).
- Pre-built sampler index (`scripts/build_sampler_index.py`; see [](../data/sampler.md)) so step 1 loads directly from cache.
- An exported `.safetensors` checkpoint from direct-head pre-training (export Megatron-Core runs first with `scripts/export_mcore_checkpoint.py`; see [](../checkpoints.md)).

## Commands

1. Graft direct heads into a conservative native checkpoint:

```bash
python scripts/graft_direct_to_gradient.py \
    --direct direct.safetensors --out grad_seed.safetensors --verify
```

`graft_direct_to_gradient.py` preserves model dimensions and dataset names (`commonchem.yaml` and `commonchem_gradft.yaml` share the same dataset list); pass `--config configs/chi/commonchem_gradft.yaml` to validate against the target run config, and `--allow-buffer-diff <substring>` if normalizer or reference tables intentionally differ.

2. Run gradient fine-tuning (default precision class), warm-started from the grafted checkpoint (step 1 compiles CuTe and Inductor kernels; see [](logging.md)):

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main \
    -c configs/chi/commonchem_gradft.yaml cluster=<name> \
    training.hooks.init_from_checkpoint=grad_seed.safetensors \
    training.checkpoint.save=<rundir>/commonchem_gradft
```

3. Export it and warm-start high-precision gradient fine-tuning:

```bash
python scripts/export_checkpoint.py --ckpt <rundir>/commonchem_gradft --out gradft.safetensors --verify

torchrun --standalone --nproc-per-node=8 -m chi.trainers.toolkit.main \
    -c configs/chi/commonchem_gradft_high_precision.yaml cluster=<name> \
    training.hooks.init_from_checkpoint=gradft.safetensors \
    training.checkpoint.save=<rundir>/commonchem_gradft_hp
```

4. Export the final model:

```bash
python scripts/export_checkpoint.py --ckpt <rundir>/commonchem_gradft_hp --out model.safetensors --verify
```

`init_from_checkpoint` loads network weights only (fresh optimizer, schedule, EMA, and step counter). To resume an interrupted segment within either phase, pass `training.checkpoint.load=<save dir>`; when both `load` and `init_from_checkpoint` are set, `load` takes precedence ([](resume.md)).

## Key differences between gradient and high-precision gradient fine-tuning

| Key | Gradient (`commonchem_gradft.yaml`) | High-precision (`commonchem_gradft_high_precision.yaml`) |
|---|---|---|
| `model.direct_forces` | `false` | `false` |
| `model.kernel_precision` | `bf16` | `six_term` |
| `model.linear_gemm_impl` | `torch` | `bf16w` |
| `model.routes.bf16_backbone` | `true` | `false` (required with `bf16w`) |
| `model.routes.compiled_force_vjp` | `true` | `false` |
| `model.routes.force_vjp_cuda_graph` | `true` | `true` (active only when `compiled_force_vjp=true`) |
| `training.precision.tf32` | `false` | `false` (enforced) |
| `training.precision.cublas_emulate_fp32` | `true` | `true` |
| `training.optimizer.lr` | `1.0e-4` | `1.0e-6` |
| `training.schedule.train_iters` | `1000000` | `20000` |

## Common pitfalls

| Error | Cause and fix |
|---|---|
| `the gradient run config differs from the direct model in ...` / `head slots differ` | `--config` passed to `graft_direct_to_gradient.py` must match the direct checkpoint's architecture, head slots and dataset names |
| `graft: energy table ... differs` | Supervision energy normalizer or element references changed; align the config or pass `--allow-buffer-diff <substring>` |
| `init_from_checkpoint=...: the checkpoint is built for ...` | Seed checkpoint's head slots, dataset list, or architecture do not match the target config (`src/chi/finetune/init.py`) |
| `model.routes.bf16_backbone is the default precision class's route` | High-precision (`linear_gemm_impl=bf16w`) requires `model.routes.bf16_backbone=false` |
| `training.precision.tf32=true on the high-precision line` | Keep `training.precision.tf32=false` whenever `kernel_precision=six_term` or `linear_gemm_impl=bf16w` |
| `gradient-force heads train on CUDA only on the list-attention kernels` | Keep `model.routes.fused_list_attention` set to `auto` or `kernel` on supported CUDA GPUs |
