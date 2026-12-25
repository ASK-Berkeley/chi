# Install

The `mcore` extra adds Megatron-Core (`0.18.0rc0`, pinned commit), `transformer-engine[pytorch]==2.14.0` (built from source against the locked PyTorch `2.15.0+cu132`), and `nvidia-curand`. Base requirements are in [](../get-started/install.md).

## Commands

When a CUDA 13 toolkit (`nvcc` via `CUDA_HOME`, `PATH`, or `/usr/local/cuda`) is installed on the host:

```bash
uv sync --extra mcore
```

If the host has no local `nvcc`, stage the CUDA 13.2 compiler wheels first:

```bash
uv pip install --target cuda13 \
    'nvidia-cuda-nvcc==13.2.*' 'nvidia-cuda-crt==13.2.*' 'nvidia-cuda-cccl==13.2.*' \
    'nvidia-nvvm==13.2.*' 'nvidia-cuda-runtime==13.2.*'
CUDA_HOME=$PWD/cuda13/nvidia/cu13 uv sync --extra mcore
```

On memory-constrained hosts, limit parallel compilation jobs with `MAX_JOBS=4` while Transformer Engine builds.

## Build configuration (`pyproject.toml`)

`pyproject.toml` configures the Transformer Engine build: `[tool.uv.extra-build-dependencies]` puts the locked torch and the CUDA wheels into the build, and `[tool.uv.extra-build-variables]` sets `NVTE_FRAMEWORK="pytorch"` and `NVTE_BUILD_USE_NVIDIA_WHEELS="1"`. Always install with `uv sync` rather than `pip install` so the uv constraints and the `nvidia-nccl-cu13` override apply.

## Common errors

| Error | Cause and fix |
|---|---|
| `chi training needs torch >= 2.15, < 2.16` | Wrong PyTorch environment; run `uv sync --extra mcore` |
| `nvidia-cutlass-dsl <v> is not the release the kernels were gated on (4.9.x)` | The installed `nvidia-cutlass-dsl` is not a 4.9.x release |
| `async_step_boundary needs Megatron's Adam to be TransformerEngine's FusedAdam` | Transformer Engine failed to import or `training.optimizer.name` is not `adam` |
