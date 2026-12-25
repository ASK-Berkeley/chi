# Install

Run from the repository root with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Requirements

```{table}
:class: cw-22-78

| Component | Requirement |
|---|---|
| Python | 3.13 (`>=3.13, <3.14`) |
| PyTorch | `>=2.15, <2.16` (locked to `2.15.0+cu132`) |
| GPU | NVIDIA GPU with a CUDA 13 driver |
| CuTe DSL | `nvidia-cutlass-dsl` 4.9.x (required by the CuTe kernels) |
| nvalchemi-toolkit | `>=0.4.0, <0.5` (with `nvalchemi-toolkit-ops` 0.6.0) |
| nvalchemi-models | `EricZQu/nvalchemi-models` (`chi-model` branch, pinned in `uv.lock`) |
```

Training entry points enforce PyTorch 2.15 (`src/chi/config/torch_support.py`); inference does not.

## Extras

```{table}
:class: cw-14-86

| Extra | Installs |
|---|---|
| *(base)* | `torch`, `numpy`, `nvalchemi-models`, `nvalchemi-toolkit`, `ase`, `hydra-core`, `omegaconf`, `wandb`, `zarr`, `numcodecs`, `google-crc32c`, `numba`, and the CUDA 13 stack: `nvalchemi-toolkit-ops[torch-cu13]`, `nvidia-physicsnemo`, `nvidia-cutlass-dsl[cu13]`, CUDA 13 `torch` and `torchvision` |
| `cu13` | Empty compatibility alias (same environment as plain `uv sync`) |
| `mcore` | Megatron-Core (pinned commit), `transformer-engine[pytorch]==2.14.0` (built from source), `nvidia-curand` ([](../mcore/install.md)) |
```

Use `uv sync` rather than `pip install` so the version pins in `pyproject.toml` and `uv.lock` take effect.

## Supported GPUs

```{table}
:class: cw-22-78

| Mode | Hardware |
|---|---|
| `backend="cute"` (default, CuTe kernels) | Blackwell (`sm_100`, `sm_103`), Hopper (`sm_90`), Ampere (`sm_80`) |
| `backend="torch"` (PyTorch reference) | CPU and CUDA |
```

Unsupported GPUs raise `BundleArchUnsupported` or `RuntimeError` when `ChiPotential` is constructed ([](../simulations/errors.md)).

## Verify

```bash
python -c "from nvalchemi_models import load_model"       # import check (no GPU needed)
python -m pytest tests                                    # GPU tests skip automatically on CPU
python examples/relax.py --checkpoint model.safetensors   # runs relaxation on GPU; exits 0 when converged
```

Pass `--chi-checkpoint model.safetensors` to `pytest` to include tests that load a checkpoint.

## Package layout

The network architecture and CuTe kernels live in `nvalchemi_models.models.chi`. This repository provides the inference wrappers, Zarr data pipeline, and trainers ([](../development.md)).
