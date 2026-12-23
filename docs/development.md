# Development notes

How the code is laid out, how to check a change, and the rules a change follows. For using the repository, see
[README.md](../README.md) and [AGENTS.md](../AGENTS.md).

## What this repository is

χ₀ (Chi) is a graph-free transformer machine-learning interatomic potential. This repository holds the inference front ends
(ASE calculator, nvalchemi-toolkit model), the trainers (nvalchemi-toolkit and Megatron-Core), fine-tuning, distillation, the
Zarr data pipeline and the Hydra configs. The network, the native checkpoint format and the CuTe kernels are not here: they are
in the model package `nvalchemi-models` (`nvalchemi_models.models.chi`).

## Layout

| Path | Contents |
|---|---|
| `src/chi/inference/` | `ChiPotential` (`potential.py`), the ASE calculator, the toolkit model, `dispersion/` |
| `src/chi/config/` | run config -> model config (`runconfig.py`), fine-tune keys (`finetune.py`), precision, slot ownership (`head_kinds.py`), the torch version check |
| `src/chi/data/` | Zarr readers, the multi-dataset sampler and its index cache, packing into batches |
| `src/chi/trainers/toolkit/` | the nvalchemi-toolkit trainer: entry point `main.py`, losses, metrics, `hooks/` (checkpoint, EMA, logging, ...) |
| `src/chi/trainers/mcore/` | the Megatron-Core trainer (`pretrain.py`); imports `megatron` only inside this package |
| `src/chi/trainers/shared/`, `src/chi/trainers/logging/` | pieces both trainers use (distributed setup, features, metric keys) |
| `src/chi/finetune/` | new output slots, LoRA, initialisation from a checkpoint |
| `src/chi/distill/` | teacher -> student distillation |
| `src/chi/export/` | a training checkpoint -> a native file (`checkpoint.py`), fine-tune variants, the 1-slot cut of a release |
| `configs/chi/` | Hydra roots (`commonchem*.yaml`) and their groups (`cluster/`, `model/`, `training/`, `data/`, `supervision/`, ...) |
| `scripts/` | user commands: `export_checkpoint.py`, `export_finetune_variant.py`, `export_mcore_checkpoint.py`, `cut_release_slot.py`, `graft_direct_to_gradient.py`, `distill_phase2_convert.py`; `scripts/tools/` holds repository tooling |
| `examples/` | one script per task, each ending with one `RESULT` line (`docs/examples.md`) |
| `tests/` | mirrors `src/chi/` (`tests/inference/`, `tests/trainers/toolkit/`, ...); `tests/fixtures/` holds the tiny configs |
| `docs/` | `examples.md`, `mcore.md` |

## Environment

Python 3.13, [uv](https://docs.astral.sh/uv/) and a CUDA 13 driver. From the repository root:

```bash
uv sync --extra cu13
```

torch is pinned to 2.15 (`torch>=2.15,<2.16` in `pyproject.toml`): the training entry points refuse other versions. The
optimized kernels need `nvidia-cutlass-dsl` 4.9, which `uv sync` installs. The Megatron-Core trainer needs
`uv sync --extra cu13 --extra mcore` (it builds Transformer Engine; see [mcore.md](mcore.md) for the compiler wheels).

The model package is a dependency (`nvalchemi-models` in `pyproject.toml`). Model, checkpoint-format and kernel changes go to
that package, not here; this repository calls `nvalchemi_models.models.chi` (`ChiModel`, `prepare_execution`, the training
routes in `nvalchemi_models.models.chi.training`).

## Tests

```bash
python -m pytest tests                           # the whole suite; tests that need a GPU skip without one
python -m pytest tests/inference -q              # one area
python -m pytest tests --cuda-only               # skip the tests that would fall back to CPU
python -m pytest tests --chi-checkpoint model.safetensors   # also the tests that load a trained model (CUDA)
```

- GPU tests are marked with `skipif` on `torch.cuda.is_available()` (`tests/conftest.py: cuda_only`); there is no `cuda`
  marker to select or deselect.
- Pytest options for the tests that need data: `--chi-data-path DIR` (the Zarr dataset root: runs the validation-store coverage
  test and the real-checkpoint export test against it), `--chi-val-workers N` (that coverage test's worker count, default 16).
- `tests/trainers/mcore/` skips without the `mcore` extra.
- `tests/conftest.py` restores the process-wide state after every test (the active run config, the metric caches, the fused
  route hooks). A new process-wide switch is restored there too.
- `test_every_root` builds every root in `configs/chi/`, including git-ignored `local_*` roots that `cut_release_slot.py
  --root-name` wrote; remove those before running the suite.

## Lint, format, license header

```bash
ruff check .
ruff format --check .
python scripts/tools/check_license_header.py      # every tracked file; or pass file names
```

`ruff.toml` scopes the lint to `src/chi`, `tests`, `examples` and `scripts` and targets Python 3.12 syntax. The package
installs and is tested on Python 3.13 (`requires-python = ">=3.13, <3.14"`), but `src/` must also run under 3.12, so nothing
newer than 3.12 may land there. `.pre-commit-config.yaml` runs the same three checks plus the test suite.

## Conventions

- **License header.** A new file starts with the plain `# SPDX-License-Identifier: Apache-2.0` line. Files that already carry
  the two-line NVIDIA header keep it unchanged. The checker accepts both forms and fails a missing or altered one.
- **Names say what they compute.** Functions, config keys and test names describe the quantity or the operation, not a
  ticket, an experiment or a person.
- **No measurement without its setup.** A number in a docstring, comment or document states what was run: model, preset,
  precision class, system, device.
- **Config fields.** A run config field maps to the model config in `src/chi/config/runconfig.py`; an unknown key in
  `model.routes` or `training.finetune` is refused when the config loads.
- **Precision classes.** The default class (bf16 numerics) and the high-precision class are the only two; inference takes the
  class from the checkpoint's serving record or from `high_precision=` (`src/chi/inference/potential.py: with_precision`).

## Do not touch

- Released checkpoint files (`model.safetensors`): read them, never rewrite them in place. Exports write new files.
- `uv.lock` by hand: change `pyproject.toml` and run `uv lock`.
- `NOTICE` and `.licenses/`: legal text, edited only with the maintainers.
- Generated `configs/chi/local_*.yaml` and `configs/chi/supervision/local_*.yaml`: written by `cut_release_slot.py`, git-ignored.

## Adding things

- **A config root.** Compose it from the existing groups in `configs/chi/` (start from `commonchem.yaml` or
  `commonchem_gradft.yaml`); `test_every_root` builds it.
- **A dataset.** Add its splits to a `configs/chi/data/catalog/` file (paths under `${cluster.data_path_full}`), its weight
  to `data/mixture/` (an expansion ratio; a weight below 1 is refused), its energy statistics to `data/stats/` and its per-element references
  to `data/element_refs/`; the supervision group maps it to an output slot.
- **A fine-tune.** New level of theory: `training.finetune.new_slot` (keys in `configs/chi/training/default.yaml` and
  `src/chi/config/finetune.py`). Fine-tune of a release: `scripts/cut_release_slot.py`, then `training.finetune.lora`, then
  `scripts/export_finetune_variant.py` ([training.md](training.md#lora-fine-tuning-of-a-released-model)).
