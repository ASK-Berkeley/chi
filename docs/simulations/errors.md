# Inference errors

Common exceptions raised when loading checkpoints or running predictions (`src/chi/inference/` and `nvalchemi_models.models.chi`). For checkpoint export and training errors, see [](../checkpoints.md) and [](../training/index.md).

## Checkpoint loading and presets

```{table}
:class: cw-30-35-35

| Exception | Cause | Fix |
|---|---|---|
| `ValueError: Missing 'nvalchemi_models.native' metadata` | Passed a raw training checkpoint (`state.pt` / `torch_dist`) instead of an exported `.safetensors` model | Export first with `scripts/export_checkpoint.py` or download a released model |
| `UnknownConfigKeys` (`ValueError`) | Checkpoint was written by a newer `nvalchemi-models` commit | Run `uv sync` to match `uv.lock` |
| `ReleaseFormatError` (`ValueError`) | Malformed release metadata in `.safetensors` header | Re-download the checkpoint; never edit release files in place |
| `TypeError: ChiModel does not support dtype casts` | Called `.half()` or `.to(dtype)` on the model | Only move devices with `.to(device)` and select precision via `high_precision=` |
| `PresetError: preset is required` / `unknown preset ...` | Missing or unrecognized `preset` name | Pass one of the valid presets listed in the error message |
| `PresetError: this checkpoint has no presets (format 1 export)` | Passed `preset=` to a format-1 export | Omit `preset=`; select the dataset with `dataset=` on `ChiPotential.from_checkpoint` or `dataset_id` per system |
| `PresetError` naming the file's datasets | A format-1 export that serves several datasets was called without a dataset | Pass `dataset=` to `ChiPotential.from_checkpoint`, or `dataset_id` per system |
| `PresetError: preset ... takes no charge / spin` | Nonzero charge or `spin != 1` on a neutral-singlet-only preset | Switch to a preset supporting charge/spin (e.g., `omol`) or reset to neutral singlet |
| `PresetError: ... is the LoRA variant ...` | Switching into or out of an exclusive LoRA variant after load | Pass `preset=<variant>` directly to `ChiPotential.from_checkpoint` |
```

## Kernels and execution

```{table}
:class: cw-30-35-35

| Exception | Cause | Fix |
|---|---|---|
| `CuteDslVersionUnsupported` (`RuntimeError`) | Installed `nvidia-cutlass-dsl` is not `4.9.x`, or its CUDA libraries do not match PyTorch's CUDA build | Run `uv sync` |
| `ValueError: backend='cute' requires a CUDA device, the model is on cpu; ...` | `backend="cute"` (the default) with a CPU model | Pass `backend="torch"` |
| `ValueError: backend must be 'cute' or 'torch', got ...` | Any other `backend` value | Pass `"cute"` or `"torch"` |
| `BundleArchUnsupported` / `RuntimeError: Chi has no native backend for sm_...` | GPU architecture is not covered by the CuTe kernel bundles | Run on Ampere (`sm_80`), Hopper (`sm_90`), or Blackwell (`sm_100`/`sm_103`), or pass `backend="torch"` |
| `KernelUnavailable` / `ModelOutsideContract` | Model configuration or call shape falls outside the CuTe pipeline contract | Pass `backend="torch"` |
| `DispersionUnavailable` (`RuntimeError`) | Passed `dispersion=` other than `"none"` | Omit `dispersion=` (runtime dispersion add-back is not included in this release) |
```

## Inputs and release envelope

```{table}
:class: cw-30-35-35

| Exception | Cause | Fix |
|---|---|---|
| `ValueError: non-finite positions or cell in the batch` | Diverged trajectory or bad geometry (`check_finite=True` or `systems_to_mapping`) | Reduce MD time step `dt` or inspect input coordinates |
| `ValueError: spin multiplicity (2S + 1) must be an integer >= 1, got 0` | Passed multiplicity `0` to `SystemInput` or `spin=0` in `atoms.info` | Pass the multiplicity `2S + 1` (`1` = singlet) |
| `ValueError: toolkit 'spin' is read as the spin multiplicity (2S + 1 >= 1)` | Passed `data.spin` below `1` to `ChiToolkitModel` | Pass the multiplicity `2S + 1` (`1` = singlet) |
| `TypeError: ... unexpected keyword argument 'spin'` | `SystemInput(spin=...)` from an older release | Use `multiplicity=2S + 1` |
| `TypeError: ... unexpected keyword argument 'optimized'` | `ChiPotential(optimized=...)` from an older release | Use `backend="cute"` or `"torch"` |
| `ValueError: name a dataset for every system of a batch, or for none` | Mixed `dataset=None` and explicit dataset names in `systems_to_mapping` | Specify `dataset` on all `SystemInput` items or none |
| `DensePeriodicRefused` (`ValueError`) | Periodic cell passed to `omol`, `omol_nodisp`, or `opoly` with `dense_periodic="plain"` | Load with `dense_periodic="image_sum"`, or use a periodic preset |
| `ImageSumTooLarge` (`MemoryError`) | PyTorch reference image sum exceeds GPU memory | Use `backend="cute"` |
| `PeriodicDenseRouteRefused` (`RuntimeError`, with a `code`) | A periodic cell on a molecular preset under `dense_periodic="image_sum"` that the dense periodic route cannot serve; see the codes below | Use a smaller cell, a non-periodic system, or a materials preset |
| `ReleaseEnvelopeRefused` (`rows_below_min`, `rows_above_max`, `slots_above_max`) | Padded atom rows outside `[64, 131072]` or neighbor list slots `> 1024` | Split the batch, use [domain decomposition](multi-gpu.md), or pass `backend="torch"` |
| `LatticeOverflowError` / `ListCapacityOverflow` / `RuntimeRefused` | Neighbor image count or arena memory exceeds static kernel limits | Check for collapsed cells/overlapping atoms, use domain decomposition, or pass `backend="torch"` |
```

## Large systems

`LargeSystemRefused` (`ValueError` carrying `.code`, `src/chi/inference/large_system.py`) is raised before execution when `ChiPotential.predict` cannot serve a large system ([](single-points.md)); underlying model-package exceptions are chained on `__cause__`.

```{table}
:class: cw-28-36-36

| `code` | Cause | Fix |
|---|---|---|
| `too_large` | System exceeds single-GPU or host memory for this model | Switch to a direct-force model, reduce atom count, or use [multi-GPU domain decomposition](multi-gpu.md) |
| `no_gpu_backend` | Large system requested with `backend="torch"` or on CPU | Run on CUDA with `backend="cute"` |
| `unsupported_model` | Custom architecture outside the supported size table | Use a standard model configuration |
| `process_group` | Called from inside an existing multi-rank `torch.distributed` group | Evaluate from a single process, or use `load_domain_predictor` (`examples/dd.py`) |
| `periodic_molecular` | Periodic or slab cell above `131,072` atoms on a molecular preset | Use a non-periodic system, a 3D-periodic materials preset, or `<= 131,072` atoms |
| `open_cell_materials` | Non-periodic or slab cell above `131,072` atoms on a materials preset | Use a 3D-periodic cell, a non-periodic molecular preset, or `<= 131,072` atoms |
```

`PeriodicDenseRouteRefused` (`RuntimeError` carrying `.code`, underlying error on `__cause__`) is raised for periodic cells on molecular presets under `dense_periodic="image_sum"`:

```{table}
:class: cw-28-36-36

| `code` | Cause | Fix |
|---|---|---|
| `periodic_tiles_size` | Padded atom rows (rounded to 128) exceed the default-class limit (`32,768`) | Reduce the cell's atom count |
| `memory_budget` | Step exceeds planned or available GPU memory | Reduce cell size or run on a larger-memory GPU |
| `periodic_dense_one_system` | Multiple periodic structures batched in a single call | Evaluate one periodic structure per call |
| `periodic_tiles_heads` | Model declares more than 12 dense attention heads | Use a standard model configuration |
| `periodic_dense_refused` | Other dense-periodic route refusal | Inspect `__cause__` for details |
```

## Multi-GPU domain decomposition

All ranks raise the same exception (`nvalchemi_models.models.chi.domain_decomposition`; see [](multi-gpu.md)):

```{table}
:class: cw-30-35-35

| Exception | Cause | Fix |
|---|---|---|
| `RuntimeRefused` (`no_optimized_pipeline`) | No CuTe pipeline or CUDA device available | Run one process per GPU on CUDA with `backend="cute"` |
| `ArchitectureRefused` | Unsupported GPU architecture or missing CuTe DSL | Run on Ampere (`sm_80`), Hopper (`sm_90`), or Blackwell (`sm_100`, `sm_103`) |
| `EmptyRankRefused` | Too many ranks for atom count (`N <= 128 * (world - 1)`) | Reduce rank count below the maximum reported in the message |
| `AtomsPerRankRefused` (gradient models) | Owned atoms per rank exceed `max_atoms_per_rank_gradient` (`131,072`) | Increase rank count as indicated in the message, or use a direct-force model |
| `DomainPresetRefused` | Unloaded LoRA variant, composition-routed `+U` preset, or mismatched `dataset_id` | Load with `preset=<variant>` up front, or pass the explicit PBE / PBE+U dataset |
| `DenseEmbeddingGroupRefused` | Dense embedding group active on a periodic cell or without dense heads | Use a non-periodic cell with dense heads, or a materials preset |
| `DenseAttentionHeadsRequired` | Non-periodic or slab cell on a model without active dense heads | Use a 3D-periodic cell or a molecular preset |
| `StressRefused` | `want_stress=True` on a non-3D-periodic cell or a head without stress | Pass `want_stress=False`, or use a 3D-periodic cell on a stress-capable model |
| `MemoryBudgetRefused` | Decomposition exceeds GPU or host memory budget | Add ranks (or set `gradient_inputs_on_host=False` when host-bound) |
| `HaloCapacityExceeded` | Halo atoms exceed static key-column capacity on a rank | Increase `halo_capacity_lower` / `halo_capacity_upper` in `DomainDecompositionOptions`, or add ranks |
```
