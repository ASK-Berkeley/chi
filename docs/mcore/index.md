# Megatron-Core trainer

`chi.trainers.mcore` trains the Chi network inside Megatron-Core's pretrain loop (`torch_dist` checkpointing, distributed Adam optimizer, overlapped grad-reduce/param-gather, and LR schedules), sharing the `chi.data` Zarr pipeline, `ChiTrainModel` losses, and Hydra configuration tree with the toolkit trainer.

```{toctree}
:maxdepth: 1

install
launch
config
checkpoints
routes
vs_toolkit
```

## Module map (`src/chi/trainers/mcore/`)

| Component | Module / script |
|---|---|
| Entry point | `chi.trainers.mcore.pretrain:main` (launched via `torchrun`) |
| Hydra → Megatron argv | `chi.trainers.mcore.configs.to_megatron_argv` |
| Model wrapper & build | `chi.trainers.mcore.model` (`McoreChiModel`, `build_mcore_model`, `native_state_dict`) |
| Data iterator | `chi.trainers.mcore.stream` (wraps `chi.data` readers, sampler, and packing) |
| Capturable optimizer step | `chi.trainers.mcore.async_step.AsyncStepBoundary` over Transformer Engine `FusedAdam` |
| EMA, spike skip, envelope LR, retention | `chi.trainers.mcore.training_features.TrainingFeatureManager` |
| Metrics & W&B logging | `chi.trainers.mcore.mcore_logging.McoreLogger` |
| Checkpoint export | `scripts/export_mcore_checkpoint.py` |

Parameters inside `McoreChiModel` carry a `potential.` prefix (`group_losses.*` for loss buffers, `distill_proj.*` for student projections); `native_state_dict` strips `potential.` when exporting `.safetensors`.
