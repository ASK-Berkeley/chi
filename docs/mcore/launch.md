# Launch

`chi.trainers.mcore.pretrain` (`src/chi/trainers/mcore/pretrain.py`) composes a Hydra root config, translates training flags via `to_megatron_argv`, and calls Megatron's `pretrain()`. It must be launched with `torchrun`.

## Single node

```bash
torchrun --standalone --nproc-per-node=8 -m chi.trainers.mcore.pretrain \
    -c configs/chi/commonchem.yaml cluster=<name> [hydra overrides...]
```

`-c` / `--config` selects the root YAML; all remaining tokens are passed to Hydra (`compose(overrides=...)`).

## Multi-node

Launch on every node with `torchrun` rendezvous arguments (`WORLD_SIZE` sets `data_parallel_size`, which scales `training.batch.global_batch_size`):

```bash
torchrun --nnodes=<N> --nproc-per-node=<G> --rdzv-backend=c10d --rdzv-endpoint=<host>:<port> \
    -m chi.trainers.mcore.pretrain -c configs/chi/commonchem.yaml cluster=<name> \
    data.packing.require_staged_index=true
```

Setting `data.packing.require_staged_index=true` prevents ranks from falling back to per-rank inline index construction in host RAM if the shared sampler index is unavailable ([](../data/sampler.md)).

## Startup checks

Before calling Megatron `pretrain()`, `main()` verifies PyTorch `2.15.x`, resolves the Hydra config, checks `cluster.data_path_full` and `cluster.run_dir`, rejects toolkit-only knobs (`training.finetune.enabled`, `val_fixed_num_packs != "train"`), and configures TF32 / cuBLAS fp32 emulation prior to creating any CUDA handles.

| Error | Cause and fix |
|---|---|
| `chi.trainers.mcore.pretrain must be launched under torchrun.` | Invoked with plain `python`; launch with `torchrun` |
| `the site paths are not set: ...` | Set `cluster=<name>` or pass `cluster.data_path_full=... cluster.run_dir=...` |
| `knobs the mcore trainer would ignore are set: [...]` | Unset `training.finetune.enabled` / `val_fixed_num_packs` or use `chi.trainers.toolkit.main` |
| `training.schedule sets both train_iters=... and train_samples=...` | Set the unused stop key to `null` |
