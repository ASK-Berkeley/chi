# Site paths and data

Training requires two site paths: the Zarr dataset root (`cluster.data_path_full`) and an output directory for checkpoints, logs, and sampler caches (`cluster.run_dir`).

Copy `configs/chi/cluster/example.yaml` to `configs/chi/cluster/<name>.yaml` (`local*.yaml` is git-ignored), fill in both paths, and pass `cluster=<name>`, or override them directly on the command line:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml \
    cluster.data_path_full=/path/to/zarr/datasets cluster.run_dir=/path/to/runs
```

If either key is unset, startup fails immediately (`check_site_paths` in `src/chi/config/runconfig.py`).

## Data pipeline

Datasets and splits are declared under `configs/chi/data/catalog/`, weighted in `configs/chi/data/mixture/`, indexed by `ToolkitBatchSampler` (staged in node-local memory under `cluster.sampler_index_root`), and bin-packed into fixed-shape `ChiBatch` microbatches (`data.packing.max_atoms_per_pack`, `max_atoms_per_rank`). Full details: [](../data/index.md).

## Loader and staging keys

Defaults live in `configs/chi/cluster/example.yaml` and `configs/chi/data/mixture/*.yaml`:

| Key | Default | Description |
|---|---|---|
| `cluster.sampler_index_root` | `/dev/shm/sampler_index` | Node-local directory for staged epoch sampler indices (point at local NVMe if `/dev/shm` is small) |
| `data.packing.require_staged_index` | `false` | Fail instead of building the index inline per rank in host RAM when the shared staged index is missing |
| `data.loader.zarr_threads` | `4` | Per-process I/O and decompression threads in `src/chi/data/zarr_direct.py` |
| `data.loader.zarr_max_open_files` | `256` | Maximum open shard file descriptors cached per array |
| `data.loader.stream_wait_log_interval` | `0` | Log mean/max dataloader wait every `N` batches on rank 0 (`0` disables, toolkit trainer only) |
