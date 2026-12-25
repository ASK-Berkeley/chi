# Sampler

`ToolkitBatchSampler` (`src/chi/data/batch_sampler.py`) groups shuffled virtual sample indices into contiguous atom-budget batches per rank. For training splits, epoch indices are persisted under `data.packing.index_cache_dir` and staged once per node in shared memory (`src/chi/data/shared_index_store.py`).

## Batching rules

1. **Shuffle & filter:** Epoch `e` uses seed `job.seed + e * 1009`. Samples with `natoms <= 0` are skipped; samples with `natoms > max_atoms_per_pack` are dropped and counted in `samples_filtered`.
2. **Greedy atom-budget packing:** Samples are appended in shuffled order until adding the next structure would exceed `max_num_samples_per_batch` (counted in `samples_capped`) or `max_atoms_per_rank`. Completed batches with at least `min_atoms` atoms are emitted.
3. **Per-rank striding:** With `G` global batches across `W` data-parallel ranks, rank `r` at step `k` reads global batch `r + k * W`. When `drop_last=False` (default), trailing slots past `G` wrap around; validation marks wrapped batches with `meta["is_padding_duplicate"] = True` so each structure is counted once.

## Persistent cache and `/dev/shm` staging

Building an epoch index inline on every rank duplicates multi-million-sample arrays in host RAM. When `data.packing.index_cache_dir` is set (default `${cluster.run_dir}/sampler_index_cache`), the `train` split uses a two-level index store:

- **Persistent cache (`<index_cache_dir>/<cache_key>/`):** stores `key.json` plus per-epoch `e<epoch>/{flat_index.npy,offsets.npy,meta.json}`. The 16-char SHA-1 `cache_key` (`src/chi/data/index_cache.py`) hashes `dataset_order`, `train.sampling`, `max_atoms_per_rank`, `max_atoms_per_pack`, `min_atoms`, `max_samples_per_batch`, `job.seed`, `split`, and `subsample` (independent of rank or node count). At load time, `meta.json` also checks `num_virtual`, `reader_real_sizes`, and `reader_total_atoms` against the live Zarr stores so modified stores invalidate stale entries automatically.
- **Node-local staging (`<cluster.sampler_index_root>/<job_id>/<cache_key>/e<epoch>/`):** `LOCAL_RANK 0` on each node copies (or builds via parallel Numba bucket-shuffle in `src/chi/data/index_kernels.py` and saves) `flat_index.npy` and `offsets.npy` into `/dev/shm/sampler_index` (or a configured NVMe path). All local ranks wait for `.ready` and `mmap` both arrays read-only, cleaning up `/dev/shm` at exit.

Runs sharing `cluster.run_dir` reuse `<run_dir>/sampler_index_cache` automatically across fresh launches and resumes, and log the cache outcome at startup:

```text
[chi startup] sampler index: loading from cache <index_cache_dir>/<cache_key>/e0
[chi startup] sampler index: building (no cached index for key <cache_key> under <index_cache_dir>; the closest cached key <other> differs in max_atoms_per_rank 20000 -> 700)
```

If concurrent jobs miss the same key simultaneously, the first to finish publishes the entry atomically and the others produce identical bytes. Startup warns if `data.packing.index_cache_dir` is `null` or points at a node-local path (`/dev/shm`, `/tmp`, `/var/tmp`, `/run`, or `cluster.sampler_index_root`).

## Pre-building on a CPU node (`scripts/build_sampler_index.py`)

To avoid spending GPU wall time building epoch 0 on a cache miss, pre-build the index on an exclusive CPU node using the exact root config and data/packing/seed overrides of the training job:

```bash
srun -p <cpu_partition> --exclusive python scripts/build_sampler_index.py -c configs/chi/commonchem.yaml cluster=<name>
python scripts/build_sampler_index.py -c configs/chi/commonchem.yaml cluster=<name> --check   # exits 0 when cached
```

`build_sampler_index.py` resolves the config identically to the trainers, writes the cached epoch files under `data.packing.index_cache_dir`, and prints elapsed time and peak RSS. Useful flags: `--epochs 0,1` (build multiple epochs), `--cache-dir` (override `index_cache_dir`), and `--threads` (cap Numba thread count).

## Fallback and `require_staged_index`

- **During iteration:** Ranks synchronize staging status via `all_reduce`. If staging failed on any rank and `data.packing.require_staged_index` is `false` (default), all ranks fall back together to an inline `torch.randperm` build. On large multi-GPU nodes where inline builds would exhaust host RAM, set `data.packing.require_staged_index: true` to fail fast with `SharedIndexUnavailable` instead.
- **During resume count probes:** Because `index_kernels.build_index` (bucket-shuffle) and the inline `torch.randperm` path produce slightly different batch counts, non-collective epoch-length probes never fall back inline; instead, `MicrobatchStream` reads batch counts from `meta.json` and caches walked epoch counts in `<save_dir>/epoch_batch_counts.json`.
