# Data errors

Common exceptions and warnings raised by `src/chi/data/` when opening Zarr stores, building mixtures, staging sampler indices, or packing batches. Config-level validation errors are listed in [](../configuration/refusals.md).

## Zarr stores and shard reader (`zarr_reader.py`, `zarr_direct.py`)

| Error / warning | Cause and fix |
|---|---|
| `FileNotFoundError: Zarr store does not exist at <src>` / `<src> is not a Zarr store` | Missing directory, wildcard glob, or directory without `.zarr` suffix / `zarr.json`; point `cluster.data_path_full` or `data.catalog.<ds>.splits.<split>.src` at a Zarr store |
| `Zarr store ... has no 'store_version' attribute (required)` / `no 'all_active' attribute (required)` | Store write was interrupted before sealing (`store_version` is written last) or was not created by `write_store`; rebuild the store |
| `Zarr store ... carries conflicting values for '<name>'` | Bare and `<word>_`-prefixed attribute keys exist with different values; remove the stale key |
| `Zarr store ... has store_version=<v>, but this reader expects 3` / `carries soft-deleted samples` | Incompatible store version, or a store with soft-deleted samples; rebuild as a dense store ([](format.md)) |
| `d3_correction='subtract' but the store has no complete ... side arrays` | Use `d3_correction: keep` or populate the D3 side arrays |
| `OSError: <shard>: shard index crc32c mismatch` / `short chunk read` | Corrupted shard file on disk; re-stage or rebuild the store |
| `WARNING: ZarrReader ...: direct reads unavailable ...; using zarr.` | Store is not row-sharded with `bytes` + `blosc`; reads proceed via `zarr-python` (slower) |

## Mixture and sampling (`multi_dataset.py`)

| Error | Cause and fix |
|---|---|
| `MultiToolkitDataset sampling weight < 1 TRUNCATES a store to a prefix` | Explicit mixture weights in `(0, 1)` are forbidden; keep active weights `>= 1` and raise other stores' weights instead ([](mixture.md)) |
| `sampling.entries must be 1:1 with the readers in the same order` | Mismatch between `sampling.entries` and constructed readers |
| `sampling.temperature must be >= 1.0` | Set `temperature >= 1.0` when `sampling.type: temperature` |
| `data.<split>.sampling references dataset '<name>' absent from data.dataset_order` | Add `<name>` to `data.dataset_order` and `data.catalog` (raised by the Megatron-Core stream, `trainers/mcore/stream.py`) |

## Shared index staging and packing (`shared_index_store.py`, `packing.py`)

| Error / warning | Cause and fix |
|---|---|
| `SharedIndexUnavailable` (`require_staged_index=true` or during a count probe) | `LOCAL_RANK 0` failed to build or copy the index into `cluster.sampler_index_root` (check `/dev/shm` free space or point `cluster.sampler_index_root` at local NVMe; inspect rank 0 logs for the underlying error) |
| `Timed out after 1800s waiting for LOCAL_RANK 0 to stage the shared index marker` | Slow filesystem or hung `LOCAL_RANK 0` during initial cache generation |
| `Graph <i> has <n> atoms, which exceeds max_atoms_per_pack=<A>` | Direct `pack_batch` call bypassed sampler filtering; raise `max_atoms_per_pack` or filter upstream |
| `WARNING: Packing overflow: FFD produced <m> packs but fixed_num_packs=<P>; dropping ...` | Batch atom distribution fragmented across more than `fixed_num_packs` bins; lower `data.packing.max_atoms_per_rank` or raise `data.packing.fixed_num_packs` |
| `WARNING: Dropped <k> sample(s) with a non-finite position or cell` | Corrupted geometry in a store; dropped automatically and counted in `num_samples_dropped_nonfinite` |
