# Mixture weights

`compute_sampling_ratios` (`src/chi/data/multi_dataset.py`) assigns an expansion ratio `r_i` to each reader in a split. `MultiToolkitDataset` exposes a virtual span of `int(r_i * size_i)` samples per reader and maps virtual indices back to physical records via modulo wrap `(idx - offset_i) % size_i`.

## Sampling modes (`data.<split>.sampling.type`)

| `type` | Ratio `r_i` | Notes |
|---|---|---|
| `explicit`, `weighted` | `entries[i].weight` (default `1.0`) | `entries` must align 1:1 with readers; used for `train` |
| `balanced` | `max(sizes) / size_i` | Repeats smaller readers to match the largest reader |
| `temperature` | Proportional to `(size_i / total_size)^(1/T)`, scaled so the largest reader has `r_i = 1.0` | Requires `sampling.temperature >= 1.0`; `T = 1.0` weights by dataset size |

When `training.schedule.full_validation: true`, validation streams ignore mixture weights and evaluate every validation split once (`r_i = 1.0`).

## Why `0 < weight < 1` is rejected

Because virtual indices wrap by modulo, setting `0 < int(r_i * size_i) < size_i` would sample only a prefix of that store and never visit the remaining structures. `MultiToolkitDataset` rejects any weight in `(0, 1)` with `ValueError`. Keep all active weights `>= 1` and adjust relative proportions by scaling up the other stores' weights (`weight = 0` is allowed and excludes the entry).

## Subsampling (`data.subsample`)

For data-efficiency experiments on `train` splits, `data.subsample: {frac, seed}` (`0 < frac < 1`) restricts each reader to a deterministic uniform subset of `max(1, round(frac * size_i))` records while preserving the virtual epoch span `int(r_i * size_i)`. `subsample` is included in the sampler index cache key ([](sampler.md)).

## Per-sample metadata

`MultiToolkitDataset` attaches `dataset_id` (index in `sorted(data.dataset_order)`), `sample_uid` (`(reader_idx << 40) | record_idx`), and `eval_group_id` (index in `sorted(set("{dataset}_{split}"))`) to every loaded structure.
