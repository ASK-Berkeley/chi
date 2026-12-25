# SPDX-License-Identifier: Apache-2.0
"""Build the training split's sampler index before training, on a CPU node::

    python scripts/build_sampler_index.py -c configs/chi/<root>.yaml cluster=<name> [hydra overrides ...]
    python scripts/build_sampler_index.py -c configs/chi/<root>.yaml cluster=<name> --check

The run config is composed as the trainers compose it, and the index is written under ``data.packing.index_cache_dir`` with the
key and the bytes a trainer writes on a cache miss, so every later run of that root with the same data, mixture, packing and seed
loads it (``[chi startup] sampler index: loading from cache ...``) instead of building it at start. Nothing here touches a GPU,
builds a model or initialises ``torch.distributed``.

The key hashes ``data.dataset_order``, the training mixture's ``sampling``, ``data.packing.max_atoms_per_rank``,
``max_atoms_per_pack``, ``min_atoms``, ``max_samples_per_batch``, ``job.seed`` and ``data.subsample``; pass a changed value as a
Hydra override (``data.packing.max_atoms_per_rank=...``). The number of ranks is not part of it: one index serves any world size.
Only the training split is cached (validation and test batches are built exactly at start).

``--check`` reports a hit or the reason of a miss without building; the exit code is 0 on a hit and 1 on a miss.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


# numpy's huge-page hint stalls every first touch on nodes with transparent-hugepage defrag=madvise; a user's own value wins
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")


def _peak_rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return float("nan")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-c", "--config", required=True, help="Root config YAML (configs/chi/<root>.yaml).")
    parser.add_argument("--epochs", default="0", help="Comma-separated epochs to build (default 0, the first epoch).")
    parser.add_argument("--cache-dir", default=None, help="Override data.packing.index_cache_dir.")
    parser.add_argument(
        "--threads", type=int, default=None, help="CPU threads of the index build (default: every core)."
    )
    parser.add_argument("--check", action="store_true", help="Report a hit or the reason of a miss; build nothing.")
    args, overrides = parser.parse_known_args(argv)

    if args.threads:
        os.environ["NUMBA_NUM_THREADS"] = str(
            args.threads
        )  # read when numba loads, before the index kernels import it
    from hydra import compose, initialize_config_dir

    from chi.config.runconfig import build_resolved_config, set_active_run_config
    from chi.data.index_cache import cache_key_fields, compute_cache_key, epoch_dir, memoized_reader_fingerprint
    from chi.data.microbatch import MicrobatchStream
    from chi.data.shared_index_store import cache_miss_reason, save_index

    config_path = Path(args.config).resolve()
    if args.cache_dir:
        overrides = [*overrides, f"data.packing.index_cache_dir={args.cache_dir}"]
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        cfg = compose(config_name=config_path.stem, overrides=overrides)
    run_cfg = build_resolved_config(cfg, world_size=1)  # the world size sets the global batch only, not the index
    set_active_run_config(run_cfg)
    base = run_cfg.data.packing.get("index_cache_dir")
    if not base:
        print("data.packing.index_cache_dir is null: nothing is cached; set it or pass --cache-dir", file=sys.stderr)
        return 2
    key = compute_cache_key(run_cfg, "train")
    fields = cache_key_fields(run_cfg, "train")
    cache_dir = os.path.join(str(base), key)
    print(f"key {key}: {cache_dir}", flush=True)

    t0 = time.monotonic()
    # the trainers' own train dataset (readers, mixture ratios, subsample) and sampler arguments; no model fields are needed
    stream = MicrobatchStream(run_cfg, split="train", num_replicas=1, rank=0, model_config={})
    dataset = stream.dataset
    print(f"dataset: {len(dataset):,} samples in the epoch, opened in {time.monotonic() - t0:.1f} s", flush=True)

    missed = 0
    for epoch in (int(e) for e in args.epochs.split(",") if e.strip()):
        sampler = stream._build_sampler(epoch, 0)
        reason = cache_miss_reason(
            cache_dir, epoch, len(dataset), memoized_reader_fingerprint(dataset), key_fields=fields
        )
        if reason is None:
            print(f"epoch {epoch}: cached at {epoch_dir(cache_dir, epoch)}", flush=True)
            continue
        missed += 1
        print(f"epoch {epoch}: not cached ({reason})", flush=True)
        if args.check:
            continue
        from chi.data.index_kernels import build_index

        t = time.monotonic()
        flat, offsets, meta = build_index(
            dataset,
            max_atoms_per_rank=sampler.max_atoms_per_rank,
            max_atoms_per_pack=sampler.max_atoms_per_pack,
            min_atoms=sampler.min_atoms,
            max_num_samples_per_batch=sampler.max_num_samples_per_batch,
            shuffle=sampler.shuffle,
            seed=sampler.seed,
            epoch=sampler.epoch,
        )
        built = time.monotonic() - t
        out = save_index(cache_dir, epoch, flat, offsets, meta, key_fields=fields)
        print(
            f"epoch {epoch}: built {meta['num_batches']:,} batches in {built:.1f} s, "
            f"{(flat.nbytes + offsets.nbytes) / 1024**3:.2f} GB written to {out} in {time.monotonic() - t - built:.1f} s; "
            f"peak memory {_peak_rss_gb():.1f} GB",
            flush=True,
        )
    return 1 if args.check and missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
