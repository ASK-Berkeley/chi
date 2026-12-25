# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Epoch-cycling microbatch stream over the Chi datapath (toolkit path).

``MicrobatchStream`` drives the toolkit trainer's external data iterator;
``DataStream`` is a thin adapter injecting DP rank/world and the resume
offset (batches yield on CPU — the strategy owns the device move).

The multi-process trainer ``ToolkitMicrobatchIterator`` is an INDEPENDENT reimplementation of
the same epoch-cycling contract (does NOT wrap this class); both build on the
``chi.data`` primitives, so the two must be kept in behavioral parity by hand
— a config knob honored by one and not the other is a real divergence.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Any

from .adapters import adapt_input
from .batch import ChiBatch
from .batch_sampler import (
    ToolkitBatchSampler,
    collate_toolkit_atom_budget_samples,
    make_toolkit_atom_budget_dataloader,
)
from .index_cache import cache_key_fields
from .multi_dataset import MultiToolkitDataset, compute_sampling_ratios
from .reader_factory import direct_read_options, make_reader, train_subsample_from_config
from .shared_index_store import staging_root_of
from .transforms import rotation_transform


logger = logging.getLogger(__name__)

__all__ = [
    "MicrobatchStream",
    "collate_samples",
]


class _PaddingMarkedLoader:
    """Stamp ``meta["is_padding_duplicate"]`` on wrap-padded batches.

    ``ToolkitBatchSampler`` (``drop_last=False``) equalizes per-rank counts by
    repeating the epoch's first batches; the fetch path drops the sampler identity,
    so the flag is stamped here (after collate). Validation accumulators skip flagged
    batches to count each global batch once while keeping equal per-rank counts.
    """

    def __init__(self, loader: Any, sampler: ToolkitBatchSampler) -> None:
        self.loader = loader
        self.sampler = sampler

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Any:
        pad_positions = self.sampler.padding_duplicate_positions()
        for position, batch in enumerate(self.loader):
            if position in pad_positions:
                meta = getattr(batch, "meta", None)
                if isinstance(meta, dict):
                    meta["is_padding_duplicate"] = True
            yield batch


def _plain_container(value: Any) -> Any:
    """OmegaConf node -> plain python, so fingerprints JSON-round-trip stably.

    Mirrors ``index_cache._to_plain``, kept local to avoid eagerly importing
    ``index_cache``'s numba dependency.
    """
    from omegaconf import OmegaConf  # lazy: config-only consumers skip omegaconf

    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, tuple):
        return list(value)
    return value


# Sentinel: ``collate_samples`` takes ``fixed_num_packs`` from the model config (the
# train contract) unless the caller overrides it. A module-level object, not ``None``,
# because ``None`` is itself a meaningful override (dynamic pack count).
_PACKS_FROM_CONFIG = object()


def collate_samples(
    samples: Sequence[Any],
    *,
    config: Any,
    dataset_key_to_id: dict[str, int],
    eval_group_id_to_name: dict[int, str] | None = None,
    apply_filters: bool = False,
    fixed_num_packs: Any = _PACKS_FROM_CONFIG,
) -> ChiBatch:
    """Collate toolkit samples and pack them into an ``ChiBatch``.

    ``apply_filters``: the train stream's training-time sample filters (force-max);
    val streams leave it off. ``fixed_num_packs``: override of the config's pack count
    (``None`` = as many packs as FFD needs); the toolkit VAL stream passes ``None`` so a
    validation batch never drops the size-biased overflow packs a fixed train-sized count
    would force (``pack_batch`` is fail-soft) -- validation must score every row.

    Module-level (not a closure) so ``functools.partial`` of it pickles for
    ``num_workers > 0`` dataloaders.
    """
    toolkit_batch = collate_toolkit_atom_budget_samples(samples)
    extra = {} if fixed_num_packs is _PACKS_FROM_CONFIG else {"fixed_num_packs": fixed_num_packs}
    return adapt_input(
        toolkit_batch,
        config=config,
        head_specs=config.heads,
        dataset_key_to_id=dataset_key_to_id,
        eval_group_id_to_name=eval_group_id_to_name,
        apply_filters=apply_filters,
        **extra,
    )


def resolve_padded_epoch_offset(
    total_global_batches: int, count_fn: Any, num_replicas: int, *, first_epoch: int = 0
) -> tuple[int, int]:
    """``(epoch, in-epoch global offset)`` of ``total_global_batches`` consumed, walking the rank-padded epochs.

    Each epoch serves ``ceil(count / num_replicas) * num_replicas`` global batches (the sampler pads every rank to
    the same length with wrap duplicates); offsets inside an epoch's padded tail resume at the next epoch's start.
    ``count_fn(epoch)`` is that epoch's (unpadded) global batch count. The multi-process trainer stream walks the same counts
    unpadded (``trainers.mcore.resume_utils.resolve_epoch_offset``); the two give the same per-rank position
    (``offset // num_replicas``) at the resume points.
    """
    remaining = int(total_global_batches)
    epoch = int(first_epoch)
    while True:
        num_global = int(count_fn(epoch))
        if num_global <= 0:
            raise RuntimeError(f"Sampler epoch {epoch} produced no batches; cannot resume.")
        served = math.ceil(num_global / num_replicas) * num_replicas
        if remaining < num_global:
            return epoch, remaining
        remaining = max(0, remaining - served)
        epoch += 1
        if remaining == 0:
            return epoch, 0


class MicrobatchStream:
    """Infinite epoch-cycling iterator of packed multi-dataset batches.

    Yields CPU ``ChiBatch``es; adapters own any device move. Sampler epochs are
    seeded ``job.seed + epoch * 1009``; the dataset-id namespace is
    ``sorted(data.dataset_order)``, shared with the model's stacked ``(K, D)``
    tables (each reader stamps its dataset_id so the collated ``dataset_id``
    indexes the matching row).

    Resume contract (train only): ``start_global_batch`` is the number of
    trainer-consumed global sampler-batches (per-rank batch count x save-time DP
    world), DP-size invariant (the global batch list is built from
    ``max_atoms_per_rank``). ``_resolve_resume_position`` maps multi-epoch
    offsets to ``(epoch, within-epoch offset)`` by walking epochs and recomputing
    each epoch's deterministic count; each epoch serves
    ``rank_length(num_global) * num_replicas`` batches (rank padding wraps up to
    W-1 duplicates — offsets in that padded tail resume at the next epoch's
    start). Walked counts cache in the optional ``epoch_counts_cache`` sidecar.

    Args:
        run_cfg: Resolved run config (``build_resolved_config`` output).
        split: ``"train"`` | ``"val"`` | ``"test"`` (``"valid"`` is an alias).
        num_replicas: DP world size (adapter-injected).
        rank: DP rank (adapter-injected).
        start_global_batch: Train-stream resume offset (trainer-consumed global
            sampler-batches); may span multiple sampler epochs.
        epoch_counts_cache: Optional JSON sidecar caching per-epoch global batch
            counts (rank 0 writes; ignored when stale).
        model_config: Pre-built ``ChiConfig`` for the collate; built from
            ``run_cfg`` when omitted.
    """

    _SPLIT_ALIASES: dict[str, str] = {"valid": "val"}

    def __init__(
        self,
        run_cfg: Any,
        *,
        split: str,
        num_replicas: int,
        rank: int,
        start_global_batch: int = 0,
        epoch_counts_cache: str | None = None,
        model_config: Any | None = None,
        toolkit_batches: bool = False,
    ) -> None:
        self.toolkit_batches = (
            toolkit_batches  # distillation: yield toolkit Batches (the teacher scorer's input), unpacked
        )
        key = self._SPLIT_ALIASES.get(split, split)
        if key not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {split!r}; expected 'train', 'val' or 'test'.")
        mixture = run_cfg.data.get(key)
        sampling = mixture.get("sampling") if mixture is not None else None
        if sampling is None:
            raise ValueError(f"data.{key}.sampling is required for split={key}.")
        entries = list(sampling.get("entries") or [])
        if not entries:
            raise ValueError(f"data.{key}.sampling.entries is empty for split={key}.")

        # Canonical id namespace shared with the model's (K, D) tables.
        dataset_order = list(run_cfg.data.dataset_order)
        dataset_key_to_id = {name: i for i, name in enumerate(sorted(dataset_order))}

        names: list[str] = []
        readers: list[Any] = []
        dataset_ids: list[int] = []
        # Per-reader reporting-only label "{dataset}_{split}" (matches the multi-process trainer),
        # parallel to dataset_ids; lets val report one metric per split even
        # though all splits of a dataset share dataset_id.
        eval_groups: list[str] = []
        for entry in entries:
            name = str(entry["dataset"])
            if name not in dataset_key_to_id:
                raise ValueError(
                    f"data.{key}.sampling references dataset '{name}' absent "
                    f"from data.dataset_order ({dataset_order})."
                )
            catalog_entry = run_cfg.data.catalog.get(name)
            if catalog_entry is None:
                raise ValueError(f"data.catalog has no entry for dataset '{name}'.")
            # Each mixture entry's own split: wins (stream key is the default),
            # so one val stream can fan out across a dataset's catalog splits.
            entry_split = str(entry.get("split", key))
            catalog_split = catalog_entry.splits.get(entry_split)
            if catalog_split is None or not catalog_split.get("src"):
                raise ValueError(
                    f"data.catalog.{name}.splits.{entry_split}.src is required "
                    f"(split entry {entry_split!r} for stream split {key})."
                )
            names.append(name)
            # YAML calls it sample_n; the reader calls it limit.
            readers.append(
                make_reader(
                    catalog_split.src,
                    limit=catalog_split.get("sample_n"),
                    canonical_cell=bool(run_cfg.data.get("canonical_cell", False)),
                    # Catalog knob (D3-corrected splits only): keep | subtract the stored D3 correction.
                    d3_correction=str(catalog_split.get("d3_correction", "keep")),
                    **direct_read_options(run_cfg),
                )
            )
            dataset_ids.append(dataset_key_to_id[name])
            eval_groups.append(f"{name}_{entry_split}")

        # full_validation: evaluate every dataset's capped val split deterministically
        # (uniform ratios, no shuffle/aug). Wrap-duplicate batches are flagged so
        # accumulators count each once. Otherwise use the weighted mixture.
        full_validation = bool(run_cfg.training.schedule.get("full_validation", False))
        exact_val = key == "val" and full_validation
        if exact_val:
            ratios = [1.0] * len(readers)
        else:
            ratios = compute_sampling_ratios([len(r) for r in readers], names, sampling)
        augment = key == "train" and bool(mixture.get("augment_rotation", True))
        transforms = [rotation_transform] if augment else []

        if model_config is None:
            # Lazy: config-only consumers don't pay the transformers import.
            from chi.config.runconfig import make_model_config as make_model_config

            model_config = make_model_config(run_cfg)

        self.run_cfg = run_cfg
        self.split = key
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        # ``data.loader.stream_wait_log_interval``: batches between data-wait log lines (0 = off); see _record_wait
        self._wait_log_every = int((run_cfg.data.get("loader") or {}).get("stream_wait_log_interval", 0) or 0)
        # data.subsample: TRAIN stores only (val / test stay exact).
        subsample = train_subsample_from_config(run_cfg) if key == "train" else None
        self.dataset = MultiToolkitDataset(
            readers,
            dataset_ids,
            ratios,
            transforms=transforms,
            seed=run_cfg.job.seed,
            eval_groups=eval_groups,
            subsample=None if subsample is None else subsample[0],
            subsample_seed=0 if subsample is None else subsample[1],
        )
        self.iterator: Any | None = None
        # the collate reads the model fields as attributes (``config.heads``, ``getattr(config, "max_atoms_per_pack", ...)``):
        # a plain mapping from make_model_config would make those getattr defaults win silently
        self.model_config = SimpleNamespace(**model_config) if isinstance(model_config, Mapping) else model_config
        self.dataset_key_to_id = dataset_key_to_id
        # eval_group_id -> name map (single-sourced from the dataset so ids can't
        # drift); the collate stamps the per-sample meta["eval_group"] label.
        self.eval_group_id_to_name = self.dataset.eval_group_id_to_name

        self.epoch = 0
        self._start_global_batch = int(start_global_batch)
        self._epoch_counts_cache = epoch_counts_cache
        if self._start_global_batch and key != "train":
            raise ValueError("start_global_batch is train-only; val/test never resume mid-stream.")

    def __iter__(self) -> MicrobatchStream:
        return self

    def _index_cache_location(self) -> tuple[str | None, str | None]:
        """Keyed shared-index dir + key for this split, or ``(None, None)`` to disable.

        Only the train split benefits (val is exact/small); the per-config key
        (mixture/seed/budgets) isolates runs so a stale index can't leak. Mirrors
        the multi-process trainer stream so ``data.packing.index_cache_dir`` works on BOTH paths —
        without it every rank rebuilds the O(dataset-size) index at startup.
        """
        base = self.run_cfg.data.packing.get("index_cache_dir")
        if not base or self.split != "train":
            return None, None
        from .index_cache import compute_cache_key

        key = compute_cache_key(self.run_cfg, "train")
        return os.path.join(str(base), key), key

    def _build_sampler(self, epoch: int, start_global_batch: int) -> ToolkitBatchSampler:
        packing_cfg = self.run_cfg.data.packing
        cache_dir, cache_key = self._index_cache_location()
        sampler = ToolkitBatchSampler(
            self.dataset,
            max_atoms_per_rank=packing_cfg.max_atoms_per_rank,
            max_atoms_per_pack=packing_cfg.max_atoms_per_pack,
            num_replicas=self.num_replicas,
            rank=self.rank,
            seed=self.run_cfg.job.seed + epoch * 1009,
            shuffle=self.split == "train",
            min_atoms=int(packing_cfg.get("min_atoms", 0) or 0),
            max_num_samples_per_batch=packing_cfg.max_samples_per_batch,
            start_global_batch=start_global_batch,
            index_cache_dir=cache_dir,
            cache_key=cache_key,
            cache_key_fields=cache_key_fields(self.run_cfg, "train") if cache_key else None,
            staging_root=staging_root_of(self.run_cfg),
            require_staged_index=bool(packing_cfg.get("require_staged_index", False)),
        )
        sampler.set_epoch_and_start_iteration(epoch, 0)
        return sampler

    def _make_dataloader(self, sampler: ToolkitBatchSampler) -> Any:
        loader_cfg = self.run_cfg.data.loader
        num_workers = loader_cfg.num_workers
        loader = make_toolkit_atom_budget_dataloader(
            self.dataset,
            batch_sampler=sampler,
            collate_fn=collate_toolkit_atom_budget_samples
            if self.toolkit_batches
            else partial(
                collate_samples,
                config=self.model_config,
                dataset_key_to_id=self.dataset_key_to_id,
                eval_group_id_to_name=self.eval_group_id_to_name,
                apply_filters=self.split == "train",
                # Val packs dynamically: a train-sized fixed pack count drops the overflow
                # packs of a val batch.
                fixed_num_packs=self._val_fixed_num_packs() if self.split != "train" else _PACKS_FROM_CONFIG,
            ),
            num_workers=num_workers,
            pin_memory=loader_cfg.pin_memory,
            prefetch_factor=loader_cfg.prefetch_factor,
            persistent_workers=num_workers > 0 and loader_cfg.persistent_workers,
        )
        return _PaddingMarkedLoader(loader, sampler)

    def _val_fixed_num_packs(self) -> Any:
        """The val collate's pack count: dynamic (``None``) unless ``data.packing.val_fixed_num_packs`` says otherwise.

        TEST-ONLY knob: ``train`` packs val batches into the train-sized fixed pack count
        exactly as the multi-process trainer stream does (its per-layer CUDA graphs fix the shape), dropping the same overflow samples
        -- so a toolkit validation can be compared sample for sample with the multi-process trainer's. An int fixes that count. The
        drops are counted (``meta["num_samples_dropped"]``, logged as ``val/packing_samples_dropped`` on both
        trainers).
        """
        value = self.run_cfg.data.packing.get("val_fixed_num_packs")
        if value is None:
            return None
        if str(value) == "train":
            return _PACKS_FROM_CONFIG
        return int(value)

    def _cached_epoch_counts(self) -> tuple[dict[int, int], dict[str, Any]]:
        """Load the per-epoch count cache; empty when missing or stale.

        The fingerprint carries everything the counts depend on: seed, packing
        knobs, and MIXTURE identity (dataset order, sampling entries, per-reader
        real sizes). Without the mixture pieces a length-preserving mixture edit
        would silently reuse old counts and resume at the wrong data position.
        """
        packing = self.run_cfg.data.packing
        max_samples = packing.get("max_samples_per_batch")
        mixture = self.run_cfg.data.get(self.split)
        sampling = mixture.get("sampling") if mixture is not None else None
        real_sizes = getattr(self.dataset, "real_sizes", None)
        fingerprint = {
            "job_seed": int(self.run_cfg.job.seed),
            "split": self.split,
            "len_dataset": len(self.dataset),
            "max_atoms_per_rank": int(packing.max_atoms_per_rank),
            "max_atoms_per_pack": int(packing.max_atoms_per_pack),
            "min_atoms": int(packing.get("min_atoms", 0) or 0),
            # Gates batch boundaries, so it changes per-epoch counts; a non-null
            # override must invalidate the cache (null is derived from the fields
            # above, already covered transitively).
            "max_samples_per_batch": None if max_samples is None else int(max_samples),
            "dataset_order": _plain_container(self.run_cfg.data.get("dataset_order")),
            "sampling": _plain_container(sampling),
            "reader_real_sizes": None if real_sizes is None else [int(size) for size in real_sizes],
            # The shared index (data.packing.index_cache_dir) and the inline packer give different counts:
            # the cache is keyed by which one served, and by the index's own key.
            "index_cache_key": self._index_cache_location()[1],
        }
        path = self._epoch_counts_cache
        if not path or not os.path.exists(path):
            return {}, fingerprint
        try:
            with open(path) as f:
                payload = json.load(f)
            if payload.get("fingerprint") != fingerprint:
                logger.warning("Ignoring stale epoch-count cache %s (fingerprint mismatch).", path)
                return {}, fingerprint
            return {int(k): int(v) for k, v in payload["counts"].items()}, fingerprint
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring unreadable epoch-count cache %s: %s", path, exc)
            return {}, fingerprint

    def _write_epoch_counts(self, counts: dict[int, int], fingerprint: dict[str, Any]) -> None:
        path = self._epoch_counts_cache
        if not path or self.rank != 0:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp"
            with open(tmp, "w") as f:
                json.dump({"fingerprint": fingerprint, "counts": {str(k): v for k, v in counts.items()}}, f)
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Could not write epoch-count cache %s: %s", path, exc)

    def _epoch_count(self, epoch: int) -> int:
        """One epoch's global batch count for the resume walk, ``meta.json`` first.

        With ``data.packing.index_cache_dir`` the precomputed epoch's count is read from its ``meta.json`` -- the
        multi-process trainer stream's source -- so the walk never stages an epoch's whole index into ``/dev/shm`` just to count it
        (a very large index per epoch). The meta is trusted only when its reader fingerprint matches the live dataset
        (rejected on every rank alike, the meta is shared). Otherwise a collective-free probe: the epoch walk can
        diverge across ranks (a rank whose cache read failed walks epochs its peers skip), so it must never enter the
        sampler's collective fallback.
        """
        cache_dir, _ = self._index_cache_location()
        if cache_dir is not None:
            from .index_cache import read_cached_num_batches

            cached = read_cached_num_batches(cache_dir, epoch, fingerprint_source=self.dataset)
            if cached is not None:
                return int(cached)
        return self._build_sampler(epoch, 0).num_global_batches()

    def _resolve_resume_position(self) -> None:
        """Map the trainer-consumed resume offset to ``(epoch, offset)`` (:func:`resolve_padded_epoch_offset`).

        Counts are deterministic and identical on every rank; the walk never touches collectives. Walked counts
        land in the ``epoch_counts_cache`` sidecar.
        """
        counts, fingerprint = self._cached_epoch_counts()
        before = dict(counts)
        start = time.monotonic()

        def count(epoch: int) -> int:
            if epoch not in counts:
                counts[epoch] = self._epoch_count(epoch)
            return counts[epoch]

        epoch, remaining = resolve_padded_epoch_offset(
            self._start_global_batch, count, self.num_replicas, first_epoch=self.epoch
        )
        walked_fresh = len(counts) - len(before)
        if walked_fresh:
            self._write_epoch_counts(counts, fingerprint)
        logger.info(
            "Resume offset %d global batches -> epoch %d offset %d (%d epoch counts computed, %.1fs).",
            self._start_global_batch,
            epoch,
            remaining,
            walked_fresh,
            time.monotonic() - start,
        )
        self.epoch = epoch
        self._start_global_batch = remaining

    def _new_iterator(self) -> Any:
        if self._start_global_batch:
            self._resolve_resume_position()
        sampler = self._build_sampler(self.epoch, self._start_global_batch)
        # Seed augmentation RNG off the sampler epoch (no-op for val).
        self.dataset.set_augmentation_epoch(self.epoch)
        self.epoch += 1
        self._start_global_batch = 0  # only the first (resume) epoch skips consumed batches
        return iter(self._make_dataloader(sampler))

    def __next__(self) -> ChiBatch:
        start = time.monotonic() if self._wait_log_every else 0.0
        batch = self._next_batch()
        if self._wait_log_every:
            self._record_wait(time.monotonic() - start)
        return batch

    def _next_batch(self) -> ChiBatch:
        iterator = self.iterator
        if iterator is None:
            iterator = self._new_iterator()
            self.iterator = iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = self._new_iterator()
            self.iterator = iterator
            return next(iterator)

    def _record_wait(self, wait_s: float) -> None:
        """Accumulate the time the consumer blocked in ``__next__`` (``data.loader.stream_wait_log_interval``).

        Rank 0 logs the mean / max wait every ``data.loader.stream_wait_log_interval`` batches: a
        mean near the step time means the loader, not the GPU, paces training.
        """
        self._wait_sum = getattr(self, "_wait_sum", 0.0) + wait_s
        self._wait_max = max(getattr(self, "_wait_max", 0.0), wait_s)
        self._wait_n = getattr(self, "_wait_n", 0) + 1
        if self._wait_n >= self._wait_log_every:
            if self.rank == 0:
                logger.info(
                    "stream wait over %d batches: mean %.3fs max %.3fs",
                    self._wait_n,
                    self._wait_sum / self._wait_n,
                    self._wait_max,
                )
            self._wait_sum, self._wait_max, self._wait_n = 0.0, 0.0, 0
