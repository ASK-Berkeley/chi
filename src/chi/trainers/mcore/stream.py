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

"""MCore external dataloader: split-dataset builder + microbatch iterator.

``ToolkitMicrobatchIterator`` is the Megatron ``train_valid_test_datasets_provider``
stream — an independent reimplementation of the same epoch-cycling contract as the
toolkit path's ``MicrobatchStream``, kept in parity by hand. ``build_split_dataset``
builds the identical virtual dataset the offline index precompute uses, so the index
cache key stays consistent.
"""

from __future__ import annotations

import os
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from megatron.training import get_args, print_rank_0

from chi.config.runconfig import get_active_run_config, make_model_config, resolve_entry_catalog_split
from chi.data import (
    MultiToolkitDataset,
    ToolkitBatchSampler,
    collate_samples,
    compute_sampling_ratios,
    make_reader,
    make_toolkit_atom_budget_dataloader,
    megatron_data_parallel_sampler_kwargs,
    rotation_transform,
)
from chi.data.index_cache import cache_key_fields
from chi.data.reader_factory import direct_read_options, train_subsample_from_config
from chi.data.shared_index_store import staging_root_of
from chi.trainers.mcore.resume_utils import resolve_epoch_offset


# The sid digests of the TRAIN microbatches served since the last step (the jsonl record's batch digests; host only).
_DIGESTS: list[str | None] = []


def record_digest(batch: Any) -> None:
    """Remember a served train microbatch's digest (``trainers.shared.jsonl.batch_digest``) for the step record."""
    from chi.trainers.shared.jsonl import batch_digest

    if len(_DIGESTS) < 4096:  # bounded: only a jsonl sink drains it
        _DIGESTS.append(batch_digest(batch))


def pop_digests() -> list[str | None]:
    """The digests of the microbatches served since the last call (one step's), oldest first."""
    out = list(_DIGESTS)
    _DIGESTS.clear()
    return out


# Megatron passes 'train'/'valid'/'test'; mixtures + catalogs use 'train'/'val'/'test'.
_SPLIT_TO_KEY: dict[str, str] = {"train": "train", "valid": "val", "test": "test"}


def build_split_dataset(run_cfg: Any, split: str) -> tuple[Any, dict[str, int], bool]:
    """Build the ``MultiToolkitDataset`` + dataset-id map for a Megatron split.

    Shared by :class:`ToolkitMicrobatchIterator` and the offline index precompute so
    both construct the *identical* virtual dataset (the index cache key relies on it).
    Returns ``(dataset, dataset_key_to_id, exact_val)``.
    """
    key = _SPLIT_TO_KEY.get(split)
    if key is None:
        raise ValueError(f"Unknown Megatron split '{split}'; expected one of {sorted(_SPLIT_TO_KEY)}.")
    mixture = run_cfg.data.get(key)
    sampling = mixture.get("sampling") if mixture is not None else None
    if sampling is None:
        raise ValueError(f"data.{key}.sampling is required for split={split}.")
    entries = list(sampling.get("entries") or [])
    if not entries:
        raise ValueError(f"data.{key}.sampling.entries is empty for split={split}.")

    # Canonical id namespace shared with the model's stacked (K, D) tables:
    # sorted(dataset_order). Each reader stamps its dataset_id so the collator-built id
    # indexes the matching normalizer/element-ref row.
    dataset_order = list(run_cfg.data.dataset_order)
    dataset_key_to_id = {name: i for i, name in enumerate(sorted(dataset_order))}

    names: list[str] = []
    readers: list[Any] = []
    dataset_ids: list[int] = []
    # Per-reader "{dataset}_{split}" label (matching runconfig.derive_eval_group_map),
    # parallel to dataset_ids; lets val report one metric per split even when entries
    # share a dataset_id.
    eval_groups: list[str] = []
    for entry in entries:
        name = str(entry["dataset"])
        if name not in dataset_key_to_id:
            raise ValueError(
                f"data.{key}.sampling references dataset '{name}' absent from data.dataset_order ({dataset_order})."
            )
        catalog_entry = run_cfg.data.catalog.get(name)
        if catalog_entry is None:
            raise ValueError(f"data.catalog has no entry for dataset '{name}'.")
        # Each mixture entry's own split wins; the stream key is only the default
        # (chi.data.microbatch does the same).
        entry_split, catalog_split = resolve_entry_catalog_split(entry, catalog_entry, dataset=name, stream_key=key)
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

    # full_validation: evaluate every dataset's capped val split exactly once,
    # deterministically (uniform ratios, no shuffle/aug); else weighted mixture.
    full_validation = bool(run_cfg.training.schedule.get("full_validation", False))
    exact_val = split == "valid" and full_validation
    if exact_val:
        ratios = [1.0] * len(readers)
    else:
        ratios = compute_sampling_ratios([len(r) for r in readers], names, sampling)
    augment = split == "train" and bool(mixture.get("augment_rotation", True))
    transforms = [rotation_transform] if augment else []
    # data.subsample: TRAIN stores only (val / test stay exact); parity with microbatch.py.
    subsample = train_subsample_from_config(run_cfg) if split == "train" else None
    dataset = MultiToolkitDataset(
        readers,
        dataset_ids,
        ratios,
        transforms=transforms,
        seed=run_cfg.job.seed,
        eval_groups=eval_groups,
        subsample=None if subsample is None else subsample[0],
        subsample_seed=0 if subsample is None else subsample[1],
    )
    return dataset, dataset_key_to_id, exact_val


class ToolkitMicrobatchIterator:
    """Infinite external Megatron dataloader yielding packed multi-dataset batches."""

    # Megatron passes 'train'/'valid'/'test'; mixtures + catalogs use 'train'/'val'/'test'.
    _SPLIT_TO_KEY: dict[str, str] = _SPLIT_TO_KEY

    def __init__(self, *, split: str) -> None:
        run_cfg = get_active_run_config()
        self.dataset, self.dataset_key_to_id, exact_val = build_split_dataset(run_cfg, split)
        self.full_validation = bool(run_cfg.training.schedule.get("full_validation", False))
        self.run_cfg = run_cfg
        self.split = split
        self.exact_val = exact_val
        self.iterator: Any | None = None
        # the collate reads the model fields as attributes (as chi.data.microbatch.MicrobatchStream passes them)
        self.model_config = SimpleNamespace(**make_model_config(run_cfg, trainer="mcore"))

        # DIAGNOSTIC-ONLY (training.debug.fixed_batch_cycle, off by default): replay a fixed cycle of
        # distinct batches instead of the stream, e.g. "AAB" -> A, A, B, A, A, B, ...
        # Its whole purpose is CUDA-graph stale-buffer detection: a graph replayed with
        # a stale input buffer returns batch A's answer for batch B, and with a normal
        # stream (every step a fresh batch, weights moving) nothing distinguishes that
        # from correct training. Pinning the batches makes step-over-step equality the
        # test. Pair it with lr=0 so the weights hold still.
        self._cycle_pattern = (
            str((run_cfg.training.get("debug") or {}).get("fixed_batch_cycle", "") or "").strip()
            if split == "train"
            else ""
        )
        self._cycle_batches: dict[str, Any] = {}
        self._cycle_pos = 0

        # Resume the train stream by skipping consumed global sampler-batches
        # (consumed_train_samples // micro_batch_size). DP-size invariant (the global
        # batch list is built from max_atoms_per_rank). Mapped to (epoch, in-epoch
        # offset) so resume works PAST one sampler epoch (upsampled small datasets make
        # a sampler epoch short, so a multi-hour segment wraps it many times).
        self.epoch = 0
        self._start_global_batch = 0
        if split == "train":
            args = get_args()
            consumed = int(getattr(args, "consumed_train_samples", 0) or 0)
            mbs = int(getattr(args, "micro_batch_size", 1) or 1)
            if consumed > 0 and mbs > 0:
                total_gb = consumed // mbs
                # data.loader.resume_skip_batches (default 0): skip N MORE global batches on
                # this resume. A rollback recipe (PaLM-style): after a
                # loss-spike kill, resume from the last save at the SAME LR but past the batch
                # window that preceded the death. Head-segment only (HEAD_EXTRA): it is not
                # persisted -- the next checkpoint's consumed_train_samples counts
                # iterations, so the segment after this one replays these N positions once
                # (data seen minutes earlier; harmless) and the N batches past the save are
                # skipped for good.
                skip = int(run_cfg.data.loader.get("resume_skip_batches", 0) or 0)
                if skip > 0:
                    total_gb += skip
                    print_rank_0(
                        f"train data resume: skipping {skip} extra global batches "
                        "(data.loader.resume_skip_batches; spike rollback)"
                    )
                cache_dir, _cache_key = self._index_cache_location()

                def _count_fn(e: int) -> int:
                    # Read each candidate epoch's batch count from meta.json (no
                    # staging). Staging every probed epoch would copy a whole epoch index to
                    # /dev/shm and purge the prior epoch's .ready marker mid-resolution,
                    # deadlocking ranks still awaiting it. Fall back to a one-time build
                    # only for an unprecomputed epoch.
                    if cache_dir is not None:
                        from chi.data.index_cache import read_cached_num_batches

                        # fingerprint_source: trust the cached count only when the meta's
                        # reader fingerprint matches the live dataset. A stale meta is
                        # rejected on EVERY rank (shared on the shared filesystem), so all ranks take the
                        # probe below together rather than some consuming the stale count
                        # while a probing rank rebuilds to a different one.
                        cached = read_cached_num_batches(cache_dir, e, fingerprint_source=self.dataset)
                        if cached is not None:
                            return cached
                    # COUNT PROBE (collective=False): this branch can run on a SUBSET of
                    # ranks (read_cached_num_batches swallows rank-local errors into
                    # None), so the sampler must not enter the collective fallback nor
                    # build the inline permutation (whose batch count differs from the
                    # shared index, corrupting the offset). A failed probe raises
                    # SharedIndexUnavailable: loud and retryable.
                    return self._build_sampler(e, 0).num_global_batches()

                self.epoch, self._start_global_batch = resolve_epoch_offset(total_gb, _count_fn)
                print_rank_0(
                    f"train data resume: consumed_train_samples={consumed}, mbs={mbs} -> "
                    f"{total_gb} global sampler-batches -> resume at epoch {self.epoch}, "
                    f"in-epoch offset {self._start_global_batch}"
                )

    def __iter__(self) -> ToolkitMicrobatchIterator:
        return self

    def _index_cache_location(self) -> tuple[str | None, str | None]:
        """Keyed index-cache dir + key for this split, or ``(None, None)`` to disable.

        Only train benefits (val is exact/small); the per-config key isolates
        mixtures/seeds/budgets.
        """
        base = self.run_cfg.data.packing.get("index_cache_dir")
        if not base or self.split != "train":
            return None, None
        from chi.data.index_cache import compute_cache_key

        key = compute_cache_key(self.run_cfg, "train")
        return os.path.join(str(base), key), key

    def _build_sampler(self, epoch: int, start_global_batch: int) -> ToolkitBatchSampler:
        run_cfg = self.run_cfg
        packing_cfg = run_cfg.data.packing
        sampler_kwargs = megatron_data_parallel_sampler_kwargs()
        cache_dir, cache_key = self._index_cache_location()
        sampler = ToolkitBatchSampler(
            self.dataset,
            max_atoms_per_rank=packing_cfg.max_atoms_per_rank,
            max_atoms_per_pack=packing_cfg.max_atoms_per_pack,
            num_replicas=sampler_kwargs["num_replicas"],
            rank=sampler_kwargs["rank"],
            seed=run_cfg.job.seed + epoch * 1009,
            shuffle=self.split == "train",
            min_atoms=int(packing_cfg.get("min_atoms", 0) or 0),
            max_num_samples_per_batch=packing_cfg.max_samples_per_batch,
            start_global_batch=start_global_batch,
            index_cache_dir=cache_dir,
            cache_key=cache_key,
            cache_key_fields=cache_key_fields(self.run_cfg, "train") if cache_key else None,
            staging_root=staging_root_of(run_cfg),
            require_staged_index=bool(packing_cfg.get("require_staged_index", False)),
        )
        sampler.set_epoch_and_start_iteration(epoch, 0)
        return sampler

    def num_eval_batches(self) -> int:
        """Per-rank batch count for one full val pass (used to set eval_iters).

        COUNT PROBE: ``__len__`` runs collective-free (moot today — the index
        cache is train-only, so val samplers always build inline).
        """
        return len(self._build_sampler(epoch=0, start_global_batch=0))

    def _new_iterator(self) -> Any:
        """Build a fresh dataloader iterator for the current epoch."""
        run_cfg = self.run_cfg
        sampler = self._build_sampler(self.epoch, self._start_global_batch)
        if self._start_global_batch:
            # Offset resolved in-epoch for self.epoch in __init__. Defensive: if a
            # per-epoch count mismatch left it past this epoch, restart the epoch fresh
            # (warn) instead of an empty stream. ITERATION-path count (collective=True):
            # every rank reaches this in lockstep just before iterating this sampler, so
            # the shared-vs-inline decision runs here and matches what serves.
            num_global = sampler.num_global_batches(collective=True)
            if self._start_global_batch >= num_global:
                print_rank_0(
                    f"resume: in-epoch offset {self._start_global_batch} >= epoch "
                    f"{self.epoch} batch count {num_global}; restarting this epoch fresh."
                )
                self._start_global_batch = 0
                sampler = self._build_sampler(self.epoch, 0)
        # Seed augmentation RNG off the sampler epoch for reproducible per-epoch
        # rotations (no-op for val).
        self.dataset.set_augmentation_epoch(self.epoch)
        self.epoch += 1
        self._start_global_batch = 0  # only the first (resume) epoch skips batches
        num_workers = run_cfg.data.loader.num_workers
        return iter(
            make_toolkit_atom_budget_dataloader(
                self.dataset,
                batch_sampler=sampler,
                collate_fn=partial(
                    collate_samples,
                    config=self.model_config,
                    dataset_key_to_id=self.dataset_key_to_id,
                    eval_group_id_to_name=self.dataset.eval_group_id_to_name,
                    # Training-time sample filters (data.filters.fmax) apply to TRAIN only.
                    apply_filters=self.split == "train",
                ),
                num_workers=num_workers,
                pin_memory=run_cfg.data.loader.pin_memory,
                prefetch_factor=run_cfg.data.loader.prefetch_factor,
                persistent_workers=num_workers > 0 and run_cfg.data.loader.persistent_workers,
            )
        )

    def _next_from_stream(self) -> Any:
        batch = self._next_host_batch()
        if self.split == "train":
            record_digest(batch)
        return batch.to(torch.device("cuda", torch.cuda.current_device()), non_blocking=True)

    def _next_host_batch(self) -> Any:
        iterator = self.iterator
        if iterator is None:
            iterator = self._new_iterator()
            self.iterator = iterator
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = self._new_iterator()
            self.iterator = iterator
            batch = next(iterator)
        return batch

    def __next__(self) -> Any:
        if not self._cycle_pattern:
            return self._next_from_stream()

        # Fixed-cycle diagnostic mode: pull one distinct batch per label on first use,
        # then serve them forever in the given order.
        label = self._cycle_pattern[self._cycle_pos % len(self._cycle_pattern)]
        self._cycle_pos += 1
        batch = self._cycle_batches.get(label)
        if batch is None:
            batch = self._next_from_stream()
            self._cycle_batches[label] = batch
            atom_mask = getattr(batch, "atom_mask", None)
            real_atoms = int(atom_mask.sum().item()) if atom_mask is not None else -1
            packs, max_atoms = tuple(atom_mask.shape) if atom_mask is not None else (-1, -1)
            print_rank_0(
                f"fixed-batch cycle {self._cycle_pattern!r}: pinned batch {label!r} "
                f"packs={packs} max_atoms={max_atoms} real_atoms={real_atoms} "
                f"padding={1.0 - real_atoms / max(1, packs * max_atoms):.4f}"
            )
        return batch
