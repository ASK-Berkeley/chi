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

"""Atom-budget batching for toolkit ``Dataset`` inputs."""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterator, Sequence
from functools import partial
from typing import Any

import numpy as np
import torch
from nvalchemi.data import Batch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Sampler

from chi.trainers.shared.distributed import all_reduce, get_rank, is_initialized


__all__ = [
    "ToolkitBatchSampler",
    "collate_toolkit_atom_budget_samples",
    "make_toolkit_atom_budget_dataloader",
    "megatron_data_parallel_sampler_kwargs",
]


def collate_toolkit_atom_budget_samples(
    samples: Sequence[Any],
    *,
    skip_validation: bool = True,
) -> Batch:
    """Collate atom-budget dataset samples into a toolkit ``Batch``."""

    data_list = [sample[0] if isinstance(sample, tuple) else sample for sample in samples]
    return Batch.from_data_list(data_list, skip_validation=skip_validation)


class ToolkitBatchSampler(Sampler[list[int]]):
    """Build variable-size toolkit batches (lists of dataset indices) under an atom budget.

    Samples larger than ``max_atoms_per_pack`` are filtered before packing.
    ``max_atoms_per_rank`` is per-rank, per-microbatch (one emitted batch is one
    rank's microbatch), *not* a global all-rank total. ``max_num_samples_per_batch``
    caps the sample count per batch so the collator's per-sample flat-pad dim stays
    bounded even for batches of many tiny samples.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        max_atoms_per_rank: int,
        max_atoms_per_pack: int | None = None,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
        min_atoms: int = 0,
        max_num_samples_per_batch: int | None = None,
        start_global_batch: int = 0,
        index_cache_dir: str | None = None,
        cache_key: str | None = None,
        staging_root: str | None = None,
        require_staged_index: bool = False,
        cache_key_fields: dict[str, Any] | None = None,
    ) -> None:
        if max_atoms_per_rank <= 0:
            raise ValueError(f"max_atoms_per_rank must be positive; got {max_atoms_per_rank}.")
        if max_atoms_per_pack is not None and max_atoms_per_pack <= 0:
            raise ValueError(f"max_atoms_per_pack must be positive when provided; got {max_atoms_per_pack}.")
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive; got {num_replicas}.")
        if not 0 <= rank < num_replicas:
            raise ValueError(
                f"rank must satisfy 0 <= rank < num_replicas; got rank={rank}, num_replicas={num_replicas}."
            )

        self.dataset = dataset
        self.max_atoms_per_rank = int(max_atoms_per_rank)
        self.max_atoms_per_pack = int(max_atoms_per_pack or max_atoms_per_rank)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.min_atoms = int(min_atoms)
        self.max_num_samples_per_batch = int(
            max_num_samples_per_batch if max_num_samples_per_batch is not None else max(1, max_atoms_per_rank // 2)
        )
        if self.max_num_samples_per_batch <= 0:
            raise ValueError(f"max_num_samples_per_batch must be positive; got {self.max_num_samples_per_batch}.")

        self.epoch = 0
        self.start_iter = 0
        # Global sampler-batches to skip on resume; skipping GLOBAL (not per-rank)
        # batches is DP-size invariant.
        self.start_global_batch = max(0, int(start_global_batch))
        self.samples_filtered = 0
        self.samples_capped = 0
        # Optional shared-memory index cache: epoch index loaded into /dev/shm
        # (one copy per node) instead of a per-rank list. See chi.data.index_cache.
        self.index_cache_dir = index_cache_dir
        # the fields cache_key hashes (chi.data.index_cache.cache_key_fields): saved with a built index, compared on a miss
        self.cache_key_fields = cache_key_fields
        self.cache_key = cache_key
        # ``cluster.sampler_index_root`` and ``data.packing.require_staged_index`` (see the refusal in _load_or_prepare_batches)
        self.staging_root = staging_root
        self.require_staged_index = bool(require_staged_index)
        # Batches built lazily and cached per epoch so __len__ and __iter__ share
        # one O(dataset) pass; a new epoch invalidates it.
        self._cached_batches: Any = None
        self._cached_epoch: int | None = None
        # True when the cache was built under the ITERATION-path collective
        # decision; a probe-built cache must not bypass that decision.
        self._cached_collective = False

    def _reader_fingerprint(self) -> dict[str, Any]:
        """Memoized reader fingerprint (process-scope, weakly keyed by dataset).

        the multi-process trainer rebuilds the sampler every epoch and the natoms scan sums billions of
        int64 at scale, so it must run at most once per process per dataset.
        """
        from .index_cache import memoized_reader_fingerprint

        return memoized_reader_fingerprint(self.dataset)

    def _ensure_batches(self, *, collective: bool) -> Any:
        """Build (or reuse) this epoch's batch list.

        ``collective=True`` (ITERATION): all ranks in lockstep; shared-index
        failures degrade via the COLLECTIVE fallback so every rank picks
        shared-vs-inline together. ``collective=False`` (PROBE): may run on a subset
        of ranks, so it must never enter the collective (rank-divergent all-reduce
        misaligns peers) nor fall back inline (a DIFFERENT batch count corrupts
        resume offsets) — a failed probe raises ``SharedIndexUnavailable``.

        A successful probe caches its list but marks it probe-built, so the first
        iteration call re-runs collectively.
        """
        stale = self._cached_batches is None or self._cached_epoch != self.epoch
        if stale or (collective and not self._cached_collective):
            self._cached_batches = self._load_or_prepare_batches(collective=collective)
            self._cached_epoch = self.epoch
            # Without a shared index, probe and iteration build the identical
            # inline list, so mark it iteration-ready to avoid a second build.
            self._cached_collective = collective or self.index_cache_dir is None
        return self._cached_batches

    def _consumed_per_rank(self) -> int:
        """Per-rank batches already served before resume.

        ``start_global_batch`` (== ``per_rank_batch_count * dp_world_size``) is a
        multiple of ``num_replicas``, so this division is exact.
        """
        return self.start_global_batch // self.num_replicas

    def _load_or_prepare_batches(self, *, collective: bool) -> Any:
        """Shared precomputed index when configured, else the inline per-rank build.

        The shared path returns a ``list[list[int]]``-compatible view over an mmap'd
        ``/dev/shm`` copy. Failure handling by caller kind (see ``_ensure_batches``):

        - ITERATION (``collective=True``): degrade to inline COLLECTIVELY — shared
          shuffle and inline ``randperm`` are different permutations, so a lone
          fallback desyncs the schedule. Every rank all-reduces its failure flag; if
          ANY failed, ALL build inline from the identical seed.
        - PROBE (``collective=False``): raise ``SharedIndexUnavailable`` (a subset
          all-reduce misaligns the world, inline returns a different count corrupting
          resume offsets). Loads ``probe=True`` so the wait fails fast unless a
          builder is in flight.
        """
        if self.index_cache_dir is None:
            # Inline build is the one permutation, identical on every rank.
            if not self.shuffle:  # validation / test: small, exact, never cached
                return self._prepare_batches()
            from .. import startup

            with startup.stage(
                "sampler index",
                f"epoch {self.epoch}: building on every rank (data.packing.index_cache_dir is null, nothing is cached)",
            ) as out:
                batches = self._prepare_batches()
                out["detail"] = f"{len(batches):,} batches on rank {self.rank}"
            return batches
        from .index_cache import SharedIndexUnavailable
        from .index_kernels import build_index
        from .shared_index_store import load_shared_index

        def _builder() -> Any:
            return build_index(
                self.dataset,
                max_atoms_per_rank=self.max_atoms_per_rank,
                max_atoms_per_pack=self.max_atoms_per_pack,
                min_atoms=self.min_atoms,
                max_num_samples_per_batch=self.max_num_samples_per_batch,
                shuffle=self.shuffle,
                seed=self.seed,
                epoch=self.epoch,
            )

        shared: Any = None
        failure: str | None = None
        try:
            shared = load_shared_index(
                self.index_cache_dir,
                self.epoch,
                cache_key=self.cache_key or "default",
                num_virtual=len(self.dataset),
                reader_fingerprint=self._reader_fingerprint,
                builder=_builder,
                # Probes may run on a subset of ranks; fail fast when no builder
                # is in flight rather than sleeping into others' collective watchdog.
                probe=not collective,
                staging_root=self.staging_root,
                key_fields=self.cache_key_fields,
            )
            if shared is None:
                failure = f"no shared index staged for epoch {self.epoch} at {self.index_cache_dir}"
        except Exception as exc:  # noqa: BLE001 - iteration path must never crash training
            failure = repr(exc)

        if not collective:
            if failure is not None:
                raise SharedIndexUnavailable(
                    f"shared index unavailable for epoch {self.epoch} at "
                    f"{self.index_cache_dir} during a count probe ({failure}). "
                    f"Probes never fall back to the inline build — it packs to a "
                    f"DIFFERENT batch count than the shared index, which would "
                    f"silently corrupt resume offsets — and may run on a subset "
                    f"of ranks, so the collective fallback cannot run either. "
                    f"Retry the run; if this persists, repair or rebuild the "
                    f"cache."
                )
            return shared
        if self._shared_index_failed_anywhere(failure):
            if self.require_staged_index:
                # many processes on one node would each build the full epoch in host RAM and can exhaust it:
                # fail this run cheaply instead
                raise SharedIndexUnavailable(
                    f"shared sampler index unavailable for epoch {self.epoch} at {self.index_cache_dir} ({failure}) and "
                    "data.packing.require_staged_index=true forbids the inline per-rank build (host-RAM exhaustion): stage "
                    "the index first or fix the staging directory (cluster.sampler_index_root)."
                )
            return self._prepare_batches()
        return shared

    def _shared_index_failed_anywhere(self, failure: str | None) -> bool:
        """Collectively decide the inline fallback; ``True`` -> every rank builds inline.

        Runs the flag all-reduce (MAX) on every rank on BOTH success and failure
        paths — the collective must stay symmetric or healthy ranks hang. When
        ``torch.distributed`` is uninitialized the local outcome decides.
        """
        if failure is not None:
            print(
                f"[chi sampler index] rank {get_rank()}: shared index unavailable for epoch {self.epoch} ({failure}).",
                flush=True,
            )
        if not is_initialized():
            if failure is not None:
                print(
                    f"[chi sampler index] falling back to inline build for epoch {self.epoch}.",
                    flush=True,
                )
            return failure is not None
        flag = all_reduce(
            0.0 if failure is None else 1.0,
            op=torch.distributed.ReduceOp.MAX,
            device=self._collective_device(),
        )
        if float(flag) == 0.0:
            return False
        print(
            f"[chi sampler index] shared index failed on at least one rank; ALL ranks "
            f"discard it and build epoch {self.epoch} inline from the shared seed "
            f"(identical permutation everywhere). Inline builds materialize the full "
            f"epoch per rank and can exhaust host RAM at very large scale — fix the "
            f"shared-index cache instead of relying on this fallback.",
            flush=True,
        )
        return True

    @staticmethod
    def _collective_device() -> torch.device:
        """Device for the tiny fallback-flag collective (NCCL needs a CUDA tensor)."""
        if "nccl" in str(torch.distributed.get_backend()) and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def num_global_batches(self, *, collective: bool = False) -> int:
        """Global (pre-rank-slice) batch count for this epoch, before the skip.

        PROBE by default (resume-offset walks may run on a subset of ranks, so a
        shared-index failure raises rather than entering the collective fallback);
        all-ranks-lockstep callers pass ``collective=True``.
        """
        return len(self._ensure_batches(collective=collective))

    def __len__(self) -> int:
        # PROBE: length consumers aren't guaranteed to run on all ranks.
        full = self._rank_length(len(self._ensure_batches(collective=False)))
        return max(0, full - self._consumed_per_rank())

    def __iter__(self) -> Iterator[list[int]]:
        # Pad + rank-slice the FULL epoch, THEN drop the served per-rank prefix, so
        # the per-rank schedule matches a non-resumed run (slicing before padding
        # re-pads and reorders the tail). ITERATION: all ranks lockstep, so the
        # collective shared-vs-inline decision runs here.
        batches = self._ensure_batches(collective=True)
        num_batches = len(batches)
        num_samples = self._rank_length(num_batches)
        start = self._consumed_per_rank() + self.start_iter
        if num_batches == 0 or start >= num_samples:
            return iter(())
        return self._iter_rank(batches, num_batches, num_samples, start)

    def set_epoch_and_start_iteration(self, epoch: int, start_iter: int) -> None:
        self.epoch = int(epoch)
        self.start_iter = int(start_iter)

    def _prepare_batches(self) -> list[list[int]]:
        order = list(range(len(self.dataset)))
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            order = torch.randperm(len(order), generator=generator).tolist()

        batches: list[list[int]] = []
        cur_batch: list[int] = []
        cur_atoms = 0
        self.samples_filtered = 0
        self.samples_capped = 0

        natoms_for_order = _bulk_sample_metadata(self.dataset, order)

        for idx, atoms in zip(order, natoms_for_order):
            if atoms <= 0:
                continue
            if atoms > self.max_atoms_per_pack:
                self.samples_filtered += 1
                continue

            cap_hit = len(cur_batch) >= self.max_num_samples_per_batch
            budget_hit = cur_batch and cur_atoms + atoms > self.max_atoms_per_rank
            if cap_hit or budget_hit:
                if cap_hit:
                    self.samples_capped += 1
                if cur_atoms >= self.min_atoms:
                    batches.append(cur_batch)
                cur_batch = [int(idx)]
                cur_atoms = atoms
            else:
                cur_batch.append(int(idx))
                cur_atoms += atoms

        if cur_batch and cur_atoms >= self.min_atoms:
            batches.append(cur_batch)

        return batches

    def _rank_length(self, num_batches: int) -> int:
        if num_batches == 0:
            return 0
        if self.drop_last:
            return num_batches // self.num_replicas
        return math.ceil(num_batches / self.num_replicas)

    def _iter_rank(self, batches: Any, num_batches: int, num_samples: int, start: int) -> Iterator[list[int]]:
        """Lazily yield this rank's slice of the padded global batch list.

        Per-rank position ``k`` is global padded position ``rank + k * W``; with
        ``drop_last=False`` positions past ``num_batches`` wrap back to the
        epoch's first batches (the equal-count padding). Arithmetic indexing
        avoids materializing multi-GB per-rank Python lists at scale.
        """
        for k in range(start, num_samples):
            pos = self.rank + k * self.num_replicas
            if pos >= num_batches:
                # drop_last truncates to a multiple of W, so this wrap only runs
                # on the padded (drop_last=False) tail.
                pos = (pos - num_batches) % num_batches
            yield batches[pos]

    def padding_duplicate_positions(self) -> frozenset[int]:
        """Yielded-batch positions that are wrap-padding duplicates on this rank.

        With ``drop_last=False`` the per-rank slice repeats the epoch's first
        batches; those repeats land at the final position of ranks
        ``>= num_global % num_replicas``. Positions are relative to what ``__iter__``
        yields (after the resume-consumed skip). Validation consumers use the flag to
        count each global batch once while keeping equal per-rank counts.
        """
        if self.drop_last:
            return frozenset()
        # ITERATION: called at iteration start on every rank, lockstep with
        # __iter__ (which reuses this build).
        num_batches = len(self._ensure_batches(collective=True))
        if num_batches == 0:
            return frozenset()
        remainder = num_batches % self.num_replicas
        if remainder == 0 or self.rank < remainder:
            return frozenset()
        last = self._rank_length(num_batches) - 1
        start = self._consumed_per_rank() + self.start_iter
        return frozenset({last - start}) if last >= start else frozenset()


def megatron_data_parallel_sampler_kwargs(
    *,
    with_context_parallel: bool = False,
    partial_data_parallel: bool = False,
    parallel_state_module: Any | None = None,
) -> dict[str, int]:
    """Return ``ToolkitBatchSampler`` replica kwargs from the multi-process trainer's DP state.

    Uses the multi-process trainer's data-parallel rank (not the global rank) for slicing, so TP
    and PP ranks in the same DP replica consume the same dataset shard.
    """

    state = parallel_state_module
    if state is None:
        from megatron.core import parallel_state as mcore_parallel_state

        state = mcore_parallel_state

    return {
        "num_replicas": int(
            state.get_data_parallel_world_size(
                with_context_parallel=with_context_parallel,
                partial_data_parallel=partial_data_parallel,
            )
        ),
        "rank": int(
            state.get_data_parallel_rank(
                with_context_parallel=with_context_parallel,
                partial_data_parallel=partial_data_parallel,
            )
        ),
    }


def make_toolkit_atom_budget_dataloader(
    dataset: Any,
    *,
    batch_sampler: ToolkitBatchSampler,
    **dataloader_kwargs: Any,
) -> Any:
    """Construct an atom-budget toolkit dataloader.

    Uses the toolkit's native ``batch_sampler`` if available, else a torch
    fallback.
    """

    skip_validation = bool(dataloader_kwargs.pop("skip_validation", True))
    collate_fn = dataloader_kwargs.pop("collate_fn", None)
    if collate_fn is None:
        collate_fn = partial(collate_toolkit_atom_budget_samples, skip_validation=skip_validation)

    from nvalchemi.data.datapipes import DataLoader

    # Toolkit loader is only usable when it accepts BOTH knobs; Chi needs its
    # packing collate_fn, so a batch_sampler-only loader takes the torch fallback.
    signature = inspect.signature(DataLoader)
    if "batch_sampler" in signature.parameters and "collate_fn" in signature.parameters:
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            **dataloader_kwargs,
        )

    dataloader_kwargs.pop("batch_size", None)
    dataloader_kwargs.pop("shuffle", None)
    dataloader_kwargs.pop("drop_last", None)
    dataloader_kwargs.pop("sampler", None)

    num_workers = int(dataloader_kwargs.pop("num_workers", 0) or 0)
    pin_memory = bool(dataloader_kwargs.pop("pin_memory", False))
    prefetch_factor = dataloader_kwargs.pop("prefetch_factor", None)
    persistent_workers = bool(dataloader_kwargs.pop("persistent_workers", False))
    if persistent_workers and num_workers <= 0:
        raise ValueError("persistent_workers=True requires num_workers > 0.")

    loader_kwargs: dict[str, Any] = {
        "batch_sampler": batch_sampler,
        "collate_fn": collate_fn,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
    loader_kwargs.update(dataloader_kwargs)

    return TorchDataLoader(
        dataset,
        **loader_kwargs,
    )


def natoms_metadata(dataset: Any, indices: Sequence[int] | np.ndarray) -> np.ndarray:
    """Per-sample atom counts (int64) aligned with ``indices``, from ONE bulk ``get_metadata("natoms", indices)``.

    That accessor is the dataset contract of the atom-budget sampler and the index build
    (:class:`~chi.data.multi_dataset.MultiToolkitDataset` serves it as one gather). The per-index metadata and
    load-the-sample fallbacks do not exist: a dataset without the bulk accessor raises.
    """
    getter = getattr(dataset, "get_metadata", None)
    if getter is None:
        raise TypeError(
            f"{type(dataset).__name__} has no get_metadata('natoms', indices); the atom-budget sampler needs the bulk "
            "natoms accessor of MultiToolkitDataset."
        )
    values = getter("natoms", indices)
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    arr = np.asarray(values)
    if arr.dtype == object or arr.ndim != 1 or arr.shape[0] != len(indices):
        raise ValueError(
            f"{type(dataset).__name__}.get_metadata('natoms', <{len(indices)} indices>) returned "
            f"{type(values).__name__} of shape {arr.shape} / dtype {arr.dtype}; expected {len(indices)} integer counts."
        )
    return arr.astype(np.int64, copy=False)


def _bulk_sample_metadata(dataset: Any, indices: Sequence[int]) -> list[int]:
    """Per-sample atom counts aligned with ``indices`` (:func:`natoms_metadata`, as Python ints)."""
    if len(indices) == 0:
        return []
    return natoms_metadata(dataset, indices).tolist()
