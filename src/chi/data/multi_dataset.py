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

"""Multi-dataset concatenation + weighted/temperature sampling.

``MultiToolkitDataset`` holds N toolkit ``Reader``s, expands each into an
``int(ratio * len)``-sample virtual span (oversampling by index wrap), and
stamps each sample's ``dataset_id`` so the existing sampler + collate +
``pack_batch`` path is reused unchanged. Semantics mirror fairchem's
``mt_concat_dataset``.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from nvalchemi.data import AtomicData as ToolkitAtomicData

from .toolkit_compat import attach_node_property
from .transforms import DictTransform


__all__ = [
    "MultiToolkitDataset",
    "compute_sampling_ratios",
]

# Per-atom fields a reader may emit that the toolkit AtomicData constructor does
# not accept directly. Attached via ``attach_node_property``: a bare
# ``add_node_property`` only survives ``Batch.from_data_list`` if a validated
# setattr follows on the same object (the ``add_system_property`` below did that
# incidentally) — see ``chi.data.toolkit_compat`` for the mechanism.
_NODE_PROPERTY_KEYS: tuple[str, ...] = ("fixed",)


# SPDX-SnippetBegin
# SPDX-SnippetCopyrightText: Copyright (c) Meta, Inc. and its affiliates.
# SPDX-License-Identifier: MIT
# (derived from fairchem/core/datasets/mt_concat_dataset.py, ConcatDataset._dataset_sampling; see NOTICE)
def compute_sampling_ratios(
    real_sizes: Sequence[int],
    names: Sequence[str],
    sampling: Mapping[str, Any],
) -> list[float]:
    """Per-dataset expansion ratios (fairchem ``mt_concat_dataset`` semantics).

    ``explicit`` / ``weighted``: ratio = per-dataset weight from ``entries``.
    ``temperature`` (>= 1.0): p_i = (D_i / D_total)^(1/T), normalized; the largest
    dataset is pinned to ratio 1.0 and the rest scaled to match.
    ``balanced``: ratio = max_size / size.
    """
    stype = sampling["type"]
    if stype in ("explicit", "weighted"):
        # One weight per reader, positionally (entry i feeds reader i). Keying by
        # dataset NAME would collapse a val mixture that fans one dataset across
        # several splits to a single weight.
        entries = list(sampling.get("entries") or [])
        if len(entries) != len(names) or any(str(e["dataset"]) != n for e, n in zip(entries, names)):
            raise ValueError(
                "sampling.entries must be 1:1 with the readers in the same order; got entries "
                f"{[str(e.get('dataset')) for e in entries]} vs readers {list(names)}."
            )
        return [float(e.get("weight", 1.0)) for e in entries]
    if stype == "balanced":
        target = max(real_sizes)
        return [target / size for size in real_sizes]
    if stype == "temperature":
        temperature = float(sampling["temperature"])
        if temperature < 1.0:
            raise ValueError(f"sampling.temperature must be >= 1.0; got {temperature}.")
        total = float(sum(real_sizes))
        probs = [(size / total) ** (1.0 / temperature) for size in real_sizes]
        probs = [p / sum(probs) for p in probs]
        max_idx = int(np.argmax(real_sizes))
        target_size = real_sizes[max_idx] / probs[max_idx]
        return [(target_size * p) / size for p, size in zip(probs, real_sizes)]
    raise NotImplementedError(f"Unknown sampling.type {stype!r}.")


# SPDX-SnippetEnd


# ``sample_uid = (reader << SAMPLE_UID_SHIFT) | internal``: the reader index and the sample's index inside it.
SAMPLE_UID_SHIFT = 40


class MultiToolkitDataset:
    """Sampling-weighted concatenation of toolkit ``Reader`` sources.

    Parameters
    ----------
    readers:
        One reader per dataset (nvalchemi ``Reader`` + fast ``natoms`` accessor).
    dataset_ids:
        Global ``dataset_id`` per reader, in the ``sorted(dataset_order)``
        namespace shared with the model's ``(K, D)`` stat tables.
    ratios:
        Per-reader expansion ratio (see :func:`compute_sampling_ratios`).
    transforms:
        Optional per-sample dict transforms (e.g. rotation aug), train only.
    seed:
        Base RNG seed for sample transforms; each sample derives its own generator from
        (seed, epoch, global index), so augmentation is reproducible, independent of the
        worker and of a resume offset, and off the global RNG.
    eval_groups:
        Reporting-only per-reader label ``"{dataset}_{split}"`` parallel to
        ``dataset_ids`` — distinct per catalog split even when readers share a
        ``dataset_id``. ``None`` -> no label. Stamped as a numeric
        ``eval_group_id`` (local ``sorted(unique)`` namespace) so it survives the
        numeric collater; name map exposed via :attr:`eval_group_id_to_name`.
    """

    def __init__(
        self,
        readers: Sequence[Any],
        dataset_ids: Sequence[int],
        ratios: Sequence[float],
        *,
        transforms: Sequence[DictTransform] = (),
        seed: int = 0,
        eval_groups: Sequence[str] | None = None,
        subsample: float | None = None,
        subsample_seed: int = 0,
    ) -> None:
        if not (len(readers) == len(dataset_ids) == len(ratios)):
            raise ValueError(
                "readers, dataset_ids and ratios must have equal length; got "
                f"{len(readers)}, {len(dataset_ids)}, {len(ratios)}."
            )
        if eval_groups is not None and len(eval_groups) != len(readers):
            raise ValueError(
                f"eval_groups must have one label per reader; got {len(eval_groups)} for {len(readers)} readers."
            )
        if len(readers) == 0:
            raise ValueError("MultiToolkitDataset requires at least one reader.")

        self.readers = list(readers)
        self.dataset_ids = [int(i) for i in dataset_ids]
        self.transforms = tuple(transforms)
        self.seed = int(seed)
        # sorted(unique) so the name map and stamped ids share one ordering.
        self.eval_groups = list(eval_groups) if eval_groups is not None else None
        if self.eval_groups is not None:
            ordered = sorted(set(self.eval_groups))
            name_to_id = {name: i for i, name in enumerate(ordered)}
            self._eval_group_ids = [name_to_id[name] for name in self.eval_groups]
            self.eval_group_id_to_name: dict[int, str] | None = dict(enumerate(ordered))
        else:
            self._eval_group_ids = None
            self.eval_group_id_to_name = None
        self._epoch = 0
        self.real_sizes = [len(r) for r in self.readers]

        # int(ratio * real_size) virtual samples per reader; cumulative bounds
        # let __getitem__ / get_metadata bisect a global index back to a reader.
        self._sizes = [int(ratio * size) for ratio, size in zip(ratios, self.real_sizes)]
        # A ratio below 1 does NOT subsample: the virtual -> real map is a MODULO, so
        # int(ratio * size) < size draws the store's FIRST int(ratio * size) records only.
        # OMat stores are written grouped by system, so that prefix is a biased subset
        # (a store down-weighted this way never shows its larger cells). Down-weight a store
        # by raising the OTHERS instead (all weights >= 1).
        prefix = [
            (i, float(ratios[i]), self.real_sizes[i], n)
            for i, n in enumerate(self._sizes)
            if 0 < n < self.real_sizes[i]
        ]
        if prefix:
            detail = "; ".join(
                f"reader[{i}] (dataset_id={self.dataset_ids[i]}): weight {r:g} -> only the first "
                f"{n:,} of {s:,} records would ever be drawn"
                for i, r, s, n in prefix
            )
            raise ValueError(
                "MultiToolkitDataset sampling weight < 1 TRUNCATES a store to a prefix "
                f"(virtual indices map to real ones by modulo): {detail}. Keep every explicit "
                "weight >= 1 and express the mixture by raising the other stores' weights."
            )
        truncated = [
            (i, float(ratios[i]), self.real_sizes[i])
            for i, n in enumerate(self._sizes)
            if n == 0 and ratios[i] > 0 and self.real_sizes[i] > 0
        ]
        if truncated:
            detail = ", ".join(
                f"reader[{i}] (dataset_id={self.dataset_ids[i]}): int({r:g} * {s}) == 0" for i, r, s in truncated
            )
            raise ValueError(
                "MultiToolkitDataset sampling ratio truncates a non-empty dataset "
                f"to 0 virtual samples: {detail}. Raise its sampling weight or drop "
                "it from the mixture."
            )
        self.cumulative_sizes: list[int] = []
        total = 0
        for size in self._sizes:
            total += size
            self.cumulative_sizes.append(total)
        if total == 0:
            raise ValueError(
                "MultiToolkitDataset produced 0 samples after applying sampling "
                f"ratios {list(ratios)} to sizes {self.real_sizes}."
            )
        self._natoms_arrays = [np.asarray(r.natoms, dtype=np.int64) for r in self.readers]
        # Uniform store sub-sampling (``data.subsample``):
        # every reader draws its records from a FIXED uniform random subset of
        # ``round(subsample * size)`` records (seeded by ``subsample_seed`` + reader position,
        # independent of ``seed`` so every run of a configuration sees the same subset), while the
        # VIRTUAL span keeps the full store's ``int(ratio * size)``: mixture proportions,
        # epoch length and the sampler index size are unchanged and the subset is simply
        # repeated ``1 / subsample`` times more. A modulo over a RANDOM subset -- not the
        # biased prefix a ratio < 1 would draw (guard above). Subsets are sorted so the
        # wrapped reads stay chunk-local.
        self.subsample = None if subsample is None else float(subsample)
        self.subsample_seed = int(subsample_seed)
        self._subset: list[np.ndarray | None] = [None] * len(self.readers)
        self._eff_sizes = list(self.real_sizes)
        if self.subsample is not None:
            if not 0.0 < self.subsample <= 1.0:
                raise ValueError(f"subsample must be in (0, 1]; got {self.subsample}")
            if self.subsample < 1.0:
                for i, size in enumerate(self.real_sizes):
                    n_sub = max(1, int(round(self.subsample * size))) if size > 0 else 0
                    if n_sub == 0 or n_sub >= size:
                        continue
                    rng = np.random.default_rng([self.subsample_seed, i])
                    pick = np.sort(rng.choice(size, n_sub, replace=False))
                    self._subset[i] = pick.astype(np.int32 if size < 2**31 - 1 else np.int64)
                    self._eff_sizes[i] = int(len(pick))
        self._has_subset = any(s is not None for s in self._subset)
        if self._has_subset:
            # Flat concatenation + per-reader offsets so the vectorised map stays one gather.
            self._subset_off = np.zeros(len(self.readers), dtype=np.int64)
            self._subset_flat = np.concatenate(
                [s if s is not None else np.empty(0, dtype=np.int32) for s in self._subset]
            ).astype(np.int64)
            self._subset_off[1:] = np.cumsum([0 if s is None else len(s) for s in self._subset])[:-1]
            self._subset_mask = np.asarray([s is not None for s in self._subset], dtype=bool)
        # Lazy flat view for O(N) bulk natoms lookup (see get_metadata): all readers'
        # natoms concatenated + per-reader start offsets. Built only on bulk lookup.
        self._concat_natoms: np.ndarray | None = None
        self._real_offsets: np.ndarray | None = None

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def _ensure_concat_natoms(self) -> None:
        if self._concat_natoms is None:
            self._real_offsets = np.concatenate([[0], np.cumsum(self.real_sizes)]).astype(np.int64)
            self._concat_natoms = (
                np.concatenate(self._natoms_arrays) if self._natoms_arrays else np.empty(0, dtype=np.int64)
            )

    def natoms_per_virtual_frame(self) -> np.ndarray:
        """Per-virtual-frame atom counts in virtual (unshuffled) order, as int32.

        Each reader's real ``natoms`` is cyclically tiled to its virtual span
        (``np.resize`` = the same index-wrap as ``__getitem__``), via sequential
        writes so the sampler-index precompute can carry it through the shuffle
        scatter instead of randomly gathering ``natoms[order]``. int32 fits any
        atom count and halves the footprint vs int64.
        """
        out = np.empty(self.cumulative_sizes[-1], dtype=np.int32)
        start = 0
        for r, size in enumerate(self._sizes):
            natoms = self._natoms_arrays[r]
            if self._subset[r] is not None:
                natoms = natoms[self._subset[r]]  # the subset's atom counts, tiled like __getitem__
            out[start : start + size] = np.resize(natoms, size)
            start += size
        return out

    def total_atoms_per_reader(self) -> list[int]:
        """Total real atoms per reader (``Σ natoms`` over each reader's frames).

        One sum per reader over the materialised ``natoms`` arrays (no per-sample
        scan). Used for the per-dataset train atom weight of the val loss.
        """
        return [int(arr.sum()) for arr in self._natoms_arrays]

    def set_augmentation_epoch(self, epoch: int) -> None:
        """Set the epoch that seeds the sample-transform RNG (:meth:`_sample_generator`)."""
        self._epoch = int(epoch)

    def _sample_generator(self, idx: int) -> torch.Generator:
        """The sample-transform RNG of global virtual index ``idx``: seeded from ``self.seed``, the epoch and ``idx``.

        Keyed on the sample, never on a stream position: a sample gets the same rotation whatever worker builds it,
        in whatever order, and a mid-epoch resume (which restarts the loader at an offset) replays the exact
        augmentation the continuous run drew. A per-worker sequential stream did not: after a resume the same
        samples came back with different rotations, so a save -> reload round trip did not reproduce the losses.
        """
        mask = (1 << 63) - 1
        key = (
            self.seed * 0x9E3779B97F4A7C15 + (self._epoch + 1) * 0xBF58476D1CE4E5B9 + int(idx) * 0x94D049BB133111EB
        ) & mask
        key ^= key >> 31
        gen = torch.Generator()
        gen.manual_seed(key)
        return gen

    def _locate(self, idx: int) -> tuple[int, int]:
        """Map a global virtual index to ``(reader_idx, internal_idx)``."""
        reader_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        prev = self.cumulative_sizes[reader_idx - 1] if reader_idx > 0 else 0
        internal = (idx - prev) % self._eff_sizes[reader_idx]
        sub = self._subset[reader_idx]
        if sub is not None:
            internal = int(sub[internal])
        return reader_idx, internal

    def _locate_many(self, idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized ``_locate`` over an array of global indices."""
        bounds = np.asarray(self.cumulative_sizes, dtype=np.int64)
        reader_idx = np.searchsorted(bounds, idxs, side="right")
        prev = np.where(reader_idx > 0, bounds[np.clip(reader_idx - 1, 0, None)], 0)
        eff = np.asarray(self._eff_sizes, dtype=np.int64)[reader_idx]
        internal = (idxs - prev) % eff
        if self._has_subset:
            m = self._subset_mask[reader_idx]
            if m.any():
                internal = internal.copy()
                internal[m] = self._subset_flat[self._subset_off[reader_idx[m]] + internal[m]]
        return reader_idx, internal

    def __getitem__(self, idx: int) -> tuple[ToolkitAtomicData, dict[str, int]]:
        reader_idx, internal = self._locate(int(idx))
        return self._build(reader_idx, internal, self.readers[reader_idx]._load_sample(internal), int(idx))

    def __getitems__(self, idxs: Sequence[int]) -> list[tuple[ToolkitAtomicData, dict[str, int]]]:
        """Fetch a whole sampler batch, letting readers amortize their I/O.

        ``torch``'s map-style fetcher calls this instead of per-index
        ``__getitem__`` whenever the loader is driven by a ``batch_sampler``,
        which is how Chi builds it. Readers exposing ``_load_many_samples``
        (:class:`~chi.data.zarr_reader.ZarrReader`) then read each field once for
        the batch rather than once per sample -- roughly a batch-size reduction in
        per-read overhead. Readers without it fall back to a per-sample loop.

        Only the raw I/O is grouped by reader. ``_build`` then runs in the
        caller's REQUESTED order (each sample's transform RNG is keyed on its own
        index, so the order no longer changes the rotations; the output order does).

        NOTE: this path is reached through torch's map-style fetcher, i.e. the
        ``make_toolkit_atom_budget_dataloader`` fallback. The pinned toolkit
        ``DataLoader`` exposes no ``collate_fn``, which Chi's packing collate
        requires, so the toolkit loader is not selected and ``prefetch_factor``
        queues worker batches rather than driving toolkit fused prefetch.
        """
        indices = np.asarray(idxs, dtype=np.int64)
        reader_idx, internal = self._locate_many(indices)
        raw: list[dict[str, Any] | None] = [None] * indices.size
        for reader in np.unique(reader_idx):
            slots = np.nonzero(reader_idx == reader)[0]
            dicts = self._load_batch(int(reader), [int(i) for i in internal[slots]])
            for slot, data_dict in zip(slots, dicts, strict=True):
                raw[int(slot)] = data_dict
        return [
            self._build(int(reader_idx[i]), int(internal[i]), raw[i], int(indices[i]))  # type: ignore[arg-type]
            for i in range(indices.size)
        ]

    def _load_batch(self, reader_idx: int, internals: list[int]) -> list[dict[str, Any]]:
        reader = self.readers[reader_idx]
        load_many = getattr(reader, "_load_many_samples", None)
        if load_many is not None:
            return list(load_many(internals))
        return [reader._load_sample(i) for i in internals]

    def _build(
        self, reader_idx: int, internal: int, data_dict: dict[str, Any], idx: int
    ) -> tuple[ToolkitAtomicData, dict[str, int]]:
        """Turn one reader's raw field dict (global virtual index ``idx``) into the stamped toolkit ``AtomicData``."""
        if self.transforms:
            generator = self._sample_generator(idx)
            for transform in self.transforms:
                data_dict = transform(data_dict, generator=generator)
        # Per-atom custom fields (e.g. ``fixed``) go through attach_node_property —
        # the AtomicData constructor only takes standard physical fields.
        node_properties = {key: data_dict.pop(key) for key in _NODE_PROPERTY_KEYS if key in data_dict}
        # fp64 energy smuggled as int64 (see zarr_reader); pop before construction
        # and re-attach as a system property.
        # TODO: remove the int64 bitcast of the fp64 energy once the toolkit keeps fp64 fields.
        energy_bits = data_dict.pop("energy_bits", None)
        # dataset_id rides as a system property so it survives Batch.from_data_list
        # and indexes the model's (K, D) stat tables.
        data = ToolkitAtomicData(**data_dict)
        for key, value in node_properties.items():
            attach_node_property(data, key, value)
        if energy_bits is not None:
            data.add_system_property("energy_bits", energy_bits)
        data.add_system_property(
            "dataset_id",
            torch.tensor([self.dataset_ids[reader_idx]], dtype=torch.long),
        )
        # Host sample identity (``(reader << 40) | internal index``), numeric so it survives the collater; pack_batch
        # turns it into meta["sid"], the one input of the shared batch digest (trainers.shared.jsonl).
        data.add_system_property(
            "sample_uid",
            torch.tensor([(int(reader_idx) << SAMPLE_UID_SHIFT) | int(internal)], dtype=torch.long),
        )
        if self._eval_group_ids is not None:
            # Numeric so it survives the collater; resolved back to
            # "{dataset}_{split}" in pack_batch. Local namespace, NOT dataset_id.
            data.add_system_property(
                "eval_group_id",
                torch.tensor([self._eval_group_ids[reader_idx]], dtype=torch.long),
            )
        return data, {"natoms": int(self._natoms_arrays[reader_idx][internal])}

    def get_metadata(self, attr: str, idx: int | list[int] | np.ndarray) -> Any:
        """``natoms`` accessor consumed by ``ToolkitBatchSampler``."""
        if attr != "natoms":
            return None
        if isinstance(idx, (list, tuple, np.ndarray)):
            idxs = np.asarray(idx, dtype=np.int64)
            reader_idx, internal = self._locate_many(idxs)
            # One fancy-index gather: O(N), vs the old O(num_readers * N) per-reader
            # mask loop that dominated the index precompute at scale.
            self._ensure_concat_natoms()
            return self._concat_natoms[self._real_offsets[reader_idx] + internal]
        reader_idx, internal = self._locate(int(idx))
        return int(self._natoms_arrays[reader_idx][internal])
