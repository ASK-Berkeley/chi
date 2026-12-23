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

"""Zarr ``Reader`` backend for the Chi toolkit data path.

The datapath's only reader, over stores written by a converter from Arrow (not part of this
package). Emits the canonical field dict that ``MultiToolkitDataset`` / packing / both trainers consume,
identical to the converter's Arrow reference reader.

Why a subclass rather than the toolkit's ``AtomicDataZarrReader`` as-is:

* **Chi field conventions.** The store keeps physical fields in their compact
  on-disk form (``atomic_numbers`` uint8, Voigt-6 ``stress``, per-atom ``fixed``
  in ``custom/``); this reader restores the canonical Chi dict (long Z, 3x3
  stress, cell regularization, the fp64-``energy_bits`` smuggle).
* **``get_metadata`` signature.** Chi's ``ToolkitBatchSampler`` calls
  ``get_metadata("natoms", idx)`` with vectorized indices; the toolkit base class
  defines ``get_metadata(index) -> (num_atoms, num_edges)``.
* **Single-sample hot path.** ``MultiToolkitDataset.__getitem__`` reads one
  sample at a time. The base ``_load_sample`` re-lists the store's array keys and
  rebuilds the run-merging plan on every call; here the array handles are
  resolved once in ``refresh`` and each field is sliced directly.
* **No edge/soft-delete state.** These stores never carry edges or deletions, so
  the base class's eager ``edges_ptr`` + ``torch.where(samples_mask)`` tables
  (both O(num_samples) int64, large on the biggest splits) are skipped.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from nvalchemi.data.datapipes.backends.zarr import AtomicDataZarrReader

from .reader_common import regularize_cell as _regularize_cell
from .reader_common import voigt6_to_3x3
from .zarr_direct import DirectArray
from .zarr_layout import (
    ALL_ACTIVE_ATTR,
    ATOM_F32,
    ATOM_F32_COLUMNS,
    ATOM_U8,
    ATOM_U8_COLUMNS,
    COLUMNS_ATTR,
    D3_CORRECTION_ATOM_F32,
    D3_CORRECTION_ATOM_F32_COLUMNS,
    D3_CORRECTION_ATTR,
    D3_CORRECTION_MODES,
    D3_CORRECTION_SYSTEM_F64,
    D3_CORRECTION_SYSTEM_F64_COLUMNS,
    EMITTED_FIELD_LEVELS,
    ENERGY,
    STORE_FORMAT_VERSION,
    STORE_VERSION_ATTR,
    SYSTEM_F32,
    SYSTEM_F32_COLUMNS,
)


__all__ = ["STORE_FORMAT_VERSION", "ZarrReader"]

_LOG = logging.getLogger(__name__)


def _spans(columns: tuple[tuple[str, int, int], ...]) -> dict[str, slice]:
    return {field: slice(c0, c1) for field, c0, c1 in columns}


# Derived from zarr_layout rather than restated, so a column edit cannot leave the
# reader decoding stale offsets; `_check_columns` additionally validates them
# against what the store itself recorded.
_A = _spans(ATOM_F32_COLUMNS)
_U = _spans(ATOM_U8_COLUMNS)
_S = _spans(SYSTEM_F32_COLUMNS)
_POS, _FRC = _A["positions"], _A["forces"]
_Z, _FIXED = _U["atomic_numbers"].start, _U["fixed"].start
_CELL, _STRESS, _PBC = _S["cell"], _S["stress"], _S["pbc"]
_D3F = _spans(D3_CORRECTION_ATOM_F32_COLUMNS)["forces"]
_D3E = _spans(D3_CORRECTION_SYSTEM_F64_COLUMNS)["energy"]
_D3S = _spans(D3_CORRECTION_SYSTEM_F64_COLUMNS)["stress"]
_CHARGE, _SPIN = _S["charge"].start, _S["spin"].start


def _rows_from_ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenated ``arange(start, start + count)`` for many ranges, vectorized.

    Builds the flat atom-row index for a batch without a Python loop over samples.
    """
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    # Lay down per-row +1 steps, then overwrite each range's first slot with the
    # jump from the PREVIOUS range's last row (start + count - 1, not start +
    # count); a cumsum then yields the row indices. Signed jumps make this correct
    # for repeated and out-of-order ranges too.
    steps = np.ones(total, dtype=np.int64)
    heads = np.zeros(counts.size, dtype=np.int64)
    np.cumsum(counts[:-1], out=heads[1:])
    steps[0] = starts[0]
    if counts.size > 1:
        steps[heads[1:]] = starts[1:] - (starts[:-1] + counts[:-1] - 1)
    return np.cumsum(steps)


class ZarrReader(AtomicDataZarrReader):
    """Random-access reader over an Chi CommonChem Zarr store.

    Args:
        src: Path to a ``*.zarr`` store written by a converter from Arrow (not part of this package).
        limit: Optional cap on the sample count.
        regularize_cell: When True (default), map singular/zero-volume cells to a
            300 A box and disable PBC on non-periodic axes; else emit raw cells.
        d3_correction: ``"keep"`` (default) serves the labels as stored.
            ``"subtract"`` removes the store's Grimme-D3 correction side arrays
            (``d3_correction_atom_f32`` / ``d3_correction_system_f64``, written by
            the data-prep step that adds them) from ``forces``,
            ``energy``/``energy_bits`` and ``stress`` at read time, so a PBE+D3 /
            RPBE+D3 store serves plain PBE / RPBE labels. Requires the store's
            D3-correction attribute to be ``complete``; the arithmetic is
            the one the data-prep step uses to fill the ``*_pbe`` sibling stores,
            so both routes are bit-identical. With ``"keep"`` the side arrays are
            never opened and the read path is unchanged.

    Batch reads (``_load_many_samples``) go through :class:`~chi.data.zarr_direct.DirectArray`
    (one ``pread`` + blosc decode per chunk, cached shard indices): bit-identical to zarr's
    ``oindex``, with much less CPU per batch, which is what bounds the loader at high rank counts.
    A store whose layout :class:`DirectArray` does not support is read through zarr, with a warning.
    """

    def __init__(
        self,
        src: str,
        *,
        limit: int | None = None,
        regularize_cell: bool = True,
        canonical_cell: bool = False,
        d3_correction: str = "keep",
        direct_threads: int | None = None,
        direct_max_fds: int | None = None,
    ) -> None:
        if isinstance(src, (str, os.PathLike)) and not os.path.exists(src):
            raise FileNotFoundError(f"Zarr store does not exist at {src}")
        if d3_correction not in D3_CORRECTION_MODES:
            raise ValueError(f"d3_correction must be one of {D3_CORRECTION_MODES}, got {d3_correction!r}")
        # Consulted by refresh(), which the base constructor calls.
        self.d3_correction = str(d3_correction)
        # ``data.loader.zarr_threads`` / ``zarr_max_open_files`` (None: the DirectArray defaults); they travel with the reader
        self._direct_threads, self._direct_max_fds = direct_threads, direct_max_fds
        self._direct: dict[str, DirectArray] | None = None
        super().__init__(src, pin_memory=False, include_index_in_metadata=False)

        full_len = int(self._atoms_ptr_np.shape[0] - 1)
        self._len = min(int(limit), full_len) if limit is not None else full_len
        self.src = str(src)
        self.regularize_cell = bool(regularize_cell)
        # Niggli-reduce fully periodic cells (see reader_common.canonicalize_cell);
        # only meaningful together with ``regularize_cell``.
        self.canonical_cell = bool(canonical_cell)

    def refresh(self) -> None:
        """Resolve pointer arrays and per-field array handles from the store.

        Overrides the base implementation: caches the concrete ``zarr.Array``
        objects the hot path slices (the base re-lists them per read) and skips
        the ``edges_ptr`` / ``active_indices`` tables these stores never need.
        """
        import zarr

        self._root = zarr.open(self._store, mode="r")
        attrs = dict(self._root.attrs)
        if STORE_VERSION_ATTR not in attrs:
            # The converter writes this attribute LAST, so its absence means the
            # conversion never finished. Zarr serves unwritten chunks as the fill
            # value, so accepting such a store would silently train on zeros.
            raise ValueError(
                f"Zarr store {self._store!r} is unsealed: no {STORE_VERSION_ATTR} attribute. "
                "Its conversion did not complete (interrupted or preempted). Rebuild the store."
            )
        version = int(attrs[STORE_VERSION_ATTR])
        if version != STORE_FORMAT_VERSION:
            raise ValueError(
                f"Zarr store {self._store!r} has {STORE_VERSION_ATTR}={version}, but this "
                f"reader expects {STORE_FORMAT_VERSION}. Rebuild the store."
            )
        if not attrs.get(ALL_ACTIVE_ATTR, False):
            raise ValueError(
                f"Zarr store {self._store!r} carries soft-deleted samples "
                f"({ALL_ACTIVE_ATTR} is false); Chi stores must be fully dense."
            )

        self._atoms_ptr_np: np.ndarray = np.asarray(self._root["meta"]["atoms_ptr"][:], dtype=np.int64)
        # Base-class attributes some inherited helpers still reference.
        self._atoms_ptr = torch.from_numpy(self._atoms_ptr_np)
        self._samples_mask = None
        self._active_indices = None
        self._edges_ptr = None
        self._fields_metadata = dict(attrs.get("fields", {"core": {}, "custom": {}}))

        # Four packed arrays, not one per field: read cost is dominated by chunks
        # touched, which scales with array count (see chi.data.zarr_layout).
        core = self._root["core"]
        self._a_atom_f32 = core[ATOM_F32]
        self._a_atom_u8 = core[ATOM_U8]
        self._a_system = core[SYSTEM_F32]
        self._a_energy = core[ENERGY]

        self._check_columns(attrs.get(COLUMNS_ATTR))
        self._natoms: np.ndarray = np.diff(self._atoms_ptr_np)

        # D3-correction side arrays: opened only for d3_correction="subtract", so the
        # default read path costs exactly what it did before they existed.
        self._a_d3_atom = None
        self._a_d3_system = None
        if self.d3_correction == "subtract":
            d3 = dict(attrs.get(D3_CORRECTION_ATTR) or {})
            if not d3.get("complete", False):
                raise ValueError(
                    f"Zarr store {self._store!r}: d3_correction='subtract' but the store has no "
                    f"complete {D3_CORRECTION_ATTR!r} side arrays "
                    "(the store was converted without the D3 correction fill; convert it with the D3 side arrays)."
                )
            self._check_d3_columns(d3.get("columns"))
            self._a_d3_atom = core[D3_CORRECTION_ATOM_F32]
            self._a_d3_system = core[D3_CORRECTION_SYSTEM_F64]

        self._direct = self._build_direct()

    def _build_direct(self) -> dict[str, DirectArray] | None:
        """One :class:`DirectArray` per packed array, or ``None`` (-> zarr path) if any is unsupported."""
        handles = {
            ATOM_F32: self._a_atom_f32,
            ATOM_U8: self._a_atom_u8,
            SYSTEM_F32: self._a_system,
            ENERGY: self._a_energy,
        }
        if self._a_d3_atom is not None:
            handles[D3_CORRECTION_ATOM_F32] = self._a_d3_atom
            handles[D3_CORRECTION_SYSTEM_F64] = self._a_d3_system
        root = str(self._store)
        out: dict[str, DirectArray] = {}
        for name, handle in handles.items():
            direct = DirectArray(
                os.path.join(root, "core", name), threads=self._direct_threads, max_fds=self._direct_max_fds
            )
            if not direct.supported:
                _LOG.warning(
                    "ZarrReader %s: direct reads unavailable for %s (%s); using zarr.", root, name, direct.reason
                )
                return None
            if tuple(direct.shape) != tuple(handle.shape) or direct.dtype != np.dtype(handle.dtype):
                _LOG.warning("ZarrReader %s: direct metadata for %s disagrees with zarr; using zarr.", root, name)
                return None
            out[name] = direct
        return out

    def _gather(self, name: str, handle: Any, rows: np.ndarray) -> np.ndarray:
        """``handle.oindex[rows]``, via the direct path when the store supports it (zarr fallback on error)."""
        if self._direct is not None:
            try:
                return self._direct[name].take_rows(rows)
            except Exception as e:  # noqa: BLE001 - never fail a training step on the fast path
                _LOG.warning(
                    "ZarrReader %s: direct read of %s failed (%s: %s); this reader falls back to zarr.",
                    self._store,
                    name,
                    type(e).__name__,
                    e,
                )
                self._direct = None
        return handle.oindex[rows]

    def _check_d3_columns(self, stored: Any) -> None:
        expected = {
            D3_CORRECTION_ATOM_F32: {f: [c0, c1] for f, c0, c1 in D3_CORRECTION_ATOM_F32_COLUMNS},
            D3_CORRECTION_SYSTEM_F64: {f: [c0, c1] for f, c0, c1 in D3_CORRECTION_SYSTEM_F64_COLUMNS},
        }
        got = {a: {k: list(v) for k, v in dict((stored or {}).get(a, {})).items()} for a in expected}
        if got != expected:
            raise ValueError(
                f"Zarr store {self._store!r} D3-correction column map is {got}, but this reader expects {expected}."
            )

    def _check_columns(self, stored: Any) -> None:
        """Fail loudly if the store's recorded column map differs from this build's.

        The spans above come from :mod:`chi.data.zarr_layout`; a store written by
        a different layout revision would otherwise be decoded at the wrong
        offsets and produce plausible-looking but wrong physics.
        """
        if not stored:
            return
        expected = {
            ATOM_F32: {f: [c0, c1] for f, c0, c1 in ATOM_F32_COLUMNS},
            ATOM_U8: {f: [c0, c1] for f, c0, c1 in ATOM_U8_COLUMNS},
            SYSTEM_F32: {f: [c0, c1] for f, c0, c1 in SYSTEM_F32_COLUMNS},
        }
        for array, want in expected.items():
            got = {k: list(v) for k, v in dict(stored.get(array, {})).items()}
            if got != want:
                raise ValueError(
                    f"Zarr store {self._store!r} column map for {array!r} is {got}, but this "
                    f"reader expects {want}. The store predates the current chi.data.zarr_layout."
                )

    @property
    def field_levels(self) -> dict[str, str]:
        """Levels of the fields this reader EMITS, not of the packed arrays.

        ``AtomicDataZarrReader`` derives this from the store's ``fields`` attr,
        which here describes ``atom_f32``/``atom_u8``/``system_f32``/``energy``.
        Consumers classify the canonical dict (``positions``, ``fixed``, ...), so
        that mapping would misfile every emitted field.
        """
        return dict(EMITTED_FIELD_LEVELS)

    def __len__(self) -> int:
        return self._len

    @property
    def natoms(self) -> np.ndarray:
        """Per-sample atom counts, length ``len(self)``."""
        return self._natoms[: self._len]

    def _get_sample_metadata(self, index: int) -> dict[str, Any]:
        return {"natoms": int(self._natoms[index])}

    def get_metadata(self, index: int) -> tuple[int, int]:
        """``(num_atoms, num_edges)`` -- the toolkit ``Reader`` contract.

        Reimplemented rather than inherited only because ``refresh`` skips the
        O(num_samples) ``edges_ptr`` table (~1 GB on the largest split); these
        stores are edge-free by construction, so the edge count is always 0.
        """
        return int(self._natoms[self._normalize(index)]), 0

    def natoms_at(self, idx: int | list[int] | np.ndarray) -> Any:
        """Vectorized per-sample atom counts.

        Deliberately NOT named ``get_metadata``: that name belongs to
        ``AtomicDataZarrReader`` with a ``(index) -> (num_atoms, num_edges)``
        signature, and overriding it with a different arity broke toolkit
        ``Dataset`` composition *and* silently disabled the single-argument fast
        path in ``chi.data.batch_sampler`` (which swallows the ``TypeError``).
        ``MultiToolkitDataset`` owns the ``get_metadata("natoms", idx)`` contract
        the samplers use and serves it from its own tables.
        """
        if isinstance(idx, (list, tuple, np.ndarray)):
            return self._natoms[np.asarray(idx, dtype=np.int64)]
        return int(self._natoms[int(idx)])

    def _normalize(self, index: int) -> int:
        if index < 0:
            index = self._len + index
        if index < 0 or index >= self._len:
            raise IndexError(f"Index {index} out of range for ZarrReader with {self._len} samples.")
        return index

    def _load_many_samples(self, indices: Sequence[int]) -> list[dict[str, torch.Tensor]]:
        """Load a whole sampler batch with one read per packed array.

        This is the path that makes Zarr competitive. Read cost is dominated by
        the number of chunks touched, and randomly shuffled samples each land in
        their own chunk *per array*, so the cost is roughly
        ``batch_size x num_arrays x (cost per chunk)``. Batching removes the ``batch_size``
        factor from the per-sample dispatch, and the packed layout
        (:mod:`chi.data.zarr_layout`) holds ``num_arrays`` at 4 instead of 10.

        Requires ``MultiToolkitDataset.__getitems__`` to be reached, i.e. a
        DataLoader driven by a ``batch_sampler`` (which is how Chi builds it).
        """
        normalized = np.asarray([self._normalize(int(i)) for i in indices], dtype=np.int64)
        if normalized.size == 0:
            return []

        # Sorted physical order so each zarr chunk is touched (and decompressed) once.
        order = np.argsort(normalized, kind="stable")
        sample_rows = normalized[order]
        starts = self._atoms_ptr_np[sample_rows]
        counts = self._atoms_ptr_np[sample_rows + 1] - starts
        atom_rows = _rows_from_ranges(starts, counts)
        splits = np.cumsum(counts)[:-1]

        atom_f32 = np.split(self._gather(ATOM_F32, self._a_atom_f32, atom_rows), splits)
        atom_u8 = np.split(self._gather(ATOM_U8, self._a_atom_u8, atom_rows), splits)
        system = self._gather(SYSTEM_F32, self._a_system, sample_rows)
        energy = self._gather(ENERGY, self._a_energy, sample_rows)
        if self._a_d3_atom is not None:
            d3_atom = np.split(self._gather(D3_CORRECTION_ATOM_F32, self._a_d3_atom, atom_rows), splits)
            d3_system = self._gather(D3_CORRECTION_SYSTEM_F64, self._a_d3_system, sample_rows)
        else:
            d3_atom = d3_system = None

        out: list[dict[str, torch.Tensor] | None] = [None] * len(sample_rows)
        for i, original in enumerate(order):
            out[int(original)] = self._assemble(
                atom_f32[i],
                atom_u8[i],
                system[i],
                energy[i],
                None if d3_atom is None else d3_atom[i],
                None if d3_system is None else d3_system[i],
            )
        return out  # type: ignore[return-value]

    def _assemble(
        self,
        atom_f32: np.ndarray,
        atom_u8: np.ndarray,
        system: np.ndarray,
        energy: np.ndarray,
        d3_atom: np.ndarray | None = None,
        d3_system: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """Unpack one sample's column spans into the canonical Chi field dict.

        With ``d3_atom`` / ``d3_system`` given (``d3_correction="subtract"``), the D3
        term is removed with the exact arithmetic of the data-prep step that fills the ``*_pbe`` stores: fp32 forces
        and stress go through fp64 and back, energy stays fp64, and the NaN stress
        sentinel is preserved.
        """
        num_atoms = int(atom_f32.shape[0])
        system = np.ascontiguousarray(system).reshape(-1)
        forces_np = np.ascontiguousarray(atom_f32[:, _FRC])
        energy_np = np.asarray(energy, dtype=np.float64).reshape(1, 1)
        stress_np = np.ascontiguousarray(system[_STRESS])
        if d3_atom is not None:
            d3_system = np.asarray(d3_system, dtype=np.float64).reshape(-1)
            forces_np = (forces_np.astype(np.float64) - np.asarray(d3_atom[:, _D3F], dtype=np.float64)).astype(
                np.float32
            )
            energy_np = energy_np - d3_system[_D3E]
            st = stress_np.astype(np.float64)
            stress_np = np.where(np.isfinite(st), st - d3_system[_D3S], st).astype(np.float32)

        cell_raw = torch.from_numpy(np.ascontiguousarray(system[_CELL])).to(torch.float32).reshape(1, 3, 3)
        pbc_raw = torch.from_numpy(np.ascontiguousarray(system[_PBC])).to(torch.bool).reshape(1, 3)
        if self.regularize_cell:
            cell, pbc = _regularize_cell(cell_raw, pbc_raw, canonical=self.canonical_cell)
        else:
            cell, pbc = cell_raw, pbc_raw

        # Toolkit force-casts floats to fp32, quantizing the ~1e4-1e5 eV energy.
        # Smuggle fp64 bits through as int64 (packing bitcasts back); fp32
        # `energy` stays the packing presence flag. Mirrors the Arrow reference reader.
        # TODO: remove the int64 bitcast of the fp64 energy once the toolkit keeps fp64 fields.
        e64 = torch.from_numpy(np.ascontiguousarray(energy_np, dtype=np.float64)).reshape(1, 1)
        return {
            "positions": torch.from_numpy(np.ascontiguousarray(atom_f32[:, _POS])).reshape(num_atoms, 3),
            "forces": torch.from_numpy(forces_np).reshape(num_atoms, 3),
            # uint8 on disk (Z <= 118); the model indexes embeddings with a long.
            "atomic_numbers": torch.from_numpy(np.ascontiguousarray(atom_u8[:, _Z])).to(torch.long).reshape(num_atoms),
            "fixed": torch.from_numpy(np.ascontiguousarray(atom_u8[:, _FIXED])).to(torch.bool).reshape(num_atoms),
            "cell": cell,
            "pbc": pbc,
            "charge": torch.from_numpy(np.ascontiguousarray(system[_CHARGE])).to(torch.float32).reshape(1, 1),
            "spin": torch.from_numpy(np.ascontiguousarray(system[_SPIN])).to(torch.float32).reshape(1, 1),
            "energy": e64.to(torch.float32),
            "energy_bits": e64.contiguous().view(torch.int64).clone(),
            # Voigt-6 on disk (NaN-filled where the source has no stress), expanded to
            # the symmetric 3x3 that pack_batch's _full_3x3_to_voigt_6 inverts.
            "stress": voigt6_to_3x3(torch.from_numpy(stress_np).to(torch.float32)),
        }

    def _load_sample(self, index: int) -> dict[str, torch.Tensor]:
        index = self._normalize(index)
        start = int(self._atoms_ptr_np[index])
        stop = int(self._atoms_ptr_np[index + 1])
        strip = self._a_d3_atom is not None
        return self._assemble(
            self._a_atom_f32[start:stop],
            self._a_atom_u8[start:stop],
            self._a_system[index],
            self._a_energy[index],
            self._a_d3_atom[start:stop] if strip else None,
            self._a_d3_system[index] if strip else None,
        )
