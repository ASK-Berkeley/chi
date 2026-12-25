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

"""On-disk column layout of an Chi Zarr store.

Single-sourced here because the external converter that writes the stores (not part of this package) writes these
arrays and :class:`~chi.data.zarr_reader.ZarrReader` reads them: a column offset
that disagreed between the two would silently mis-decode every sample rather than
fail. Deliberately torch-free and numpy-free so the converter can import it
without pulling in the training stack.

Why physical fields are packed rather than one array per field
--------------------------------------------------------------
Reading a shuffled batch costs roughly

    batch_size x number_of_arrays x (cost per chunk)

because randomly scattered samples each land in their own chunk *per array*, and
the cost per chunk touched is nearly independent of chunk size, compression level
and array width. Chunk size and codec are therefore not levers -- array count is.
The model always reads every field together, so packing 10 arrays into 4 cuts the
dominant term by more than half at no cost in compression.

``energy`` stays separate because it is the one fp64 field (extensive totals need
the precision); folding it into an fp32 pack would defeat the whole
``energy_bits`` smuggle.

OC25's per-atom ``tags`` column is deliberately NOT carried. No reader emits it
and nothing downstream consumes it, so it could never be covered by
the converter's verify step (which diffs the canonical field dict against
the Arrow reference reader) -- storing a field no test can validate is worse than omitting
one the Arrow release still holds. Dropping it also makes every store the same
shape rather than widening ``atom_u8`` for two splits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


__all__ = [
    "D3_CORRECTION_ATOM_F32",
    "D3_CORRECTION_ATOM_F32_COLUMNS",
    "D3_CORRECTION_ATOM_F32_WIDTH",
    "D3_CORRECTION_ATTR",
    "D3_CORRECTION_MODES",
    "D3_CORRECTION_SYSTEM_F64",
    "D3_CORRECTION_SYSTEM_F64_COLUMNS",
    "D3_CORRECTION_SYSTEM_F64_WIDTH",
    "ATOM_F32",
    "ATOM_F32_COLUMNS",
    "ATOM_F32_WIDTH",
    "ATOM_U8",
    "ATOM_U8_COLUMNS",
    "ATOM_U8_WIDTH",
    "EMITTED_FIELD_LEVELS",
    "ENERGY",
    "PACKED_DEFAULTS",
    "resolve_attr",
    "STORE_FORMAT_VERSION",
    "SYSTEM_F32",
    "SYSTEM_F32_COLUMNS",
    "SYSTEM_F32_WIDTH",
]

# Bumped whenever the layout below changes; the reader refuses any other value so
# a stale store can never be silently misread. It doubles as the SEAL: the
# converter writes this attribute only after every fill task has succeeded, so a
# store from an interrupted (or preempted) conversion has no version and the
# reader rejects it rather than serving unwritten chunks as zeros.
STORE_FORMAT_VERSION = 3

ATOM_F32 = "atom_f32"
ATOM_U8 = "atom_u8"
SYSTEM_F32 = "system_f32"
ENERGY = "energy"

# (field, column start, column stop) within each packed array. Widths are the
# flattened source shapes: cell is row-major 3x3, stress is Voigt-6.
ATOM_F32_COLUMNS: tuple[tuple[str, int, int], ...] = (
    ("positions", 0, 3),
    ("forces", 3, 6),
)
ATOM_U8_COLUMNS: tuple[tuple[str, int, int], ...] = (
    ("atomic_numbers", 0, 1),
    ("fixed", 1, 2),
)
SYSTEM_F32_COLUMNS: tuple[tuple[str, int, int], ...] = (
    ("cell", 0, 9),
    ("stress", 9, 15),
    ("pbc", 15, 18),
    ("charge", 18, 19),
    ("spin", 19, 20),
)

ATOM_F32_WIDTH = 6
ATOM_U8_WIDTH = 2
SYSTEM_F32_WIDTH = 20

# Level of each field the reader EMITS, which is not the same thing as the level
# of the packed arrays it reads: `atom_u8` is one atom-level array, but it yields
# `atomic_numbers` and `fixed`, and `energy` yields both `energy` and the
# `energy_bits` smuggle. Consumers that classify the canonical dict (toolkit
# `Dataset`, batching) need this map, not the packed-array one.
EMITTED_FIELD_LEVELS: dict[str, str] = {
    "positions": "atom",
    "forces": "atom",
    "atomic_numbers": "atom",
    "fixed": "atom",
    "cell": "system",
    "pbc": "system",
    "energy": "system",
    "energy_bits": "system",
    "stress": "system",
    "charge": "system",
    "spin": "system",
}

# Per-field fill where the Arrow source has no column / a null row. Matches
# the Arrow reference reader of the converter: absent stress is the NaN sentinel the EFS head's isfinite mask
# drops, absent spin is the closed-shell multiplicity 1.
# Optional D3-correction side arrays, written into the OMC25 / ODAC25 / OC25
# stores by a separate data-prep step: the Grimme-D3 term VASP
# added to those labels (energy, forces, Voigt-6 stress; ASE stress sign), kept
# next to the labels so ``ZarrReader(d3_correction="subtract")`` can remove it at
# read time and serve plain PBE / RPBE from the same store. Atom- and system-level
# data cannot share an array, so this is +2 chunk reads per shuffled sample -- on
# those splits only, and only when subtraction is requested; the default read
# path (``d3_correction="keep"``) never opens them. The root attribute
# ``D3_CORRECTION_ATTR`` records ``{"complete": bool, "spec": {...},
# "columns": {...}}``; ``complete`` is written LAST (like the store version attribute) so
# a half-filled side array is never served as zeros.
D3_CORRECTION_ATOM_F32 = "d3_correction_atom_f32"
D3_CORRECTION_SYSTEM_F64 = "d3_correction_system_f64"
D3_CORRECTION_ATOM_F32_COLUMNS: tuple[tuple[str, int, int], ...] = (("forces", 0, 3),)
D3_CORRECTION_SYSTEM_F64_COLUMNS: tuple[tuple[str, int, int], ...] = (
    ("energy", 0, 1),
    ("stress", 1, 7),
)
D3_CORRECTION_ATOM_F32_WIDTH = 3
D3_CORRECTION_SYSTEM_F64_WIDTH = 7
# Attribute names of the on-disk dataset format (what the writer emits). Read: STORE_VERSION_ATTR (the seal + format
# version), ALL_ACTIVE_ATTR (dense stores only), COLUMNS_ATTR (cross-checked against the column spans above),
# D3_CORRECTION_ATTR (only for d3_correction="subtract"). KNOBS_ATTR records the writer settings and is informational.
# Zarr v3 keeps its own metadata (``zarr_format``, ``node_type``) outside the user attributes, so the bare names cannot
# collide with it. The reader finds each attribute through :func:`resolve_attr`, which also accepts a ``<word>_`` prefix.
STORE_VERSION_ATTR = "store_version"
COLUMNS_ATTR = "columns"
ALL_ACTIVE_ATTR = "all_active"
KNOBS_ATTR = "knobs"
D3_CORRECTION_ATTR = "d3_correction"
D3_CORRECTION_MODES = ("keep", "subtract")

PACKED_DEFAULTS: dict[str, float] = {
    "stress": float("nan"),
    "spin": 1.0,
}


_MISSING = object()


def resolve_attr(attrs: Mapping[str, Any], name: str, default: Any = _MISSING, *, store: Any = None) -> Any:
    """Value of the store attribute ``name``, stored bare or with one ``<word>_`` prefix (``re.compile(r"^(?:[a-z0-9]+_)?name$")``).

    Two keys matching the same name must hold equal values, otherwise the store is ambiguous and a ``ValueError`` names both keys.
    A missing attribute returns ``default`` when one is given, else raises ``ValueError`` naming the bare ``name``.
    """
    pat = re.compile(rf"^(?:[a-z0-9]+_)?{re.escape(name)}$")
    keys = [k for k in attrs if isinstance(k, str) and pat.match(k)]
    if not keys:
        if default is not _MISSING:
            return default
        where = f"Zarr store {store!r}" if store is not None else "Zarr store"
        raise ValueError(f"{where} has no {name!r} attribute (required).")
    first = attrs[keys[0]]
    for k in keys[1:]:
        if attrs[k] != first:
            raise ValueError(
                f"Zarr store {store!r} carries conflicting values for {name!r}: "
                f"{keys[0]!r} = {first!r} but {k!r} = {attrs[k]!r}."
            )
    return first
