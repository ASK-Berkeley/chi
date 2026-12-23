# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
This source code is licensed under the Apache-2.0 license
found in the LICENSE file in the root directory of this source tree.

Per-atom node properties must survive ``Batch.from_data_list`` UNCONDITIONALLY.

Against the pinned nvalchemi-toolkit (``0.2.0-rc``, pydantic
2.12.5), whether a bare ``add_node_property`` survives depends on what happens to
the same ``AtomicData`` AFTERWARDS:

- ``from_data_list`` discovers keys via ``model_dump(exclude_none=True)`` and
  classifies them via ``__node_keys__``;
- ``add_node_property`` registers ``__node_keys__`` but writes the value with
  ``object.__setattr__``, so it sits in ``__dict__``, outside
  ``__pydantic_extra__``, and never reaches ``model_dump`` -> the field is
  DROPPED;
- any later pydantic-VALIDATED setattr (e.g. ``add_system_property``) migrates
  the stray ``__dict__`` entry into ``__pydantic_extra__`` -> RESCUED.

``MultiToolkitDataset.__getitem__`` always calls ``add_system_property
("dataset_id", ...)`` after attaching, so production has always landed in the
rescued case. ``chi.data.toolkit_compat.attach_node_property`` does the
validated setattr itself so correctness no longer depends on that ordering.

These tests pin BOTH arms of the toolkit behaviour, so the tripwire below fails
for the right reason if a toolkit/pydantic bump changes it.
"""

from __future__ import annotations

import torch
from nvalchemi.data import Batch

from chi.data.packing import pack_batch
from chi.data.toolkit_compat import attach_node_property

from .test_alchemi_packing import make_toolkit_atomic_data


NATOMS = (3, 4)


def _expected_fixed() -> torch.Tensor:
    return torch.cat([torch.arange(n) % 2 == 0 for n in NATOMS])


def _system_property(data, index: int) -> None:
    """The validated setattr production performs after attaching (dataset_id)."""
    data.add_system_property("dataset_id", torch.tensor([index], dtype=torch.long))


def _batch(attach, *, then_system_property: bool = False) -> Batch:
    data_list = []
    for system_index, num_nodes in enumerate(NATOMS):
        data = make_toolkit_atomic_data(num_nodes, system_index=system_index)
        attach(data, "fixed", torch.arange(num_nodes) % 2 == 0)
        if then_system_property:
            _system_property(data, system_index)
        data_list.append(data)
    return Batch.from_data_list(data_list, skip_validation=True)


def _packed_fixed(batch: Batch) -> torch.Tensor:
    return pack_batch(batch, max_atoms_per_pack=8).fixed


def test_attach_node_property_round_trips_through_pack_batch():
    """attach -> Batch -> pack_batch -> ChiBatch.fixed, values intact."""
    packed = pack_batch(_batch(attach_node_property), max_atoms_per_pack=8)
    assert torch.equal(packed.scatter_nodes_to_flat(packed.fixed).cpu(), _expected_fixed())
    # Guard the specific failure mode: an all-False `fixed` would silently disable
    # free-atom masking rather than erroring.
    assert packed.fixed.any(), "fixed collapsed to all-zeros: free-atom masking would be a no-op"


def test_attach_node_property_keeps_field_at_node_level():
    """Node-level, not system-level: one value per ATOM, not per sample."""
    batch = _batch(attach_node_property)
    assert "fixed" in [name for name, _ in batch]
    assert batch.fixed.shape == (sum(NATOMS),)


def test_attach_node_property_survives_regardless_of_what_follows():
    """The point of the helper: order-independence.

    A bare add_node_property is order-DEPENDENT (see the two tests below); this
    one must hold in both orderings.
    """
    for then_system_property in (False, True):
        batch = _batch(attach_node_property, then_system_property=then_system_property)
        assert _packed_fixed(batch).any(), f"lost with then_system_property={then_system_property}"


def _bare_add(data, name, value):
    data.add_node_property(name, value)


def test_bare_add_node_property_is_lossy_with_nothing_after():
    """Tripwire arm 1 — the toolkit drops a bare add_node_property.

    If this FAILS, the toolkit/pydantic bump made add_node_property sufficient on
    its own; simplify chi.data.toolkit_compat.attach_node_property and delete
    this pair of tests.
    """
    assert not _packed_fixed(_batch(_bare_add)).any()


def test_bare_add_node_property_is_rescued_by_a_later_system_property():
    """Tripwire arm 2 — and why production was never broken.

    The rescue is what made the bare call safe on the production path. Pinning it
    explicitly keeps arm 1 honest: without this, arm 1 would pass for the wrong
    reason (it asserts on THIS test's call ordering, not on toolkit behaviour).
    """
    packed = pack_batch(_batch(_bare_add, then_system_property=True), max_atoms_per_pack=8)
    assert torch.equal(packed.scatter_nodes_to_flat(packed.fixed).cpu(), _expected_fixed())
