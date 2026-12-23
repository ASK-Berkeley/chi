# SPDX-License-Identifier: Apache-2.0
"""A sample with a non-finite position or cell is dropped before packing, counted and named (``pack_batch``).

Without the drop such an atom fails every distance comparison, leaves the image lists, and the step trains on the
structure without it, silently.
"""

import logging
import math

import torch

from chi.data.packing import pack_batch
from tests.data import make_toolkit_batch


def _poison(batch, *, atom: int | None = None, cell_of: int | None = None):
    if atom is not None:
        batch.positions[atom, 1] = float("nan")
    if cell_of is not None:
        batch["cell"][cell_of, 0, 0] = float("inf")
    return batch


def test_nonfinite_position_drops_its_sample_only(caplog):
    clean = pack_batch(make_toolkit_batch((2, 3, 4), dataset_ids=[0, 1, 1]), max_atoms_per_pack=10)
    with caplog.at_level(logging.WARNING):
        packed = pack_batch(
            _poison(make_toolkit_batch((2, 3, 4), dataset_ids=[0, 1, 1]), atom=3),  # atom 3 = graph 1's second atom
            max_atoms_per_pack=10,
            dataset_id_to_name={0: "ds_a", 1: "ds_b"},
        )
    assert packed.meta["num_samples_dropped_nonfinite"] == 1
    assert packed.meta["num_samples_dropped_fmax"] == 0 and packed.num_samples_dropped == 0
    assert packed.sample_mask.tolist() == [True, False, True]
    assert int(packed.atom_mask.sum()) == 6 and torch.isfinite(packed.pos).all()
    assert math.isnan(float(packed.targets["energy"][1]))
    assert packed.meta["natoms_list"] == [2, 4]
    assert "non-finite position or cell: ds_b sample 1" in caplog.text
    # the kept samples are bitwise the clean batch's
    keep = clean.sample_id[clean.atom_mask] != 1
    assert torch.equal(packed.pos[packed.atom_mask], clean.pos[clean.atom_mask][keep])
    assert torch.equal(packed.targets["energy"][[0, 2]], clean.targets["energy"][[0, 2]])


def test_nonfinite_cell_drops_its_sample():
    batch = make_toolkit_batch((2, 3), dataset_ids=[0, 0])
    packed = pack_batch(_poison(batch, cell_of=0), max_atoms_per_pack=10)
    assert packed.meta["num_samples_dropped_nonfinite"] == 1
    assert packed.sample_mask.tolist() == [False, True]


def test_clean_batch_counts_zero():
    packed = pack_batch(make_toolkit_batch((2, 3), dataset_ids=[0, 0]), max_atoms_per_pack=10)
    assert packed.meta["num_samples_dropped_nonfinite"] == 0


def test_with_the_fmax_filter_each_drop_counted_once():
    # graph 2 (|F| ~ 3.5) is filtered by fmax; graph 1 carries the NaN position
    packed = pack_batch(_poison(make_toolkit_batch((2, 3, 4), dataset_ids=[1, 1, 1]), atom=2), max_atoms_per_pack=10,
                        fmax_filter={1: 3.0})  # fmt: skip
    assert packed.meta["num_samples_dropped_nonfinite"] == 1 and packed.meta["num_samples_dropped_fmax"] == 1
    assert packed.sample_mask.tolist() == [True, False, False]
