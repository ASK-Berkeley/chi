# SPDX-License-Identifier: Apache-2.0
"""``ChiPotential.predict`` reads the per-system atom counts from the device (one host sync) only when the batch pointer is not the tensor
of the last call or was written to; a mapping kept across calls makes no read. Tiny random model, CPU, torch backend."""

from __future__ import annotations

import pytest
import torch


pytest.importorskip("nvalchemi_models")
pytest.importorskip("ase")

from chi.inference.potential import ChiPotential  # noqa: E402

from .test_adapters import EFS, _crystal, _mapping, _model  # noqa: E402


@pytest.fixture(scope="module")
def potential() -> ChiPotential:
    return ChiPotential(_model(), backend="torch")


@pytest.fixture
def reads(monkeypatch):
    """The device reads of the counts, counted (the real read still runs)."""
    calls: list[tuple[int, ...]] = []
    real = ChiPotential._read_counts

    def counting(ptr):
        out = real(ptr)
        calls.append(out)
        return out

    monkeypatch.setattr(ChiPotential, "_read_counts", staticmethod(counting))
    return calls


def test_a_mapping_kept_across_calls_makes_one_read(potential, reads):
    m = _mapping([_crystal()])
    first = potential.predict(m, EFS)
    m["positions"].add_(0.01)  # the positions change, the pointer does not
    second = potential.predict(m, EFS)
    third = potential.predict(m, EFS)
    assert reads == [(5,)]
    ref = potential.predict({k: v.clone() for k, v in m.items()}, EFS)  # a fresh mapping of the same values
    for k in EFS:
        assert torch.equal(third[k], ref[k]) and torch.equal(second[k], third[k]), k
    assert not torch.equal(first["forces"], second["forces"])


def test_a_new_mapping_reads_again(potential, reads):
    potential.predict(_mapping([_crystal()]), EFS)
    potential.predict(_mapping([_crystal()]), EFS)
    assert reads == [(5,), (5,)]


def test_a_changed_system_count_or_size_reads_again(potential, reads):
    one = potential.predict(_mapping([_crystal()]), EFS)
    two = potential.predict(_mapping([_crystal(), _crystal()]), EFS)
    assert reads == [(5,), (5, 5)]
    assert one["energy"].shape[0] == 1 and two["energy"].shape[0] == 2


def test_a_batch_pointer_written_in_place_reads_again(potential):
    ptr = torch.tensor([0, 3, 8], dtype=torch.int32)
    assert potential._system_counts(ptr) == (3, 5)
    assert potential._system_counts(ptr) == (3, 5)
    ptr[1] = 4
    assert potential._system_counts(ptr) == (4, 4)
    ptr.copy_(torch.tensor([0, 1, 8], dtype=torch.int32))
    assert potential._system_counts(ptr) == (1, 7)


def test_a_pointer_replaced_in_the_mapping_reads_again(potential, reads):
    m = _mapping([_crystal()])
    potential.predict(m, EFS)
    m["batch_ptr"] = m["batch_ptr"].clone()
    potential.predict(m, EFS)
    assert reads == [(5,), (5,)]


def test_no_stale_counts_when_a_freed_pointer_address_is_reused(potential):
    for k in range(60):  # the allocator hands the next small tensor the freed block
        ptr = torch.tensor([0, k + 1], dtype=torch.int32)
        assert potential._system_counts(ptr) == (k + 1,), k
