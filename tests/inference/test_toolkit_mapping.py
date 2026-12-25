# SPDX-License-Identifier: Apache-2.0
"""``ChiToolkitModel`` keeps one mapping while the structure is unchanged and writes the positions and the cell into it (tiny random model,
CPU, torch backend). Every field the mapping's structure part is built from rebuilds it when it changes; results equal the fresh-mapping path."""

from __future__ import annotations

import pytest
import torch


pytest.importorskip("nvalchemi")
pytest.importorskip("nvalchemi_models")
ase = pytest.importorskip("ase")

from nvalchemi.data import AtomicData, Batch  # noqa: E402

from chi.inference.potential import ChiPotential, SystemInput  # noqa: E402
from chi.inference.toolkit import ChiToolkitModel, batch_to_mapping  # noqa: E402

from .test_adapters import EFS, _crystal, _model  # noqa: E402


@pytest.fixture(scope="module")
def potential() -> ChiPotential:
    return ChiPotential(_model(), backend="torch")


class _Recorder:
    """The potential's ``predict`` with the mapping objects it was called with recorded; the real predict runs."""

    def __init__(self, potential: ChiPotential):
        self.potential = potential
        self.maps: list[dict[str, torch.Tensor]] = []
        self.predict_real = potential.predict

    def __enter__(self):
        def spy(mapping, outputs=("energy", "forces")):
            self.maps.append(mapping)
            return self.predict_real(mapping, outputs)

        self.potential.predict = spy
        return self

    def __exit__(self, *exc):
        del self.potential.predict  # back to the class's method


def _batch(system: SystemInput | None = None, **extra) -> Batch:
    s = system or _crystal()
    data = AtomicData(
        positions=s.positions.clone(),
        atomic_numbers=s.atomic_numbers.long(),
        cell=s.cell.reshape(1, 3, 3).clone(),
        pbc=s.pbc.reshape(1, 3).clone(),
        **extra,
    )
    return Batch.from_data_list([data], device="cpu")


def _fresh(potential: ChiPotential, batch: Batch) -> dict[str, torch.Tensor]:
    """What the model returns for ``batch`` through a mapping built from scratch."""
    return potential.predict(batch_to_mapping(batch, torch.device("cpu")), EFS)


def _assert_equal_to_fresh(potential, out, batch):
    ref = _fresh(potential, batch)
    for k in EFS:
        assert torch.equal(out[k].to(ref[k].dtype), ref[k]), k


def test_one_mapping_is_kept_while_the_structure_is_unchanged(potential):
    batch = _batch()
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad(), _Recorder(potential) as rec:
        wrapper(batch)
        batch.positions.add_(0.01)  # an integrator's in-place update
        out = wrapper(batch)
        batch.positions.add_(0.01)
        out = wrapper(batch)
    assert len(rec.maps) == 3 and rec.maps[0] is rec.maps[1] is rec.maps[2]
    assert torch.equal(rec.maps[0]["positions"], batch.positions)
    with torch.no_grad():
        _assert_equal_to_fresh(potential, out, batch)


def test_a_cell_change_is_copied_in_without_a_new_mapping(potential):
    batch = _batch()
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad(), _Recorder(potential) as rec:
        wrapper(batch)
        batch.cell.mul_(1.01)  # a variable-cell integrator: the positions scale with the cell
        batch.positions.mul_(1.01)
        out = wrapper(batch)
    assert rec.maps[0] is rec.maps[1]
    assert torch.equal(rec.maps[1]["cell"], batch.cell.reshape(1, 3, 3))
    with torch.no_grad():
        _assert_equal_to_fresh(potential, out, batch)


def test_a_batch_built_every_call_takes_the_fresh_path(potential):
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad(), _Recorder(potential) as rec:
        a, b = wrapper(_batch()), wrapper(_batch())
    assert rec.maps[0] is not rec.maps[1]
    for k in EFS:
        assert torch.equal(a[k], b[k])


def _fewer_atoms() -> SystemInput:
    s = _crystal()
    return SystemInput(atomic_numbers=s.atomic_numbers[:4], positions=s.positions[:4], cell=s.cell, pbc=s.pbc)


def _other_species() -> SystemInput:
    s = _crystal()
    z = s.atomic_numbers.clone()
    z[4] = 7
    return SystemInput(atomic_numbers=z, positions=s.positions, cell=s.cell, pbc=s.pbc)


def _in_place_species(batch: Batch) -> None:
    batch.atomic_numbers[4] = 7


def _in_place_pbc(batch: Batch) -> None:
    batch.pbc[0, 2] = False


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("atom_count", lambda b: _batch(_fewer_atoms())),
        ("species_replaced", lambda b: _batch(_other_species())),
        ("species_in_place", lambda b: (_in_place_species(b), b)[1]),
        ("pbc_in_place", lambda b: (_in_place_pbc(b), b)[1]),
    ],
)
def test_the_mapping_is_rebuilt_when_the_structure_changes(potential, name, change):
    batch = _batch()
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad(), _Recorder(potential) as rec:
        wrapper(batch)
        batch = change(batch)
        out = wrapper(batch)
        again = wrapper(batch)  # unchanged since the rebuild: kept again
    assert rec.maps[0] is not rec.maps[1], name
    assert rec.maps[1] is rec.maps[2], name
    with torch.no_grad():
        _assert_equal_to_fresh(potential, out, batch)
        for k in EFS:
            assert torch.equal(again[k], out[k]), k


class _StubPotential:
    """The attributes ``ChiToolkitModel`` reads from a potential, with a ``predict`` that records the mapping and returns zeros: the tiny
    model's preset takes no charge, spin or dataset id, so those fields are tested on the wrapper's mapping alone."""

    device = torch.device("cpu")
    outputs = frozenset({"energy", "forces"})
    model = torch.nn.Identity()

    def __init__(self):
        self.maps: list[dict[str, torch.Tensor]] = []

    def predict(self, mapping, outputs=("energy", "forces")):
        self.maps.append(mapping)
        n = mapping["positions"].shape[0]
        return {"energy": torch.zeros(1, 1), "forces": torch.zeros(n, 3)}


def _per_system_batch(**fields) -> Batch:
    batch = _batch()
    for name, value in fields.items():
        batch[name] = value.clone()
    return batch


@pytest.mark.parametrize(
    ("name", "first", "change"),
    [
        (
            "charge_replaced",
            {"charge": torch.tensor([[0.0]])},
            lambda b: _per_system_batch(charge=torch.tensor([[1.0]])),
        ),
        ("charge_in_place", {"charge": torch.tensor([[0.0]])}, lambda b: (b["charge"].add_(1.0), b)[1]),
        ("spin_replaced", {"spin": torch.tensor([[1.0]])}, lambda b: _per_system_batch(spin=torch.tensor([[2.0]]))),
        ("spin_in_place", {"spin": torch.tensor([[1.0]])}, lambda b: (b["spin"].add_(1.0), b)[1]),
        (
            "dataset_replaced",
            {"dataset_id": torch.tensor([[0]])},
            lambda b: _per_system_batch(dataset_id=torch.tensor([[1]])),
        ),
        ("dataset_in_place", {"dataset_id": torch.tensor([[0]])}, lambda b: (b["dataset_id"].add_(1), b)[1]),
    ],
)
def test_the_mapping_is_rebuilt_when_a_per_system_field_changes(name, first, change):
    stub = _StubPotential()
    wrapper = ChiToolkitModel(stub)
    batch = _per_system_batch(**first)
    with torch.no_grad():
        wrapper(batch)
        batch = change(batch)
        wrapper(batch)
        wrapper(batch)
    assert stub.maps[0] is not stub.maps[1], name
    assert stub.maps[1] is stub.maps[2], name
    if "charge" in name:
        assert stub.maps[1]["charge"].tolist() == [1]
    if "spin" in name:
        assert stub.maps[1]["spin"].tolist() == [1]  # multiplicity 2 -> the model's spin code 1
    if "dataset" in name:
        assert stub.maps[1]["dataset_index"].tolist() == [1]


def test_a_cell_added_to_the_batch_rebuilds_the_mapping(potential):
    s = _crystal()
    with_cell = _batch(s)
    no_cell = Batch.from_data_list(
        [
            AtomicData(
                positions=s.positions.clone(), atomic_numbers=s.atomic_numbers.long(), pbc=s.pbc.reshape(1, 3).clone()
            )
        ],
        device="cpu",
    )
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad(), _Recorder(potential) as rec:
        wrapper(no_cell)
        wrapper(with_cell)
    assert rec.maps[0] is not rec.maps[1]
