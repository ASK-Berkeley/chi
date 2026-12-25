# SPDX-License-Identifier: Apache-2.0
"""The teacher-label mode's inputs to the student: a toolkit batch reaches the packer as a view carrying the system fields and the
``teacher_*`` labels (:func:`as_packer_input`), and the teacher's float64 energy reaches the loss exactly through
``teacher_energy_bits`` (:class:`EnergyBitsTeacher`), where the toolkit's fp32 cast of ``teacher_energy`` would round it."""

from __future__ import annotations

import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.base import BaseModelMixin, ModelConfig

from chi.distill.distill import TEACHER_PREFIX, EnergyBitsTeacher, as_packer_input
from tests.conftest import make_tiny_gradient_heads, make_tiny_train_model, set_seed


OFFSET = 1234.5678901234567  # an fp64 energy fp32 cannot hold


def _items(sizes=(3, 4)):
    gen = torch.Generator().manual_seed(0)
    out = []
    for n in sizes:
        z = torch.tensor([8] + [1] * (n - 1))
        data = AtomicData(
            positions=torch.rand(n, 3, generator=gen) * 3.0,
            atomic_numbers=z,
            cell=torch.zeros(1, 3, 3),
            pbc=torch.zeros(1, 3, dtype=torch.bool),
        )
        data.add_system_property("dataset_id", torch.tensor([[0]], dtype=torch.long))
        data.add_system_property("charge", torch.tensor([[0.0]]))
        data.add_system_property("spin", torch.tensor([[1.0]]))
        out.append(data)
    return out


class _StubTeacher(torch.nn.Module, BaseModelMixin):
    """E = OFFSET + sum of squared coordinates / 2 per system (float64), F = -x."""

    def __init__(self):
        super().__init__()
        self.asked: list[set] = []
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            neighbor_config=None,
        )

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data, **kwargs):
        return data

    def forward(self, data, **kwargs):
        self.asked.append(set(self.model_config.active_outputs))
        x = data.positions
        e = torch.full((data.num_graphs, 1), OFFSET, dtype=torch.float64).scatter_add_(
            0, data.batch_idx.unsqueeze(-1), (0.5 * (x * x).sum(-1, keepdim=True)).double()
        )
        return self.adapt_output({"energy": e, "forces": -x}, data)


def test_the_wrapper_adds_energy_bits_and_asks_the_inner_teacher_for_energy():
    inner = _StubTeacher()
    teacher = EnergyBitsTeacher(inner)
    assert "energy_bits" in teacher.model_config.outputs and teacher.teacher is inner
    out = teacher(Batch.from_data_list(_items()))
    assert "energy_bits" not in inner.asked[-1] and "energy" in inner.asked[-1]
    assert out["energy_bits"].dtype == torch.int64
    assert torch.equal(out["energy_bits"].view(torch.float64), out["energy"].to(torch.float64))


def test_a_toolkit_batch_becomes_a_view_with_the_system_fields_and_the_labels():
    items = _items()
    for data in items:
        data.add_system_property("teacher_energy", torch.tensor([[1.5]]))
    batch = Batch.from_data_list(items)
    view = as_packer_input(batch)
    assert not isinstance(view, Batch)
    for name in (
        "positions",
        "atomic_numbers",
        "batch_idx",
        "batch_ptr",
        "charge",
        "spin",
        "dataset_id",
        "cell",
        "pbc",
    ):
        assert name in view, name
    assert "teacher_energy" in view
    assert view["positions"] is batch.positions  # no copy
    assert as_packer_input(view) is view  # a packer input passes through


def test_the_teachers_fp64_energy_reaches_the_loss_exactly():
    set_seed(0)
    student = make_tiny_train_model(heads=make_tiny_gradient_heads(), direct_forces=False).eval()
    items = _items()
    teacher = EnergyBitsTeacher(_StubTeacher())
    exact = teacher(Batch.from_data_list(items))["energy"].reshape(-1).to(torch.float64)
    assert not torch.equal(exact.float().double(), exact)  # fp32 would round it
    for i, data in enumerate(items):  # as the strategy attaches them: the fp32 cast energy and the int64 bits
        data.add_system_property(f"{TEACHER_PREFIX}energy", exact[i].reshape(1, 1).float())
        data.add_system_property(f"{TEACHER_PREFIX}energy_bits", exact[i].reshape(1, 1).contiguous().view(torch.int64))
    packed = student.adapt_input(as_packer_input(Batch.from_data_list(items)), target_source_prefix=TEACHER_PREFIX)
    group = next(h for h in student.potential.heads.values() if hasattr(h, "energy_tasks"))
    target = packed.targets[group.energy_tasks[0]].reshape(-1)[: len(items)]
    assert target.dtype == torch.float64
    assert torch.equal(target, exact)
