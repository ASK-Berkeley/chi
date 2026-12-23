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

from __future__ import annotations

import pytest
import torch
from nvalchemi.data import Batch

from chi.data.batch import ChiBatch
from chi.data.packing import pack_batch, scatter_packed_nodes
from chi.data.toolkit_compat import attach_node_property
from tests.data import make_toolkit_atomic_data, make_toolkit_batch


def test_pack_batch_requires_real_toolkit_batch():
    with pytest.raises(TypeError, match="requires a real nvalchemi.data.Batch"):
        pack_batch({"positions": torch.zeros(1, 3)}, max_atoms_per_pack=4)  # type: ignore[arg-type]


def test_pack_batch_multi_pack_geometry_and_metadata():
    batch = make_toolkit_batch((2, 3, 4))

    packed = pack_batch(batch, max_atoms_per_pack=5)

    assert isinstance(batch, Batch)
    assert isinstance(packed, ChiBatch)
    assert packed.num_samples == 3
    assert packed.num_packs == 2
    assert packed.atomic_numbers.shape == (2, 5)
    assert packed.pos.shape == (2, 5, 3)
    assert packed.atom_mask.shape == (2, 5)
    assert packed.natoms.tolist() == [2, 3, 4]
    assert packed.sample_id.tolist() == [
        [2, 2, 2, 2, -1],
        [1, 1, 1, 0, 0],
    ]
    assert packed.packed_to_flat_index.tolist() == [
        [5, 6, 7, 8, -1],
        [2, 3, 4, 0, 1],
    ]
    assert packed.flat_to_packed_index.tolist() == [8, 9, 5, 6, 7, 0, 1, 2, 3]
    assert packed.batch_idx.tolist() == batch.batch_idx.tolist()
    assert torch.equal(packed.atom_mask, packed.sample_id >= 0)
    assert int(packed.atom_mask.sum().item()) == int(batch.atomic_numbers.numel())
    assert torch.all(packed.atomic_numbers[~packed.atom_mask] == 0)
    assert torch.all(packed.pos[~packed.atom_mask] == 0.0)
    assert packed.sample_mask.tolist() == [True, True, True]


def test_pack_batch_variable_atom_counts_and_partially_padded_pack():
    batch = make_toolkit_batch((1, 4, 2))

    packed = pack_batch(batch, max_atoms_per_pack=6)

    assert packed.num_packs == 2
    assert packed.natoms.tolist() == [1, 4, 2]
    assert packed.sample_id.tolist() == [
        [1, 1, 1, 1, 2, 2],
        [0, -1, -1, -1, -1, -1],
    ]
    assert packed.atom_mask.tolist() == [
        [True, True, True, True, True, True],
        [True, False, False, False, False, False],
    ]
    assert torch.all(packed.atomic_numbers[~packed.atom_mask] == 0)
    assert torch.all(packed.pos[~packed.atom_mask] == 0.0)


def test_pack_batch_can_pad_to_fixed_num_packs_without_dropping_samples():
    batch = make_toolkit_batch((2, 1), include_optional=False)

    packed = pack_batch(
        batch,
        max_atoms_per_pack=5,
        fixed_num_packs=3,
        pad_value=1.5,
    )

    assert packed.num_packs == 3
    assert packed.atom_mask[1:].sum().item() == 0
    assert torch.all(packed.pos[0, 3:] == 1.5)
    assert torch.all(packed.pos[1:] == 1.5)
    assert "energy" not in packed
    assert "forces" not in packed
    assert "stress" not in packed
    assert "fixed" in packed
    assert torch.equal(packed.fixed, torch.zeros_like(packed.fixed, dtype=torch.bool))


def test_pack_batch_restores_original_node_order_exactly():
    batch = _make_batch_with_optional_node_fields((2, 3, 4))
    packed = pack_batch(batch, max_atoms_per_pack=5)

    restored_pos = packed.scatter_nodes_to_flat(packed.pos)
    restored_atomic_numbers = scatter_packed_nodes(
        packed.atomic_numbers,
        packed.packed_to_flat_index,
        atom_mask=packed.atom_mask,
        num_nodes=packed.num_nodes,
    )
    restored_forces = packed.scatter_nodes_to_flat(packed.targets["forces"])
    restored_fixed = packed.scatter_nodes_to_flat(packed.fixed)

    assert torch.equal(restored_atomic_numbers, batch.atomic_numbers)
    assert torch.allclose(restored_pos, batch.positions)
    assert torch.allclose(restored_forces, batch.forces)
    assert torch.equal(restored_fixed, batch.fixed)

    packed_flat_atomic_numbers = packed.atomic_numbers.reshape(-1)
    assert torch.equal(
        packed_flat_atomic_numbers[packed.flat_to_packed_index],
        batch.atomic_numbers,
    )


def test_pack_batch_preserves_graph_fields_in_original_order():
    batch = make_toolkit_batch((2, 3, 4), dataset_ids=(6, 7, 8))

    packed = pack_batch(batch, max_atoms_per_pack=5)

    for name in ("cell", "pbc", "charge", "spin", "dataset_id"):
        expected = getattr(batch, name)
        if expected.ndim == 2 and expected.shape[1] == 1:
            expected = expected[:, 0]
        assert torch.equal(getattr(packed, name), expected)
    assert torch.equal(packed.targets["energy"], batch.energy[:, 0])
    expected_stress = torch.stack(
        (
            batch.stress[:, 0, 0],
            batch.stress[:, 1, 1],
            batch.stress[:, 2, 2],
            batch.stress[:, 1, 2],
            batch.stress[:, 0, 2],
            batch.stress[:, 0, 1],
        ),
        dim=-1,
    )
    assert torch.equal(packed.targets["stress"], expected_stress)

    for sample_idx, n_atoms in enumerate(batch.num_nodes_per_graph.tolist()):
        where = (
            packed.sample_id == sample_idx
        )  # (P, N): the slots of this sample (pack and first slot = its placement)
        pack_idx = int(where.any(dim=1).nonzero()[0].item())
        offset = int(where[pack_idx].nonzero()[0].item())
        node_start = int(batch.batch_ptr[sample_idx].item())
        node_stop = node_start + n_atoms
        assert torch.allclose(
            packed.pos[pack_idx, offset : offset + n_atoms],
            batch.positions[node_start:node_stop],
        )


def test_pack_batch_does_not_materialize_absent_optional_fields():
    batch = make_toolkit_batch((2, 2), include_optional=False)

    packed = pack_batch(batch, max_atoms_per_pack=4)

    for name in ("forces", "tags", "energy", "stress"):
        assert name not in packed
    assert "fixed" in packed
    assert torch.equal(packed.fixed, torch.zeros_like(packed.fixed, dtype=torch.bool))


def test_pack_batch_keeps_fixed_and_drops_unread_node_fields():
    # Only ``fixed`` is read downstream (the Zarr reader emits positions / forces / atomic_numbers / fixed and nothing
    # else per atom): any other node-aligned toolkit tensor (``tags`` here) is NOT packed -- it was a per-batch copy nobody read.
    batch = _make_batch_with_optional_node_fields((2, 1))

    packed = pack_batch(batch, max_atoms_per_pack=4)

    assert "forces" in packed
    assert "fixed" in packed
    assert "tags" not in packed
    assert "node_fields" not in packed.meta
    assert torch.equal(packed.scatter_nodes_to_flat(packed.fixed), batch.fixed)
    assert torch.allclose(
        packed.scatter_nodes_to_flat(packed.targets["forces"]),
        batch.forces,
    )


def test_pack_batch_maps_toolkit_fields_to_task_targets():
    batch = make_toolkit_batch((2, 3), dataset_ids=(1, 2))

    packed = pack_batch(
        batch,
        max_atoms_per_pack=5,
        target_field_map={
            "oc20_energy": "energy",
            "oc20_forces": "forces",
            "oc20_stress": "stress",
        },
        dataset_id_to_name={1: "ds-a", 2: "ds-b"},
    )

    assert set(packed.targets) == {"oc20_energy", "oc20_forces", "oc20_stress"}
    assert torch.equal(packed.targets["oc20_energy"], batch.energy[:, 0])
    assert torch.allclose(
        packed.scatter_nodes_to_flat(packed.targets["oc20_forces"]),
        batch.forces,
    )
    assert packed.targets["oc20_stress"].shape == (2, 6)
    assert packed.dataset_name == ["ds-a", "ds-b"]


def test_pack_batch_pads_graph_targets_with_nan_when_sample_dim_is_fixed():
    batch = make_toolkit_batch((2,), include_optional=True)

    packed = pack_batch(batch, max_atoms_per_pack=4, max_num_samples=3)

    assert packed.num_samples == 3
    assert packed.sample_mask.tolist() == [True, False, False]
    assert packed.natoms.tolist() == [2, 0, 0]
    assert torch.isfinite(packed.targets["energy"][0])
    assert torch.isnan(packed.targets["energy"][1:]).all()


def test_pack_batch_rejects_graph_larger_than_pack_capacity():
    batch = make_toolkit_batch((6,))

    with pytest.raises(
        ValueError,
        match=r"Graph 0 has 6 atoms, which exceeds max_atoms_per_pack=5",
    ):
        pack_batch(batch, max_atoms_per_pack=5)


def test_pack_batch_drops_overflow_packs_when_fixed_num_packs_exceeded(caplog):
    # 3 packs needed but only 2 slots: pack_batch fails soft — warns, drops the
    # overflow pack, and masks the dropped sample out of the loss (sample_mask
    # False + per-sample targets NaN'd).
    batch = make_toolkit_batch((4, 4, 4))

    with caplog.at_level("WARNING"):
        packed = pack_batch(batch, max_atoms_per_pack=4, fixed_num_packs=2)

    assert packed.num_packs == 2
    assert packed.num_samples == 3
    assert packed.meta["num_samples_dropped"] == 1
    # FFD fills packs in sample order, so sample 2 is the dropped overflow pack.
    assert packed.sample_mask.tolist() == [True, True, False]
    assert torch.isnan(packed.targets["energy"][2])
    assert torch.isfinite(packed.targets["energy"][:2]).all()
    assert any("Packing overflow" in record.getMessage() for record in caplog.records)


def test_pack_batch_preflight_reports_missing_required_field():
    batch = Batch.from_data_list(
        [
            make_toolkit_atomic_data(2),
            make_toolkit_atomic_data(1, system_index=1),
        ],
        exclude_keys=["positions"],
    )

    with pytest.raises(ValueError, match="missing required field.*positions"):
        pack_batch(batch, max_atoms_per_pack=4)


def test_scatter_packed_nodes_validates_leading_shape():
    batch = make_toolkit_batch((2, 1))
    packed = pack_batch(batch, max_atoms_per_pack=4)

    with pytest.raises(ValueError, match="leading dimensions must match"):
        scatter_packed_nodes(
            packed.pos[:, :3],
            packed.packed_to_flat_index,
            atom_mask=packed.atom_mask,
            num_nodes=packed.num_nodes,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_pack_batch_preserves_cuda_device():
    batch = make_toolkit_batch((2, 3, 4), device="cuda")

    packed = pack_batch(batch, max_atoms_per_pack=5)

    for value in packed.values():
        if isinstance(value, torch.Tensor):
            assert value.device.type == "cuda"


def _make_batch_with_optional_node_fields(
    num_nodes_per_graph: tuple[int, ...],
) -> Batch:
    data_list = []
    for system_index, num_nodes in enumerate(num_nodes_per_graph):
        data = make_toolkit_atomic_data(num_nodes, system_index=system_index)
        local_index = torch.arange(num_nodes, dtype=torch.long)
        # attach_node_property, not add_node_property: a bare add_node_property is
        # silently dropped by Batch.from_data_list (see chi.data.toolkit_compat).
        attach_node_property(data, "fixed", local_index % 2 == 0)
        attach_node_property(data, "tags", local_index + system_index * 10)
        data_list.append(data)
    return Batch.from_data_list(data_list)


def test_pack_batch_routes_canonical_targets_by_name_in_all_single_atom_batch():
    # All 1-atom (num_nodes == num_graphs): the regime where the old leading-dim
    # heuristic misrouted graph-level energy/stress as node-level. Canonical
    # fields now dispatch by NAME.
    batch = make_toolkit_batch((1, 1))

    packed = pack_batch(batch, max_atoms_per_pack=2)

    assert packed.targets["energy"].shape == (2,)
    assert torch.equal(packed.targets["energy"], batch.energy[:, 0])
    assert packed.targets["stress"].shape == (2, 6)
    assert torch.allclose(
        packed.scatter_nodes_to_flat(packed.targets["forces"]),
        batch.forces,
    )


def test_pack_batch_rejects_ambiguous_custom_field_in_all_single_atom_batch():
    # A custom field in an all-1-atom batch is undecidable by shape, so
    # pack_batch must refuse loudly rather than guess.
    batch = make_toolkit_batch((1, 1))

    with pytest.raises(ValueError, match="node-level or graph-level"):
        pack_batch(
            batch,
            max_atoms_per_pack=2,
            target_field_map={"custom_task": "charge"},
        )


def test_pack_batch_custom_field_shape_dispatch_still_works_when_unambiguous():
    batch = make_toolkit_batch((2, 3))

    packed = pack_batch(
        batch,
        max_atoms_per_pack=5,
        target_field_map={"custom_task": "charge"},
    )

    # num_nodes != num_graphs, so the leading-dim heuristic routes it graph-level.
    assert packed.targets["custom_task"].shape == (2, 1)
