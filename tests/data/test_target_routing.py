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

"""Target routing keys off explicit slot ``datasets``, not normalizer coverage."""

from __future__ import annotations

from types import SimpleNamespace

from chi.data.adapters import toolkit_target_routing


def _stacked_spec(slots: list[dict]) -> dict:
    return {"ef_stack": {"kind": "stacked_direct_energy_force", "slots": slots}}


def test_routing_covers_datasets_without_normalizer_stats():
    # 'c' is in the slot's datasets but has no normalizer stats. It must still
    # route — routing follows explicit membership, not normalizer coverage.
    slots = [
        {
            "energy_task": "e",
            "forces_task": "f",
            "datasets": ["a", "b", "c"],
            "energy_normalizer": {"dataset_stats": {"a": {"mean": 0.0, "std": 1.0}}},
        }
    ]
    routing = toolkit_target_routing(head_specs=_stacked_spec(slots))

    assert routing["energy"] == {"a": "e", "b": "e", "c": "e"}
    assert routing["forces"] == {"a": "f", "b": "f", "c": "f"}


def test_routing_without_explicit_datasets_falls_back_to_normalizer_stats():
    # Legacy slots (e.g. hand-written HF specs) carry no ``datasets`` key, so
    # routing falls back to the normalizer ``dataset_stats`` keys.
    slots = [
        {
            "energy_task": "e",
            "forces_task": "f",
            "energy_normalizer": {"dataset_stats": {"a": {"mean": 0.0, "std": 1.0}}},
        }
    ]
    routing = toolkit_target_routing(head_specs=_stacked_spec(slots))

    assert routing["energy"] == {"a": "e"}
    assert routing["forces"] == {"a": "f"}


def test_routing_reads_datasets_attr_from_slot_objects():
    # The runtime ``heads`` path routes from slot_specs objects (attribute
    # access), not dicts. A slot object exposing ``datasets`` routes from it.
    slot = SimpleNamespace(energy_task="e", forces_task="f", datasets=("a", "b"))
    head = SimpleNamespace(slot_specs=(slot,))
    routing = toolkit_target_routing(heads={"ef_stack": head})

    assert routing["energy"] == {"a": "e", "b": "e"}
    assert routing["forces"] == {"a": "f", "b": "f"}


def test_routing_multi_slot_levels_of_theory():
    # Two LoT slots: each dataset routes its physical energy/forces to its own
    # per-LoT task. This is how K>1 slots split one physical column.
    slots = [
        {"energy_task": "e_dft", "forces_task": "f_dft", "datasets": ["dft_a", "dft_b"]},
        {"energy_task": "e_mp2", "forces_task": "f_mp2", "datasets": ["mp2"]},
    ]
    routing = toolkit_target_routing(head_specs=_stacked_spec(slots))

    assert routing["energy"] == {"dft_a": "e_dft", "dft_b": "e_dft", "mp2": "e_mp2"}
    assert routing["forces"] == {"dft_a": "f_dft", "dft_b": "f_dft", "mp2": "f_mp2"}
