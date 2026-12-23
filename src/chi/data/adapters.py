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

"""Shared adapters from toolkit batches to Chi batches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nvalchemi.data import Batch as ToolkitBatch

from chi.config.head_kinds import STACKED_HEAD_KINDS, slot_owned_dataset_names
from chi.data.batch import ChiBatch

from .packing import pack_batch


__all__ = [
    "ToolkitBatch",
    "adapt_input",
    "dataset_id_to_name",
    "dataset_key_to_id_from_config",
    "max_atoms_in_toolkit_batch",
    "toolkit_output_names",
    "toolkit_target_field_map",
    "toolkit_target_routing",
]

# Stacked head kinds whose specs carry routable slots. Single-sourced in
# ``chi.config.head_kinds`` (torch-free, so the datapath never imports the model
# package) and shared with both model builders.
_STACKED_HEAD_KINDS = frozenset(STACKED_HEAD_KINDS)


def toolkit_target_field_map(
    *,
    heads: Any | None = None,
    head_specs: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Map configured Chi task names to toolkit physical label fields."""
    target_map = _target_field_map_from_heads(heads)
    if target_map or head_specs is None:
        return target_map
    return _target_field_map_from_specs(head_specs)


def toolkit_output_names(
    *,
    heads: Any | None = None,
    head_specs: Mapping[str, Any] | None = None,
) -> set[str]:
    return set(toolkit_target_field_map(heads=heads, head_specs=head_specs).values()) or {
        "energy",
        "forces",
        "stress",
    }


def toolkit_target_routing(
    *,
    heads: Any | None = None,
    head_specs: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    """Map ``property -> {dataset_name: task_name}`` for per-LoT target routing.

    Lets ``pack_batch`` send one physical ``energy``/``forces`` column to the right
    per-LoT slot task (others NaN). Empty without stacked head specs.
    """
    routing: dict[str, dict[str, str]] = {"energy": {}, "forces": {}, "stress": {}}
    slots: list[Any] = []
    if heads is not None:
        for head in heads.values():
            slots.extend(getattr(head, "slot_specs", ()))
    elif head_specs is not None:
        for raw_spec in head_specs.values():
            spec = dict(raw_spec)
            if spec.get("kind") not in _STACKED_HEAD_KINDS:
                continue
            slots.extend(spec.get("slots", ()))
    for slot in slots:
        _add_slot_routing(routing, slot)
    return {prop: mapping for prop, mapping in routing.items() if mapping}


def _add_slot_routing(routing: dict[str, dict[str, str]], slot: Any) -> None:
    # Route by explicit ``datasets`` membership: a dataset missing from a
    # normalizer still trains (identity norm) and must route.
    datasets = _slot_datasets(slot)
    if not datasets:
        return
    for prop in ("energy", "forces", "stress"):
        task = _slot_value(slot, f"{prop}_task")
        if task:
            for ds in datasets:
                routing[prop][ds] = str(task)


def _slot_datasets(slot: Any) -> list[str]:
    """Datasets routed to a slot, on the datapath's raw-YAML representation.

    The rule itself is ``chi.config.head_kinds.slot_owned_dataset_names`` — the
    single source shared with the model side's
    the model side's slot-owned-datasets rule, which must pick the SAME owning
    slot for the routed gradient backward that this function routes targets to.
    """
    stats_by_prop = []
    for prop in ("energy", "forces", "stress"):
        norm = _slot_value(slot, f"{prop}_normalizer")
        stats_by_prop.append(norm.get("dataset_stats") if isinstance(norm, Mapping) else None)
    return slot_owned_dataset_names(_slot_value(slot, "datasets"), stats_by_prop)


def dataset_key_to_id_from_config(config: Any) -> dict[str, int]:
    dataset_list = list(getattr(config, "dataset_list", []) or [])
    return {name: idx for idx, name in enumerate(sorted(dataset_list))}


def dataset_id_to_name(dataset_key_to_id: Mapping[str, int]) -> dict[int, str]:
    return {idx: name for name, idx in dataset_key_to_id.items()}


def max_atoms_in_toolkit_batch(batch: ToolkitBatch) -> int:
    counts = batch.num_nodes_per_graph
    if counts.numel() == 0:
        raise ValueError("The model requires at least one graph in the Batch.")
    return int(counts.max().item())


def adapt_input(
    data: ToolkitBatch | ChiBatch,
    *,
    config: Any,
    heads: Any | None = None,
    head_specs: Mapping[str, Any] | None = None,
    dataset_key_to_id: Mapping[str, int] | None = None,
    eval_group_id_to_name: Mapping[int, str] | None = None,
    model_name: str = "ChiModel",
    apply_filters: bool = False,
    target_source_prefix: str = "",
    **kwargs: Any,
) -> ChiBatch:
    """Convert toolkit ``Batch`` input into private packed ``ChiBatch``.

    ``apply_filters`` (the TRAIN collate sets it) turns on the training-time sample
    filters of the config (``config.fmax_filter``: dataset -> max free-atom |F|);
    validation and inference never drop samples.

    ``target_source_prefix`` reads every physical label from ``<prefix><field>`` (distillation: ``"teacher_"`` makes the
    teacher's ``teacher_energy`` / ``teacher_forces`` / ``teacher_stress`` the targets of the stacked heads).
    """
    if isinstance(data, ChiBatch):
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected ChiBatch input argument(s): {names}.")
        return data
    if not isinstance(data, ToolkitBatch):
        raise TypeError(
            f"{model_name}.adapt_input requires a real nvalchemi.data.Batch or ChiBatch; got {type(data).__name__}."
        )

    max_atoms_per_pack = kwargs.pop(
        "max_atoms_per_pack",
        getattr(config, "max_atoms_per_pack", None),
    )
    fixed_num_packs = kwargs.pop(
        "fixed_num_packs",
        getattr(config, "fixed_num_packs", None),
    )
    max_num_samples = kwargs.pop(
        "max_num_samples",
        getattr(config, "max_num_samples_per_batch", None),
    )
    pad_value = kwargs.pop("pad_value", 0.0)
    if kwargs:
        names = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected toolkit input argument(s): {names}.")

    if max_atoms_per_pack is None or int(max_atoms_per_pack) <= 0:
        max_atoms_per_pack = max_atoms_in_toolkit_batch(data)

    if dataset_key_to_id is None:
        dataset_key_to_id = dataset_key_to_id_from_config(config)

    # Per-dataset level-of-theory routing (id-keyed). Empty -> flat field map.
    name_routing = toolkit_target_routing(heads=heads, head_specs=head_specs)
    target_routing: dict[str, dict[int, str]] = {}
    for prop, mapping in name_routing.items():
        id_map = {dataset_key_to_id[ds]: task for ds, task in mapping.items() if ds in dataset_key_to_id}
        if id_map:
            target_routing[prop] = id_map

    fmax_by_id: dict[int, float] | None = None
    fmax_by_name = getattr(config, "fmax_filter", None) if apply_filters else None
    if fmax_by_name:
        fmax_by_id = {
            dataset_key_to_id[ds]: float(thr) for ds, thr in dict(fmax_by_name).items() if ds in dataset_key_to_id
        }

    return pack_batch(
        data,
        max_atoms_per_pack=int(max_atoms_per_pack),
        fixed_num_packs=fixed_num_packs,
        max_num_samples=max_num_samples,
        pad_value=pad_value,
        target_field_map={
            task: f"{target_source_prefix}{src}"
            for task, src in toolkit_target_field_map(heads=heads, head_specs=head_specs).items()
        },
        target_routing=target_routing or None,
        target_source_prefix=target_source_prefix,
        dataset_id_to_name=dataset_id_to_name(dataset_key_to_id),
        eval_group_id_to_name=eval_group_id_to_name,
        fmax_filter=fmax_by_id or None,
    )


def _target_field_map_from_heads(heads: Any | None) -> dict[str, str]:
    target_map: dict[str, str] = {}
    if heads is None:
        return target_map
    for head in heads.values():
        for slot in getattr(head, "slot_specs", ()):
            _add_slot_targets(target_map, slot)
    return target_map


def _target_field_map_from_specs(head_specs: Mapping[str, Any]) -> dict[str, str]:
    target_map: dict[str, str] = {}
    for raw_spec in head_specs.values():
        spec = dict(raw_spec)
        kind = spec.get("kind")
        if kind not in _STACKED_HEAD_KINDS:
            continue
        for slot in spec.get("slots", ()):
            _add_slot_targets(target_map, slot)
    return target_map


def _add_slot_targets(target_map: dict[str, str], slot: Any) -> None:
    energy_task = _slot_value(slot, "energy_task")
    forces_task = _slot_value(slot, "forces_task")
    stress_task = _slot_value(slot, "stress_task")
    if energy_task:
        target_map[str(energy_task)] = "energy"
    if forces_task:
        target_map[str(forces_task)] = "forces"
    if stress_task:
        target_map[str(stress_task)] = "stress"


def _slot_value(slot: Any, name: str) -> Any:
    if isinstance(slot, Mapping):
        return slot.get(name)
    return getattr(slot, name, None)
