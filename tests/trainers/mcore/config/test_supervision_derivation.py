# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Golden test: supervision -> the model config's heads spec.

The pre-Hydra mcore entrypoint hardcoded an ``_heads_spec(dataset_key)`` shape; the
supervision -> heads derivation must reproduce it exactly for the single-group EF
case so model behavior is unperturbed.
"""

from __future__ import annotations

from typing import Any

import pytest
from omegaconf import OmegaConf

from chi.config.runconfig import derive_heads_spec as _derive_heads_spec
from chi.config.runconfig import derive_task_metadata as _derive_task_metadata


def derive_heads_spec(sup: Any, *, regress_stress: bool = False) -> dict[str, Any]:
    """Test shim: lift the plain-dict fixtures to a DictConfig and default the
    stack flag to EF. Production passes a DictConfig + the model's regress_stress."""
    return _derive_heads_spec(OmegaConf.create(sup), regress_stress=regress_stress)


def derive_task_metadata(sup: Any) -> list[dict[str, Any]]:
    return _derive_task_metadata(OmegaConf.create(sup))


def _legacy_normalizer_spec(dataset_key: str) -> dict[str, Any]:
    """Inlined pre-Hydra ``_normalizer_spec`` from the retired pretrain script."""
    return {
        "transform": "linear",
        "default_dataset": dataset_key,
        "dataset_stats": {dataset_key: {"mean": 0.0, "std": 1.0}},
    }


def _legacy_heads_spec(dataset_key: str = "synthetic") -> dict[str, Any]:
    """Inlined pre-Hydra ``_heads_spec`` from the retired pretrain script.

    Kept so the regression doesn't depend on deleted code. Defaults match the
    historical hardcoded values in ``_build_stacked_ef_group``.
    """
    return {
        "ef_stack": {
            "kind": "stacked_direct_energy_force",
            # loss_kind is stack-level (per branch), applied across every slot. The loss reduction / denominator /
            # heavy-atom / free-atom policies are constants, not spec keys.
            "energy_loss_kind": "per_atom_mae",
            "forces_loss_kind": "l2_norm",
            "slots": [
                {
                    # derive_heads_spec stamps explicit group membership onto each
                    # slot for target routing (independent of normalizer coverage).
                    "datasets": [dataset_key],
                    "energy_task": "energy",
                    "forces_task": "forces",
                    "energy_coef": 1.0,
                    "forces_coef": 1.0,
                    "energy_normalizer": _legacy_normalizer_spec(dataset_key),
                    "forces_normalizer": _legacy_normalizer_spec(dataset_key),
                }
            ],
        }
    }


def _ef_output(task: str, prop: str, level: str, *, dataset_key: str, kind: str) -> dict[str, Any]:
    """Build one supervision output entry as a plain dict."""
    return {
        "task": task,
        "property": prop,
        "level": level,
        "loss": {"kind": kind, "coefficient": 1.0},
        "normalizer": {
            "transform": "linear",
            "default_dataset": dataset_key,
            "stats": {dataset_key: {"mean": 0.0, "std": 1.0}},
        },
    }


def _synthetic_supervision(dataset_key: str = "synthetic") -> dict[str, Any]:
    return {
        "groups": [
            {
                "name": dataset_key,
                "datasets": [dataset_key],
                "outputs": {
                    "energy": _ef_output("energy", "energy", "system", dataset_key=dataset_key, kind="per_atom_mae"),
                    "forces": _ef_output("forces", "forces", "atom", dataset_key=dataset_key, kind="l2_norm"),
                },
            }
        ]
    }


def test_derived_heads_match_legacy_synthetic_spec():
    sup = _synthetic_supervision("synthetic")
    assert derive_heads_spec(sup) == _legacy_heads_spec("synthetic")


def test_derived_heads_match_legacy_commonchem_spec():
    sup = _synthetic_supervision("commonchem")
    assert derive_heads_spec(sup) == _legacy_heads_spec("commonchem")


def test_loss_reduction_mean_is_accepted_and_not_emitted():
    """``loss.reduction: mean`` (the only reduction) is accepted and emits no spec key."""
    sup = _synthetic_supervision("synthetic")
    sup["groups"][0]["outputs"]["forces"]["loss"]["reduction"] = "mean"
    assert derive_heads_spec(sup) == _legacy_heads_spec("synthetic")


@pytest.mark.parametrize("reduction", ["per_structure", "per_atom"])
def test_other_loss_reductions_are_rejected(reduction):
    sup = _synthetic_supervision("synthetic")
    sup["groups"][0]["outputs"]["forces"]["loss"]["reduction"] = reduction
    with pytest.raises(ValueError, match="loss.reduction"):
        derive_heads_spec(sup)


@pytest.mark.parametrize("key", ["global_denominator", "norm_energy_by_heavy", "free_atoms_only"])
def test_retired_stack_knobs_accept_only_true(key):
    """The retired stack-wide loss knobs: ``true`` (their constant) is accepted and emits nothing; anything else is
    a recipe the model does not implement."""
    sup = _synthetic_supervision("synthetic")
    sup[key] = True
    assert derive_heads_spec(sup) == _legacy_heads_spec("synthetic")
    sup[key] = False
    with pytest.raises(ValueError, match=key):
        derive_heads_spec(sup)


@pytest.mark.parametrize(
    ("where", "key", "value"),
    [
        ("loss", "coefficient_by_dataset", {"synthetic": 2.0}),
        ("loss", "lowf_power", 2.0),
        ("group", "detach_backbone_datasets", ["synthetic"]),
    ],
)
def test_retired_loss_keys_are_rejected(where, key, value):
    sup = _synthetic_supervision("synthetic")
    if where == "loss":
        sup["groups"][0]["outputs"]["forces"]["loss"][key] = value
    else:
        sup["groups"][0][key] = value
    with pytest.raises(ValueError, match="not supported"):
        derive_heads_spec(sup)


def test_summed_energy_arcsinh_is_rejected():
    sup = _synthetic_supervision("synthetic")
    sup["groups"][0]["outputs"]["energy"]["normalizer"]["transform"] = "arcsinh"
    with pytest.raises(ValueError, match="arcsinh"):
        derive_heads_spec(sup)
    sup["groups"][0]["outputs"]["energy"]["normalizer"]["transform"] = "arcsinh_atom"
    derive_heads_spec(sup)


def test_two_groups_become_two_slots_in_group_order():
    sup = {
        "groups": [
            {
                "name": "a",
                "datasets": ["a"],
                "outputs": {
                    "energy": {
                        "task": "a_energy",
                        "property": "energy",
                        "level": "system",
                        "loss": {"kind": "per_atom_mae", "coefficient": 2.0},
                    },
                    "forces": {
                        "task": "a_forces",
                        "property": "forces",
                        "level": "atom",
                        "loss": {"kind": "l2_norm", "coefficient": 1.0},
                    },
                },
            },
            {
                "name": "b",
                "datasets": ["b"],
                "outputs": {
                    "energy": {
                        "task": "b_energy",
                        "property": "energy",
                        "level": "system",
                        "loss": {"kind": "per_atom_mae", "coefficient": 1.0},
                    },
                    "forces": {
                        "task": "b_forces",
                        "property": "forces",
                        "level": "atom",
                        "loss": {"kind": "l2_norm", "coefficient": 1.0},
                    },
                },
            },
        ]
    }
    heads = derive_heads_spec(sup)
    slots = heads["ef_stack"]["slots"]
    assert [slot["energy_task"] for slot in slots] == ["a_energy", "b_energy"]
    assert slots[0]["energy_coef"] == 2.0
    assert slots[1]["energy_coef"] == 1.0


def test_regress_stress_flag_selects_stack():
    """The stack kind comes from the model's regress_stress flag, not from the
    supervision output properties."""
    ef = _synthetic_supervision("synthetic")
    assert next(iter(derive_heads_spec(ef, regress_stress=False))) == "ef_stack"

    efs = {
        "groups": [
            {
                "name": "synthetic",
                "datasets": ["synthetic"],
                "outputs": {
                    "energy": _ef_output("energy", "energy", "system", dataset_key="synthetic", kind="per_atom_mae"),
                    "forces": _ef_output("forces", "forces", "atom", dataset_key="synthetic", kind="l2_norm"),
                    "stress": _ef_output("stress", "stress", "system", dataset_key="synthetic", kind="l2_norm"),
                },
            }
        ]
    }
    heads = derive_heads_spec(efs, regress_stress=True)
    assert "efs_stack" in heads
    assert heads["efs_stack"]["kind"] == "stacked_direct_energy_force_stress"
    assert heads["efs_stack"]["slots"][0]["stress_task"] == "stress"


def _efs_group(name: str, dataset_key: str) -> dict[str, Any]:
    """One supervision group with energy + forces + stress outputs (EFS-complete)."""
    return {
        "name": name,
        "datasets": [dataset_key],
        "outputs": {
            "energy": _ef_output(f"{name}_energy", "energy", "system", dataset_key=dataset_key, kind="per_atom_mae"),
            "forces": _ef_output(f"{name}_forces", "forces", "atom", dataset_key=dataset_key, kind="l2_norm"),
            "stress": _ef_output(f"{name}_stress", "stress", "system", dataset_key=dataset_key, kind="l2_norm"),
        },
    }


def test_multi_group_efs_emits_stress_task_per_slot():
    """The EFS stack is all-or-nothing: with regress_stress=True every slot must
    carry a stress_task (else _build_stacked_ef_group raises). Mirrors the
    commonchemfull_efs production shape where each LoT slot gets a <slot>_stress."""
    sup = {"groups": [_efs_group("lot_a", "ds_a"), _efs_group("lot_b", "ds_b")]}
    heads = derive_heads_spec(sup, regress_stress=True)
    stack = heads["efs_stack"]
    assert stack["kind"] == "stacked_direct_energy_force_stress"
    slots = stack["slots"]
    assert len(slots) == 2
    # Every slot has a stress_task + stress_normalizer (the model-build guard).
    assert [s["stress_task"] for s in slots] == ["lot_a_stress", "lot_b_stress"]
    assert all("stress_normalizer" in s for s in slots)
    assert stack["stress_loss_kind"] == "l2_norm"


def test_derive_task_metadata_emits_one_record_per_output():
    sup = _synthetic_supervision("synthetic")
    tasks = derive_task_metadata(sup)
    names = {t["name"] for t in tasks}
    assert names == {"energy", "forces"}
    for t in tasks:
        assert t["datasets"] == ["synthetic"]


def test_derive_heads_keys_off_property_not_dict_key():
    """Output dict keys are user-named labels; slot keys come from ``property``."""
    sup = {
        "groups": [
            {
                "name": "synthetic",
                "datasets": ["synthetic"],
                "outputs": {
                    # Non-canonical dict keys; ``property`` is the canonical
                    # signal that decides slot-field names.
                    "e_label": _ef_output(
                        "energy_task_name", "energy", "system", dataset_key="synthetic", kind="per_atom_mae"
                    ),
                    "f_label": _ef_output(
                        "forces_task_name", "forces", "atom", dataset_key="synthetic", kind="l2_norm"
                    ),
                },
            }
        ]
    }
    heads = derive_heads_spec(sup)
    slot = heads["ef_stack"]["slots"][0]
    assert slot["energy_task"] == "energy_task_name"
    assert slot["forces_task"] == "forces_task_name"


def test_derive_heads_rejects_element_refs_on_non_energy_output():
    """Element references are energy-only — derive_heads_spec is the gate."""
    sup = {
        "groups": [
            {
                "name": "synthetic",
                "datasets": ["synthetic"],
                "outputs": {
                    "energy": _ef_output("energy", "energy", "system", dataset_key="synthetic", kind="per_atom_mae"),
                    "forces": {
                        **_ef_output("forces", "forces", "atom", dataset_key="synthetic", kind="l2_norm"),
                        "element_refs": {
                            "default_dataset": "synthetic",
                            "refs": {"synthetic": [0.0, 0.0, 0.0]},
                        },
                    },
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="element_refs"):
        derive_heads_spec(sup)


def test_derive_heads_rejects_empty_groups():
    """An empty supervision builds no heads — derive_heads_spec fails loud."""
    with pytest.raises(ValueError, match="supervision.groups is empty"):
        derive_heads_spec({"groups": []})


def test_derive_heads_rejects_missing_task():
    sup = {
        "groups": [
            {
                "name": "a",
                "datasets": ["a"],
                "outputs": {
                    "energy": {"property": "energy", "level": "system", "loss": {"kind": "per_atom_mae"}},
                    "forces": _ef_output("f", "forces", "atom", dataset_key="a", kind="l2_norm"),
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="missing 'task'"):
        derive_heads_spec(sup)


def test_derive_heads_rejects_missing_loss_kind():
    """loss.kind is required — omitting it must fail, not silently default."""
    sup = {
        "groups": [
            {
                "name": "a",
                "datasets": ["a"],
                "outputs": {
                    # loss block present but no ``kind``.
                    "energy": {"task": "e", "property": "energy", "level": "system", "loss": {"coefficient": 1.0}},
                    "forces": _ef_output("f", "forces", "atom", dataset_key="a", kind="l2_norm"),
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="loss.kind"):
        derive_heads_spec(sup)


def test_derive_heads_rejects_duplicate_task_name_across_groups():
    """Task names key the prediction/metric dicts, so they must be unique."""
    sup = {
        "groups": [
            {
                "name": "a",
                "datasets": ["a"],
                "outputs": {
                    "energy": _ef_output("dup", "energy", "system", dataset_key="a", kind="per_atom_mae"),
                    "forces": _ef_output("a_f", "forces", "atom", dataset_key="a", kind="l2_norm"),
                },
            },
            {
                "name": "b",
                "datasets": ["b"],
                "outputs": {
                    "energy": _ef_output("dup", "energy", "system", dataset_key="b", kind="per_atom_mae"),
                    "forces": _ef_output("b_f", "forces", "atom", dataset_key="b", kind="l2_norm"),
                },
            },
        ]
    }
    with pytest.raises(ValueError, match="globally unique"):
        derive_heads_spec(sup)


def test_derive_heads_rejects_normalizer_dataset_outside_group():
    """normalizer.stats keys must be datasets the group carries."""
    sup = {
        "groups": [
            {
                "name": "a",
                "datasets": ["a"],
                "outputs": {
                    "energy": {
                        "task": "e",
                        "property": "energy",
                        "level": "system",
                        "loss": {"kind": "per_atom_mae", "coefficient": 1.0},
                        "normalizer": {
                            "transform": "linear",
                            "default_dataset": "a",
                            "stats": {"not_in_group": {"mean": 0.0, "std": 1.0}},
                        },
                    },
                    "forces": _ef_output("f", "forces", "atom", dataset_key="a", kind="l2_norm"),
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="outside group.datasets"):
        derive_heads_spec(sup)


def test_derive_heads_rejects_duplicate_property_in_group():
    """Two outputs with the same ``property`` collide on the slot field name."""
    sup = {
        "groups": [
            {
                "name": "synthetic",
                "datasets": ["synthetic"],
                "outputs": {
                    "e_a": _ef_output("ea", "energy", "system", dataset_key="synthetic", kind="per_atom_mae"),
                    "e_b": _ef_output("eb", "energy", "system", dataset_key="synthetic", kind="per_atom_mae"),
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="two outputs with property"):
        derive_heads_spec(sup)
