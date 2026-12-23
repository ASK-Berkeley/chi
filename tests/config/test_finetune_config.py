# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``training.finetune.new_slot`` -> the extended run config, and the settings read from the same block."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from chi.config.finetune import extend_run_config_for_finetune
from chi.config.runconfig import derive_heads_spec


def _cfg(**new_slot):
    base_group = {
        "name": "pbe",
        "datasets": ["ds_pbe"],
        "outputs": {
            "energy": {"task": "pbe_energy", "property": "energy", "level": "system",
                       "loss": {"kind": "per_atom_mae", "coefficient": 1.0}},
            "forces": {"task": "pbe_forces", "property": "forces", "level": "atom",
                       "loss": {"kind": "l2_norm", "coefficient": 1.0}},
        },
    }  # fmt: skip
    ns = {"name": "r2scan", "datasets": ["mp_a", "mp_b"], "periodic": True, "stats": {"mp_a": {"mean": 1.0, "std": 2.0},
          "mp_b": {"mean": 1.5, "std": 2.5}}, "element_refs": {"mp_a": {"1": -1.0, "8": -2.0}, "mp_b": [0.5] * 120}}  # fmt: skip
    ns.update(new_slot)
    return OmegaConf.create({
        "data": {"dataset_order": ["ds_pbe"], "dataset_embedding_groups": {"ds_pbe": "pbe"}},
        "model": {"head_group_datasets": {"ds_pbe": [0]}},
        "supervision": {"groups": [base_group]},
        "training": {"finetune": {"enabled": True, "new_slot": ns}},
    })  # fmt: skip


def test_extension_appends_one_group_and_the_datasets():
    cfg = _cfg()
    assert extend_run_config_for_finetune(cfg)
    assert list(cfg.data.dataset_order) == ["ds_pbe", "mp_a", "mp_b"]
    assert cfg.data.dataset_embedding_groups.mp_a == "r2scan" == cfg.data.dataset_embedding_groups.mp_b
    assert list(cfg.model.head_group_datasets.mp_a) == [0]
    spec = derive_heads_spec(cfg.supervision, regress_stress=False, direct_forces=False)
    slots = next(iter(spec.values()))["slots"]
    assert [s["energy_task"] for s in slots] == ["pbe_energy", "r2scan_energy"]  # base order kept, new slot LAST
    new = slots[1]
    assert new["datasets"] == ["mp_a", "mp_b"]
    assert new["energy_normalizer"]["dataset_stats"]["mp_b"] == {"mean": 1.5, "std": 2.5}
    refs = new["energy_element_references"]["dataset_element_references"]
    assert refs["mp_a"][1] == -1.0 and refs["mp_a"][8] == -2.0 and len(refs["mp_b"]) == 120


def test_molecular_slot_keeps_the_dense_group_and_stress_adds_a_task():
    cfg = _cfg(periodic=False, stress=True)
    extend_run_config_for_finetune(cfg)
    assert list(cfg.model.head_group_datasets.mp_a) == [0, 1]
    names = [o.task for o in cfg.supervision.groups[-1].outputs.values()]
    assert names == ["r2scan_energy", "r2scan_forces", "r2scan_stress"]


def test_refusals():
    with pytest.raises(ValueError, match="already in data.dataset_order"):
        extend_run_config_for_finetune(_cfg(datasets=["ds_pbe"], stats={"ds_pbe": {"mean": 0.0, "std": 1.0}}))
    with pytest.raises(ValueError, match="stats lacks"):
        extend_run_config_for_finetune(_cfg(stats={"mp_a": {"mean": 0.0, "std": 1.0}}))
    cfg = _cfg()
    cfg.training.finetune.enabled = False
    assert not extend_run_config_for_finetune(cfg)


def test_into_joins_an_existing_group_without_a_new_slot():
    cfg = _cfg(into="pbe", embedding_group={"mp_a": "g_a", "mp_b": "g_b"})
    assert extend_run_config_for_finetune(cfg)
    assert [g.name for g in cfg.supervision.groups] == ["pbe"]
    g = cfg.supervision.groups[0]
    assert list(g.datasets) == ["ds_pbe", "mp_a", "mp_b"]
    assert g.outputs.energy.normalizer.stats.mp_b.std == 2.5
    assert g.outputs.energy.element_refs.refs.mp_a[8] == -2.0
    assert cfg.data.dataset_embedding_groups.mp_a == "g_a" and cfg.data.dataset_embedding_groups.mp_b == "g_b"
    spec = derive_heads_spec(cfg.supervision, regress_stress=False, direct_forces=False)
    assert len(next(iter(spec.values()))["slots"]) == 1


def test_finetune_settings_read_every_new_slot_knob():
    from chi.finetune.finetune import FinetuneSettings

    cfg = OmegaConf.create(
        {
            "base": {"checkpoint": "/x"},
            "lora": {"enabled": False},
            "new_slot": {"name": "r2scan", "into": None, "init_from": "pbe"},
        }
    )
    st = FinetuneSettings.from_cfg(cfg)
    assert st.init_from == "pbe" and st.into is None and st.lora is None and st.new_slot_name == "r2scan"


def test_from_cfg_keywords_are_dataclass_fields():
    """Static guard (no torch): every keyword ``FinetuneSettings.from_cfg`` passes to ``cls(...)`` is a declared field. Twice a scripted
    edit that added a knob to ``from_cfg`` but not to the dataclass silently did nothing and a launched run died in stage 1."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2] / "src/chi/finetune/finetune.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "FinetuneSettings")
    fields = {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)}
    from_cfg = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_cfg")
    passed = {
        k.arg
        for c in ast.walk(from_cfg)
        if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "cls"
        for k in c.keywords
    }
    assert passed and passed <= fields, f"not dataclass fields: {sorted(passed - fields)}"
