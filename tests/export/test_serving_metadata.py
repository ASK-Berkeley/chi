# SPDX-License-Identifier: Apache-2.0
"""Serving metadata of a run's source checkpoint (:mod:`chi.export.serving_metadata`): presets, variants and isolated-atom references are
carried into the saved config by name; a namespace that changed keeps only what still exists; a variant whose tensors are not saved is
dropped; every drop is one log line (or a refusal under ``strict``); a run from scratch saves none."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from nvalchemi_models.models.chi import ChiModel

from chi.export.serving_metadata import (
    RELEASE_CARRY_KEYS,
    ServingMetadataError,
    carry_serving_metadata,
    config_record,
    namespace_identical,
    recall_source,
    remember_source,
    saved_variant_names,
    with_serving_metadata,
)
from chi.finetune.new_slot import transfer_base_state
from chi.trainers.toolkit.hooks.checkpoint import CheckpointHook, _remember_saved_source
from tests.finetune._tiny import gradient_heads, slot, tiny_config, tiny_network, tiny_train_model


IDENTITY = {"model_name": "chi", "model_version": "0", "model_id": "chi-0-50m-cons"}


def _preset(slot_name, datasets, group, theory, **extra):
    return {
        "slot": slot_name,
        "datasets": list(datasets),
        "embedding_group": group,
        "domain": "periodic",
        "charge_spin": False,
        "theory": theory,
        "dispersion": "none",
        "variant": None,
        **extra,
    }


def _table(tag):
    return {"source": f"test {tag}", "energies": {"1": {"0": -1.0}, "8": {"0": -2.0}}}


OLD_SLOT = lambda: slot("old", "ds_b", mean=1.5, std=2.0)  # noqa: E731
NEW_SLOT = lambda: slot("new", "ds_a", mean=-3.0, std=0.5)  # noqa: E731
GROUPS_ONE = {"ds_b": "pbe"}
GROUPS_TWO = {"ds_b": "pbe", "ds_a": "r2scan"}


def _release(**extra):
    return {
        "format_version": 2,
        "presets": {"pbe": _preset("old", ["ds_b"], "pbe", "pbe")},
        "iso_atom_refs": {"tables": {"t_b": _table("b")}, "datasets": {"ds_b": "t_b"}},
        **extra,
    }


def _release_two(iso=None, **extra):
    return {
        "format_version": 2,
        "presets": {
            "pbe": _preset("old", ["ds_b"], "pbe", "pbe"),
            "r2scan": _preset("new", ["ds_a"], "r2scan", "r2scan"),
        },
        "iso_atom_refs": iso
        or {"tables": {"t_b": _table("b"), "t_a": _table("a")}, "datasets": {"ds_b": "t_b", "ds_a": "t_a"}},
        **extra,
    }


def _one_slot_cfg(**release):
    return tiny_config(gradient_heads([OLD_SLOT()]), ["ds_b"], dataset_embedding_groups=GROUPS_ONE, **release)


def _two_slot_cfg(**release):
    heads = gradient_heads([OLD_SLOT(), NEW_SLOT()])
    return tiny_config(heads, ["ds_b", "ds_a"], dataset_embedding_groups=GROUPS_TWO, **release)


def _source_model(cfg, seed=0):
    net = tiny_network(cfg, seed=seed)
    model = ChiModel(cfg, device="cpu")
    model.potential.load_state_dict(net.state_dict())
    return model


def _lines():
    got: list[str] = []
    return got, got.append


def _infer(model, preset):
    """Energy of a small non-periodic system served as ``preset`` (the canonical torch path)."""
    n = 5
    g = torch.Generator().manual_seed(3)
    model.select_preset(preset)
    inputs = {
        "atomic_numbers": torch.randint(1, 9, (n,), generator=g, dtype=torch.int32),
        "positions": (torch.rand(n, 3, generator=g) * 5.0).float(),
        "batch_idx": torch.zeros(n, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, n], dtype=torch.int32),
        "cell": (30.0 * torch.eye(3)).reshape(1, 3, 3).float(),
        "pbc": torch.zeros(1, 3, dtype=torch.bool),
    }
    return model(inputs)["energy"].detach().double().reshape(-1)


def _save_and_load(cfg, state, path):
    model = ChiModel(cfg, device="cpu")
    model.potential.load_state_dict(state)
    model.save_checkpoint(path)
    return ChiModel.from_checkpoint(str(path), device="cpu")


# ------------------------------------------------------------------------------------------------ 1. same namespace
def test_fine_tune_same_namespace_carries_the_record_and_serves_the_preset(tmp_path):
    src_cfg = _two_slot_cfg(**_release_two(), **IDENTITY)
    source = _source_model(src_cfg)
    run_cfg = _two_slot_cfg()  # what the run builds: no release keys
    assert namespace_identical(src_cfg.model_dump(), run_cfg.model_dump())
    lines, log = _lines()
    carried = carry_serving_metadata(src_cfg, run_cfg, saved_variants=set(), strict=False, log=log)
    assert carried == _release_two() and not lines
    assert not set(carried) & set(IDENTITY)  # a trained model is a new model

    # "fine-tuning" moves only the new slot's rows
    state = {k: v.clone() for k, v in source.potential.state_dict().items()}
    g = torch.Generator().manual_seed(7)
    for k, v in state.items():
        if k.rsplit(".", 1)[-1] in ("gate_W", "up_W", "down_W", "down_b"):
            v[1] += 0.1 * torch.randn(v[1].shape, generator=g)
    loaded = _save_and_load(with_serving_metadata(run_cfg, carried), state, tmp_path / "ft.safetensors")
    rec = loaded.export_construction().model
    assert rec.presets == carried["presets"] and rec.iso_atom_refs == carried["iso_atom_refs"]
    assert rec.format_version == 2 and rec.model_id is None and rec.model_name is None  # identity is not copied
    loaded.select_preset("pbe")
    assert loaded.served_preset == "pbe"
    torch.testing.assert_close(
        _infer(loaded, "pbe"), _infer(source, "pbe"), rtol=1e-6, atol=1e-6
    )  # the untouched slot


# ------------------------------------------------------------------------------------------------ 2. new-slot growth
def test_new_slot_growth_remaps_by_name_and_the_old_preset_serves_the_same_head(tmp_path):
    src_cfg = _one_slot_cfg(**_release())
    source = _source_model(src_cfg)
    run_cfg = _two_slot_cfg()
    assert not namespace_identical(src_cfg, run_cfg)
    lines, log = _lines()
    carried = carry_serving_metadata(src_cfg, run_cfg, saved_variants=set(), strict=False, log=log)
    # by name: the preset still names its slot and dataset; the dataset's ID is NOT carried (it moved from 0 to 1)
    assert carried["presets"]["pbe"]["slot"] == "old" and carried["presets"]["pbe"]["datasets"] == ["ds_b"]
    assert sorted(["ds_b"]).index("ds_b") == 0 and sorted(["ds_b", "ds_a"]).index("ds_b") == 1
    assert carried["iso_atom_refs"] == _release()["iso_atom_refs"]
    assert not [line for line in lines if "dropped" in line]
    assert any(
        "ds_a" in line and "in no carried preset" in line for line in lines
    )  # the new dataset has no preset yet

    ext = tiny_network(run_cfg, seed=5)
    transfer_base_state(ext, source.potential.state_dict(), src_cfg, run_cfg)
    loaded = _save_and_load(with_serving_metadata(run_cfg, carried), ext.state_dict(), tmp_path / "grown.safetensors")
    assert loaded.export_construction().model.presets == carried["presets"]
    # K vs K + 1 slots may pick another GEMM algorithm: fp32 noise only
    torch.testing.assert_close(_infer(loaded, "pbe"), _infer(source, "pbe"), rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------------------------------------------ 3. dataset removed
def test_a_removed_dataset_drops_its_preset_with_one_line_and_strict_refuses():
    src_cfg = _two_slot_cfg(**_release_two(iso={"tables": {"t_b": _table("b")}, "datasets": {"ds_b": "t_b"}}))
    run_cfg = _one_slot_cfg()
    lines, log = _lines()
    carried = carry_serving_metadata(src_cfg, run_cfg, saved_variants=set(), strict=False, log=log)
    assert list(carried["presets"]) == ["pbe"]
    assert len(lines) == 1 and "r2scan" in lines[0] and "ds_a" in lines[0] and "dropped preset" in lines[0], lines
    with pytest.raises(ServingMetadataError, match="r2scan"):
        carry_serving_metadata(src_cfg, run_cfg, saved_variants=set(), strict=True, log=log)
    assert len(lines) == 1  # a refusal logs nothing and saves nothing


def test_iso_refs_keep_existing_datasets_and_drop_unreferenced_tables_or_everything():
    run_cfg = _one_slot_cfg()
    lines, log = _lines()
    carried = carry_serving_metadata(
        _two_slot_cfg(**_release_two()), run_cfg, saved_variants=set(), strict=False, log=log
    )
    assert carried["iso_atom_refs"] == _release()["iso_atom_refs"]  # t_a went with ds_a
    iso_lines = [line for line in lines if "iso_atom_refs" in line]
    assert len(iso_lines) == 1 and "ds_a" in iso_lines[0] and "t_a" in iso_lines[0]

    only_a = {"tables": {"t_a": _table("a")}, "datasets": {"ds_a": "t_a"}}
    lines, log = _lines()
    carried = carry_serving_metadata(
        _two_slot_cfg(**_release_two(iso=only_a)), run_cfg, saved_variants=set(), strict=False, log=log
    )
    assert "iso_atom_refs" not in carried and "presets" in carried
    assert len([line for line in lines if "iso_atom_refs entirely" in line]) == 1


# ------------------------------------------------------------------------------------------------ 4. from scratch
def test_a_run_from_scratch_saves_no_presets_or_refs(tmp_path):
    run_cfg = _two_slot_cfg()
    lines, log = _lines()
    assert carry_serving_metadata(None, run_cfg, saved_variants=set(), strict=True, log=log) == {}
    assert not set(config_record(run_cfg, None)) & set(RELEASE_CARRY_KEYS)
    hook = CheckpointHook(tmp_path, step_interval=1, chi_config=run_cfg)
    record = hook._config_record(run_cfg, recall_source(tiny_train_model(run_cfg)), {}, key=None)
    assert not {k for k in record if k in RELEASE_CARRY_KEYS and record[k] is not None}
    assert not lines


def test_the_checkpoint_hook_carries_the_remembered_source_and_logs_a_drop_once(tmp_path, caplog):
    src_cfg = _two_slot_cfg(**_release_two())
    run_cfg = _one_slot_cfg()
    model = tiny_train_model(run_cfg)
    remember_source(model, src_cfg)
    hook = CheckpointHook(tmp_path, step_interval=1, chi_config=run_cfg)
    with caplog.at_level("WARNING"):
        first = hook._config_record(run_cfg, recall_source(model), {"heads.x": 0}, key=None)
        second = hook._config_record(run_cfg, recall_source(model), {"heads.x": 0}, key=None)
    assert first == second and list(first["presets"]) == ["pbe"] and first["format_version"] == 2
    assert len([r for r in caplog.records if "r2scan" in r.getMessage()]) == 1
    strict = CheckpointHook(tmp_path, step_interval=1, chi_config=run_cfg, strict_serving_metadata=True)
    with pytest.raises(ServingMetadataError, match="r2scan"):
        strict._config_record(run_cfg, recall_source(model), {}, key=None)


def test_a_resume_remembers_the_record_it_saved():
    students = {"a": SimpleNamespace(), "b": SimpleNamespace()}
    multi = SimpleNamespace(students=students)
    _remember_saved_source(multi, {"a": {"presets": {"p": {}}}, "b": {"name": "no presets"}})
    assert recall_source(multi, "a")["presets"] == {"p": {}} and recall_source(multi, "b") is None
    single = SimpleNamespace()
    _remember_saved_source(single, {"presets": {"p": {}}})
    assert recall_source(single)["presets"] == {"p": {}}


# ------------------------------------------------------------------------------------------------ 5. LoRA variant
def _lora_release():
    rel = _release()
    rel["variants"] = {
        "lora_r": {
            "lora": {"rank": 2, "alpha": 4.0, "targets": ["q_proj", "k_proj"]},
            "slot": "old",
            "datasets": [],
            "embedding_group": None,
            "sha256": "0" * 64,
            "trained": True,
            "eval": None,
            "owns_slot": False,
        }
    }
    rel["presets"]["pbe_lora"] = _preset("old", ["ds_b"], "pbe", "pbe + adapter", variant="lora_r")
    return rel


def test_a_lora_preset_whose_adapter_is_not_saved_is_dropped_and_one_with_its_adapter_is_kept():
    src_cfg = _one_slot_cfg(**_lora_release())
    run_cfg = _one_slot_cfg()
    # the trainer saves the network's state dict: no ``variants.<name>.`` tensors
    state_keys = ["heads.grad_stack.head.down_W", "model.layers.0.q_proj.weight"]
    assert saved_variant_names(src_cfg, state_keys) == set()
    lines, log = _lines()
    carried = config_record(run_cfg, src_cfg, state_keys=state_keys, log=log)
    assert list(carried["presets"]) == ["pbe"] and "variants" not in carried
    assert len(lines) == 2
    assert sum("variant 'lora_r'" in line and "dropped variant" in line for line in lines) == 1
    assert sum("preset 'pbe_lora'" in line for line in lines) == 1
    with pytest.raises(ServingMetadataError, match="lora_r"):
        config_record(run_cfg, src_cfg, state_keys=state_keys, strict=True)

    # the adapter is among the saved tensors: both survive unchanged
    kept_keys = [*state_keys, "variants.lora_r.model/layers/0/q_proj.lora_A"]
    assert saved_variant_names(src_cfg, kept_keys) == {"lora_r"}
    lines, log = _lines()
    carried = config_record(run_cfg, src_cfg, state_keys=kept_keys, log=log)
    assert carried["presets"] == _lora_release()["presets"] and carried["variants"] == _lora_release()["variants"]
    assert not lines
