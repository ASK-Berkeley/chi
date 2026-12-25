# SPDX-License-Identifier: Apache-2.0
"""``scripts/graft_direct_to_gradient.py``: a direct native checkpoint -> a gradient native checkpoint (the warm start of a
gradient run).

The graft is silent-failure-shaped: every tensor it moves has a plausible same-shaped neighbour (take channel 1 of the direct head
instead of channel 0 and the result still loads and trains, a force channel optimised as an energy). So the tests pin what reading
the state dict does not show: the gradient head's single output column IS the direct head's ENERGY column, the energy before any
training step is the direct model's, and the written checkpoint warm-starts a gradient train module through
``init_from_checkpoint``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from nvalchemi_models.models.chi import ChiModel

from chi.finetune.init import ConstructionMismatch, init_from_checkpoint
from chi.trainers.toolkit.model import ChiTrainModel
from tests.finetune._tiny import tiny_config, tiny_network


REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("graft_tool", REPO / "scripts" / "graft_direct_to_gradient.py")
graft_tool = importlib.util.module_from_spec(_spec)
sys.modules["graft_tool"] = graft_tool  # dataclasses resolve the module of their class
_spec.loader.exec_module(graft_tool)


def _direct_heads(ds: str, *, explicit_datasets: bool = True) -> dict:
    norm = {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.5, "std": 2.0}}}
    slot = {"energy_task": "e", "forces_task": "f", "energy_normalizer": norm, "forces_normalizer": norm}
    if explicit_datasets:
        slot["datasets"] = [ds]
    return {"ef_stack": {"kind": "stacked_direct_energy_force", "slots": [slot]}}


def _direct_native(tmp_path, ds: str = "ds", *, explicit_datasets: bool = True) -> tuple[str, ChiModel]:
    heads = _direct_heads(ds, explicit_datasets=explicit_datasets)
    cfg = tiny_config(heads, [ds], embed_cutoff_caps=(4.0, 6.0))  # two embedding groups: a tied envelope
    net = tiny_network(cfg, seed=4, direct_forces=True)
    with torch.no_grad():  # a trained-looking model: every head output column distinct, the envelopes off their init
        net.heads["ef_stack"].head.down_W.normal_(0.0, 0.3)
        net.heads["ef_stack"].head.down_b.normal_(0.0, 0.3)
        for name, p in net.named_parameters():
            if "group_envelopes" in name:
                p.add_(0.25)
    model = ChiModel(cfg, device="cpu")
    model.potential.load_state_dict(net.state_dict())
    path = tmp_path / "direct.safetensors"
    model.save_checkpoint(path)
    return str(path), ChiModel.from_checkpoint(str(path), device="cpu")


def test_the_twin_construction_switches_the_head_kind_and_drops_the_force_normaliser():
    twin, groups = graft_tool.gradient_construction(tiny_config(_direct_heads("ds"), ["ds"]))
    assert groups == ["ef_stack"]
    spec = twin.heads["ef_stack"]
    assert spec["kind"] == "stacked_gradient_energy_force"
    assert "forces_normalizer" not in spec["slots"][0] and "energy_normalizer" in spec["slots"][0]


def test_the_gradient_column_is_the_direct_energy_column_and_the_energy_is_preserved(tmp_path):
    path, direct = _direct_native(tmp_path)
    out = tmp_path / "gradient.safetensors"
    rep, lines = graft_tool.graft(path, str(out), check=True)
    assert sorted(rep.sliced) == ["heads.ef_stack.head.down_W", "heads.ef_stack.head.down_b"]
    gradient = ChiModel.from_checkpoint(str(out), device="cpu")
    w_d = direct.potential.heads["ef_stack"].head.down_W
    w_g = gradient.potential.heads["ef_stack"].head.down_W
    assert w_g.shape[-1] == 1 and torch.equal(w_g[..., 0], w_d[..., 0])
    assert not torch.equal(w_g[..., 0], w_d[..., 1])
    assert lines and not any("FAIL" in line for line in lines), lines
    # the tied embedding envelopes (two names, one tensor) carry the trained values under BOTH names
    tied = [k for k in direct.potential.state_dict() if "group_envelopes" in k]
    assert tied
    for k in tied:
        assert torch.equal(gradient.potential.state_dict()[k], direct.potential.state_dict()[k]), k
    # the energies again, by hand, on the written file
    batch = graft_tool.synthetic_batch(gradient.config, "cpu")
    e_d, e_g = graft_tool.energies(direct, batch), graft_tool.energies(gradient, batch)
    assert torch.allclose(e_d["e"], e_g["e"], rtol=1e-5, atol=0.0)


def test_verify_checks_a_slot_that_owns_its_datasets_through_the_normaliser(tmp_path):
    # a slot without a ``datasets`` list owns its normaliser's dataset_stats keys (the model's rule); verify checks it as the owner
    path, _direct = _direct_native(tmp_path, explicit_datasets=False)
    assert "datasets" not in _direct.config.heads["ef_stack"]["slots"][0]
    rep, lines = graft_tool.graft(path, str(tmp_path / "gradient.safetensors"), check=True)
    assert lines and not any("FAIL" in line or "no slot owns" in line for line in lines), lines
    assert any(line.startswith("e (owner)") for line in lines), lines


def test_the_written_checkpoint_warm_starts_a_gradient_train_module(tmp_path):
    path, _direct = _direct_native(tmp_path)
    out = tmp_path / "gradient.safetensors"
    graft_tool.graft(path, str(out))
    twin = ChiModel.from_checkpoint(str(out), device="cpu").config
    tm = ChiTrainModel(tiny_network(twin, seed=9))
    init_from_checkpoint(tm, str(out))
    for k, v in ChiModel.from_checkpoint(str(out), device="cpu").potential.state_dict().items():
        assert torch.equal(tm.potential.state_dict()[k], v), k


def test_a_mismatched_run_construction_is_refused(tmp_path):
    path, _direct = _direct_native(tmp_path, ds="old_ds")
    twin, _ = graft_tool.gradient_construction(ChiModel.from_checkpoint(path, device="cpu").config)
    assert twin.dataset_list == ["old_ds"] and twin.heads["ef_stack"]["slots"][0]["datasets"] == ["old_ds"]
    _rep, lines = graft_tool.graft(path, str(tmp_path / "g.safetensors"), check=True)
    assert lines and not any("FAIL" in line for line in lines), lines
    with pytest.raises(ValueError, match="differs"):
        graft_tool.check_constructions(twin, twin.model_copy(update={"hidden_size": 128}))
    with pytest.raises(ValueError, match="differs"):  # another dataset name is a different construction, not a rename
        graft_tool.check_constructions(twin, twin.model_copy(update={"dataset_list": ["new_ds"]}))


def test_init_from_a_checkpoint_of_another_construction_names_both_sides(tmp_path):
    # a run whose construction is not the checkpoint's (here: two datasets vs one) gets one typed sentence, not a size-mismatch dump
    path, direct = _direct_native(tmp_path)
    other = tiny_config(_direct_heads("ds"), ["ds", "ds2"], embed_cutoff_caps=(4.0, 6.0))
    tm = ChiTrainModel(tiny_network(other, seed=9, direct_forces=True))
    with pytest.raises(ConstructionMismatch) as err:
        init_from_checkpoint(tm, path)
    msg = str(err.value)
    assert "1 head slots / 1 datasets" in msg and "1 head slots / 2 datasets" in msg, msg
    assert "cut_release_slot.py" in msg and "graft_direct_to_gradient.py" in msg, msg


def test_a_run_config_that_names_the_head_stack_otherwise_grafts_by_slot(tmp_path):
    # --config: the gradient run names its stack from its supervision spec (grad_efs_stack), the direct release keeps efs_stack;
    # a direct and a gradient stack never share a key set, so the name-only alignment of init_from_checkpoint cannot pair them
    path, direct = _direct_native(tmp_path)
    twin, _ = graft_tool.gradient_construction(direct.config)
    target = twin.model_copy(update={"heads": {"grad_ef_stack": twin.heads["ef_stack"]}})
    graft_tool.check_constructions(twin, target)
    heads = graft_tool.head_renames(twin, target)
    assert heads == {"ef_stack": "grad_ef_stack"}
    network = tiny_network(target, seed=9)
    with pytest.raises(KeyError, match="grad_ef_stack"):
        graft_tool.graft_state(direct.potential.state_dict(), network)
    state, rep = graft_tool.graft_state(direct.potential.state_dict(), network, heads=heads)
    assert sorted(rep.sliced) == ["heads.grad_ef_stack.head.down_W", "heads.grad_ef_stack.head.down_b"]
    w_d = direct.potential.heads["ef_stack"].head.down_W
    assert torch.equal(
        state["heads.grad_ef_stack.head.down_W"][..., 0],
        w_d[..., 0].to(state["heads.grad_ef_stack.head.down_W"].dtype),
    )
    other = twin.model_copy(update={"heads": {"grad_ef_stack": {**twin.heads["ef_stack"], "slots": []}}})
    with pytest.raises(ValueError, match="head groups differ"):
        graft_tool.head_renames(twin, other)
