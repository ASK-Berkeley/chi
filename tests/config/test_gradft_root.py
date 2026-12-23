# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The grad-FT roots. The first phase ``commonchem_gradft`` (the main FT, the bf16 line) is a FAITHFUL gradient conversion of ``commonchem``.

It must describe the SAME model as the pre-training root (whose direct fine-tune it is grafted from) up to the conversion knobs,
the same dataset_id namespace and data up to the grad-FT data add (the OC25 no-solvent train split, non-D3, and
19950 max atoms per rank), and the same energy objective (``arcsinh_atom``); the forces / stress normalizers are the only
supervision difference. Config-side half of ``scripts/graft_direct_to_gradient.py`` (which copies the backbone
tensor for tensor and checks the energy normaliser per slot). The second phase ``commonchem_gradft_high_precision`` (a short
FT on top in the HIGH-PRECISION class) is phase 1 up to the precision class and a short fresh schedule.
Composition only: no dataset, no GPU.
"""

from __future__ import annotations

import copy

import pytest
from omegaconf import OmegaConf

from chi.config.runconfig import (
    derive_heads_spec,
    high_precision_line,
    make_model_config,
    resolve_precision_env,
    validate_trainer_knobs,
)
from tests.config import config_delta, plain, resolve_root


GRADFT = "commonchem_gradft"
GRADFT_HP = "commonchem_gradft_high_precision"
# model.* keys that differ from commonchem: the gradient heads (one list-attention line is left).
MODEL_DELTAS = {
    "direct_forces": (False, True),
    "routes.fused_norms": ("auto", "off"),
    "routes.compiled_force_vjp": (True, False),  # the compiled vjp split
}
# model.* keys of phase 2 that differ from phase 1: the high-precision class (bf16x3 on every decoder linear, bf16x6
# on the activation-side kernels; the dir-value readout follows the class: no key)
EC_MODEL_DELTAS = {
    "routes.compiled_force_vjp": (False, True),  # phase 2 eager
    "routes.bf16_backbone": (False, True),  # phase 2 is the fp32 stream
    "kernel_precision": ("six_term", "bf16"),
    "linear_gemm_impl": ("bf16w", "torch"),
}
NO_SOLVENT_ENTRY = {"dataset": "oc25", "split": "train_nosolv", "weight": 100}
# The grad FT uses the OMol25 relaxation set with large-system frames (omol_relax_v7; pre-training uses v6, pinned by
# test_root_equivalence). The rename keeps the sorted dataset_order, so the dataset_id namespace is unchanged.
RELAX_V6, RELAX_V7 = "omol_relax_v6", "omol_relax_v7"


def _relax_v7(value):
    """The pre-training (v6) value with the omol_relax name swapped to v7, anywhere in a nested plain config."""
    if isinstance(value, dict):
        return {_relax_v7(k): _relax_v7(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_relax_v7(v) for v in value]
    return RELAX_V7 if value == RELAX_V6 else value


GRADFT_MAX_ATOMS = 19950


@pytest.fixture(scope="module")
def grad():
    return resolve_root(GRADFT)


@pytest.fixture(scope="module")
def hp():
    return resolve_root(GRADFT_HP)


@pytest.fixture(scope="module")
def direct():
    return resolve_root("commonchem")


def test_model_is_the_model_with_gradient_heads(grad, direct):
    # head_group_datasets is keyed by dataset name: the v6 -> v7 swap only
    assert config_delta(plain(grad.model), _relax_v7(plain(direct.model))) == MODEL_DELTAS


def test_data_is_the_data_plus_the_no_solvent_split_and_relax_v7_at_19950_atoms_per_rank(grad, direct):
    g, d = plain(grad.data), plain(direct.data)
    # the dataset_id namespace (and so every (K, D) table and the embedding map) is unchanged: omol_relax_v7 takes omol_relax_v6's sorted slot
    assert sorted(set(g["dataset_order"])) == sorted(set(_relax_v7(d["dataset_order"])))
    assert g["dataset_order"] == _relax_v7(d["dataset_order"])
    assert [n for n in g["dataset_order"] if n != RELAX_V7] == [n for n in d["dataset_order"] if n != RELAX_V6]
    assert g["dataset_order"].index(RELAX_V7) == d["dataset_order"].index(RELAX_V6)
    assert RELAX_V7 in g["catalog"]
    assert g["catalog"][RELAX_V7]["splits"]["train"]["src"].endswith("/OMol25/omol_relax_v7_train")
    assert g["catalog"][RELAX_V7]["splits"]["val"]["src"].endswith("/OMol25/omol_relax_v7_val")
    # v7 swaps in for v6 everywhere the data block names it: the rest is the pre-training data up to the no-solvent split
    # and the max atoms per rank (the v6 catalog entry stays defined by the parent catalog, so it is a catalog-side extra, not a delta)
    delta = config_delta(g, _relax_v7(d))
    assert set(delta) == {
        "catalog.oc25.splits.train_nosolv.src",
        "catalog.oc25.splits.train_nosolv.d3_correction",
        "catalog.omol_relax_v6.splits.train.src",
        "catalog.omol_relax_v6.splits.val.src",
        "catalog.omol_relax_v7.splits.train.src",
        "catalog.omol_relax_v7.splits.val.src",
        "packing.max_atoms_per_rank",
        "packing.max_samples_per_batch",  # derived from max_atoms_per_rank by build_resolved_config
        "train.sampling.entries",
    }, delta
    assert g["packing"]["max_atoms_per_rank"] == GRADFT_MAX_ATOMS
    assert g["train"]["sampling"]["entries"] == [*_relax_v7(d["train"]["sampling"]["entries"]), NO_SOLVENT_ENTRY]
    assert g["val"] == _relax_v7(d["val"])
    assert {"dataset": RELAX_V7, "split": "train", "weight": 30} in g["train"]["sampling"]["entries"]


def test_no_solvent_split_reads_non_d3_labels_like_oc25_train(grad):
    splits = grad.data.catalog.oc25.splits
    assert splits.train_nosolv.d3_correction == splits.train.d3_correction == "subtract"
    assert splits.train_nosolv.src == f"{grad.cluster.data_path_full}/OC25/oc25_train_nosolv"
    assert "val_nosolv" not in splits  # no val split for it yet
    # mixture weights are expansion ratios: < 1 truncates a store and is rejected (MultiToolkitDataset)
    assert all(float(e.weight) >= 1.0 for e in grad.data.train.sampling.entries)


def test_supervision_differs_only_by_the_forces_stress_normalizers(grad, direct):
    g = OmegaConf.to_container(grad.supervision, resolve=True)
    d = _relax_v7(OmegaConf.to_container(direct.supervision, resolve=True))
    for group in d["groups"]:
        for out in group["outputs"].values():
            if out["property"] in ("forces", "stress"):
                out.pop("normalizer")
    assert g == d


def test_heads_are_gradient_with_the_energy_objective(grad, direct):
    grad_heads = derive_heads_spec(
        grad.supervision, regress_stress=grad.model.regress_stress, direct_forces=grad.model.direct_forces
    )
    direct_heads = derive_heads_spec(
        direct.supervision, regress_stress=direct.model.regress_stress, direct_forces=direct.model.direct_forces
    )
    (grad_stack,) = grad_heads.values()
    (direct_stack,) = direct_heads.values()
    assert grad_stack["kind"] == "stacked_gradient_energy_force_stress"
    assert direct_stack["kind"] == "stacked_direct_energy_force_stress"
    assert len(grad_stack["slots"]) == len(direct_stack["slots"]) == 3
    for grad_slot, direct_slot in zip(grad_stack["slots"], direct_stack["slots"], strict=True):
        for key in ("datasets", "energy_task", "energy_coef", "energy_normalizer", "energy_element_references"):
            assert grad_slot.get(key) == _relax_v7(direct_slot.get(key)), (direct_slot.get("energy_task"), key)
        assert grad_slot["energy_normalizer"]["transform"] == "arcsinh_atom"
        # physical forces / stress: no normaliser at all (the optional mean-0 sigma tables are left out)
        assert "forces_normalizer" not in grad_slot and "stress_normalizer" not in grad_slot


def test_builds_the_toolkit_config(grad):
    validate_trainer_knobs(grad, "toolkit")
    cfg = make_model_config(grad, trainer="toolkit")
    assert cfg["direct_forces"] is False
    assert cfg["routes"]["fused_list_attention"] == "auto"
    assert cfg["routes"]["compiled_force_vjp"]  # the compiled vjp split
    assert cfg["precision_policy"] == "bf16-backbone-fp32-residual" and cfg["kernel_precision"] == "bf16"


def test_training_recipe(grad):
    t = grad.training
    assert t.checkpoint.load is None  # the seed is the graft of the direct FT's output, passed by the launcher
    assert t.toolkit.sharding == "ddp"
    # phase 1 = the default / bf16 line with the fp32 residual: pre-training's policy
    assert t.precision.policy == "fp32" and grad.model.routes.bf16_backbone
    assert resolve_precision_env(grad) == (False, True)
    assert not high_precision_line(grad.model)
    assert grad.model.kernel_precision == "bf16" and grad.model.linear_gemm_impl == "torch"
    assert t.schedule.train_iters == 1_000_000 and t.schedule.train_samples is None
    # a 1e-6 floor
    assert (t.optimizer.lr, t.optimizer.min_lr, t.optimizer.lr_decay_style) == (1e-4, 1e-6, "cosine")
    assert t.optimizer.lr_warmup_samples == 0 and t.optimizer.lr_decay_samples is None
    # the envelope group frozen: its LR never exceeds the 1e-12 peak
    env = t.hooks.lr_warmup_envelope
    assert (env.decay_start_iters, env.decay_end_iters, env.min_lr_ratio) == (0, 1, 0.0) and env.peak_lr <= 1e-12
    assert t.hooks.resume.override_opt_param_scheduler is True


# ---------------------------------------------------------------------------------------------------- phase 2 (hp)


def test_high_precision_model_is_phase_1_in_the_high_precision_class(hp, grad):
    assert config_delta(plain(hp.model), plain(grad.model)) == EC_MODEL_DELTAS
    assert high_precision_line(hp.model)


def test_high_precision_data_and_supervision_are_phase_1s(hp, grad):
    assert plain(hp.data) == plain(grad.data)
    assert OmegaConf.to_container(hp.supervision, resolve=True) == OmegaConf.to_container(
        grad.supervision, resolve=True
    )


def test_high_precision_training_is_phase_1_with_the_precision_class_and_a_short_fresh_schedule(hp, grad):
    delta = config_delta(plain(hp.training), plain(grad.training))
    assert set(delta) == {
        "schedule.train_iters",
        "optimizer.lr",
        "optimizer.min_lr",
        "optimizer.lr_decay_style",
        "optimizer.lr_warmup_iters",  # phase 1 warms up over 1000 steps, phase 2 does not
        "optimizer.lr_decay_iters",
    }, delta
    t = hp.training
    # the live direct FT's precision: fp32, TF32 off, cuBLAS bf16x9 emulation (the trainer exports both env vars)
    assert (t.precision.policy, t.precision.tf32, t.precision.cublas_emulate_fp32) == ("fp32", False, True)
    assert resolve_precision_env(hp) == (False, True)
    # a weights-only warm start (the graft of phase 1's export), from step 0
    assert t.checkpoint.load is None and t.hooks.resume.override_opt_param_scheduler is True
    assert t.schedule.train_iters < grad.training.schedule.train_iters
    assert (t.optimizer.lr, t.optimizer.min_lr, t.optimizer.lr_warmup_iters) == (1e-6, 0.0, 0)  # phase 1 floor
    assert t.optimizer.lr_decay_iters == t.schedule.train_iters
    assert hp.job.run_name == "commonchem_gradft_high_precision"


def test_high_precision_builds_the_toolkit_config(hp):
    validate_trainer_knobs(hp, "toolkit")
    cfg = make_model_config(hp, trainer="toolkit")
    assert cfg["direct_forces"] is False and cfg["precision_policy"] == "fp32"  # no bf16 autocast islands
    # the six-term line with its double backward
    assert (cfg["kernel_precision"], cfg["routes"]["double_backward"]) == ("six_term", "auto")
    assert cfg["linear_gemm_impl"] == "bf16w"
    assert "attn_dir_value_proj_bf16" not in cfg  # the readout follows the class


def test_tf32_is_refused_on_the_high_precision_line(hp, direct):
    """TF32 is not a precision class: the trainers refuse it under the phase-2 model; the bf16-line roots
    take the training default (TF32 off + bf16x9 emulation)."""
    on = copy.deepcopy(hp)
    on.training.precision.tf32 = True
    on.training.precision.cublas_emulate_fp32 = False
    with pytest.raises(ValueError, match="not a precision class"):
        resolve_precision_env(on)
    emu_tf32 = copy.deepcopy(hp)
    emu_tf32.model.kernel_precision = "bf16"
    emu_tf32.model.linear_gemm_impl = "torch"
    emu_tf32.training.precision.tf32 = True
    with pytest.raises(ValueError, match="cublas_emulate_fp32"):
        resolve_precision_env(emu_tf32)
    assert resolve_precision_env(direct) == (False, True)  # the training default
