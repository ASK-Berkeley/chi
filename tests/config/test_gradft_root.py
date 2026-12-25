# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gradient fine-tuning roots. ``commonchem_gradft`` (gradient fine-tuning, the bf16 line) is a FAITHFUL gradient conversion of ``commonchem``.

It must describe the SAME model as the pre-training root (whose direct fine-tune it is grafted from) up to the conversion knobs,
the same dataset_id namespace and data up to the grad-FT data add (the OC25 no-solvent train split, non-D3, and
19950 max atoms per rank), and the same energy objective (``arcsinh_atom``); the forces / stress normalizers are the only
supervision difference. Config-side half of ``scripts/graft_direct_to_gradient.py`` (which copies the backbone
tensor for tensor and checks the energy normaliser per slot). ``commonchem_gradft_high_precision`` (high-precision gradient
fine-tuning, a short FT on top in the HIGH-PRECISION class) is gradient fine-tuning up to the precision class and a short fresh schedule.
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
    resolve_routes,
    validate_trainer_knobs,
)
from tests.config import config_delta, plain, resolve_root


GRADFT = "commonchem_gradft"
GRADFT_HP = "commonchem_gradft_high_precision"
# model.* keys that differ from commonchem: the gradient heads (one list-attention line is left).
MODEL_DELTAS = {
    "direct_forces": (
        False,
        True,
    ),  # the routes follow the head kind (resolve_routes; tests/config/test_routes_frozen.py)
}
# model.* keys of high-precision gradient fine-tuning that differ from gradient fine-tuning: the high-precision class (bf16x3 on every decoder linear, bf16x6
# on the activation-side kernels; the dir-value readout follows the class: no key)
EC_MODEL_DELTAS = {
    # the routes follow the class (eager, the fp32 stream: resolve_routes; tests/config/test_routes_frozen.py)
    "kernel_precision": ("six_term", "bf16"),
    "linear_gemm_impl": ("bf16w", "torch"),
}
NO_SOLVENT_ENTRY = {"dataset": "oc25", "split": "train_nosolv", "weight": 100}
# The grad FT trains on the same dataset names as pre-training: omol_relax is the omol_relax_v7 store here (large-system frames) and
# the omol_relax_v6 store in pre-training (the catalog entry differs, the name and so the dataset_id namespace do not).
RELAX = "omol_relax"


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
    assert config_delta(plain(grad.model), plain(direct.model)) == MODEL_DELTAS


def test_data_is_the_data_plus_the_no_solvent_split_and_the_v7_relax_store_at_19950_atoms_per_rank(grad, direct):
    g, d = plain(grad.data), plain(direct.data)
    # the dataset_id namespace (and so every (K, D) table and the embedding map) is the pre-training one: same names, same order
    assert g["dataset_order"] == d["dataset_order"]
    assert RELAX in g["catalog"] and "omol_relax_v6" not in g["catalog"] and "omol_relax_v7" not in g["catalog"]
    assert g["catalog"][RELAX]["splits"]["train"]["src"].endswith("/OMol25/omol_relax_v7_train")
    assert g["catalog"][RELAX]["splits"]["val"]["src"].endswith("/OMol25/omol_relax_v7_val")
    assert d["catalog"][RELAX]["splits"]["train"]["src"].endswith("/OMol25/omol_relax_v6_train")
    # the rest is the pre-training data up to the no-solvent split, the relax store and the max atoms per rank
    delta = config_delta(g, d)
    assert set(delta) == {
        "catalog.oc25.splits.train_nosolv.src",
        "catalog.oc25.splits.train_nosolv.d3_correction",
        "catalog.omol_relax.splits.train.src",
        "catalog.omol_relax.splits.val.src",
        "packing.max_atoms_per_rank",
        "packing.max_samples_per_batch",  # derived from max_atoms_per_rank by build_resolved_config
        "train.sampling.entries",
    }, delta
    assert g["packing"]["max_atoms_per_rank"] == GRADFT_MAX_ATOMS
    assert g["train"]["sampling"]["entries"] == [*d["train"]["sampling"]["entries"], NO_SOLVENT_ENTRY]
    assert g["val"] == d["val"]
    assert {"dataset": RELAX, "split": "train", "weight": 30} in g["train"]["sampling"]["entries"]


def test_no_solvent_split_reads_non_d3_labels_like_oc25_train(grad):
    splits = grad.data.catalog.oc25.splits
    assert splits.train_nosolv.d3_correction == splits.train.d3_correction == "subtract"
    assert splits.train_nosolv.src == f"{grad.cluster.data_path_full}/OC25/oc25_train_nosolv"
    assert "val_nosolv" not in splits  # no val split for it yet
    # mixture weights are expansion ratios: < 1 truncates a store and is rejected (MultiToolkitDataset)
    assert all(float(e.weight) >= 1.0 for e in grad.data.train.sampling.entries)


def test_supervision_differs_only_by_the_forces_stress_normalizers(grad, direct):
    g = OmegaConf.to_container(grad.supervision, resolve=True)
    d = OmegaConf.to_container(direct.supervision, resolve=True)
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
            assert grad_slot.get(key) == direct_slot.get(key), (direct_slot.get("energy_task"), key)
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
    # gradient fine-tuning = the default / bf16 line with the fp32 residual: pre-training's policy
    assert t.precision.policy == "fp32" and resolve_routes(grad.model)["bf16_backbone"]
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


# ---------------------------------------------------------------------------------------------------- high-precision gradient fine-tuning


def test_high_precision_model_is_gradft_in_the_high_precision_class(hp, grad):
    assert config_delta(plain(hp.model), plain(grad.model)) == EC_MODEL_DELTAS
    assert high_precision_line(hp.model)


def test_high_precision_data_and_supervision_are_gradfts(hp, grad):
    assert plain(hp.data) == plain(grad.data)
    assert OmegaConf.to_container(hp.supervision, resolve=True) == OmegaConf.to_container(
        grad.supervision, resolve=True
    )


def test_high_precision_training_is_gradft_with_the_precision_class_and_a_short_fresh_schedule(hp, grad):
    delta = config_delta(plain(hp.training), plain(grad.training))
    assert set(delta) == {
        "schedule.train_iters",
        "optimizer.lr",
        "optimizer.min_lr",
        "optimizer.lr_decay_style",
        "optimizer.lr_warmup_iters",  # gradient fine-tuning warms up over 1000 steps, the high-precision run does not
        "optimizer.lr_decay_iters",
    }, delta
    t = hp.training
    # the live direct FT's precision: fp32, TF32 off, cuBLAS bf16x9 emulation (the trainer exports both env vars)
    assert (t.precision.policy, t.precision.tf32, t.precision.cublas_emulate_fp32) == ("fp32", False, True)
    assert resolve_precision_env(hp) == (False, True)
    # a weights-only warm start (the gradient fine-tuning export), from step 0
    assert t.checkpoint.load is None and t.hooks.resume.override_opt_param_scheduler is True
    assert t.schedule.train_iters < grad.training.schedule.train_iters
    assert (t.optimizer.lr, t.optimizer.min_lr, t.optimizer.lr_warmup_iters) == (
        1e-6,
        0.0,
        0,
    )  # the gradient fine-tuning floor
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
    """TF32 is not a precision class: the trainers refuse it under the high-precision model; the bf16-line roots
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
