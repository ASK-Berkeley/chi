# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every shipped root composes with Hydra and builds an ``ChiConfig`` for both trainers (no dataset, no GPU)."""

from __future__ import annotations

import pytest

from chi.config.runconfig import make_model_config as make_model_config
from chi.config.runconfig import validate_trainer_knobs
from chi.trainers.mcore.configs import _check_no_megatron_cuda_graphs
from tests.config import CONFIG_DIR, generated_roots, resolve_root


# roots that extend the generated student config do not resolve as shipped (see tests/config/test_routes_frozen.py)
ROOTS = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem not in generated_roots())


def test_roots_are_found():
    assert "commonchem" in ROOTS and len(ROOTS) >= 8


@pytest.mark.parametrize("root", ROOTS)
@pytest.mark.parametrize("trainer", ["toolkit", "mcore"])
def test_root_builds_for_trainer(root, trainer):
    cfg = resolve_root(root)
    if trainer == "mcore" and (cfg.training.get("finetune") or {}).get("enabled", False):
        # a fine-tune root (e.g. one cut_release_slot.py writes next to the shipped roots) is toolkit-only: refused, by name
        with pytest.raises(ValueError, match="training.finetune.enabled"):
            validate_trainer_knobs(cfg, trainer)
        return
    validate_trainer_knobs(cfg, trainer)
    if trainer == "mcore":
        _check_no_megatron_cuda_graphs(cfg.training)  # the Megatron argv build's refusal of training.hooks.cuda_graphs
    if trainer == "mcore" and not cfg.model.get("direct_forces", True):
        pytest.skip(
            "the multi-process trainer model has no gradient heads; chi.trainers.mcore refuses such a root, not the config builder"
        )
    make_model_config(cfg, trainer=trainer)


_SITE = ["cluster.data_path_full=/data/site", "cluster.run_dir=/runs/site"]


@pytest.mark.parametrize("root", ROOTS)
@pytest.mark.parametrize("trainer", ["toolkit", "mcore"])
def test_root_passes_the_trainer_start_checks_as_shipped(root, trainer):
    """Every config-level check a trainer's entry runs before it builds a model, in the entry's order, on the root as shipped
    (only the site paths set): a root that cannot start on a trainer fails here without a GPU."""
    from chi.config.runconfig import check_finetune_bf16_backbone, check_site_paths, resolve_precision_env
    from chi.distill.distill import apply_student_shape, validate_distill_config

    cfg = resolve_root(root, _SITE, world_size=8)
    if trainer == "mcore" and (cfg.training.get("finetune") or {}).get("enabled", False):
        pytest.skip("a fine-tune root is toolkit-only (refused by name in test_root_builds_for_trainer)")
    check_site_paths(cfg)
    validate_trainer_knobs(cfg, trainer)
    dcfg = validate_distill_config(cfg)
    resolve_precision_env(cfg)
    if trainer == "toolkit":
        from chi.trainers.toolkit.main import _sharding_mode
        from chi.trainers.toolkit.optim import resolve_iteration_schedule

        resolve_iteration_schedule(cfg.training)
        cfg = apply_student_shape(cfg, dcfg)
        _sharding_mode(cfg.training)
        model_config = make_model_config(cfg)
        check_finetune_bf16_backbone(cfg, bool(model_config["routes"]["bf16_backbone"]))
    else:
        from chi.trainers.mcore.configs import to_megatron_argv

        if not cfg.model.get("direct_forces", True):
            pytest.skip("the multi-process trainer refuses gradient heads at its model build, not in the config")
        assert to_megatron_argv(cfg)


def test_a_multi_student_root_under_zero1_is_refused_by_the_config_check():
    cfg = resolve_root("commonchem_distill_small_mid", [*_SITE, "training.toolkit.sharding=zero1"])
    with pytest.raises(
        ValueError,
        match=r"multi-student distillation on the toolkit trainer supports training\.toolkit\.sharding=ddp only",
    ):
        validate_trainer_knobs(cfg, "toolkit")
    validate_trainer_knobs(cfg, "mcore")  # the Megatron-Core trainer does not read training.toolkit


@pytest.mark.parametrize("root", ROOTS)
def test_distill_root_teacher_dataset_map_names_known_datasets(root):
    """``teacher_dataset_map`` keys are datasets the root trains on (``data.dataset_order``) and its values are datasets of the
    root's catalog (``data.catalog``): a misspelt or retired name fails here, without the teacher file."""
    cfg = resolve_root(root)
    distill = cfg.training.hooks.get("distill") or {}
    if not distill.get("enabled", False):
        pytest.skip("not a distill root")
    order, catalog = set(cfg.data.dataset_order), set(cfg.data.catalog)
    dmap = dict(distill.get("teacher_dataset_map") or {})
    assert not {k: v for k, v in dmap.items() if k not in order or v not in catalog}, (root, dmap)
    assert not dmap, (root, dmap)  # the teacher and the students name their datasets alike: no map


def test_a_train_iters_override_on_a_sample_based_root_is_refused_naming_both():
    cfg = resolve_root("commonchem", ["training.schedule.train_iters=20"])
    with pytest.raises(ValueError, match=r"train_iters=20 and train_samples=3712000000"):
        validate_trainer_knobs(cfg, "toolkit")
    cfg = resolve_root("commonchem", ["training.schedule.train_iters=20", "training.schedule.train_samples=null"])
    validate_trainer_knobs(cfg, "toolkit")
    assert cfg.training.schedule.train_iters == 20


def test_an_unknown_toolkit_key_is_refused_naming_the_allowed_set():
    cfg = resolve_root("commonchem", ["+training.toolkit.compile=true"])
    with pytest.raises(ValueError, match=r"unknown training.toolkit key\(s\) \['compile'\]; allowed: \["):
        validate_trainer_knobs(cfg, "toolkit")


def test_a_training_run_without_the_site_paths_stops_naming_what_to_set():
    from chi.config.runconfig import check_site_paths

    with pytest.raises(
        ValueError, match=r"cluster\.data_path_full, cluster\.run_dir.*cluster=<name>.*cluster\.data_path_full=\.\.\."
    ):
        check_site_paths(resolve_root("commonchem"))
    check_site_paths(resolve_root("commonchem", ["cluster.data_path_full=/x", "cluster.run_dir=/y"]))


@pytest.mark.parametrize("root", ROOTS)
def test_every_root_lifts_the_nccl_watchdog_for_the_first_compile(root):
    """The first compiled steps can keep a rank out of the gradient all-reduce for longer than NCCL's 10 min default (a cold
    kernel compile); a root that leaves ``training.toolkit.pg_timeout_min`` unset hangs there and aborts on rank 0."""
    cfg = resolve_root(root)
    assert float((cfg.training.get("toolkit") or {}).get("pg_timeout_min") or 0) >= 30, root
