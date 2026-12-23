# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every shipped root composes with Hydra and builds an ``ChiConfig`` for both trainers (no dataset, no GPU)."""

from __future__ import annotations

import pytest

from chi.config.runconfig import make_model_config as make_model_config
from chi.config.runconfig import validate_trainer_knobs
from tests.config import CONFIG_DIR, resolve_root


ROOTS = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


def test_roots_are_found():
    assert "commonchem" in ROOTS and len(ROOTS) >= 9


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
    if trainer == "mcore" and not cfg.model.get("direct_forces", True):
        pytest.skip(
            "the multi-process trainer model has no gradient heads; chi.trainers.mcore refuses such a root, not the config builder"
        )
    make_model_config(cfg, trainer=trainer)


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
