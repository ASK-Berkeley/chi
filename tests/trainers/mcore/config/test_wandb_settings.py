# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``derive_wandb_settings`` — the shared wandb run identity.

One derivation feeds both trainers so runs are named/stored identically. Pins:
- name precedence (wandb.run_name → job.run_name → "chi_mcore"),
- the ``_resume@{iter}`` suffix from the load dir's marker,
- ``resume_same_run`` suppressing it (fixed-WANDB_RUN_ID flows),
- ``save_dir`` defaulting to ``<run_output_dir>/wandb``,
- ``None`` when wandb is disabled.
"""

from __future__ import annotations

from omegaconf import OmegaConf

from chi.config.runconfig import derive_wandb_settings


def _cfg(**wandb_overrides):
    return OmegaConf.create(
        {
            "job": {"run_name": "my_run", "timestamp_id": "ts0"},
            "cluster": {"run_dir": "/tmp/runs/"},
            "training": {
                "checkpoint": {"save": None, "load": None},
                "logging": {"wandb": {"enabled": True, "project": None, "entity": None, **wandb_overrides}},
            },
        }
    )


def test_disabled_returns_none():
    cfg = _cfg(enabled=False)
    assert derive_wandb_settings(cfg) is None


def test_name_precedence_and_save_dir_default():
    settings = derive_wandb_settings(_cfg())
    assert settings["name"] == "my_run"
    assert settings["project"] == "chi"
    assert settings["entity"] is None
    # run_output_dir = <run_dir>/<run_name>/<timestamp_id>
    assert settings["save_dir"] == "/tmp/runs/my_run/ts0/wandb"

    named = derive_wandb_settings(_cfg(run_name="explicit", save_dir="/elsewhere/wandb"))
    assert named["name"] == "explicit"
    assert named["save_dir"] == "/elsewhere/wandb"


def test_resume_suffix_from_checkpoint_marker(tmp_path):
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1000")
    cfg = _cfg()
    cfg.training.checkpoint.load = str(tmp_path)
    assert derive_wandb_settings(cfg)["name"] == "my_run_resume@1000"


def test_resume_same_run_suppresses_suffix(tmp_path):
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1000")
    cfg = _cfg(resume_same_run=True)
    cfg.training.checkpoint.load = str(tmp_path)
    assert derive_wandb_settings(cfg)["name"] == "my_run"


def test_load_without_marker_is_not_a_resume(tmp_path):
    cfg = _cfg()
    cfg.training.checkpoint.load = str(tmp_path)  # empty dir: no marker yet
    assert derive_wandb_settings(cfg)["name"] == "my_run"
