# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The geometry-envelope LR group must survive a checkpoint resume.

Megatron's optimizer load matches saved param groups to the live ones by
``(wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr)`` only, so the envelope group and
the backbone's no-decay group collide: ``default_config`` and the envelope ``max_lr`` are
lost and the schedule would go INERT on every resumed segment. The manager
recovers the group from the parameters it holds and restores its peak / floor.
"""

from types import SimpleNamespace

import torch

from chi.trainers.mcore.training_features import TrainingFeatureManager


class _Envelope(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cutoff = torch.nn.Parameter(torch.tensor([5.0]))
        self.raw_alpha_cutoff = torch.nn.Parameter(torch.tensor([1.0]))


class _Model(torch.nn.Module):
    # Real names are ``...self_attn.envelope.cutoff``; the globs need the dotted prefix.
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 4))
        self.norm = torch.nn.Parameter(torch.ones(4))
        self.envelope = _Envelope()

    @property
    def cutoff(self) -> torch.nn.Parameter:
        return self.envelope.cutoff

    @property
    def raw_alpha_cutoff(self) -> torch.nn.Parameter:
        return self.envelope.raw_alpha_cutoff


def _manager(model: torch.nn.Module, optimizer, *, peak: float = 1e-2, ratio: float = 1e-3) -> TrainingFeatureManager:
    mgr = TrainingFeatureManager.__new__(TrainingFeatureManager)
    mgr.model = model
    mgr.optimizer = optimizer
    mgr.opt_param_scheduler = SimpleNamespace(max_lr=8e-4, min_lr=1e-5)
    mgr._env_enabled = True
    mgr._env_peak_lr = peak
    mgr._env_min_lr_ratio = ratio
    mgr._env_decay_end_iters = 50000
    return mgr


def _collided_groups(model: _Model) -> list[dict]:
    # After a resume every group reads default_config=True and the no-decay backbone group
    # has inherited the envelope peak (the saved dicts collided on the identifier key).
    return [
        {"params": [model.weight], "max_lr": 8e-4, "min_lr": 1e-5, "default_config": True, "wd_mult": 1.0},
        {"params": [model.norm], "max_lr": 1e-2, "min_lr": 1e-5, "default_config": True, "wd_mult": 0.0},
        {
            "params": [model.cutoff, model.raw_alpha_cutoff],
            "max_lr": 8e-4,
            "min_lr": 1e-5,
            "default_config": True,
            "wd_mult": 0.0,
        },
    ]


def test_resume_recovers_the_envelope_group_by_params_plain_optimizer() -> None:
    model = _Model()
    groups = _collided_groups(model)
    mgr = _manager(model, SimpleNamespace(param_groups=groups))
    mgr._tag_envelope_param_group()
    assert mgr._env_enabled
    assert [g.get("_chi_envelope", False) for g in groups] == [False, False, True]
    assert groups[2]["default_config"] is False
    assert groups[2]["max_lr"] == 1e-2 and groups[2]["min_lr"] == 1e-5
    # The backbone group that had inherited the envelope peak is back on the scheduler's.
    assert groups[1]["max_lr"] == 8e-4 and groups[0]["max_lr"] == 8e-4


def test_resume_recovers_the_envelope_group_via_distributed_index_map() -> None:
    model = _Model()
    groups = _collided_groups(model)
    for g in groups:
        g["params"] = [torch.zeros(1)]  # ZeRO-1: anonymous flat shards, not the model params
    index_map = {model.weight: (0, 0), model.norm: (1, 0), model.cutoff: (2, 0), model.raw_alpha_cutoff: (2, 1)}
    sub = SimpleNamespace(param_groups=groups, model_param_group_index_map=index_map)
    chained = SimpleNamespace(param_groups=groups, chained_optimizers=[sub])
    mgr = _manager(model, chained)
    mgr._tag_envelope_param_group()
    assert mgr._env_enabled
    assert [g.get("_chi_envelope", False) for g in groups] == [False, False, True]
    assert groups[2]["max_lr"] == 1e-2 and groups[1]["max_lr"] == 8e-4


def test_fresh_run_default_config_path_still_tags_and_pins_lrs() -> None:
    model = _Model()
    groups = _collided_groups(model)
    groups[2]["default_config"] = False
    groups[1]["max_lr"] = 8e-4
    mgr = _manager(model, SimpleNamespace(param_groups=groups))
    mgr._tag_envelope_param_group()
    assert groups[2]["_chi_envelope"] and groups[2]["max_lr"] == 1e-2


def test_no_envelope_params_leaves_schedule_inert() -> None:
    model = torch.nn.Linear(2, 2)
    groups = [{"params": list(model.parameters()), "max_lr": 8e-4, "default_config": True}]
    mgr = _manager(model, SimpleNamespace(param_groups=groups))
    mgr._tag_envelope_param_group()
    assert mgr._env_enabled is False
    assert "_chi_envelope" not in groups[0]
