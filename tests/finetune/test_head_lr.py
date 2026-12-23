# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``training.finetune.head_lr_mult``: the head stacks form their own optimizer group at ``lr * mult``, no decay, the trunk schedule."""

from __future__ import annotations

from omegaconf import OmegaConf

from chi.trainers.shared.param_groups import is_head_param
from chi.trainers.toolkit.optim import (
    HEAD,
    build_lr_lambdas,
    group_kinds,
    matrix_decay_param_groups,
    optimizer_layout_tag,
    toolkit_optimizer_setup,
)
from tests.finetune._tiny import gradient_heads, slot, tiny_config, tiny_train_model


def _model():
    return tiny_train_model(tiny_config(gradient_heads([slot("t", "ds")]), ["ds"]), seed=0)


def _training_cfg(head_mult, *, enabled=True):
    return OmegaConf.create(
        {
            "schedule": {"train_iters": 10},
            "optimizer": {
                "lr": 1e-3,
                "min_lr": 1e-4,
                "weight_decay": 0.1,
                "lr_decay_style": "cosine",
                "lr_warmup_iters": 2,
            },
            "batch": {"global_batch_size": 1},
            "hooks": {"lr_warmup_envelope": None},
            "finetune": {"enabled": enabled, "head_lr_mult": head_mult},
        }
    )


def test_head_group_has_its_own_lr_and_no_decay():
    m = _model()
    params = [p for p in m.parameters() if p.requires_grad]
    groups = matrix_decay_param_groups(params, weight_decay=0.1, model=m, head_lr=1e-3)
    kinds = group_kinds(groups)
    assert HEAD in kinds and kinds[-1] == HEAD
    assert optimizer_layout_tag(kinds) == "decay_nodecay_head"
    head = groups[kinds.index(HEAD)]
    want = {id(p) for n, p in m.named_parameters() if p.requires_grad and is_head_param(n)}
    assert want
    assert {id(p) for p in head["params"]} == want
    assert head["lr"] == 1e-3 and head["weight_decay"] == 0.0
    # every parameter is in exactly one group
    assert sorted(id(p) for g in groups for p in g["params"]) == sorted(id(p) for p in params)
    # no head parameter leaked into the decay / no-decay groups
    assert not ({id(p) for g in groups if g is not head for p in g["params"]} & want)


def test_without_head_lr_the_layout_is_unchanged():
    m = _model()
    params = [p for p in m.parameters() if p.requires_grad]
    kinds = group_kinds(matrix_decay_param_groups(params, weight_decay=0.1, model=m))
    assert HEAD not in kinds
    assert optimizer_layout_tag(kinds) == "decay2"


def test_head_lambda_is_the_trunk_schedule():
    opt_cfg = OmegaConf.create(
        {
            "lr": 1e-4,
            "min_lr": 1e-5,
            "lr_decay_style": "cosine",
            "lr_warmup_iters": 10,
            "lr_decay_iters": 100,
            "lr_warmup_init": 0.0,
        }
    )
    fns = build_lr_lambdas(opt_cfg, 100, ["decay", "no_decay", HEAD])
    assert len(fns) == 3 and fns[2](50) == fns[0](50)


def test_the_optimizer_setup_reads_head_lr_mult_from_the_finetune_block():
    m = _model()
    setup = toolkit_optimizer_setup(m, _training_cfg(10.0))
    assert setup["kinds"][-1] == HEAD and len(setup["lr_lambdas"]) == len(setup["kinds"])
    head = setup["groups"][setup["kinds"].index(HEAD)]
    assert head["lr"] == 1e-3 * 10.0 and setup["optimizer_kwargs"]["head_lr"] == head["lr"]
    # a multiplier of 1, or a disabled fine-tune, leaves the layout alone
    assert HEAD not in toolkit_optimizer_setup(m, _training_cfg(1.0))["kinds"]
    assert HEAD not in toolkit_optimizer_setup(m, _training_cfg(10.0, enabled=False))["kinds"]
