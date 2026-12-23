# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Unit tests for the toolkit-path optimizer and LR schedule helpers.
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly, build_lr_lambda, matrix_decay_param_groups


def test_adamw_decay_split():
    matrix = torch.nn.Parameter(torch.randn(4, 4))
    bias = torch.nn.Parameter(torch.randn(4))
    opt = AdamWDecayMatrixOnly([matrix, bias], lr=1e-3, weight_decay=0.1)
    by_wd = {g["weight_decay"]: g["params"] for g in opt.param_groups}
    assert by_wd[0.1] == [matrix]
    assert by_wd[0.0] == [bias]


def test_adamw_decay_split_drops_empty_groups():
    bias = torch.nn.Parameter(torch.randn(4))
    opt = AdamWDecayMatrixOnly([bias], lr=1e-3, weight_decay=0.1)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == 0.0


def _name_ending(named, suffix):
    """The one parameter name ending in ``suffix`` (the wrapper adds its own prefix)."""
    (name,) = [n for n in named if n.endswith(suffix)]
    return name


def _decay_by_param(opt):
    """Map ``id(param) -> weight_decay`` across all param groups."""
    return {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}


def test_adamw_base_rule_decays_3d_stacked_weights():
    """Without a model, the multi-process trainer's shape rule decays the 3-D stacked weights."""
    stacked = torch.nn.Parameter(torch.randn(2, 8, 4))
    opt = AdamWDecayMatrixOnly([stacked], lr=1e-3, weight_decay=0.1)
    assert _decay_by_param(opt)[id(stacked)] == 0.1


def test_adamw_model_without_no_weight_decay_uses_shape_rule():
    """A model lacking ``no_weight_decay()`` contributes no exemptions."""
    lin = torch.nn.Linear(4, 4)
    opt = AdamWDecayMatrixOnly(lin.parameters(), lr=1e-3, weight_decay=0.1, model=lin)
    by_param = _decay_by_param(opt)
    assert by_param[id(lin.weight)] == 0.1
    assert by_param[id(lin.bias)] == 0.0


def test_adamw_honors_model_no_weight_decay_default():
    """Every head param is exempt (``no_weight_decay``)."""
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    opt = AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model)
    by_param = _decay_by_param(opt)
    # BatchedHeadStack: 3-D weights AND the 2-D down_b stacked bias.
    head = model.heads["ef_stack"].head
    for name in ("gate_W", "up_W", "down_W", "down_b"):
        assert by_param[id(getattr(head, name))] == 0.0, name
    # The full contract: exempt names and 1-D params get 0, the rest decay.
    no_wd = model.no_weight_decay()
    for name, p in model.named_parameters():
        expected = 0.0 if (p.ndim < 2 or name in no_wd) else 0.1
        assert by_param[id(p)] == expected, name
    # Sanity: backbone matrices still decay (exemptions are not blanket).
    named = dict(model.named_parameters())
    assert by_param[id(named[_name_ending(named, "layers.0.self_attn.q_proj.weight")])] == 0.1


def test_adamw_rejects_unresolvable_exemption_names():
    class BadContract(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def no_weight_decay(self):
            return {"nonexistent.param"}

    bad = BadContract()
    with pytest.raises(ValueError, match="no_weight_decay"):
        AdamWDecayMatrixOnly(bad.parameters(), lr=1e-3, model=bad)


def _opt_cfg(**overrides):
    base = {
        "lr": 1.0e-3,
        "min_lr": 1.0e-4,
        "lr_warmup_iters": 0,
        "lr_warmup_init": 0.0,
        "lr_decay_iters": None,
        "lr_decay_style": "constant",
    }
    base.update(overrides)
    return OmegaConf.create(base)


def test_lr_constant():
    factor = build_lr_lambda(_opt_cfg(), train_iters=100)
    assert factor(0) == 1.0
    assert factor(99) == 1.0


def test_lr_warmup_ramp():
    factor = build_lr_lambda(_opt_cfg(lr_warmup_iters=10, lr_decay_style="cosine"), train_iters=100)
    # the multi-process trainer OptimParamScheduler indexing: the scheduler steps AFTER each
    # optimizer step, so step i trains at factor(i-1). factor(0) is exactly
    assert factor(0) == pytest.approx(0.0)
    assert factor(1) == pytest.approx(0.1)
    assert factor(9) == pytest.approx(0.9)
    assert factor(10) == 1.0  # the multi-process trainer's get_lr: the warm-up branch includes num_steps == warmup


def test_lr_warmup_init():
    factor = build_lr_lambda(
        _opt_cfg(lr_warmup_iters=10, lr_warmup_init=1.0e-4, lr_decay_style="cosine"),
        train_iters=100,
    )
    assert factor(0) == pytest.approx(0.1)
    assert factor(5) == pytest.approx(0.55)


def test_lr_cosine_endpoints():
    cfg = _opt_cfg(lr_decay_style="cosine")
    factor = build_lr_lambda(cfg, train_iters=100)
    assert factor(0) == pytest.approx(1.0)
    # Past the decay window: pinned at min_lr / lr.
    assert factor(100) == pytest.approx(0.1)
    assert factor(10_000) == pytest.approx(0.1)
    # Midpoint: halfway between lr and min_lr.
    assert factor(50) == pytest.approx((1.0 + 0.1) / 2.0)


def test_lr_linear_midpoint():
    factor = build_lr_lambda(_opt_cfg(lr_decay_style="linear"), train_iters=100)
    assert factor(50) == pytest.approx((1.0 + 0.1) / 2.0)


def test_lr_rejects_unknown_style():
    with pytest.raises(ValueError, match="lr_decay_style"):
        build_lr_lambda(_opt_cfg(lr_decay_style="exp"), train_iters=10)


def test_lr_rejects_warmup_beyond_decay():
    with pytest.raises(ValueError, match="lr_warmup_iters"):
        build_lr_lambda(_opt_cfg(lr_warmup_iters=20, lr_decay_style="cosine"), train_iters=10)


def test_lr_lambdas_one_trunk_factor():
    """Both groups follow the trunk schedule."""
    from chi.trainers.toolkit.optim import build_lr_lambdas

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    opt = AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1)
    assert len(opt.param_groups) == 2  # [decay (matrix), no-decay (biases + norm gains)]
    fns = build_lr_lambdas(_opt_cfg(), train_iters=100, num_groups=2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, fns)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1e-3, 1e-3])
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    sched.step()
    assert fns[0](7) == fns[1](7)
    assert len(build_lr_lambdas(_opt_cfg(), train_iters=100, num_groups=1)) == 1
    with pytest.raises(ValueError):
        build_lr_lambdas(_opt_cfg(), train_iters=100, num_groups=3)


def test_adamw_wd_policy_default_is_inert():
    """``WDPolicy()`` (the default.yaml block) reproduces the plain toolkit split."""
    from chi.trainers.shared.wd_policy import WDPolicy
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    plain = AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model)
    policy = AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model, wd_policy=WDPolicy())
    assert _decay_by_param(plain) == _decay_by_param(policy)


def test_adamw_wd_policy_qk_decays_only_the_qk_norm_gains():
    """With norms='qk' and embeddings=False: QK-norm gains decay, other norm gains / tables / heads stay exempt."""
    from chi.trainers.shared.wd_policy import WDPolicy
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    opt = AdamWDecayMatrixOnly(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        model=model,
        wd_policy=WDPolicy(norms="qk", embeddings=False),
    )
    assert len(opt.param_groups) == 2
    by_param = _decay_by_param(opt)
    qk, other_norm = [], []
    for name, p in model.named_parameters():
        if name.endswith((".q_norm.weight", ".k_norm.weight")):
            qk.append(name)
            assert by_param[id(p)] == 0.1, name
        elif name.endswith("norm.weight"):
            other_norm.append(name)
            assert by_param[id(p)] == 0.0, name
        elif p.ndim < 2:
            assert by_param[id(p)] == 0.0, name
    assert qk and other_norm
    named = dict(model.named_parameters())
    assert by_param[id(named[_name_ending(named, "embed_tokens.atomic_embedding.weight")])] == 0.0
    assert by_param[id(named[_name_ending(named, "layers.0.self_attn.q_proj.weight")])] == 0.1
    head = model.heads["ef_stack"].head
    for name in ("gate_W", "up_W", "down_W", "down_b"):
        # a non-default policy decides every parameter by name, as in the multi-process trainer -- the heads (and the 2-D
        # down_b, named ``_b`` rather than ``.bias``) decay
        assert by_param[id(getattr(head, name))] == 0.1, name


def test_adamw_wd_policy_all_norms_and_embedding_tables():
    """``norms: all, embeddings: true`` decays every norm gain and the tables (multi-process trainer semantics)."""
    from chi.trainers.shared.wd_policy import WDPolicy
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    opt = AdamWDecayMatrixOnly(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        model=model,
        wd_policy=WDPolicy(norms="all", embeddings=True),
    )
    by_param = _decay_by_param(opt)
    for name, p in model.named_parameters():
        if name.endswith("norm.weight") or name.endswith("_embedding.weight"):
            assert by_param[id(p)] == 0.1, name
        elif name.endswith(".bias"):
            assert by_param[id(p)] == 0.0, name
    head = model.heads["ef_stack"].head
    assert by_param[id(head.gate_W)] == 0.1
    assert by_param[id(head.down_b)] == 0.1  # the multi-process trainer's predicate: 2-D, not a ``.bias``


def test_adamw_wd_policy_needs_model_for_names():
    from chi.trainers.shared.wd_policy import WDPolicy

    matrix = torch.nn.Parameter(torch.randn(4, 4))
    with pytest.raises(ValueError, match="wd_policy"):
        AdamWDecayMatrixOnly([matrix], lr=1e-3, weight_decay=0.1, wd_policy=WDPolicy(norms="qk"))


def test_decay_group_report_counts_kinds():
    from chi.trainers.shared.wd_policy import WDPolicy
    from chi.trainers.toolkit.optim import decay_group_report
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    groups = matrix_decay_param_groups(
        list(model.parameters()), weight_decay=0.1, model=model, wd_policy=WDPolicy(norms="qk")
    )
    report = decay_group_report(model, groups)
    assert "qk_norm: decayed" in report and "excluded 0t" in report.split("qk_norm: ")[1].split(";")[0]
    assert "matrix: decayed" in report


def test_legacy_rule_keeps_the_old_head_exemption():
    """``legacy_decay2_param_groups`` is the pre-migration rule the checkpoint migration rebuilds old layouts from."""
    from chi.trainers.shared.wd_policy import WDPolicy
    from chi.trainers.toolkit.optim import legacy_decay2_param_groups
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    groups = legacy_decay2_param_groups(
        list(model.parameters()), weight_decay=0.1, model=model, wd_policy=WDPolicy(norms="qk", embeddings=False)
    )
    assert [g["chi_group"] for g in groups] == ["decay", "no_decay"]
    by_param = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    head = model.heads["ef_stack"].head
    for name in ("gate_W", "up_W", "down_W", "down_b"):
        assert by_param[id(getattr(head, name))] == 0.0, name


def test_envelope_group():
    """``envelope_lr``: the envelope globs' parameters in a third, undecayed group at that LR."""
    from chi.trainers.shared.param_groups import is_envelope_param
    from chi.trainers.shared.wd_policy import WDPolicy
    from chi.trainers.toolkit.optim import group_kinds, optimizer_layout_tag
    from tests.conftest import make_tiny_train_model

    model = make_tiny_train_model()
    opt = AdamWDecayMatrixOnly(
        model.parameters(), lr=1e-3, weight_decay=0.1, model=model, wd_policy=WDPolicy(norms="qk"), envelope_lr=2e-3
    )
    assert group_kinds(opt.param_groups) == ["decay", "no_decay", "envelope"]
    assert optimizer_layout_tag(group_kinds(opt.param_groups)) == "decay_nodecay_env"
    env = opt.param_groups[2]
    assert env["lr"] == 2e-3 and env["weight_decay"] == 0.0
    names = {id(p): n for n, p in model.named_parameters()}
    env_names = {names[id(p)] for p in env["params"]}
    assert env_names == {n for n in names.values() if is_envelope_param(n)} and env_names
    # without the hook: two groups, the envelopes in no-decay at the trunk LR
    plain = AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model)
    assert group_kinds(plain.param_groups) == ["decay", "no_decay"]
    assert optimizer_layout_tag(group_kinds(plain.param_groups)) == "decay2"


def test_envelope_lambda_is_mcores_composition():
    """The envelope factor is the step hook's curve, and at the peak steps (hook silent) the value the multi-process trainer keeps."""
    from chi.trainers.shared.param_groups import EnvelopeSchedule, StepCurve
    from chi.trainers.toolkit.optim import build_lr_lambdas

    env = EnvelopeSchedule(
        StepCurve(warmup_iters=10, decay_start_iters=10, decay_end_iters=100, min_lr_ratio=1e-3), 1e-3, 1e-6
    )
    cfg = _opt_cfg(lr=5e-4, min_lr=1e-5, lr_warmup_iters=10, lr_decay_iters=1000, lr_decay_style="cosine")
    decay, no_decay, envelope = build_lr_lambdas(cfg, 1000, ["decay", "no_decay", "envelope"], envelope=env)
    assert envelope(0) == pytest.approx(0.1)  # (step + 1) / warmup
    assert envelope(8) == pytest.approx(0.9)
    assert envelope(9) == pytest.approx(0.9)  # fall-through: the hook is silent at 9 and 10, step 8's write stays
    assert envelope(10) == pytest.approx(
        1.0
    )  # ... and at 10 the multi-process trainer's scheduler value at the envelope peak
    assert envelope(11) < 1.0
    assert envelope(100) == pytest.approx(1e-3)
    assert decay(9) == no_decay(9) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="envelope"):
        build_lr_lambdas(cfg, 1000, ["decay", "envelope"])


def test_resolve_iteration_schedule_converts_samples_by_the_global_batch():
    from chi.trainers.toolkit.optim import resolve_iteration_schedule

    def t_cfg(opt=None, sched=None, gbs=1856):
        base_opt = {
            "lr": 5e-4,
            "lr_warmup_iters": 0,
            "lr_warmup_samples": 0,
            "lr_decay_iters": None,
            "lr_decay_samples": None,
            "lr_warmup_fraction": None,
        }
        base_sched = {"train_iters": None, "train_samples": None}
        return OmegaConf.create(
            {
                "optimizer": {**base_opt, **(opt or {})},
                "schedule": {**base_sched, **(sched or {})},
                "batch": {"global_batch_size": gbs},
            }
        )

    sched_cfg = t_cfg(
        {"lr_warmup_samples": 18_560_000, "lr_decay_samples": 3_712_000_000}, {"train_samples": 3_712_000_000}
    )
    iters, opt = resolve_iteration_schedule(sched_cfg)
    assert (iters, opt.lr_warmup_iters, opt.lr_decay_iters) == (2_000_000, 10_000, 2_000_000)
    assert opt.lr_warmup_samples == 0 and opt.lr_decay_samples is None
    assert sched_cfg.optimizer.lr_warmup_samples == 18_560_000  # the run config is not modified
    # lr_decay_samples unset: the multi-process trainer decays over train_samples
    iters, opt = resolve_iteration_schedule(t_cfg({"lr_warmup_samples": 1856}, {"train_samples": 1856 * 50}))
    assert (iters, opt.lr_warmup_iters, opt.lr_decay_iters) == (50, 1, 50)
    # iteration mode passes through
    iters, opt = resolve_iteration_schedule(t_cfg({"lr_warmup_iters": 7}, {"train_iters": 100}))
    assert (iters, opt.lr_warmup_iters, opt.lr_decay_iters) == (100, 7, None)
    with pytest.raises(ValueError, match="not a multiple"):
        resolve_iteration_schedule(t_cfg({"lr_warmup_samples": 1000}, {"train_samples": 1856 * 50}))
    with pytest.raises(ValueError, match="lr_warmup_iters"):
        resolve_iteration_schedule(t_cfg({"lr_warmup_iters": 5, "lr_decay_samples": 1856}, {"train_iters": 10}))
    with pytest.raises(NotImplementedError, match="lr_warmup_fraction"):
        resolve_iteration_schedule(t_cfg({"lr_warmup_fraction": 0.01}, {"train_iters": 10}))
