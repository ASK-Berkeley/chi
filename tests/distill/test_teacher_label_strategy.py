# SPDX-License-Identifier: Apache-2.0
"""The toolkit trainer builds the teacher-label mode's ``DistillationStrategy`` through :func:`teacher_label_strategy`, with the
arguments main passes: the student, the served teacher, the stacked loss, the default signals. The strategy's validation (signal
names, the loss's teacher targets, the teacher's outputs) runs at construction, so a signal it refuses fails here, not at the first
GPU run."""

from __future__ import annotations

import inspect

import torch
from nvalchemi.training import OptimizerConfig

from chi.distill.distill import DISTILL_SIGNALS, EnergyBitsTeacher, teacher_label_strategy
from chi.trainers.toolkit import main as toolkit_main
from chi.trainers.toolkit.losses import build_stacked_loss_fn
from tests.conftest import make_tiny_gradient_heads, make_tiny_train_model, set_seed
from tests.distill.test_teacher_label_inputs import _StubTeacher


def _build(teacher, distill_cfg=None):
    set_seed(0)
    student = make_tiny_train_model(heads=make_tiny_gradient_heads(), direct_forces=False)
    return teacher_label_strategy(
        student,
        teacher,
        optimizer_configs=[OptimizerConfig(optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 1e-4})],
        loss_fn=build_stacked_loss_fn(student),
        distill_cfg=distill_cfg or {},
        device=torch.device("cpu"),
        num_steps=2,
        hooks=[],
    )


def test_the_strategy_builds_with_the_default_signals():
    strategy = _build(_StubTeacher())
    assert strategy.teacher_signals == frozenset(DISTILL_SIGNALS)
    assert set(strategy.teacher_signals) >= {"energy", "forces"}


def test_the_default_signals_are_names_the_strategy_takes():
    # the strategy types teacher_signals as names; energy_bits needs a TeacherSignal spec, which only the scorer takes
    assert "energy_bits" not in DISTILL_SIGNALS
    assert all(isinstance(name, str) for name in DISTILL_SIGNALS)


def test_the_bits_wrapper_also_builds_with_the_default_signals():
    # w22's on-policy teacher subclasses the wrapper; its extra output does not disturb the name-only signal set
    assert _build(EnergyBitsTeacher(_StubTeacher())).teacher_signals == frozenset(DISTILL_SIGNALS)


def test_main_builds_the_teacher_label_strategy_through_the_helper():
    source = inspect.getsource(toolkit_main.main)
    assert "teacher_label_strategy(" in source
    assert "DistillationStrategy(" not in source
