# SPDX-License-Identifier: Apache-2.0
"""The teacher-label mode allows a student and a served teacher of either precision class: the teacher leaves the process
switches at its own values after its first call, and the student's kernels take their line from the student network. The trainer
logs one line naming both classes (:func:`describe_precision_classes`); nothing is refused, and there is no override key."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from chi.distill import distill
from chi.distill.distill import DistillConfig, describe_precision_classes


def _teacher(high: bool):
    return SimpleNamespace(potential=SimpleNamespace(high_precision=high))


def _student(line: str, *, gradient: bool = True):
    return SimpleNamespace(direct_forces=not gradient, kernel_precision=line)


@pytest.fixture
def fresh_process(monkeypatch):
    """The process line right after the student build and the teacher load in a fresh process: the default bf16."""
    monkeypatch.setattr(distill, "switches_snapshot", lambda: {"kernel_impl": "auto", "kernel_precision": "bf16"})


@pytest.mark.parametrize(
    "line,high,text",
    [
        ("bf16", True, "student default (kernel_precision bf16), teacher high-precision (kernel_precision six_term)"),
        (
            "six_term",
            False,
            "student high-precision (kernel_precision six_term), teacher default (kernel_precision bf16)",
        ),
        (
            "six_term",
            True,
            "student high-precision (kernel_precision six_term), teacher high-precision (kernel_precision six_term)",
        ),
        ("bf16", False, "student default (kernel_precision bf16), teacher default (kernel_precision bf16)"),
    ],
)
def test_every_pair_is_allowed_and_named(fresh_process, line, high, text):
    assert describe_precision_classes(_student(line), _teacher(high)) == f"distillation precision classes: {text}"


def test_a_teacher_without_a_serving_record_is_named_unknown(fresh_process):
    assert describe_precision_classes(_student("bf16"), SimpleNamespace()).endswith(
        "teacher unknown (kernel_precision unknown)"
    )


def _main_source() -> str:
    return (Path(distill.__file__).resolve().parents[1] / "trainers" / "toolkit" / "main.py").read_text()


def test_the_toolkit_trainer_logs_the_classes_and_has_no_override_key():
    src = _main_source()
    assert "allow_switch_mismatch" not in src
    assert "allow_switch_mismatch" not in Path(distill.__file__).read_text()
    assert "logger.info(describe_precision_classes(model.config, teacher))" in src


def test_the_toolkit_trainer_defaults_teacher_high_precision_as_the_config_does():
    defaults = [
        node.args[1].value
        for node in ast.walk(ast.parse(_main_source()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "teacher_high_precision"
        and len(node.args) > 1
    ]
    assert defaults == [DistillConfig.teacher_high_precision]
