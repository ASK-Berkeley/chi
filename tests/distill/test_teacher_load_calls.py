# SPDX-License-Identifier: Apache-2.0
"""Every ``ChiTeacherProvider.from_checkpoint(...)`` call in ``src/chi`` binds to the method's signature, and every
``cfg.<field>`` it passes is a ``DistillConfig`` field.

The Megatron trainer's call sits in a module that needs Megatron and torchrun to import, so the calls are read from the source.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path

import pytest

from chi.distill.distill import ChiTeacherProvider, DistillConfig


SRC = Path(__file__).resolve().parents[2] / "src" / "chi"


def _calls():
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_checkpoint"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "ChiTeacherProvider"
            ):
                yield f"{path.relative_to(SRC.parent)}:{node.lineno}", node


CALLS = list(_calls())


def test_the_megatron_and_toolkit_calls_are_found():
    files = {site.split(":")[0] for site, _ in CALLS}
    assert "chi/trainers/mcore/pretrain.py" in files
    assert "chi/distill/distill.py" in files


@pytest.mark.parametrize("site,call", CALLS, ids=[site for site, _ in CALLS])
def test_teacher_load_call_binds_to_the_signature(site, call):
    sig = inspect.signature(ChiTeacherProvider.from_checkpoint)
    sig.bind(*(None for _ in call.args), **{kw.arg: None for kw in call.keywords})
    fields = {f.name for f in dataclasses.fields(DistillConfig)}
    for node in ast.walk(call):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "cfg":
            assert node.attr in fields, f"{site}: cfg.{node.attr} is not a DistillConfig field"
