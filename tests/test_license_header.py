# SPDX-License-Identifier: Apache-2.0
"""The header checker: the NVIDIA two-line header or the plain one-line header; the tree passes it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_license_header", _ROOT / "scripts" / "tools" / "check_license_header.py"
)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

_NV = checker.NVIDIA_LINE + "\n"
_LIC = checker.LICENSE_LINE + "\n"


def _write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body)
    return str(p)


def test_plain_header_passes(tmp_path):
    assert checker.check_file(_write(tmp_path, "a.py", _LIC + "x = 1\n")) == []


def test_nvidia_header_passes(tmp_path):
    assert checker.check_file(_write(tmp_path, "a.py", _NV + _LIC + "x = 1\n")) == []


def test_other_nvidia_copyright_line_fails(tmp_path):
    body = "# Copyright (c) 2025 NVIDIA\n" + _LIC
    assert len(checker.check_file(_write(tmp_path, "a.py", body))) == 1


def test_nvidia_line_not_followed_by_license_line_fails(tmp_path):
    assert len(checker.check_file(_write(tmp_path, "a.py", _NV + "x = 1\n" + _LIC))) == 1


def test_docstring_mentioning_the_rule_passes(tmp_path):
    body = _LIC + '"""No NVIDIA copyright line in a plain header."""\n'
    assert checker.check_file(_write(tmp_path, "a.py", body)) == []


def test_missing_license_line_fails(tmp_path):
    assert checker.check_file(_write(tmp_path, "a.yaml", "key: 1\n"))


def test_empty_file_and_other_suffixes_pass(tmp_path):
    assert checker.check_file(_write(tmp_path, "__init__.py", "")) == []
    assert checker.check_file(_write(tmp_path, "a.md", "text\n")) == []


def test_tracked_tree_passes():
    if not (_ROOT / ".git").exists():
        pytest.skip("not a git checkout (a copy of the tree)")
    files = [f for f in checker.tracked_files() if not f.startswith(checker.EXEMPT)]
    problems = [p for f in files for p in checker.check_file(str(_ROOT / f))]
    assert problems == []
