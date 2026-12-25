# SPDX-License-Identifier: Apache-2.0
"""The checkpoint modules import in any order in a fresh interpreter: ``chi.trainers.shared.checkpoint_layout`` imports
``chi.trainers.toolkit.hooks._models`` (so the hooks package), and the hooks import the layout module back. The export of an
adapter-only checkpoint (``scripts/export_finetune_variant.py``) reaches the layout module first."""

from __future__ import annotations

import subprocess
import sys

import pytest


pytest.importorskip("nvalchemi")


@pytest.mark.parametrize(
    "module",
    [
        "chi.trainers.shared.checkpoint_layout",
        "chi.trainers.toolkit.hooks",
        "chi.trainers.shared.ckpt_interchange",
        "chi.export.finetune_variant",
    ],
)
def test_cold_import(module):
    code = f"import {module}; from chi.finetune.finetune import load_adapter_weights; print('ok')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]
