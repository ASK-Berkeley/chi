# SPDX-License-Identifier: Apache-2.0
"""``chi.trainers.toolkit.main._apply_finetune`` reports True for a ``fit_refs`` job so ``main`` exits after writing the references."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf


pytest.importorskip("nvalchemi")

from chi.finetune import finetune  # noqa: E402
from chi.trainers.toolkit import main  # noqa: E402


class _Model:
    config = object()


def _ft(**ft):
    return OmegaConf.create({"enabled": True, **ft})


def _stub(monkeypatch):
    monkeypatch.setattr(finetune.FinetuneSettings, "from_cfg", classmethod(lambda cls, cfg: object()))
    monkeypatch.setattr(finetune, "apply_finetune", lambda *a, **k: None)


def test_fit_refs_job_exits(monkeypatch, tmp_path):
    _stub(monkeypatch)
    calls = []
    monkeypatch.setattr(finetune, "fit_element_refs", lambda *a, **k: calls.append(k) or {"d": {"n": 1}})
    assert main._apply_finetune(_Model(), OmegaConf.create({}), _ft(fit_refs={"out": str(tmp_path)}), 0) is True
    assert len(calls) == 1 and calls[0]["out_dir"] == str(tmp_path)


def test_finetune_without_fit_refs_continues(monkeypatch):
    _stub(monkeypatch)
    assert main._apply_finetune(_Model(), OmegaConf.create({}), _ft(), 0) is False
