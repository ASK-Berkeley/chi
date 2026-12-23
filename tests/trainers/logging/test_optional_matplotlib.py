# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""matplotlib is optional: without it the figure loggers skip and never touch the writer."""

from __future__ import annotations

import importlib.util

from chi.trainers.logging import eval_diagnostics, media


class _Writer:
    def __init__(self):
        self.calls = []

    def log(self, payload, step):
        self.calls.append((payload, step))


def _hide_matplotlib(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda n, *a, **k: None if n == "matplotlib" else real(n, *a, **k)
    )


def test_matplotlib_available_false_when_missing(monkeypatch):
    _hide_matplotlib(monkeypatch)
    assert eval_diagnostics.matplotlib_available() is False


def test_figure_loggers_skip_without_matplotlib(monkeypatch):
    _hide_matplotlib(monkeypatch)
    w = _Writer()
    media.log_cutoff_figure(w, 1, [(0, 6.0)], [(0, 1.0)], [(0, 1.0)], 6.0)
    eval_diagnostics._log_net_force_bar({"lot": 0.1}, w, 1)
    assert w.calls == []
