# SPDX-License-Identifier: Apache-2.0
"""Errors of the dispersion option."""

from __future__ import annotations


class DispersionUnavailable(RuntimeError):
    """A dispersion add-back was requested but its implementation is not installed."""
