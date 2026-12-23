# SPDX-License-Identifier: Apache-2.0
"""The dispersion add-back option: the keys, the preset -> key table and the typed error. This release ships no implementation
(:mod:`chi.inference.dispersion.provider`)."""

from __future__ import annotations

from .errors import DispersionUnavailable
from .presets import ADDBACK_BY_PRESET, PRESET_KEYS, addback_key_for, resolve_dispersion
from .provider import load_backend, register_backend


__all__ = [
    "ADDBACK_BY_PRESET",
    "PRESET_KEYS",
    "DispersionUnavailable",
    "addback_key_for",
    "load_backend",
    "register_backend",
    "resolve_dispersion",
]
