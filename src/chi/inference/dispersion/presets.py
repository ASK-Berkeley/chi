# SPDX-License-Identifier: Apache-2.0
"""Which dispersion term a served preset needs added back.

Every preset record of the release declares ``dispersion: "none"`` (nothing is added inside the model), so the term a preset was trained
without is named HERE. The table maps the RELEASE's preset names; a preset added later gets no add-back until it is listed.
"""

from __future__ import annotations


__all__ = ["ADDBACK_BY_PRESET", "PRESET_KEYS", "addback_key_for", "resolve_dispersion"]

PRESET_KEYS = ("d3-pbe-zero", "d3-pbe-bj", "d3-rpbe-zero", "d4rev")

ADDBACK_BY_PRESET = {
    "omc": "d3-pbe-zero",  # PBE, D3 with zero damping (two-body)
    "odac": "d3-pbe-bj",  # PBE, D3 with Becke-Johnson damping (two-body)
    "oc25": "d3-rpbe-zero",  # RPBE, D3 with zero damping (two-body)
    "omol_nodisp": "d4rev",  # wB97M without its D4 (wb97m-rev) term; the term depends on the total charge
}


def addback_key_for(preset: str | None) -> str | None:
    """The add-back key of a preset name, or ``None`` (every other preset, and ``None``)."""
    return None if preset is None else ADDBACK_BY_PRESET.get(preset)


def resolve_dispersion(served_preset: str | None, requested: str) -> str | None:
    """The key to add for a call: ``"none"`` -> ``None``; ``"auto"`` -> the served preset's key (``None`` when it has none); one of
    ``PRESET_KEYS`` -> itself. Anything else is a ``ValueError``."""
    if requested == "none":
        return None
    if requested == "auto":
        return addback_key_for(served_preset)
    if requested in PRESET_KEYS:
        return requested
    raise ValueError(f"unknown dispersion {requested!r}; expected 'none', 'auto' or one of {PRESET_KEYS}")
