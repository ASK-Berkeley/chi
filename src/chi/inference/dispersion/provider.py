# SPDX-License-Identifier: Apache-2.0
"""The dispersion add-back implementation seam. This release ships none: :func:`load_backend` raises :class:`DispersionUnavailable` unless an
implementation was registered with :func:`register_backend`.

A backend provides ``add_back(key, numbers, positions, cell, pbc, charge, *, batch_idx)`` returning ``(energy (B,), forces (N, 3), stress (B, 3, 3))`` in
fp64, eV / eV per Angstrom / eV per Angstrom^3 (tensile positive; a system without a periodic direction gets zero stress); ``key`` is one of
``chi.inference.dispersion.PRESET_KEYS`` and ``charge`` the per-system total charge (read by ``d4rev``).
"""

from __future__ import annotations

from .errors import DispersionUnavailable


__all__ = ["load_backend", "register_backend"]

_BACKEND = None


def register_backend(backend):
    """Make ``backend`` the implementation used by an active add-back (process-wide); ``None`` clears it. Returns the previous one."""
    global _BACKEND
    if backend is not None and not callable(getattr(backend, "add_back", None)):
        raise TypeError(f"a dispersion backend needs an add_back method, got {type(backend).__name__}")
    previous, _BACKEND = _BACKEND, backend
    return previous


def load_backend():
    """The registered backend; :class:`DispersionUnavailable` when there is none."""
    if _BACKEND is None:
        raise DispersionUnavailable("dispersion add-back is not available in this release")
    return _BACKEND
