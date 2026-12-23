# SPDX-License-Identifier: Apache-2.0
"""nvalchemi-toolkit model wrapper over :class:`~chi.inference.potential.ChiPotential`.

:class:`ChiToolkitModel` is a toolkit ``BaseModelMixin`` module: ``model(batch)`` takes the toolkit ``Batch`` the integrators and
optimizers of ``nvalchemi.dynamics`` pass (``FIRE`` / ``FIRE2`` / ``LBFGS`` / ``NVE`` / ``NVTLangevin`` / ``NPT``) and returns
``energy`` ``[B,1]`` (eV), ``forces`` ``[N,3]`` (eV/Angstrom) and, for a stress head, ``stress`` ``[B,3,3]`` (eV/Angstrom^3).
Forces and stress are DIRECT outputs of the model's backward (``direct_derivative_keys``): the toolkit never differentiates
them. Chi is graph-free: it builds its own image lists, so the wrapper declares no neighbor list.

Per-system inputs (all optional): ``charge`` (e), ``spin`` as the spin MULTIPLICITY 2S + 1 (the same convention as
:class:`~chi.inference.ase_calculator.ChiCalculator`; converted to the model's public 2S), and ``dataset_id``, the index of a
dataset in ``sorted(dataset_list)`` (without it every system runs on the served preset's default dataset).

``check_finite`` (default off): every call checks that the positions and cells are finite and raises ``ValueError`` otherwise. It
costs one device reduction and one host read per call: measured +0.15 ms per call on 1000 atoms on a GB300 (+6 % default class,
+4 % high precision), so it is off by default. Turn it on to stop a trajectory that blew up: the model itself does not check, and a
call with a non-finite position returns without an error (in training such an atom left every image list and the predictions stayed
finite).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from nvalchemi.models.base import BaseModelMixin, ModelConfig
from torch import nn

from chi.inference.potential import ChiPotential


__all__ = ["ChiToolkitModel", "batch_to_mapping"]


def _per_system(data, name: str, b: int) -> torch.Tensor | None:
    value = getattr(data, name, None) if name in data else None
    if value is None:
        return None
    return value.reshape(b, -1)[:, 0]


def batch_to_mapping(data, device: torch.device) -> dict[str, torch.Tensor]:
    """A toolkit ``Batch`` as a Chi mapping (``make_spec`` names, multiplicity -> 2S)."""
    b = int(data.num_graphs)
    n = int(data.positions.shape[0])
    out = {
        "atomic_numbers": data.atomic_numbers.reshape(n).to(device, torch.int32),
        "batch_idx": data.batch_idx.reshape(n).to(device, torch.int32),
        "batch_ptr": data.batch_ptr.reshape(b + 1).to(device, torch.int32),
        "positions": data.positions.reshape(n, 3).to(device, torch.float32),
    }
    cell = data["cell"] if "cell" in data else None  # noqa: SIM401 (Batch has no .get)
    pbc = data["pbc"] if "pbc" in data else None  # noqa: SIM401
    out["cell"] = (
        torch.zeros(b, 3, 3, device=device) if cell is None else cell.reshape(b, 3, 3).to(device, torch.float32)
    )
    out["pbc"] = (
        torch.zeros(b, 3, dtype=torch.bool, device=device) if pbc is None else pbc.reshape(b, 3).to(device, torch.bool)
    )
    charge = _per_system(data, "charge", b)
    spin = _per_system(data, "spin", b)
    out["charge"] = (
        torch.zeros(b, dtype=torch.int32, device=device)
        if charge is None
        else torch.round(charge).to(device, torch.int32)
    )
    if spin is None:
        out["spin"] = torch.zeros(b, dtype=torch.int32, device=device)
    else:
        mult = torch.round(spin).to(device, torch.int32)
        if bool((mult < 1).any()):
            raise ValueError("toolkit 'spin' is read as the spin multiplicity (2S + 1 >= 1)")
        out["spin"] = mult - 1
    ds = _per_system(data, "dataset_id", b)
    if ds is not None:
        out["dataset_index"] = ds.to(device, torch.int32)
    return out


class ChiToolkitModel(nn.Module, BaseModelMixin):
    """Toolkit wrapper of one :class:`ChiPotential` (see the module docstring)."""

    def __init__(self, potential: ChiPotential, *, check_finite: bool = False) -> None:
        super().__init__()
        self.potential = potential
        self.check_finite = bool(check_finite)
        self.native = potential.model  # registered: .to() / .parameters() / state_dict see the model
        outputs = set(potential.outputs)
        self.model_config = ModelConfig(
            outputs=frozenset(outputs),
            active_outputs=set(outputs),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            required_inputs=frozenset(),
            optional_inputs=frozenset({"cell", "pbc", "charge", "spin", "dataset_id"}),
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=None,
        )

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return {}

    def compute_embeddings(self, data, **kwargs: Any):
        raise NotImplementedError("Chi serves energy / forces / stress through this wrapper; no embeddings")

    def direct_derivative_keys(self) -> set[str]:
        return {"forces", "stress"} & set(self.potential.outputs)

    def forward(self, data, **kwargs: Any):
        active = [k for k in ("energy", "forces", "stress") if k in self.model_config.active_outputs]
        mapping = batch_to_mapping(data, self.potential.device)
        if self.check_finite and not bool(
            torch.isfinite(mapping["positions"]).all() & torch.isfinite(mapping["cell"]).all()
        ):
            raise ValueError("non-finite positions or cell in the batch (a blown-up trajectory?)")
        res = self.potential.predict(mapping, active)
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k in active:
            v = res[k]
            out[k] = v.to(data.positions.dtype) if k == "forces" else v
        return out
