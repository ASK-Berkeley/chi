# SPDX-License-Identifier: Apache-2.0
"""nvalchemi-toolkit model wrapper over :class:`~chi.inference.potential.ChiPotential`.

:class:`ChiToolkitModel` is a toolkit ``BaseModelMixin`` module: ``model(batch)`` takes the toolkit ``Batch`` the integrators and
optimizers of ``nvalchemi.dynamics`` pass (``FIRE`` / ``FIRE2`` / ``LBFGS`` / ``NVE`` / ``NVTLangevin`` / ``NPT``) and returns
``energy`` ``[B,1]`` (eV), ``forces`` ``[N,3]`` (eV/Angstrom) and, for a stress head, ``stress`` ``[B,3,3]`` (eV/Angstrom^3).
Forces and stress are DIRECT outputs of the model's backward (``direct_derivative_keys``): the toolkit never differentiates
them. Chi is graph-free: it builds its own image lists, so the wrapper declares no neighbor list.

Per-system inputs (all optional): ``charge`` (e), ``spin`` as the spin MULTIPLICITY 2S + 1 (the same convention as
:class:`~chi.inference.ase_calculator.ChiCalculator` and ``SystemInput.multiplicity``; default 1), and ``dataset_id``, the index of a
dataset in ``sorted(dataset_list)`` of the served model (without it every system runs on the served preset's default dataset). A caller
whose batches number the datasets their own way (the chi datapath: ``sorted(data.dataset_order)`` of the run) passes those names as
``dataset_names``: the wrapper translates every ``dataset_id`` by name into the served model's index. A name of ``required_datasets``
(default: every name) the model does not have raises at construction; any other one it lacks raises at the call that carries it.

``check_finite`` (default off): every call checks that the positions and cells are finite and raises ``ValueError`` otherwise. It
costs one device reduction and one host read per call: measured +0.15 ms per call on 1000 atoms on a GB300 (+6 % default class,
+4 % high precision), so it is off by default. Turn it on to stop a trajectory that blew up: the model itself does not check, and a
call with a non-finite position returns without an error (in training such an atom left every image list and the predictions stayed
finite).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import torch
from nvalchemi.models.base import BaseModelMixin, ModelConfig
from torch import nn

from chi.inference.potential import ChiPotential, multiplicity_to_spin


__all__ = ["ChiToolkitModel", "batch_to_mapping", "dataset_index_table"]


def _structure_tensors(data) -> tuple[torch.Tensor | None, ...]:
    """The batch tensors the structure part of the mapping is built from, the cell last (``None`` where the batch has no such field)."""
    optional = tuple(
        getattr(data, name) if name in data else None for name in ("pbc", "charge", "spin", "dataset_id", "cell")
    )
    return (data.atomic_numbers, data.batch_idx, data.batch_ptr, *optional)


def _structure_key(tensors: tuple[torch.Tensor | None, ...]) -> tuple:
    """Host-only fingerprint, no device access: ``(data_ptr, _version, shape)`` per tensor. The cell is fingerprinted by presence and shape
    only: it is copied in on every call. A matching ``data_ptr`` is the same live storage only while the references are held (the model keeps
    them), and an in-place edit bumps ``_version``."""
    key = [None if t is None else (t.data_ptr(), t._version, tuple(t.shape)) for t in tensors[:-1]]
    cell = tensors[-1]
    key.append(None if cell is None else tuple(cell.shape))
    return tuple(key)


def _per_system(data, name: str, b: int) -> torch.Tensor | None:
    value = getattr(data, name, None) if name in data else None
    if value is None:
        return None
    return value.reshape(b, -1)[:, 0]


def dataset_index_table(
    names: Sequence[str], served: Sequence[str], *, required: Sequence[str] | None = None, what: str = "the batches"
) -> torch.Tensor:
    """``[len(names)]`` long: the index in ``served`` (a model's ``sorted(dataset_list)``) of each dataset of ``names`` (the namespace a
    batch's ``dataset_id`` counts in), matched BY NAME; ``-1`` for a name ``served`` lacks. A name of ``required`` (default: all of
    ``names``) that ``served`` lacks raises, naming it."""
    served = list(served)
    need = list(names) if required is None else list(required)
    missing = [str(n) for n in need if n not in served]
    if missing:
        raise ValueError(f"dataset(s) {missing} of {what} are not datasets of the served model; it has {served}")
    return torch.tensor([served.index(n) if n in served else -1 for n in names], dtype=torch.long)


def batch_to_mapping(
    data, device: torch.device, dataset_index_of: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """A toolkit ``Batch`` as a Chi mapping (``make_spec`` names; the multiplicity ``data.spin`` goes through ``multiplicity_to_spin``).
    ``dataset_index_of`` (``[K]``): the served model's dataset index of each batch ``dataset_id`` (``None``: the ids are the model's)."""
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
        out["spin"] = multiplicity_to_spin(torch.ones(b, dtype=torch.int32, device=device))
    else:
        mult = torch.round(spin).to(device, torch.int32)
        if bool((mult < 1).any()):
            raise ValueError("toolkit 'spin' is read as the spin multiplicity (2S + 1 >= 1)")
        out["spin"] = multiplicity_to_spin(mult)
    ds = _per_system(data, "dataset_id", b)
    if ds is not None:
        if dataset_index_of is not None:
            ids = ds.to(device, torch.long)
            if bool(((ids < 0) | (ids >= dataset_index_of.numel())).any()):
                raise ValueError(
                    f"dataset_id outside the {dataset_index_of.numel()} dataset names the wrapper was built with: "
                    f"{sorted(set(ds.reshape(-1).tolist()))}"
                )
            ds = dataset_index_of.to(device)[ids]
            if bool((ds < 0).any()):
                raise ValueError(
                    "a system's dataset is not a dataset of the served model (dataset_id translated by name to -1)"
                )
        out["dataset_index"] = ds.to(device, torch.int32)
    return out


class ChiToolkitModel(nn.Module, BaseModelMixin):
    """Toolkit wrapper of one :class:`ChiPotential` (see the module docstring)."""

    def __init__(
        self,
        potential: ChiPotential,
        *,
        check_finite: bool = False,
        dataset_names: Sequence[str] | None = None,
        required_datasets: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.potential = potential
        self.check_finite = bool(check_finite)
        # the batches' dataset_id namespace (None: the served model's own sorted(dataset_list)) and its translation, built once
        self.dataset_names = None if dataset_names is None else [str(n) for n in dataset_names]
        self.dataset_index_of = None
        if self.dataset_names is not None:
            self.dataset_index_of = dataset_index_table(
                self.dataset_names, potential.dataset_names, required=required_datasets
            )
        self._mapping_cache: tuple | None = (
            None  # (structure key, the batch tensors it pins, the batch device, the mapping)
        )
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

    def raw(self) -> ChiToolkitModel:
        """A wrapper over the same potential that passes ``dataset_id`` through unchanged (the caller numbers the datasets the served
        model's way); shares the weights, builds no copy."""
        return ChiToolkitModel(self.potential, check_finite=self.check_finite)

    def direct_derivative_keys(self) -> set[str]:
        return {"forces", "stress"} & set(self.potential.outputs)

    def _mapping(self, data) -> dict[str, torch.Tensor]:
        """The Chi mapping of ``data``. While the atom count, species, batch index / pointer, periodicity, charge, spin and dataset id of the
        batch are the same tensors with the same values, the SAME mapping tensors are kept and only the positions and the cell are written into
        them: the model binds the caller's tensors, so a new input tensor every step costs a rebuild of the mapping and a restage of its inputs
        (``ChiCalculator`` does the same for ASE). Any change of the fingerprinted tensors builds a fresh mapping. A batch rebuilt every call
        (a new ``Batch`` per step) always takes the fresh path."""
        tensors = _structure_tensors(data)
        key = _structure_key(tensors)
        cache = self._mapping_cache
        if cache is None or cache[0] != key or cache[2] != data.positions.device:
            mapping = batch_to_mapping(data, self.potential.device, self.dataset_index_of)
            self._mapping_cache = (
                key,
                tensors,
                data.positions.device,
                mapping,
            )  # the references pin the fingerprinted storage
            return mapping
        mapping = cache[3]
        n = mapping["positions"].shape[0]
        mapping["positions"].copy_(data.positions.reshape(n, 3))
        if tensors[-1] is not None:
            mapping["cell"].copy_(tensors[-1].reshape(-1, 3, 3))
        return mapping

    def forward(self, data, **kwargs: Any):
        active = [k for k in ("energy", "forces", "stress") if k in self.model_config.active_outputs]
        mapping = self._mapping(data)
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
