# SPDX-License-Identifier: Apache-2.0
"""One Chi model served through the shared ``make_predictor`` of nvalchemi-models.

:class:`ChiPotential` owns a loaded :class:`~nvalchemi_models.models.chi.ChiModel`, an optional optimized execution, and one
predictor per requested output set. Every front end of this package (the ASE calculator, the toolkit dynamics wrapper, the
relax and MD drivers) calls :meth:`ChiPotential.predict` with a prepared Chi mapping (:func:`systems_to_mapping`), so they
return exactly what ``make_predictor`` returns.

Mapping contract (``nvalchemi_models.models.chi.make_spec``): ``atomic_numbers`` / ``batch_idx`` int32 ``[N]``, ``batch_ptr`` int32
``[B+1]``, ``positions`` float32 ``[N,3]`` (Angstrom), ``cell`` float32 ``[B,3,3]``, ``pbc`` bool ``[B,3]``, and the optional
per-system ``charge`` (e), ``spin`` (2S, the public convention; 0 = singlet) and ``dataset_index`` int32 ``[B]`` (the index of a
dataset in ``sorted(dataset_list)``). Outputs: ``energy`` float64 ``[B,1]`` eV, ``forces`` float32 ``[N,3]`` eV/Angstrom,
``stress`` float32 ``[B,3,3]`` eV/Angstrom^3.

Precision class (``high_precision``; the model package's ``ChiServing.high_precision``). Measured on the small release model, one
GB300, ethanol and a 64-atom Si crystal:

* default class (bf16 numerics, the fast default line): forces of identical calls repeat only to ~1e-3 eV/Angstrom (3.9e-4
  ethanol, 2.8e-3 Si64), and energies are not smooth below a ~1e-2 Angstrom displacement (Si64: ~0.1 eV between geometries
  1e-3 Angstrom apart), so finite differences, relaxation to tight thresholds and energy-conserving MD are out of its reach;
* high precision: forces repeat to ~4e-7 eV/Angstrom and agree with a central finite difference of the energy down to the fp32
  resolution of the energy (~1e-5 eV on -348 eV).

Use ``high_precision=True`` for relaxation, MD and anything that differentiates the energy numerically.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from nvalchemi_models.models.chi import ChiModel
from nvalchemi_models.potentials import PotentialRequest


__all__ = ["ChiPotential", "SystemInput", "systems_to_mapping", "with_precision", "with_serving"]


def with_serving(
    model: ChiModel, *, high_precision: bool | None = None, dense_periodic: str | None = None
) -> ChiModel:
    """``model`` with its serving record's ``high_precision`` and / or ``dense_periodic`` replaced (``None`` keeps a field): the
    same object when nothing changes, else a copy built from its construction record with the same tensors (weights, variants,
    preset).

    ``dense_periodic`` is ``"plain"`` (a periodic system on a dataset with the dense head group, the molecular presets, is
    refused) or ``"image_sum"`` (served by the exact periodic image sum)."""
    update: dict[str, object] = {}
    if high_precision is not None and bool(model.serving.high_precision) != bool(high_precision):
        update["high_precision"] = bool(high_precision)
    if dense_periodic is not None:
        if dense_periodic not in ("plain", "image_sum"):
            raise ValueError(f"dense_periodic must be 'plain' or 'image_sum', got {dense_periodic!r}")
        if model.serving.dense_periodic != dense_periodic:
            update["dense_periodic"] = dense_periodic
    if not update:
        return model
    from nvalchemi_models.models.chi.checkpoint import ChiConstruction

    c = model.export_construction()
    serving = c.serving.model_copy(update={**update, "preset": model.served_preset})
    device = next(model.parameters()).device
    out = ChiModel.from_construction(ChiConstruction(model=c.model, serving=serving), device=device)
    out.load_state_dict(model.state_dict())
    return out.eval()


def _dense_periodic(model: ChiModel) -> str:
    """The dense periodic mode a model serves: its serving record's, else its construction record's (``plain`` by default)."""
    return model.serving.dense_periodic or getattr(model.potential.config, "dense_periodic", None) or "plain"


def with_precision(model: ChiModel, high_precision: bool) -> ChiModel:
    """``model`` in the requested precision class (:func:`with_serving`)."""
    return with_serving(model, high_precision=high_precision)


@dataclass(frozen=True)
class SystemInput:
    """One structure in the units of the Chi mapping.

    ``spin`` is 2S (0 = singlet, 1 = doublet, ...). ``dataset`` is a dataset name of the model, or ``None`` for the model's default.
    """

    atomic_numbers: torch.Tensor  # [n] int
    positions: torch.Tensor  # [n, 3] Angstrom
    cell: torch.Tensor  # [3, 3] Angstrom (any value on a non-periodic axis)
    pbc: torch.Tensor  # [3] bool
    charge: int = 0
    spin: int = 0
    dataset: str | None = None


def systems_to_mapping(
    systems: Sequence[SystemInput], dataset_names: Sequence[str], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Pack structures into one Chi mapping (``dataset_index`` only when some system names a dataset)."""
    if not systems:
        raise ValueError("at least one system is required")
    device = torch.device(device)
    # the model does not check: a call with a non-finite position or cell would return an answer without an error
    for i, s in enumerate(systems):
        if not bool(torch.isfinite(s.positions).all()) or not bool(torch.isfinite(s.cell).all()):
            what = "position" if not bool(torch.isfinite(s.positions).all()) else "cell"
            raise ValueError(f"system {i} has a non-finite {what}")
    counts = [int(s.atomic_numbers.numel()) for s in systems]
    ptr = torch.zeros(len(systems) + 1, dtype=torch.int32)
    ptr[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int32), 0)
    out = {
        "atomic_numbers": torch.cat([s.atomic_numbers.reshape(-1) for s in systems]).to(device, torch.int32),
        "batch_idx": torch.repeat_interleave(torch.arange(len(systems), dtype=torch.int32), torch.tensor(counts)).to(
            device
        ),
        "batch_ptr": ptr.to(device),
        "positions": torch.cat([s.positions.reshape(-1, 3) for s in systems]).to(device, torch.float32),
        "cell": torch.stack([s.cell.reshape(3, 3) for s in systems]).to(device, torch.float32),
        "pbc": torch.stack([s.pbc.reshape(3) for s in systems]).to(device, torch.bool),
        "charge": torch.tensor([int(s.charge) for s in systems], dtype=torch.int32, device=device),
        "spin": torch.tensor([int(s.spin) for s in systems], dtype=torch.int32, device=device),
    }
    if any(s.dataset is not None for s in systems):
        names = list(dataset_names)
        missing = sorted({s.dataset for s in systems if s.dataset is not None and s.dataset not in names})
        if missing:
            raise ValueError(f"unknown dataset(s) {missing}; the model has {names}")
        if any(s.dataset is None for s in systems):
            raise ValueError("name a dataset for every system of a batch, or for none")
        out["dataset_index"] = torch.tensor(
            [names.index(s.dataset) for s in systems], dtype=torch.int32, device=device
        )
    return out


class ChiPotential:
    """A loaded Chi model and its predictors.

    Args:
        model: A :class:`ChiModel` (moved to ``device`` by the caller or by :meth:`from_checkpoint`); its ``serving`` record sets
            the precision class (:func:`with_precision` switches it).
        optimized: Serve through ``prepare_execution(model, mode="optimized")`` (the CuTe kernels of the device; raises on a device
            without them). ``False`` serves the canonical torch path of the class.
        dispersion: ``"none"`` (default: the model's own output, untouched), ``"auto"`` (add the term the SERVED preset was trained without,
            ``chi.inference.dispersion.ADDBACK_BY_PRESET``; none for a preset without one; resolved at every call, so :meth:`select_preset` is followed)
            or one of ``chi.inference.dispersion.PRESET_KEYS``. An active add-back adds energy, forces and (when requested) stress in fp64 to the
            predictor's outputs (new tensors), reading the mapping's ``charge`` for D4. The backend is looked up at the first active call;
            :class:`~chi.inference.dispersion.DispersionUnavailable` is raised there when this release has none.
    """

    def __init__(self, model: ChiModel, *, optimized: bool = True, dispersion: str = "none") -> None:
        if dispersion != "none":  # the default never imports the package
            from chi.inference.dispersion import resolve_dispersion

            resolve_dispersion(None, dispersion)  # an unknown value raises ValueError here
        self.dispersion = dispersion
        self._addback = None
        self.model = model.eval()
        self.optimized = bool(optimized)
        if self.optimized and not self.high_precision and _dense_periodic(self.model) == "image_sum":
            # the optimized default-class image-sum route of the model package returns wrong forces (energies agree)
            raise ValueError(
                'dense_periodic="image_sum" is not served by the optimized default class: use high_precision=True or '
                "optimized=False"
            )
        self._execution = None
        if self.optimized:
            from nvalchemi_models.execution import prepare_execution

            self._execution = prepare_execution(self.model, mode="optimized")
        self._predictors: dict[frozenset[str], object] = {}

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cuda",
        preset: str | None = None,
        optimized: bool = True,
        high_precision: bool | None = None,
        dense_periodic: str | None = None,
        dispersion: str = "none",
    ) -> ChiPotential:
        """Load a native checkpoint. ``high_precision`` picks the precision class; ``dense_periodic="image_sum"`` serves periodic
        systems on the molecular presets (``"plain"`` refuses them) with ``high_precision=True`` or ``optimized=False``. ``None``
        keeps the file's serving record."""
        model = ChiModel.from_checkpoint(path, device=torch.device(device), preset=preset)
        model = with_serving(model, high_precision=high_precision, dense_periodic=dense_periodic)
        return cls(model, optimized=optimized, dispersion=dispersion)

    @property
    def high_precision(self) -> bool:
        return bool(self.model.serving.high_precision)

    @property
    def dense_periodic(self) -> str | None:
        """The serving record's ``dense_periodic`` (``None``: the model record's, ``plain`` for the release files)."""
        return self.model.serving.dense_periodic

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dataset_names(self) -> list[str]:
        """The dataset namespace of ``dataset_index``: ``sorted(dataset_list)``."""
        return sorted(set(self.model.potential.config.dataset_list))

    @property
    def outputs(self) -> frozenset[str]:
        """The outputs this model declares (``energy``, ``forces`` and, for a stress head, ``stress``)."""
        return frozenset(self.model.spec.outputs)

    def select_preset(self, name: str) -> None:
        """Serve a preset of the release (or a member dataset name of a base preset) from the next call on."""
        self.model.select_preset(name)
        self._predictors.clear()
        if self.optimized:
            from nvalchemi_models.execution import prepare_execution

            self._execution = prepare_execution(self.model, mode="optimized")

    def predict(
        self, mapping: Mapping[str, torch.Tensor], outputs: Iterable[str] = ("energy", "forces")
    ) -> dict[str, torch.Tensor]:
        """``make_predictor`` outputs (detached) for one prepared Chi mapping."""
        request = PotentialRequest(tuple(outputs))
        key = request.outputs
        unknown = key - self.outputs
        if unknown:
            raise ValueError(
                f"outputs {sorted(unknown)} are not served by this model (it serves {sorted(self.outputs)})"
            )
        predictor = self._predictors.get(key)
        if predictor is None:
            from nvalchemi_models.runners import make_predictor

            predictor = make_predictor(self._execution if self.optimized else self.model, mapping, request)
            self._predictors[key] = predictor
        out = dict(predictor(mapping))
        if self.dispersion != "none":
            out = self._add_dispersion(out, mapping)
        return out

    def _add_dispersion(
        self, out: dict[str, torch.Tensor], mapping: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """``out`` plus the dispersion term of the served preset, as new tensors (the predictor's buffers are never written)."""
        from chi.inference.dispersion import load_backend, resolve_dispersion

        key = resolve_dispersion(self.model.served_preset, self.dispersion)
        if key is None:
            return out
        if self._addback is None:
            self._addback = load_backend()
        e, f, s = self._addback.add_back(
            key,
            mapping["atomic_numbers"],
            mapping["positions"],
            mapping["cell"],
            mapping["pbc"],
            mapping.get("charge"),
            batch_idx=mapping["batch_idx"],
        )
        out = dict(out)
        out["energy"] = out["energy"] + e.to(out["energy"].device, torch.float64).reshape(out["energy"].shape)
        if "forces" in out:
            out["forces"] = out["forces"] + f.to(out["forces"].device, out["forces"].dtype)
        if "stress" in out:
            out["stress"] = out["stress"] + s.to(out["stress"].device, out["stress"].dtype)
        return out
