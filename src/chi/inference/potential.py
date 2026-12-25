# SPDX-License-Identifier: Apache-2.0
"""One Chi model served through the shared ``make_predictor`` of nvalchemi-models.

:class:`ChiPotential` owns a loaded :class:`~nvalchemi_models.models.chi.ChiModel`, an optional CuTe execution, and one
predictor per requested output set. Every front end of this package (the ASE calculator, the toolkit dynamics wrapper, the
relax and MD drivers) calls :meth:`ChiPotential.predict` with a prepared Chi mapping (:func:`systems_to_mapping`), so they
return exactly what ``make_predictor`` returns.

Mapping contract (``nvalchemi_models.models.chi.make_spec``): ``atomic_numbers`` / ``batch_idx`` int32 ``[N]``, ``batch_ptr`` int32
``[B+1]``, ``positions`` float32 ``[N,3]`` (Angstrom), ``cell`` float32 ``[B,3,3]``, ``pbc`` bool ``[B,3]``, and the optional
per-system ``charge`` (e), ``spin`` (2S, the model's public convention; 0 = singlet; chi's front ends take the multiplicity 2S + 1 and convert it in :func:`multiplicity_to_spin`) and ``dataset_index`` int32 ``[B]`` (the index of a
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

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from nvalchemi_models.models.chi import ChiModel
from nvalchemi_models.potentials import PotentialRequest


log = logging.getLogger(__name__)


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


def with_precision(model: ChiModel, high_precision: bool) -> ChiModel:
    """``model`` in the requested precision class (:func:`with_serving`)."""
    return with_serving(model, high_precision=high_precision)


@dataclass(frozen=True)
class SystemInput:
    """One structure in the units of the Chi mapping.

    ``multiplicity`` is the spin multiplicity 2S + 1 (1 = singlet, 2 = doublet, ...), an integer >= 1, the same convention as
    ``atoms.info["spin"]`` and the toolkit ``data.spin``. ``dataset`` is a dataset name of the model, or ``None`` for the model's default.
    """

    atomic_numbers: torch.Tensor  # [n] int
    positions: torch.Tensor  # [n, 3] Angstrom
    cell: torch.Tensor  # [3, 3] Angstrom (any value on a non-periodic axis)
    pbc: torch.Tensor  # [3] bool
    charge: int = 0
    multiplicity: int = 1
    dataset: str | None = None

    def __post_init__(self) -> None:
        check_multiplicity(self.multiplicity)


def check_multiplicity(m) -> int:
    """``m`` as an int, or ``ValueError`` unless it is an integer >= 1 (the spin multiplicity 2S + 1)."""
    if isinstance(m, bool) or int(m) != m or m < 1:
        raise ValueError(f"spin multiplicity (2S + 1) must be an integer >= 1, got {m!r}")
    return int(m)


def multiplicity_to_spin(m):
    """The model's public ``spin`` (2S) of a multiplicity (2S + 1; int or tensor). The one place chi converts."""
    return m - 1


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
        "spin": torch.tensor(
            [multiplicity_to_spin(s.multiplicity) for s in systems], dtype=torch.int32, device=device
        ),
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


BACKENDS = ("cute", "torch")


def _slice_mapping(mapping: Mapping[str, torch.Tensor], ptr: list[int], i: int, j: int) -> dict[str, torch.Tensor]:
    """The systems ``[i, j)`` of a mapping as a mapping."""
    a, b = ptr[i], ptr[j]
    out = {
        "atomic_numbers": mapping["atomic_numbers"][a:b],
        "positions": mapping["positions"][a:b],
        "batch_idx": mapping["batch_idx"][a:b] - i,
        "batch_ptr": mapping["batch_ptr"][i : j + 1] - a,
    }
    for k in ("cell", "pbc", "charge", "spin", "dataset_index"):
        if k in mapping:
            out[k] = mapping[k][i:j]
    return out


def _without_frames(e: BaseException) -> BaseException:
    """``e`` with the tracebacks of its whole cause / context chain dropped: the frames of a failed call hold the tensors it allocated
    (its arena), which must be freed before the call is retried."""
    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cur.__traceback__ = None
        cur = cur.__cause__ or cur.__context__
    return e


class ChiPotential:
    """A loaded Chi model and its predictors.

    Args:
        model: A :class:`ChiModel` (moved to ``device`` by the caller or by :meth:`from_checkpoint`); its ``serving`` record sets
            the precision class (:func:`with_precision` switches it).
        backend: ``"cute"`` (default) serves through ``prepare_execution(model, mode="optimized")`` (the CuTe kernels of the device;
            raises on a device without them). ``"torch"`` serves the canonical torch path of the class (any device).
        dispersion: ``"none"`` (default: the model's own output, untouched), ``"auto"`` (add the term the SERVED preset was trained without,
            ``chi.inference.dispersion.ADDBACK_BY_PRESET``; none for a preset without one; resolved at every call, so :meth:`select_preset` is followed)
            or one of ``chi.inference.dispersion.PRESET_KEYS``. An active add-back adds energy, forces and (when requested) stress in fp64 to the
            predictor's outputs (new tensors), reading the mapping's ``charge`` for D4. The backend is looked up at the first active call;
            :class:`~chi.inference.dispersion.DispersionUnavailable` is raised there when this release has none.
    """

    dataset: str | None = None  # the dataset of a mapping without dataset_index (None: the served preset's)

    def __init__(
        self, model: ChiModel, *, backend: str = "cute", dispersion: str = "none", dataset: str | None = None
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be 'cute' or 'torch', got {backend!r}")
        if dispersion != "none":  # the default never imports the package
            from chi.inference.dispersion import resolve_dispersion

            resolve_dispersion(None, dispersion)  # an unknown value raises ValueError here
        self.dispersion = dispersion
        self._addback = None
        self.model = model.eval()
        self.backend = backend
        if dataset is not None and dataset not in self.dataset_names:
            raise ValueError(f"unknown dataset {dataset!r}; the model has {self.dataset_names}")
        self.dataset = dataset
        if backend == "cute" and self.device.type != "cuda":
            raise ValueError(
                f"backend='cute' requires a CUDA device, the model is on {self.device}; use backend='torch' to serve it"
            )
        self._execution = None
        if self.backend == "cute":
            from nvalchemi_models.execution import prepare_execution

            self._execution = prepare_execution(self.model, mode="optimized")
        self._predictors: dict[frozenset[str], object] = {}
        self._large = None

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cuda",
        preset: str | None = None,
        backend: str = "cute",
        high_precision: bool | None = None,
        dense_periodic: str | None = None,
        dispersion: str = "none",
        dataset: str | None = None,
    ) -> ChiPotential:
        """Load a native checkpoint. ``high_precision`` picks the precision class; ``dense_periodic="image_sum"`` serves periodic
        systems on the molecular presets (``"plain"`` refuses them). ``None`` keeps the file's serving record. ``dataset``: the
        dataset of every system that names none, for a file without presets serving several datasets (it has no default: such a
        call raises ``PresetError`` naming the datasets)."""
        model = ChiModel.from_checkpoint(path, device=torch.device(device), preset=preset)
        model = with_serving(model, high_precision=high_precision, dense_periodic=dense_periodic)
        return cls(model, backend=backend, dispersion=dispersion, dataset=dataset)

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
        self.__dict__.pop("_memory_routed", None)
        if self.backend == "cute":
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
        if self.dataset is not None and "dataset_index" not in mapping:
            b = int(mapping["batch_ptr"].numel()) - 1
            ids = torch.full(
                (b,), self.dataset_names.index(self.dataset), dtype=torch.int32, device=mapping["batch_ptr"].device
            )
            mapping = {**mapping, "dataset_index": ids}
        counts = self._system_counts(mapping["batch_ptr"])
        limit = self._single_call_limit()
        # a system above the limit, or (on the GPU backend) systems that together pack above it, which the single call's envelope refuses
        if max(counts) > limit or (self.backend == "cute" and sum(counts) > limit):
            return self._predict_large(mapping, tuple(request.outputs), list(counts))
        routed = self.__dict__.setdefault(
            "_memory_routed", set()
        )  # system sizes the single call refused for memory (cleared by release_memory)
        if tuple(counts) in routed:
            return self._predict_large(mapping, tuple(request.outputs), list(counts), force_domain=True)
        refusal = self._try_single(mapping, request)
        if not isinstance(refusal, Exception):
            return refusal
        code = getattr(refusal, "code", None) or type(refusal).__name__
        del refusal  # nothing of the failed call may stay referenced while the memory is released and the call retried
        return self._after_memory_refusal(mapping, request, tuple(counts), code)

    @staticmethod
    def _read_counts(ptr: torch.Tensor) -> tuple[int, ...]:
        """The atoms of every system from the batch pointer: a device read (one host sync)."""
        return tuple((ptr[1:] - ptr[:-1]).tolist())

    def _system_counts(self, ptr: torch.Tensor) -> tuple[int, ...]:
        """``_read_counts`` of ``ptr``, read again only when it is not the tensor of the last call or its version changed. A mapping kept
        across calls (``ChiToolkitModel``, ``ChiCalculator``) then makes no device read here; a new pointer tensor, an in-place write to it
        (the version) or a resize re-reads. The cache holds the tensor, so its identity cannot be reused by another."""
        last = self.__dict__.get("_counts_cache")
        key = (ptr._version, tuple(ptr.shape))
        if last is not None and last[0] is ptr and last[1] == key:
            return last[2]
        counts = self._read_counts(ptr)
        self.__dict__["_counts_cache"] = (ptr, key, counts)
        return counts

    def _try_single(self, mapping, request: PotentialRequest):
        """The single call's outputs, or (cute backend) the exception of a refusal for lack of device memory with its traceback dropped:
        the frames of a failed call hold its tensors, and the caller frees memory and retries after this handler has exited."""
        try:
            return self._predict_single(mapping, request)
        except Exception as e:
            from chi.inference.large_system import is_memory_refusal

            if self.backend != "cute" or not is_memory_refusal(e):
                raise
            return _without_frames(e)

    def _after_memory_refusal(self, mapping, request: PotentialRequest, counts: tuple[int, ...], first_code: str):
        """The single call ran out of device memory for a system within its atom limit. The runtime keeps the plans, graphs and arenas of
        the last few sizes it served and only partly evicts them for a new one, so a size that fits in a fresh process can be refused:
        (1) release every cached plan and retry the single call once (a fresh plan of this size); (2) if that is refused for memory too,
        the large-system route, which needs less memory per atom; (3) if that refuses as well, the second single-call refusal."""
        log.info(
            "single-call route refused %d atoms (%s): releasing the cached plans and retrying once",
            sum(counts),
            first_code,
        )
        self._release_single_call()
        second = self._try_single(mapping, request)
        if not isinstance(second, Exception):
            return second
        log.info(
            "single-call route refused %d atoms again (%s): retrying through the large-system route",
            sum(counts),
            getattr(second, "code", None) or type(second).__name__,
        )
        try:
            out = self._predict_large(mapping, tuple(request.outputs), list(counts), force_domain=True)
        except Exception as large:
            raise second from large  # the single call's own typed refusal is the one the user sees
        self.__dict__.setdefault("_memory_routed", set()).add(
            tuple(counts)
        )  # the next call of this size goes straight to the large route
        return out

    @staticmethod
    def _single_call_limit() -> int:
        from chi.inference.large_system import SINGLE_CALL_MAX_ATOMS

        return SINGLE_CALL_MAX_ATOMS

    def release_memory(self) -> None:
        """Free the device memory the model keeps between calls: the cached plans, CUDA graphs and workspaces of the sizes served so far and
        the large-system predictor and the process group it created (call this before initialising ``torch.distributed`` yourself in a
        process that served a large system). The weights stay; the next call plans again (seconds, and its first calls capture the graph again).
        For a long-lived process that serves systems of many sizes."""
        import gc

        if self._large is not None:
            self._large.release()  # the process group the large-system route created, if any
        self._large = None
        self.__dict__.pop("_memory_routed", None)  # the single call is tried again for every size
        self._release_single_call()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _release_single_call(self) -> None:
        """Drop the single call's execution (weight packs) and predictors; the next small call prepares them again."""
        self._predictors.clear()
        self._execution = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _predict_single(
        self, mapping: Mapping[str, torch.Tensor], request: PotentialRequest, *, dispersion: bool = True
    ) -> dict[str, torch.Tensor]:
        if self.backend == "cute" and self._execution is None:
            from nvalchemi_models.execution import prepare_execution

            self._execution = prepare_execution(self.model, mode="optimized")
        key = request.outputs
        predictor = self._predictors.get(key)
        if predictor is None:
            from nvalchemi_models.runners import make_predictor

            predictor = make_predictor(self._execution if self.backend == "cute" else self.model, mapping, request)
            self._predictors[key] = predictor
        out = dict(predictor(mapping))
        if dispersion and self.dispersion != "none":
            out = self._add_dispersion(out, mapping)
        return out

    def _predict_large(
        self, mapping: Mapping[str, torch.Tensor], outputs, counts: list[int], *, force_domain: bool = False
    ) -> dict[str, torch.Tensor]:
        """A mapping with a system above the single-call limit: each system on its own (systems under the limit, packed in
        runs of at most the limit, through the ordinary predictor; the large ones through the domain-decomposed predictor),
        the outputs put back in the mapping's order, then the dispersion add-back on the whole mapping."""
        from chi.inference.large_system import SINGLE_CALL_MAX_ATOMS, LargeSystemRefused, LargeSystemServer

        if self.backend != "cute":
            raise LargeSystemRefused(
                f"a system of {max(counts):,} atoms is above the {SINGLE_CALL_MAX_ATOMS:,}-atom limit of the torch backend; "
                "use backend='cute' on a CUDA device",
                code="no_gpu_backend",
            )
        outputs = tuple(outputs)
        want_stress = "stress" in outputs
        if self._large is None:
            self._large = LargeSystemServer(self)
        ptr = mapping["batch_ptr"].tolist()
        nb = len(counts)
        energies: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        forces: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        stresses: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        i = 0
        while i < nb:
            if force_domain or counts[i] > SINGLE_CALL_MAX_ATOMS:  # force_domain: the single call refused on memory
                a, b = ptr[i], ptr[i + 1]
                z = mapping["atomic_numbers"][a:b]
                e, f, s = self._large.predict_system(
                    mapping["positions"][a:b], z, mapping["cell"][i], mapping["pbc"][i],
                    mapping["dataset_index"][i] if "dataset_index" in mapping else None,
                    mapping["charge"][i] if "charge" in mapping else None,
                    mapping["spin"][i] if "spin" in mapping else None,
                    want_stress=want_stress,
                )  # fmt: skip
                energies[i], forces[i], stresses[i] = e.reshape(1), f, s
                i += 1
                continue
            j, total = i, 0
            while j < nb and counts[j] <= SINGLE_CALL_MAX_ATOMS and total + counts[j] <= SINGLE_CALL_MAX_ATOMS:
                total += counts[j]
                j += 1
            sub = _slice_mapping(mapping, ptr, i, j)
            out = self._predict_single(sub, PotentialRequest(outputs), dispersion=False)
            sp = [ptr[k] - ptr[i] for k in range(i, j + 1)]
            for k in range(i, j):
                energies[k] = out["energy"].reshape(-1)[k - i].reshape(1)
                forces[k] = out["forces"][sp[k - i] : sp[k - i + 1]]
                if want_stress:
                    stresses[k] = out["stress"][k - i]
            i = j
        res = {"energy": torch.cat(energies).reshape(nb, 1), "forces": torch.cat(forces)}
        if want_stress:
            res["stress"] = torch.stack(stresses).to(res["forces"].dtype)
        if self.dispersion != "none":
            res = self._add_dispersion(res, mapping)
        return res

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
