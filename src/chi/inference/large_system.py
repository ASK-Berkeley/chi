# SPDX-License-Identifier: Apache-2.0
"""Systems above the single-call limit, served from the same ``ChiPotential.predict`` call.

A mapping with a system of more than ``SINGLE_CALL_MAX_ATOMS`` atoms goes through the domain-decomposed predictor of
nvalchemi-models on one rank (``DomainPredictor.predict_all``: atoms in the caller's order, forces back in the caller's
order). Smaller systems of the same mapping go through the ordinary predictor. Nothing here is a user option.

How a model runs at a given size (measured on one GB300, 277 GiB; high-precision class, Cu and water, chunk 16384):
:data:`MEMORY_TABLE` holds, per model (hidden size, layers), the peak GPU memory in GiB per million atoms of each way of
running the gradient step, and the pinned host memory of the slowest one. The cheapest way whose predicted peak is below
``GPU_FRACTION`` of the free device memory is taken; when none fits, :class:`LargeSystemRefused` says the size, the model
and the remedies.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from chi.inference.potential import ChiPotential


__all__ = [
    "LargeSystemRefused",
    "MEMORY_TABLE",
    "SINGLE_CALL_MAX_ATOMS",
    "LargeSystemServer",
    "MEMORY_REFUSAL_CODES",
    "is_gradient",
    "is_memory_refusal",
    "chunk_rows",
    "plan_route",
]

GPU_FRACTION = 0.9
HOST_FRACTION = 0.85
CHUNK = 16384  # rows per layer chunk of the gradient step: the size every memory row below was measured at
CHUNK_FAST = 65536  # the larger chunk, used where the memory budget has room for its extra workspace (``chunk_rows``)


def _single_call_limit() -> int:
    from nvalchemi_models.models.chi.domain_decomposition import SINGLE_CALL_MAX_ATOMS as n

    return int(n)


SINGLE_CALL_MAX_ATOMS = _single_call_limit()


@dataclass(frozen=True)
class MemoryRow:
    """GiB per million atoms. ``plain`` / ``lean`` / ``spill`` are the gradient step's three ways (all activations kept on the
    GPU; every second layer kept, owned atoms only; the kept layers in pinned host memory); ``host`` is the pinned host
    GiB per million atoms of ``spill``. A direct-head model has only ``plain`` (its forward holds no saved state)."""

    plain: float
    lean: float | None = None
    spill: float | None = None
    host: float | None = None


# Keys: (hidden_size, num_hidden_layers) of the shipped models. The slopes are the peak allocation of the largest point measured
# for each way divided by its atom count, rounded up: small systems are over-predicted, never under-predicted.
MEMORY_TABLE: dict[tuple[int, int], MemoryRow] = {
    (768, 6): MemoryRow(plain=30.0, lean=23.0),  # 50m conservative: 10M atoms measured with `lean`; no spill point
    (1024, 8): MemoryRow(plain=46.0, lean=25.0, spill=13.0, host=16.0),  # 150m conservative; direct: not shipped
    (1280, 12): MemoryRow(plain=84.0, lean=52.0, spill=17.0, host=29.0),  # 500m conservative
    (2048, 20): MemoryRow(plain=228.0, lean=122.0, spill=27.0, host=77.0),  # 1.5b conservative
}
# The direct 1.5b model: 20M atoms measured with no memory way (peak 254 GiB water, 221 GiB Cu).
DIRECT_ROWS: dict[tuple[int, int], MemoryRow] = {(2048, 20): MemoryRow(plain=13.0)}


# Extra peak GiB of a ``CHUNK_FAST`` chunk over a ``CHUNK`` chunk, constant in the atom count (measured at 196,608 and 786,432 atoms, water
# droplet, plain way): the larger of the two precision classes, rounded up.
CHUNK_WORKSPACE_GIB: dict[tuple[int, int], float] = {
    (768, 6): 17.0,  # 50m: +13.7 default / +16.3 high_precision
    (1024, 8): 19.0,  # 150m: +15.5 / +18.6
    (1280, 12): 29.0,  # 500m: +23.5 / +28.4
    (2048, 20): 46.0,  # 1.5b: +37.9 / +45.5
}


class LargeSystemRefused(ValueError):
    """The system is above the single-call limit and cannot be served here. ``code``: ``too_large`` (does not fit this device
    with any way of running the model), ``no_gpu_backend`` (``backend='torch'`` or a CPU device), ``unsupported_model`` (no
    memory row for this model), ``process_group`` (a multi-rank process group is initialised; the message says to call from a single process or use examples/dd.py),
    ``periodic_molecular`` (a periodic system on a molecular preset, not served at this size), ``open_cell_materials`` (a non-periodic or partly
    periodic system on a materials preset, not served at this size); for these two the package's exception is the ``__cause__``."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


# The single-call route's refusals for lack of device memory (``RuntimeRefused.code`` of the package): the system is within the atom limit
# but its plan, a kernel workspace or its CUDA graph does not fit. The domain route needs less memory per atom.
MEMORY_REFUSAL_CODES = frozenset({"arena_capacity", "stage_oom", "graph_capture_failed", "memory_budget"})


def is_memory_refusal(e: BaseException) -> bool:
    """True when ``e`` is the single-call route running out of device memory (a typed refusal of ``MEMORY_REFUSAL_CODES`` or a CUDA OOM)."""
    return getattr(e, "code", None) in MEMORY_REFUSAL_CODES or isinstance(e, torch.OutOfMemoryError)


def is_gradient(model) -> bool:
    """True when the model's forces are the gradient of its energy (a conservative model), False for a direct-force model."""
    heads = dict(model.potential.config.heads or {})
    return "gradient" in str(dict(next(iter(heads.values())))["kind"])


def domain_call_args(dataset_index, default_dataset_id, charge, spin, device, dataset_names=None):
    """The ``dataset_id`` / ``charge`` / ``multiplicity`` arguments of ``DomainPredictor.predict_all`` for one system of a Chi mapping.

    The mapping's ``spin`` is the public 2S (0 = singlet, 1 = doublet, 2 = triplet; chi's front ends take the multiplicity 2S + 1 and
    ``multiplicity_to_spin`` converts it once into the mapping); the domain route takes the spin MULTIPLICITY 2S + 1 as ``multiplicity=``
    (a ``spin=`` is refused there), so ``spin + 1`` is passed. This is the only place the large-system path converts. ``dataset_index`` is the mapping's
    (``None``: the dataset of the served preset, ``default_dataset_id``). Neither: a file without presets; one serving several datasets
    (``dataset_names``) has no default and raises ``PresetError`` naming them, as the single call does."""
    if dataset_index is None and default_dataset_id is None and dataset_names is not None:
        from nvalchemi_models.models.chi._presets import require_named_dataset

        require_named_dataset(dataset_names)
    ds = (
        dataset_index.reshape(1).long()
        if dataset_index is not None
        else torch.full(
            (1,), default_dataset_id if default_dataset_id is not None else 0, dtype=torch.long, device=device
        )
    )
    return ds, None if charge is None else charge.reshape(1), None if spin is None else spin.reshape(1) + 1


def _free_host_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def _row(model, gradient: bool) -> MemoryRow:
    cfg = model.potential.config
    key = (int(cfg.hidden_size), int(cfg.num_hidden_layers))
    row = (MEMORY_TABLE if gradient else DIRECT_ROWS).get(key)
    if row is None:
        raise LargeSystemRefused(
            f"this model (hidden size {key[0]}, {key[1]} layers) has no measured memory row for "
            f"{'conservative' if gradient else 'direct'} forces above {SINGLE_CALL_MAX_ATOMS} atoms",
            code="unsupported_model",
        )
    return row


def plan_route(model, n_atoms: int, *, gradient: bool, free_gpu_gib: float, free_host_gib: float) -> str:
    """The way to run ``n_atoms`` atoms: ``plain``, ``lean`` or ``spill``. The first whose predicted peak is below ``GPU_FRACTION`` x free
    GPU memory (``spill`` also needs its host bytes below ``HOST_FRACTION`` x the free host memory); if none is, the first below 1.0 x
    free on both counts. Raises :class:`LargeSystemRefused` ``too_large`` only when no way predicts under the free memory."""
    row = _row(model, gradient)
    m = n_atoms / 1e6
    # the second pass is "try it": a real out-of-memory error, or the package's own host budget, maps to the same refusal
    for fraction, host_fraction in ((GPU_FRACTION, HOST_FRACTION), (1.0, 1.0)):
        for name in ("plain", "lean", "spill"):
            slope = getattr(row, name)
            if slope is None or slope * m >= fraction * free_gpu_gib:
                continue
            if name == "spill" and row.host is not None and row.host * m > host_fraction * free_host_gib:
                continue
            return name
    cfg = model.potential.config
    raise LargeSystemRefused(
        f"a system of {n_atoms:,} atoms is too large for this model ({cfg.hidden_size}-wide, {cfg.num_hidden_layers} layers) on "
        f"this GPU ({free_gpu_gib:.0f} GiB free): use the direct-force model, fewer atoms, or several GPUs",
        code="too_large",
    )


def chunk_rows(model, n_atoms: int, route: str, *, free_gpu_gib: float, arch: tuple[int, int]) -> int:
    """Rows per layer chunk of the gradient step: ``CHUNK_FAST`` (1.07-1.4x faster per call) on Blackwell (``arch`` major 10) where the
    predicted peak with its extra workspace is below ``GPU_FRACTION`` x free GPU memory; else ``CHUNK``. Hopper and Ampere take at most
    16,384 rows per chunk (the package's documented limit). The way (``plan_route``) is chosen with the ``CHUNK`` slopes first, so this
    never changes which way runs or which sizes are served."""
    cfg = model.potential.config
    ws = CHUNK_WORKSPACE_GIB.get((int(cfg.hidden_size), int(cfg.num_hidden_layers)))
    slope = getattr(_row(model, True), route, None)
    if arch[0] != 10 or ws is None or slope is None:
        return CHUNK
    return CHUNK_FAST if slope * n_atoms / 1e6 + ws < GPU_FRACTION * free_gpu_gib else CHUNK


def _destroy_owned_group(world: list, dev: torch.device, tmp: str) -> None:
    """Destroy the default group if it is still the one a :class:`LargeSystemServer` created (``world``), then its rendezvous dir."""
    import torch.distributed as dist

    try:
        if dist.is_initialized() and dist.group.WORLD is world[0]:
            torch.cuda.synchronize(dev)
            dist.destroy_process_group()
    finally:
        world.clear()
        shutil.rmtree(tmp, ignore_errors=True)


class LargeSystemServer:
    """The domain-decomposed predictor of one :class:`ChiPotential`, built at the first system above the limit and kept
    (one per route; a route change rebuilds it)."""

    def __init__(self, potential: ChiPotential) -> None:
        self.potential = potential
        self._pred = None
        self._route: tuple[str, int] | None = None  # (way, chunk rows) the predictor was built for
        self._owned = None  # finalizer of the process group this server created (None: it holds none)
        self._world: list = []

    def _ensure_group(self) -> None:
        """The process group the package's domain route runs on. A caller's own group is used as it is (one rank) and never created,
        replaced or destroyed. With none, this server creates a one-rank group (``cpu:gloo,cuda:nccl``: a CPU collective of other code
        in the process works while it is held) at its first call and keeps it: creating and destroying one costs ~0.5 s, which would
        be paid by every MD step. It is destroyed by :meth:`release`, ``ChiPotential.release_memory()``, when the server is dropped,
        and at exit. The predictor names no group: it runs on the default group of each call."""
        import torch.distributed as dist

        if dist.is_initialized():
            if self._owned is not None and self._owned.alive and self._world and self._world[0] is dist.group.WORLD:
                return  # the group this server created
            if dist.get_world_size() != 1:
                raise LargeSystemRefused(
                    f"a system of more than {SINGLE_CALL_MAX_ATOMS:,} atoms cannot be served from a process that belongs to a "
                    f"{dist.get_world_size()}-rank group: call it from a single process, or use the domain-decomposition "
                    "example (examples/dd.py) to run one system on several GPUs",
                    code="process_group",
                )
            return  # the caller's one-rank group
        self.release()  # a group of ours that someone else destroyed: forget it
        dev = self.potential.device
        tmp = tempfile.mkdtemp(prefix="chi_dd_")
        dist.init_process_group(
            "cpu:gloo,cuda:nccl",
            init_method=f"file://{os.path.join(tmp, 'rdv')}",
            rank=0,
            world_size=1,
            device_id=torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device()),
        )
        self._world = [dist.group.WORLD]  # shared with the finalizer, which empties it
        self._owned = weakref.finalize(self, _destroy_owned_group, self._world, dev, tmp)

    def release(self) -> None:
        """Destroy the process group this server created, if it is still the default group (a no-op otherwise)."""
        if self._owned is not None:
            self._owned()
            self._owned = None

    def _options(self, route: str, gradient: bool, chunk: int = CHUNK):
        from nvalchemi_models.models.chi.domain_decomposition import DomainDecompositionOptions

        if not gradient:
            return DomainDecompositionOptions()
        kw = {"gradient_row_chunk_size": chunk, "max_atoms_per_rank_gradient": 1 << 26}
        if route in ("lean", "spill"):
            kw.update(gradient_checkpoint_every_layers=2, gradient_inputs_owned_only=True)
        if route == "spill":
            kw.update(gradient_inputs_on_host=True)
        return DomainDecompositionOptions(**kw)

    def predict_system(self, pos, z, cell, pbc, dataset_index, charge, spin, *, want_stress: bool):
        """One system: ``(energy fp64 scalar, forces [n,3] in the caller's order, stress [3,3] or None)``."""
        p = self.potential
        n = int(pos.shape[0])
        gradient = is_gradient(p.model)
        p._release_single_call()  # the single call's weight packs and predictors would sit next to the domain route's: free them first
        free_gpu = torch.cuda.mem_get_info(p.device)[0] / 2**30 + torch.cuda.memory_reserved(p.device) / 2**30
        route = plan_route(p.model, n, gradient=gradient, free_gpu_gib=free_gpu, free_host_gib=_free_host_gib())
        chunk = (
            chunk_rows(
                p.model, n, route, free_gpu_gib=free_gpu, arch=tuple(torch.cuda.get_device_capability(p.device))
            )
            if gradient
            else CHUNK
        )
        self._ensure_group()
        return self._load_and_predict(
            n, route, chunk, gradient, pos, z, cell, pbc, dataset_index, charge, spin, want_stress
        )

    def _load_and_predict(
        self, n, route, chunk, gradient, pos, z, cell, pbc, dataset_index, charge, spin, want_stress
    ):
        from nvalchemi_models.models.chi.domain_decomposition import load_domain_predictor

        p = self.potential
        if self._pred is None or (route, chunk) != self._route:
            self._pred = None
            torch.cuda.empty_cache()
            try:
                self._pred = load_domain_predictor(
                    p.model,
                    p.high_precision,
                    p.device,
                    options=self._options(route, gradient, chunk),
                    preset=p.model.served_preset,
                )
            except Exception as e:
                typed = self._typed(e, n, pbc)
                if typed is e:
                    raise
                raise typed from e
            self._route = (route, chunk)
        ds, charge, multiplicity = domain_call_args(
            dataset_index, self._pred.dataset_id, charge, spin, p.device, dataset_names=p.dataset_names
        )
        try:
            res = self._pred.predict_all(
                pos, z, cell, pbc, ds, want_stress=want_stress,
                charge=charge, multiplicity=multiplicity,
            )  # fmt: skip
        except Exception as e:
            typed = self._typed(e, n, pbc)
            if typed is e:
                raise
            raise typed from e
        stress = None
        if want_stress:
            v = res.stress  # Voigt [6]: xx yy zz yz xz xy
            stress = torch.stack([v[0], v[5], v[4], v[5], v[1], v[3], v[4], v[3], v[2]]).reshape(3, 3)
            if not bool(pbc.any()):
                stress = torch.zeros_like(stress)
        return res.energy, res.forces, stress

    def _typed(self, e: Exception, n: int, pbc: torch.Tensor | None = None) -> Exception:
        """``e`` as the typed refusal the user sees, or ``e`` itself when it is not one this route maps. ``pbc`` is the system's boundary flags."""
        code = getattr(e, "code", None)  # the package's refusals carry a stable code; its classes are not all public
        any_periodic = bool(pbc is not None and pbc.any())
        all_periodic = bool(pbc is not None and pbc.all())
        limit = f"a system of at most {SINGLE_CALL_MAX_ATOMS:,} atoms"
        if isinstance(e, torch.cuda.OutOfMemoryError) or type(e).__name__ == "MemoryBudgetRefused":
            cfg = self.potential.model.potential.config
            return LargeSystemRefused(
                f"a system of {n:,} atoms is too large for this model ({cfg.hidden_size}-wide, {cfg.num_hidden_layers} layers) on "
                "this GPU: use the direct-force model, fewer atoms, or several GPUs",
                code="too_large",
            )
        if code == "dense_embedding_group" and any_periodic:
            # a molecular preset serves a fully non-periodic cell; a slab is served by neither kind of preset at this size
            remedy = (
                f"a materials preset, or {limit}"
                if all_periodic
                else f"a system that is not periodic in any direction, or {limit}"
            )
            kind = "periodic" if all_periodic else "partly periodic"
            return LargeSystemRefused(
                f"a {kind} system of {n:,} atoms is not served with a molecular preset at this size: use "
                + ("a non-periodic system, " if all_periodic else "")
                + remedy,
                code="periodic_molecular",
            )
        if code == "dense_heads_required":
            # a molecular preset serves a fully non-periodic cell, not a slab
            kind = "partly periodic" if any_periodic else "non-periodic"
            remedy = (
                "a fully periodic cell or " + limit
                if any_periodic
                else f"a fully periodic cell, a molecular preset, or {limit}"
            )
            return LargeSystemRefused(
                f"a {kind} system of {n:,} atoms is not served with a materials preset at this size: use {remedy}",
                code="open_cell_materials",
            )
        return e
