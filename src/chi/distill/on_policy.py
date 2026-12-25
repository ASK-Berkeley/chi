# SPDX-License-Identifier: Apache-2.0
"""On-policy distillation on the toolkit's segment loop (``training.distill.on_policy``).

The student drives its own dynamics, the frozen teacher labels the frames it visits, and the student trains on them:

1. **generate** the student's propagator advances the structures by ``generation_steps``;
2. **label** every ``label_frequency`` steps the teacher scores the frame into a replay buffer;
3. **train** ``training_steps_per_segment`` optimizer steps on batches mixed from the replay buffer and a fixed teacher-labelled
   reference set (``replay_ratio`` of every batch is replay);

and the loop repeats until ``training.schedule.train_iters`` optimizer steps are done.

The toolkit requires the propagator's model to be, or to compose, the very module registered as the student (it checks the object
identity, and its weight-sync setting is reserved at 1): there is no separate generation copy that could hold stale weights.
:class:`StudentPropagator` is that composition. It runs the student's own network on the structures the dynamics hands it, so the
weights that generate a frame are the weights that the next optimizer step updates.
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import torch
from nvalchemi.models.base import BaseModelMixin, ModelConfig
from nvalchemi_models.models.chi.training import scatter_packed_nodes
from torch import nn

from chi.distill.distill import EnergyBitsTeacher, _tensor_batch


logger = logging.getLogger(__name__)

STRUCTURE_KINDS = ("water_droplets", "water_box", "file")

__all__ = [
    "OnPolicyConfigError",
    "OnPolicySettings",
    "StudentPropagator",
    "build_on_policy",
    "parse_on_policy",
    "water_boxes",
    "water_droplets",
]

# water, one molecule: O at the origin, the two H at the gas-phase geometry (Angstrom)
_WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399, 0.9266, 0.0]])
_MASS = {1: 1.00794, 8: 15.9994}
_KB_EV = 8.617333262e-5  # eV / K


class OnPolicyConfigError(ValueError):
    """``training.distill.on_policy`` asks for something this trainer does not do (the message names the key and the way out)."""


# ------------------------------------------------------------------------------------------------------------------------ settings
@dataclass
class OnPolicySettings:
    """The ``training.distill.on_policy`` block. Unknown keys are refused."""

    dataset: str = "omol"  # the student's dataset (head slot) of every generated frame
    structures: dict = field(
        default_factory=lambda: {"kind": "water_droplets", "count": 8, "molecules": [8, 24], "seed": 0}
    )
    reference: dict = field(
        default_factory=lambda: {"count": 16, "seed": 1}
    )  # teacher-labelled once; same builder as structures
    temperature: float = 300.0  # K
    timestep_fs: float = 0.5
    friction: float = 0.01  # 1 / fs
    seed: int = 7
    replay_ratio: float = 0.75
    generation_steps: int = 100
    label_frequency: int = 10
    training_steps_per_segment: int = 20
    batch_size: int = 4
    replay_capacity: int = 4096
    charge: int = 0
    multiplicity: int = 1  # spin multiplicity 2S + 1 of every structure

    def validate(self) -> OnPolicySettings:
        for name in (
            "generation_steps",
            "label_frequency",
            "training_steps_per_segment",
            "batch_size",
            "replay_capacity",
        ):
            if int(getattr(self, name)) < 1:
                raise OnPolicyConfigError(
                    f"training.distill.on_policy.{name} must be >= 1, got {getattr(self, name)!r}"
                )
        if not 0.0 < float(self.replay_ratio) <= 1.0:
            raise OnPolicyConfigError(
                f"training.distill.on_policy.replay_ratio must be in (0, 1], got {self.replay_ratio!r}"
            )
        if float(self.temperature) <= 0.0 or float(self.timestep_fs) <= 0.0 or float(self.friction) <= 0.0:
            raise OnPolicyConfigError(
                "training.distill.on_policy: temperature, timestep_fs and friction must be positive"
            )
        if int(self.multiplicity) < 1:
            raise OnPolicyConfigError("training.distill.on_policy.multiplicity is the spin multiplicity 2S + 1 (>= 1)")
        if (
            not isinstance(self.structures, Mapping)
            or self.structures.get("kind", "water_droplets") not in STRUCTURE_KINDS
        ):
            raise OnPolicyConfigError(
                f"training.distill.on_policy.structures.kind must be one of {list(STRUCTURE_KINDS)} ('file': an ASE-readable "
                "file in structures.path, periodic or not)"
            )
        if self.structures.get("kind", "water_droplets") == "file" and not self.structures.get("path"):
            raise OnPolicyConfigError("training.distill.on_policy.structures.kind=file needs structures.path")
        return self


def parse_on_policy(raw: Any, world_size: int = 1) -> OnPolicySettings:
    """The settings of a ``training.distill.on_policy`` block (a mapping / DictConfig); unknown keys raise. Every rank propagates its own
    strided share of the start structures, so a generated set (``count``) must divide by ``world_size``."""
    from omegaconf import OmegaConf

    data = OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else dict(raw)
    known = {f.name for f in fields(OnPolicySettings)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise OnPolicyConfigError(f"training.distill.on_policy: unknown keys {unknown}; known keys: {sorted(known)}")
    base = OnPolicySettings()
    merged = {k: data.get(k, getattr(base, k)) for k in known}
    for key in ("structures", "reference"):
        merged[key] = {**getattr(base, key), **dict(data.get(key) or {})}
    settings = OnPolicySettings(**merged).validate()
    check_world_size(settings, int(world_size))
    return settings


def reference_spec(settings: OnPolicySettings) -> dict:
    """The reference set's builder spec: the structures' spec with the reference block's own keys on top (a null key keeps the structures' one)."""
    return {**settings.structures, **{k: v for k, v in settings.reference.items() if v is not None}}


def check_world_size(settings: OnPolicySettings, world_size: int) -> None:
    """Refuse a generated start-structure count that is not a multiple of the number of ranks (a rank without a structure would idle
    or repeat another's)."""
    for name in ("structures", "reference"):
        spec = reference_spec(settings) if name == "reference" else settings.structures
        if spec.get("kind", "water_droplets") == "file":
            continue
        count = int(spec.get("count", 0))
        if name == "reference" and float(settings.replay_ratio) >= 1.0:
            continue
        if count % world_size:
            raise OnPolicyConfigError(
                f"training.distill.on_policy.{name}.count={count} must be a multiple of the number of ranks ({world_size}): every "
                f"rank propagates its own share of the structures. Use {count - count % world_size or world_size} or "
                f"{count + world_size - count % world_size}."
            )


# -------------------------------------------------------------------------------------------------------------------- the propagator
class SegmentProgress:
    """Counts what the segment loop does and logs one line per segment: the propagator's evaluations (the generation steps), the frames
    the teacher labelled (and how many labels were not finite), the replay buffer, and then the training steps that follow. Register
    :meth:`hook` on the strategy and set :attr:`strategy`."""

    def __init__(self, settings: OnPolicySettings) -> None:
        self.settings = settings
        self.generation_calls = 0
        self.labelled = 0
        self.nonfinite = 0
        self.segment = 0
        self.strategy = None
        self._seen_generation = 0
        self._seen_labelled = 0

    def hook(self):
        from nvalchemi.training import TrainingStage

        progress = self

        class _SegmentLog:
            frequency = 1
            stage = TrainingStage.BEFORE_FORWARD

            def __call__(self, ctx, stage):
                progress.log_if_new_segment()

        return _SegmentLog()

    def log_if_new_segment(self) -> None:
        if self.generation_calls == self._seen_generation:
            return
        self.segment += 1
        buffer = getattr(self.strategy, "replay_buffer", None)
        logger.info(
            "on-policy segment %d: generation %d propagator steps, teacher labelled %d frames (%d non-finite), replay buffer %s frames; "
            "now %d training steps",
            self.segment,
            self.generation_calls - self._seen_generation,
            self.labelled - self._seen_labelled,
            self.nonfinite,
            "?" if buffer is None else len(buffer),
            self.settings.training_steps_per_segment,
        )
        self._seen_generation = self.generation_calls
        self._seen_labelled = self.labelled
        if buffer is not None and len(buffer):
            # data-parallel runs: every rank generates its own frames, so these fingerprints differ between ranks
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 0
            )
            first, last = buffer.dataset[0][0], buffer.dataset[len(buffer) - 1][0]
            logger.info(
                "on-policy segment %d: rank %d replay fingerprint %.5f (%d frames)",
                self.segment,
                rank,
                float(first.positions.sum() + last.positions.sum()),
                len(buffer),
            )


class StudentPropagator(nn.Module, BaseModelMixin):
    """The student as a toolkit model for dynamics: energy and forces of a toolkit batch from the student's OWN network.

    ``student`` is the registered student (the toolkit training model, :class:`~chi.trainers.toolkit.model.ChiTrainModel`). It is held
    as a submodule, not copied, so the toolkit's identity check passes and the weights that generate a frame are the live training
    weights. The network runs in evaluation mode while generating (the toolkit sets the mode of the propagator for the phase); a
    train-mode call raises in the network's own ``predict`` rather than building a double-backward graph.

    Served outputs: ``energy`` ``float64 [B, 1]`` (eV) and ``forces`` ``[N, 3]`` (eV/Angstrom) of each system's owning head slot.
    """

    def __init__(
        self, student: nn.Module, progress: SegmentProgress | None = None, *, per_system: bool = False
    ) -> None:
        super().__init__()
        self.student = student
        self.progress = progress
        self.per_system = bool(
            per_system
        )  # one system per network call: the periodic dense route's memory grows with atoms x images
        net = student.potential
        groups = [h for h in net.heads.values() if hasattr(h, "energy_tasks") and hasattr(h, "dataset_to_slot")]
        if len(groups) != 1 or len(net.heads) != 1:
            raise OnPolicyConfigError(
                "training.distill.on_policy needs a student with ONE stacked head group (the released models have one); got "
                f"{sorted(net.heads)}"
            )
        group = groups[0]
        if not getattr(net, "_has_gradient_head", False):
            raise OnPolicyConfigError(
                "training.distill.on_policy needs a CONSERVATIVE (gradient-head) student: the dynamics of the student must be "
                "energy conserving. Start from a conservative model (init_from_checkpoint of a *-cons file)."
            )
        if any(t is None for t in (*group.energy_tasks, *group.forces_tasks)):
            raise OnPolicyConfigError(
                "training.distill.on_policy: every head slot of the student needs an energy and a forces task"
            )
        self._group_name = next(n for n, h in net.heads.items() if h is group)
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            active_outputs={"energy", "forces"},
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
        raise NotImplementedError("StudentPropagator serves energy and forces only")

    def direct_derivative_keys(self) -> set[str]:
        return {"forces"}

    def forward(self, data, **kwargs: Any):
        if self.progress is not None:
            self.progress.generation_calls += 1
        if self.per_system and int(data.num_graphs) > 1:
            parts = [self._forward_batch(type(data).from_data_list([one])) for one in data.to_data_list()]
            return OrderedDict((k, torch.cat([part[k] for part in parts], 0)) for k in parts[0])
        return self._forward_batch(data)

    def _forward_batch(self, data) -> OrderedDict:
        net = self.student.potential
        group = net.heads[self._group_name]
        packed = net.adapt_input(_tensor_batch(data))
        phys = net.predict(packed)
        n_sys = int(data.num_graphs)
        dev = data.positions.device
        table = group.dataset_to_slot.to(dev)
        slot_s = table[packed.dataset_id.reshape(-1).long()]  # (S,) the owning slot of every system, -1: unowned
        real = slot_s[:n_sys]
        if bool((real < 0).any()):
            raise OnPolicyConfigError(
                "a generated structure carries a dataset the student's heads do not own; set training.distill.on_policy.dataset to "
                "a dataset of the student"
            )
        energy = torch.stack([phys[t]["energy"].reshape(-1) for t in group.energy_tasks], 0)  # (K, S)
        e = energy.gather(0, slot_s.clamp(min=0)[None]).reshape(-1)[:n_sys]
        slot_a = slot_s[packed.sample_id.clamp(min=0)]  # (P, N)
        forces = torch.stack([phys[t]["forces"] for t in group.forces_tasks], 0)  # (K, P, N, 3)
        f = forces.gather(0, slot_a.clamp(min=0)[None, ..., None].expand(1, *slot_a.shape, 3))[0]
        f = f * packed.atom_mask[..., None].to(f.dtype)
        flat = scatter_packed_nodes(
            f, packed.packed_to_flat_index, atom_mask=packed.atom_mask, num_nodes=packed.num_nodes
        )
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        out["energy"] = e.reshape(n_sys, 1).to(torch.float64)
        out["forces"] = flat.to(data.positions.dtype)
        return out


class BitsTeacher(EnergyBitsTeacher):
    """:class:`chi.distill.distill.EnergyBitsTeacher` for the on-policy scorer: the dataset-id map of a student whose dataset numbering is
    not the teacher's, one system per teacher call when the structures are periodic (the periodic release route takes one system at a
    time), and the label / non-finite counters of the segment log."""

    def __init__(
        self,
        teacher: nn.Module,
        *,
        per_system: bool = False,
        dataset_id_map: torch.Tensor | None = None,
        progress: SegmentProgress | None = None,
    ) -> None:
        super().__init__(teacher)
        self.progress = progress
        self.dataset_id_map = dataset_id_map  # student dataset id -> the teacher's id (None: the same numbering)
        self.per_system = bool(per_system)

    def forward(self, data, **kwargs: Any):
        if self.dataset_id_map is None or getattr(data, "dataset_id", None) is None:
            return self._label(data, **kwargs)
        own = data.dataset_id
        mapped = self.dataset_id_map.to(own.device)[own.long().reshape(-1)]
        if bool((mapped < 0).any()):
            raise OnPolicyConfigError("a structure's dataset is not a dataset of the teacher")
        data.dataset_id = mapped.reshape(own.shape).to(own.dtype)
        try:
            return self._label(data, **kwargs)
        finally:
            data.dataset_id = own  # the scorer leaves the batch as it found it

    def _label(self, data, **kwargs: Any):
        if self.per_system and int(data.num_graphs) > 1:
            parts = [
                super(BitsTeacher, self)._label(type(data).from_data_list([one]), **kwargs)
                for one in data.to_data_list()
            ]
            out = OrderedDict((k, torch.cat([part[k] for part in parts], 0)) for k in parts[0])
        else:
            out = super()._label(data, **kwargs)
        if self.progress is not None:
            self.progress.labelled += int(data.num_graphs)
            finite = all(bool(torch.isfinite(v).all()) for v in out.values() if v.is_floating_point())
            self.progress.nonfinite += 0 if finite else int(data.num_graphs)
        return out


# ------------------------------------------------------------------------------------------------------------------- the structures
def water_droplets(
    count: int,
    molecules: Sequence[int],
    *,
    seed: int,
    dataset_id: int,
    temperature: float,
    charge: int = 0,
    multiplicity: int = 1,
):
    """``count`` water droplets as toolkit :class:`AtomicData` (isolated, no cell): each of ``molecules[i % len]`` molecules, placed on
    a cubic lattice of 3.1 Angstrom (liquid density), cut to the closest ones to the centre, randomly oriented, with Maxwell-Boltzmann
    velocities at ``temperature`` (zero total momentum)."""

    rng = np.random.default_rng(seed)
    spacing = 3.1
    out = []
    for i in range(int(count)):
        n = int(molecules[i % len(molecules)])
        k = int(math.ceil(n ** (1 / 3))) + 2
        grid = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3) * spacing
        grid = grid - grid.mean(0)
        keep = np.argsort(np.linalg.norm(grid + 0.05 * rng.normal(size=grid.shape), axis=1))[:n]
        pos = []
        for c in grid[keep]:
            q, r = np.linalg.qr(rng.normal(size=(3, 3)))
            q = q * np.sign(np.diag(r))
            if np.linalg.det(q) < 0:
                q[:, 0] = -q[:, 0]
            pos.append(_WATER @ q.T + c + 0.1 * rng.normal(size=3))
        pos = np.concatenate(pos)
        z = np.tile([8, 1, 1], n)
        out.append(_atomic_data(pos, z, rng, dataset_id, temperature, charge, multiplicity))
    return out


def water_boxes(
    count: int,
    molecules: Sequence[int],
    *,
    seed: int,
    dataset_id: int,
    temperature: float,
    charge: int = 0,
    multiplicity: int = 1,
    density: float = 0.997,
):
    """``count`` periodic cubic water boxes (``molecules[i % len]`` molecules each, ``density`` g/cm3) on a cubic lattice with random
    orientations and Maxwell-Boltzmann velocities at ``temperature``. The lattice start is not equilibrated: the student's own dynamics
    relax it (the first segments train on that)."""

    rng = np.random.default_rng(seed)
    out = []
    for i in range(int(count)):
        n = int(molecules[i % len(molecules)])
        length = (n * 18.01528 / 0.6022140857 / density) ** (1 / 3)  # Angstrom
        k = int(math.ceil(n ** (1 / 3)))
        grid = (np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * (length / k)
        keep = rng.permutation(len(grid))[:n]
        pos = []
        for c in grid[keep]:
            q, r = np.linalg.qr(rng.normal(size=(3, 3)))
            q = q * np.sign(np.diag(r))
            if np.linalg.det(q) < 0:
                q[:, 0] = -q[:, 0]
            pos.append(_WATER @ q.T + c - _WATER.mean(0) @ q.T)
        z = np.tile([8, 1, 1], n)
        out.append(
            _atomic_data(
                np.concatenate(pos),
                z,
                rng,
                dataset_id,
                temperature,
                charge,
                multiplicity,
                cell=np.eye(3) * length,
                pbc=np.ones(3, dtype=bool),
            )
        )
    return out


def structures_from_file(path: str, *, seed: int, dataset_id: int, temperature: float, charge: int, multiplicity: int):
    """Every frame of an ASE-readable file as toolkit :class:`AtomicData` (non-periodic only)."""
    from ase.io import read

    rng = np.random.default_rng(seed)
    out = []
    for atoms in read(path, index=":"):
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        out.append(
            _atomic_data(
                atoms.get_positions(),
                atoms.get_atomic_numbers(),
                rng,
                dataset_id,
                temperature,
                charge,
                multiplicity,
                cell=np.asarray(atoms.get_cell()) if pbc.any() else None,
                pbc=pbc,
            )
        )
    if not out:
        raise OnPolicyConfigError(f"training.distill.on_policy.structures.path: {path} holds no structure")
    return out


def _atomic_data(
    pos, z, rng, dataset_id: int, temperature: float, charge: int, multiplicity: int, cell=None, pbc=None
):
    from ase.data import atomic_masses
    from nvalchemi.data import AtomicData

    z = np.asarray(z, dtype=np.int64)
    mass = atomic_masses[z]
    sigma = np.sqrt(_KB_EV * temperature / mass)  # eV / amu: converted below to A / fs
    vel = rng.normal(size=(len(z), 3)) * sigma[:, None]
    vel -= (vel * mass[:, None]).sum(0) / mass.sum()
    vel *= 0.09822694788464063  # sqrt(eV / amu) -> Angstrom / fs
    data = AtomicData(
        positions=torch.tensor(np.asarray(pos), dtype=torch.float32),
        atomic_numbers=torch.tensor(z),
        atomic_masses=torch.tensor(mass, dtype=torch.float32),
        velocities=torch.tensor(vel, dtype=torch.float32),
        # an isolated system: zero cell, no periodicity (the loss routes its targets through ``cell``)
        cell=torch.zeros(1, 3, 3)
        if cell is None
        else torch.tensor(np.asarray(cell), dtype=torch.float32).reshape(1, 3, 3),
        pbc=torch.zeros(1, 3, dtype=torch.bool)
        if pbc is None
        else torch.tensor(np.asarray(pbc), dtype=torch.bool).reshape(1, 3),
    )
    data.add_system_property("dataset_id", torch.tensor([[int(dataset_id)]], dtype=torch.long))
    data.add_system_property("charge", torch.tensor([[float(charge)]], dtype=torch.float32))
    data.add_system_property("spin", torch.tensor([[float(multiplicity)]], dtype=torch.float32))
    return data


# ------------------------------------------------------------------------------------------------------------------ the loop config
def dataset_id_of(student: nn.Module, name: str) -> int:
    """The index of dataset ``name`` in ``sorted(dataset_list)`` of the student (the namespace of ``dataset_id``)."""
    names = sorted(set(student.potential.config.dataset_list))
    if name not in names:
        raise OnPolicyConfigError(
            f"training.distill.on_policy.dataset={name!r} is not a dataset of the student; it has {names}"
        )
    return names.index(name)


def build_on_policy(
    settings: OnPolicySettings,
    student: nn.Module,
    teacher: nn.Module,
    *,
    device: torch.device,
    workdir: str,
    rank: int = 0,
    world_size: int = 1,
    resuming: bool = False,
):
    """``(OnPolicyConfig, reference_dataset, propagator, signals, progress)`` of the segment loop of ``student`` (the registered student);
    ``signals`` are the teacher signals the strategy has to cover (``energy``, ``forces`` and, for periodic structures with a stress
    head, ``stress``)."""
    from nvalchemi.data import Batch
    from nvalchemi.data.datapipes import AtomicDataZarrReader, Dataset, InMemoryDataset
    from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin
    from nvalchemi.training.distillation import (
        InitialStructures,
        InProcessTeacherScorer,
        OnPolicyConfig,
        TeacherSignal,
        label_dataset,
    )

    ds = dataset_id_of(student, settings.dataset)
    teacher_names = sorted(set(teacher.potential.model.potential.config.dataset_list))
    if settings.dataset not in teacher_names:
        raise OnPolicyConfigError(
            f"training.distill.on_policy.dataset={settings.dataset!r} is not a dataset of the teacher; it has {teacher_names}"
        )
    if getattr(teacher, "dataset_index_of", None) is not None:
        # this path translates the ids itself (BitsTeacher below); a teacher that translates too would map them twice
        raise OnPolicyConfigError(
            "the on-policy scorer takes the teacher that passes dataset_id through (ChiToolkitModel.raw()); this one translates "
            "the run's ids already"
        )
    student_names = sorted(set(student.potential.config.dataset_list))
    # the two models number their datasets by their own sorted lists (a 1-slot student has fewer): the teacher is called with its own ids
    id_map = torch.tensor(
        [teacher_names.index(n) if n in teacher_names else -1 for n in student_names], dtype=torch.long
    )

    def build(spec: Mapping, seed_offset: int):
        kind = spec.get("kind", "water_droplets")
        seed = int(spec.get("seed", 0)) + seed_offset
        if kind == "file":
            return structures_from_file(
                str(spec["path"]),
                seed=seed,
                dataset_id=ds,
                temperature=settings.temperature,
                charge=settings.charge,
                multiplicity=settings.multiplicity,
            )
        builder = water_boxes if kind == "water_box" else water_droplets
        return builder(
            int(spec.get("count", 8)),
            list(spec.get("molecules", [8, 24])),
            seed=seed,
            dataset_id=ds,
            temperature=settings.temperature,
            charge=settings.charge,
            multiplicity=settings.multiplicity,
        )

    progress = SegmentProgress(settings)
    structures = build(settings.structures, 0)
    if len(structures) % int(world_size):
        raise OnPolicyConfigError(
            f"training.distill.on_policy.structures: {len(structures)} start structures for {world_size} ranks; the count must be "
            "a multiple of the number of ranks (every rank propagates its own share)"
        )
    periodic = any(bool(d.pbc.any()) for d in structures)
    signals: list = ["energy", "forces"]
    group = next(h for h in student.potential.heads.values() if hasattr(h, "energy_tasks"))
    student_stress = any(t is not None for t in getattr(group, "stress_tasks", ()))
    if periodic and student_stress and "stress" in teacher.model_config.outputs:
        signals.append("stress")
    elif periodic and student_stress:
        logger.warning("the teacher serves no stress: the student's stress head is not trained on the periodic frames")
    logger.info(
        "on-policy distillation: teacher signals %s (periodic structures: %s, student stress head: %s)",
        signals,
        periodic,
        student_stress,
    )
    scorer = InProcessTeacherScorer(
        BitsTeacher(teacher, per_system=periodic, dataset_id_map=id_map, progress=progress),
        [*signals, TeacherSignal("energy_bits", "energy_bits", "teacher_energy_bits", "system")],
    )
    reference_dataset = None
    reference: list = []
    if float(settings.replay_ratio) < 1.0:
        # the fixed teacher-labelled reference set (labelled once, by rank 0; the others wait for the store)
        reference = build(reference_spec(settings), 1000)
        store = f"{workdir}/on_policy_reference.zarr"
        if rank == 0:
            label_dataset(
                InMemoryDataset(in_memory_batch=Batch.from_data_list(reference).to(device)),
                scorer,
                store,
                batch_size=min(len(reference), int(settings.batch_size)),
                device=device,
            )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        reference_dataset = Dataset(reader=AtomicDataZarrReader(store), device=device)
    propagator = StudentPropagator(student, progress, per_system=periodic)
    dynamics = NVTLangevin(
        propagator,
        dt=float(settings.timestep_fs),
        temperature=float(settings.temperature),
        friction=float(settings.friction),
        random_seed=int(settings.seed),
    )
    config = OnPolicyConfig(
        dynamics=dynamics,
        teacher_scorer=scorer,
        initial_structures=InitialStructures(
            InMemoryDataset(in_memory_batch=Batch.from_data_list(structures).to(device))
        ),
        replay_ratio=float(settings.replay_ratio),
        training_steps_per_segment=int(settings.training_steps_per_segment),
        batch_size=int(settings.batch_size),
        generation_steps=int(settings.generation_steps),
        label_frequency=int(settings.label_frequency),
        replay_capacity=int(settings.replay_capacity),
    )
    logger.info(
        "on-policy distillation: %d start structures, %d reference structures, dataset %s (id %d), segment = %d generation steps + %d "
        "training steps",
        len(structures),
        len(reference),
        settings.dataset,
        ds,
        settings.generation_steps,
        settings.training_steps_per_segment,
    )
    if resuming:
        logger.warning(
            "on-policy distillation resumes from a checkpoint: weights, optimizer and step counters are restored; the replay buffer and "
            "the trajectories start cold (the first segment regenerates them from the start structures)"
        )
    return config, reference_dataset, propagator, frozenset(signals), progress
