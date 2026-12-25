# SPDX-License-Identifier: Apache-2.0
"""A LoRA fine-tune of a native Chi checkpoint at a new level of theory, driven step by step through the trainer's checkpoint hook (save,
restore) on synthetic structures: shared by the CPU unit tests (a tiny base) and the GPU gate (a released size).

One structure list feeds both sides of the serving check: :func:`to_batch` packs it for the train network (one pack per structure),
``chi.inference.potential.systems_to_mapping`` for the served model."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch
from nvalchemi_models.models.chi import ChiConfig, ChiModel
from nvalchemi_models.models.chi.training import ChiBatch, ChiRuntimeOptions, LoRAConfig, build_training_potential

from chi.finetune.finetune import FinetuneSettings, adapter_checkpoint_info, apply_finetune
from chi.inference.potential import SystemInput
from chi.trainers.shared.param_groups import DECAY, GROUP_KEY
from chi.trainers.toolkit.hooks.checkpoint import CheckpointHook, restore_strategy_state
from chi.trainers.toolkit.model import ChiTrainModel


RELEASE_KEYS = ("variants", "presets", "model_name", "model_version", "model_id", "format_version", "iso_atom_refs")


def _rename(spec: dict, old: list[str], new: str, prefix: str, stats: tuple[float, float]) -> dict:
    """A copy of a head slot for dataset ``new``: tasks ``<prefix>_{energy,forces,stress}``, every per-dataset key / list of the old
    datasets mapped to ``new``, the energy statistics set to ``stats`` (mean, std)."""

    def walk(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k in old:
                    if new not in out:
                        out[new] = walk(v)
                    continue
                out[k] = walk(v)
            return out
        if isinstance(obj, list | tuple):
            if obj and all(isinstance(x, str) and x in old for x in obj):
                return [new]
            return [walk(x) for x in obj]
        if isinstance(obj, str) and obj in old:
            return new
        return obj

    out = walk(copy.deepcopy(spec))
    for key in ("energy_task", "forces_task", "stress_task"):
        if out.get(key):
            out[key] = f"{prefix}_{key.split('_')[0]}"
    norm = out.get("energy_normalizer")
    if isinstance(norm, dict) and isinstance(norm.get("dataset_stats"), dict):
        norm["dataset_stats"] = {new: {"mean": float(stats[0]), "std": float(stats[1])}}
    return out


def extend_with_slot(
    base_cfg: ChiConfig,
    *,
    slot: str,
    dataset: str,
    group: str,
    stats: tuple[float, float] = (0.0, 1.0),
    periodic: bool = True,
) -> ChiConfig:
    """The EXTENDED construction of a fine-tune: the base slots, then one new slot ``slot`` (a copy of the last base slot's spec)
    owning the new dataset in its own embedding group. The release fields stay out: the run carries the base's from its source."""
    fields = base_cfg.model_dump()
    head_name, spec = next(iter(fields["heads"].items()))
    old_slot = spec["slots"][-1]
    heads = copy.deepcopy(fields["heads"])
    heads[head_name]["slots"].append(_rename(old_slot, list(old_slot.get("datasets") or []), dataset, slot, stats))
    fields["heads"] = heads
    fields["dataset_list"] = [*fields["dataset_list"], dataset]
    groups = dict(fields.get("dataset_embedding_groups") or {})
    if groups or group != dataset:
        groups.update({d: groups.get(d, d) for d in base_cfg.dataset_list})
        groups[dataset] = group
        fields["dataset_embedding_groups"] = groups
    if fields.get("num_datasets_for_embedding"):
        fields["num_datasets_for_embedding"] = int(fields["num_datasets_for_embedding"]) + 1
    old_ds = list(old_slot.get("datasets") or [])
    if fields.get("head_group_datasets"):
        # the dense (30 A) head group is molecular-only: a periodic dataset takes the list group alone
        hgd = fields["head_group_datasets"]
        groups = [0] if periodic else list(hgd.get(old_ds[0], [0]) if old_ds else [0])
        fields["head_group_datasets"] = {**hgd, dataset: groups}
    for key in RELEASE_KEYS:
        fields.pop(key, None)
    return ChiConfig(**fields)


def same_namespace(base_cfg: ChiConfig) -> ChiConfig:
    """The construction of an adapter-only fine-tune on the base's own datasets (``new_slot.into``): the base's, release fields out."""
    fields = base_cfg.model_dump()
    for key in RELEASE_KEYS:
        fields.pop(key, None)
    return ChiConfig(**fields)


def new_tasks(cfg: ChiConfig, slot: str) -> dict[str, str]:
    """``{kind: task}`` of slot ``slot`` (energy / forces / stress)."""
    for spec in cfg.heads.values():
        for s in spec.get("slots", []):
            if str(s.get("energy_task", "")).removesuffix("_energy") == slot:
                return {k.split("_")[0]: s[k] for k in ("energy_task", "forces_task", "stress_task") if s.get(k)}
    raise KeyError(slot)


def periodic_systems(n: int, *, seed: int, cell: float = 10.0, grid: int = 3, z_max: int = 8) -> list[SystemInput]:
    """``n`` periodic cubic cells of ``grid**3`` atoms on a jittered grid (no close contacts), elements 1..``z_max``."""
    g = torch.Generator().manual_seed(seed)
    out = []
    ax = torch.arange(grid, dtype=torch.float64) * (cell / grid)
    base = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    for _ in range(n):
        pos = base + (torch.rand(base.shape, generator=g, dtype=torch.float64) - 0.5) * 0.6
        z = torch.randint(1, z_max + 1, (base.shape[0],), generator=g)
        out.append(
            SystemInput(
                atomic_numbers=z, positions=pos.float(), cell=torch.eye(3) * cell, pbc=torch.ones(3, dtype=torch.bool)
            )
        )
    return out


def molecule_systems(n: int, *, seed: int, spacing: float = 1.6, grid: int = 3, z_max: int = 8) -> list[SystemInput]:
    """``n`` non-periodic clusters of ``grid**3`` atoms on a jittered grid (a 30 A box, no periodic axis), elements 1..``z_max``."""
    g = torch.Generator().manual_seed(seed)
    out = []
    ax = torch.arange(grid, dtype=torch.float64) * spacing
    base = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3) + 10.0
    for _ in range(n):
        pos = base + (torch.rand(base.shape, generator=g, dtype=torch.float64) - 0.5) * 0.3
        z = torch.randint(1, z_max + 1, (base.shape[0],), generator=g)
        out.append(
            SystemInput(
                atomic_numbers=z, positions=pos.float(), cell=torch.eye(3) * 30.0, pbc=torch.zeros(3, dtype=torch.bool)
            )
        )
    return out


def to_batch(
    systems: list[SystemInput],
    cfg: ChiConfig,
    dataset: str,
    *,
    n_pack: int = 64,
    targets: dict[str, torch.Tensor] | None = None,
    device: Any = "cpu",
) -> ChiBatch:
    """One pack of ``n_pack`` slots per structure, every structure of ``dataset`` (charge 0, singlet)."""
    p = len(systems)
    zs = torch.zeros(p, n_pack, dtype=torch.long)
    pos = torch.zeros(p, n_pack, 3)
    mask = torch.zeros(p, n_pack, dtype=torch.bool)
    sid = torch.full((p, n_pack), -1, dtype=torch.long)
    for i, s in enumerate(systems):
        m = int(s.atomic_numbers.numel())
        if m > n_pack:
            raise ValueError(f"structure {i} has {m} atoms > {n_pack} pack slots")
        zs[i, :m] = s.atomic_numbers.long()
        pos[i, :m] = s.positions.float()
        mask[i, :m] = True
        sid[i, :m] = i
    did = sorted(set(cfg.dataset_list)).index(dataset)
    if (
        targets is not None
    ):  # every task of the construction has a label tensor (the loss reads them all); the other slots' are zero
        shapes = {"energy": (p,), "forces": (p, n_pack, 3), "stress": (p, 6)}
        targets = dict(targets)
        for spec in cfg.heads.values():
            for sl in spec.get("slots", []):
                for key in ("energy_task", "forces_task", "stress_task"):
                    task = sl.get(key)
                    if task and task not in targets:
                        targets[task] = torch.zeros(
                            shapes[key.split("_")[0]], dtype=torch.float64 if key == "energy_task" else torch.float32
                        )
    fields = {
        "atomic_numbers": zs,
        "pos": pos,
        "atom_mask": mask,
        "sample_id": sid,
        "fixed": torch.zeros(p, n_pack, dtype=torch.long),
        "batch": torch.arange(p).repeat_interleave(n_pack).reshape(p, n_pack),
        "natoms": torch.tensor([int(s.atomic_numbers.numel()) for s in systems]),
        "sample_mask": torch.ones(p, dtype=torch.bool),
        "cell": torch.stack([s.cell.float() for s in systems]),
        "pbc": torch.stack([s.pbc.bool() for s in systems]),
        "charge": torch.zeros(p),
        "spin": torch.ones(p),
        "dataset_id": torch.full((p,), did, dtype=torch.long),
    }
    return ChiBatch(
        **{k: v.to(device) for k, v in fields.items()},
        targets={k: v.to(device) for k, v in (targets or {}).items()},
        num_packs=p,
        num_samples=p,
        meta={"dataset_name": [dataset] * p},
    )


def synthetic_targets(
    systems: list[SystemInput], tasks: dict[str, str], *, seed: int, n_pack: int = 64
) -> dict[str, torch.Tensor]:
    """Random energy / force labels of a smooth-ish scale (energies ~ -3 eV per atom); stress labels masked (NaN)."""
    g = torch.Generator().manual_seed(seed)
    p = len(systems)
    n_at = torch.tensor([float(s.atomic_numbers.numel()) for s in systems], dtype=torch.float64)
    out = {}
    if "energy" in tasks:
        out[tasks["energy"]] = -3.0 * n_at + torch.randn(p, generator=g, dtype=torch.float64)
    if "forces" in tasks:
        f = torch.zeros(p, n_pack, 3)
        for i, s in enumerate(systems):
            m = int(s.atomic_numbers.numel())
            f[i, :m] = torch.randn(m, 3, generator=g) * 0.5
        out[tasks["forces"]] = f
    if "stress" in tasks:
        out[tasks["stress"]] = torch.full((p, 6), float("nan"))
    return out


def predictions(network: torch.nn.Module, batch: ChiBatch, tasks: dict[str, str]) -> dict[str, torch.Tensor]:
    """Physical E [S] / F [atoms of the mask, 3] / stress [S, 3, 3] of a train network (eval mode, ``predict``), fp64."""
    net = network.eval()
    den = net.predict(batch)
    out: dict[str, torch.Tensor] = {}
    for kind, task in tasks.items():
        v = den.get(task)
        if isinstance(v, dict):
            v = v.get(kind)
        if v is None:
            continue
        v = v.detach().double()
        if kind == "energy":
            out[kind] = v.reshape(-1)
        elif kind == "forces":
            out[kind] = v.reshape(batch.atom_mask.shape + (3,))[batch.atom_mask]
        else:
            out[kind] = v.reshape(-1, 3, 3) if v.numel() == batch.num_samples * 9 else _voigt(v.reshape(-1, 6))
    return out


def _voigt(v: torch.Tensor) -> torch.Tensor:
    from nvalchemi_models.models.chi.training import voigt6_to_3x3

    return torch.cat([voigt6_to_3x3(row) for row in v])  # one sample at a time, each (1, 3, 3)


@dataclass
class LoraRun:
    train_model: ChiTrainModel
    optimizer: torch.optim.Optimizer
    scheduler: Any
    settings: FinetuneSettings
    config: ChiConfig
    tasks: dict[str, str]
    step: int = 0
    losses: list[float] = field(default_factory=list)


def build_run(
    base_path: str,
    ext_cfg: ChiConfig,
    slot: str,
    *,
    lora: LoRAConfig,
    runtime: ChiRuntimeOptions,
    device: Any = "cpu",
    lr: float = 1e-3,
    seed: int = 0,
    prepare: Any = None,
    into: str | None = None,
    freeze_backbone: bool = True,
    base_release: str | None = None,
    base_preset: str | None = None,
) -> LoraRun:
    """The run's train network (built, base loaded, LoRA + freeze), AdamW over the trainable parameters, a constant schedule.
    ``prepare(network)`` applies the training routes (after the PEFT structure, as the trainer does)."""
    torch.manual_seed(seed)
    tm = ChiTrainModel(build_training_potential(ext_cfg, runtime, device=torch.device(device))).to(device)
    settings = FinetuneSettings(base_checkpoint=base_path, lora=lora, seed=seed, into=into, freeze_backbone=freeze_backbone,
                                base_release=base_release, base_preset=base_preset)  # fmt: skip
    apply_finetune(tm, tm.config, settings)
    if prepare is not None:
        prepare(tm.potential)
    params = [p for p in tm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "weight_decay": 0.0, GROUP_KEY: DECAY}], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: 1.0])
    return LoraRun(tm, opt, sched, settings, ext_cfg, new_tasks(ext_cfg, slot))


def train(run: LoraRun, batches: list[ChiBatch], stop: int) -> list[float]:
    """Optimizer steps ``run.step .. stop - 1`` on ``batches[step]``; the summed new-slot loss of each step."""
    run.train_model.train()
    prefix = tuple(run.tasks.values())
    got = []
    while run.step < stop:
        run.optimizer.zero_grad(set_to_none=True)
        out = run.train_model(batches[run.step], mode="train")
        total = sum(v for k, v in out["loss"].items() if k.startswith(prefix))
        total.backward()
        run.optimizer.step()
        run.scheduler.step()
        got.append(float(total))
        run.step += 1
    run.losses += got
    return got


def _ctx(run: LoraRun, hooks: list | None = None) -> SimpleNamespace:
    strategy = SimpleNamespace(
        models={"main": run.train_model},
        hooks=list(hooks or []),
        step_count=run.step,
        batch_count=run.step,
        epoch_count=0,
        epoch_step_count=0,
    )
    strategy.register_hook = strategy.hooks.append
    return SimpleNamespace(
        step_count=run.step,
        batch_count=run.step,
        epoch=0,
        optimizers=[run.optimizer],
        lr_schedulers=[run.scheduler],
        models=strategy.models,
        workflow=strategy,
    )


def save(run: LoraRun, save_dir: str) -> str:
    """An adapter-only checkpoint of the run at its current step through the trainer's hook; returns the iter dir."""
    hook = CheckpointHook(
        save_dir, step_interval=1, chi_config=run.config, adapter_only=adapter_checkpoint_info(run.settings)
    )
    if not hook.save_now(_ctx(run, [hook]), run.step):
        raise RuntimeError("the checkpoint hook did not save")
    return f"{save_dir}/iter_{run.step:07d}"


def resume(run: LoraRun, save_dir: str) -> dict[str, Any]:
    """Restore the latest checkpoint of ``save_dir`` into a freshly built run (weights, optimizer, scheduler) as the trainer does."""
    from nvalchemi.training._stages import TrainingStage

    ctx = _ctx(run)
    state = restore_strategy_state(ctx.workflow, save_dir, weight_decay=0.0)
    ctx.workflow.hooks[-1](ctx, TrainingStage.BEFORE_TRAINING)  # the deferred optimizer / scheduler restore
    run.step = int(state["step_count"])
    return state


def served(
    model: ChiModel,
    preset: str,
    systems: list[SystemInput],
    device: Any,
    *,
    backend: str,
    outputs=("energy", "forces", "stress"),
    dataset: str | None = None,
) -> dict:
    """E [B] / F [N, 3] / stress [B, 3, 3] (fp64) of ``model`` served for ``preset`` on ``systems`` (``backend="cute"``: the kernel
    execution; else the canonical torch path of the model's precision class). ``preset=None``: a file without presets, served for
    ``dataset`` (every system's dataset id)."""
    import dataclasses

    from chi.inference.potential import ChiPotential, systems_to_mapping

    if preset is None:
        systems = [dataclasses.replace(s, dataset=dataset) for s in systems]
    else:
        model.select_preset(preset)
    pot = ChiPotential(model, backend=backend)
    mapping = systems_to_mapping(systems, pot.dataset_names, device)
    want = tuple(o for o in outputs if o in pot.outputs)
    out = pot.predict(mapping, want)
    res = {k: v.detach().double() for k, v in out.items()}
    if "energy" in res:
        res["energy"] = res["energy"].reshape(-1)
    return res
