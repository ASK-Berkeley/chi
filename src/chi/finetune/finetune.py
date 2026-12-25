# SPDX-License-Identifier: Apache-2.0
"""Parameter-efficient fine-tuning of a finished Chi network at a NEW level of theory (``training.finetune``).

The run config is the EXTENDED model (:func:`chi.config.finetune.extend_run_config_for_finetune`): its supervision groups are the
base model's groups in the base order plus the new group(s), so the network builds with ``K_base + n`` slots. :func:`apply_finetune`
then, on the freshly built training network (``train_model.potential``):

1. loads the finished model (a native Chi checkpoint, ``training.finetune.base.checkpoint``) into it with
   :func:`chi.finetune.new_slot.transfer_base_state` (old slots by position, datasets and embedding groups by name; the new slot's
   output starts at zero);
2. registers the LoRA adapters on the decoder linears (the model package's ``apply_lora``). A LoRA run saves adapter-only
   checkpoints (``save_mode: adapter``; :func:`chi.config.runconfig.validate_trainer_knobs` refuses a full save), and
   :func:`chi.export.finetune_variant.export_finetune_variant` writes the native checkpoint that serves the adapter as a variant preset;
3. freezes everything else (backbone, the old head rows through a gradient mask, the old embedding-group rows; optionally the
   norms / biases stay trainable).

A FULL fine-tune (``freeze_backbone: false``, no LoRA) trains the whole network instead: the backbone, the norms, the embedding and the
head rows of the slot it serves (``new_slot.into``, or the new slot); only the other base slots' head rows (and, with a new slot, the base
embedding-group rows) stay masked. Its base is a file without LoRA variants: the 1-slot cut of a release preset
(``scripts/cut_release_slot.py --full``, the preset's adapter folded in), since a trainable backbone leaves every adapter trained against
the old one. :func:`chi.export.finetune_variant.export_full_finetune` writes the result as a standalone file serving one preset.

The optimizer builds over the ``requires_grad`` parameters only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from nvalchemi_models.models.chi import ChiConfig, ChiModel
from nvalchemi_models.models.chi.training import (
    LoRAConfig,
    apply_lora,
    dataset_key_to_id_from_config,
    freeze_except,
    trainable_parameter_count,
)

from chi.export.serving_metadata import remember_source, source_record
from chi.finetune.new_slot import (
    copy_slot_rows,
    group_names,
    init_new_group_rows,
    mask_old_slots,
    mask_rows,
    old_group_rows,
    transfer_base_state,
)


__all__ = [
    "FinetuneSettings",
    "adapter_checkpoint_info",
    "apply_finetune",
    "configure_trainable",
    "lora_variants",
    "refuse_lora_variant_base",
    "slot_index",
    "fit_element_refs",
    "load_adapter_weights",
    "load_base",
    "slot_count",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FinetuneSettings:
    """``training.finetune`` (see ``configs/chi/training/default.yaml``)."""

    base_checkpoint: str
    lora: LoRAConfig | None
    freeze_backbone: bool = True
    base_release: str | None = (
        None  # base.release: the release file the base was cut from (the export's preset / identity source)
    )
    base_preset: str | None = None  # base.preset: the release preset the base was cut for
    new_slot_name: str | None = None
    seed: int = 0
    into: str | None = None  # new_slot.into: no new slot, the datasets join an existing group
    init_from: str | None = (
        None  # new_slot.init_from: the new slot starts from a COPY of this existing slot's head rows
    )
    embedding_init_from: str | None = (
        None  # new_slot.embedding_init_from: new embedding rows start as a COPY of this base group's row
    )
    extra_init_from: tuple[str | None, ...] = ()  # extra_slots[i].init_from, in order (the 2nd, 3rd ... new slot)
    adapter_weights: str | None = (
        None  # an adapter iter dir (state.pt) whose EMA / raw trainable tensors are loaded at build
    )
    adapter_use_ema: bool = True

    @classmethod
    def from_cfg(cls, cfg: Any) -> FinetuneSettings:
        base = (cfg.get("base") or {}) if cfg is not None else {}
        path = base.get("checkpoint")
        if not path:
            raise ValueError(
                "training.finetune.base.checkpoint is required (the native checkpoint of the finished model)"
            )
        lora_cfg = cfg.get("lora")
        use_lora = lora_cfg is not None and bool(lora_cfg.get("enabled", True))
        new_slot = cfg.get("new_slot") or {}
        return cls(
            base_checkpoint=str(path),
            lora=LoRAConfig.from_cfg(lora_cfg) if use_lora else None,
            freeze_backbone=bool(cfg.get("freeze_backbone", True)),
            base_release=base.get("release"),
            base_preset=base.get("preset"),
            new_slot_name=new_slot.get("name"),
            into=new_slot.get("into"),
            init_from=new_slot.get("init_from"),
            embedding_init_from=new_slot.get("embedding_init_from"),
            extra_init_from=tuple(e.get("init_from") for e in (cfg.get("extra_slots") or [])),
            adapter_weights=cfg.get("adapter_weights"),
            adapter_use_ema=bool(cfg.get("adapter_use_ema", True)),
            seed=int(cfg.get("seed", 0)),
        )


def slot_count(heads: dict | None) -> int:
    return sum(len(stack.get("slots", [])) for stack in (heads or {}).values())


def _load_base(path: str) -> tuple[ChiConfig, dict[str, torch.Tensor], dict[str, Any]]:
    model = ChiModel.from_checkpoint(path, device="cpu")
    state = {k: v.detach().clone() for k, v in model.potential.state_dict().items()}
    return model.config, state, source_record(model.potential.config)


def load_base(path: str) -> tuple[ChiConfig, dict[str, torch.Tensor]]:
    """``(construction record, network state dict)`` of a native Chi checkpoint, read on the CPU. The keys are the network's own
    (``ChiModel.potential``), the layout :func:`~chi.finetune.new_slot.transfer_base_state` takes."""
    cfg, state, _source = _load_base(path)
    return cfg, state


def configure_trainable(
    network: torch.nn.Module, settings: FinetuneSettings, base_cfg: Any, n_base: int
) -> dict[str, Any]:
    """The PEFT structure on a network that already holds the base weights: LoRA registered, old head rows / embedding rows masked,
    everything else frozen. Deterministic given ``settings``: a checkpoint export rebuilds the SAME structure (same parametrized
    keys, same ``requires_grad`` set / order for the EMA shadow) from the saved config and the settings."""
    info: dict[str, Any] = {}
    if settings.lora is not None:
        lrep = apply_lora(network, settings.lora, seed=settings.seed)
        info["lora_modules"] = len(lrep.modules)
        info["lora_params"] = lrep.n_lora_params
    # the head stacks hold the new slot's rows (the old ones are masked, not frozen: they share a tensor); a full fine-tune of an
    # existing slot (new_slot.into) trains that slot's rows too
    keep_slots = []
    if not settings.freeze_backbone and settings.into:
        keep_slots = [slot_index(base_cfg, settings.into)]
    masked = mask_old_slots(network, n_base, keep=keep_slots)
    keep = ["heads."]
    emb = getattr(getattr(getattr(network, "model", None), "embed_tokens", None), "dataset_embedding", None)
    if emb is not None and emb.weight.shape[0] > len(group_names(base_cfg)):
        # the new dataset(s) own NEW embedding-group row(s): they train; the base groups' rows stay (gradient mask by NAME: the rows
        # are the sorted group names, so a new group can sit between old ones)
        mask_rows(emb.weight, old_group_rows(base_cfg, network.config))
        keep.append("dataset_embedding")
    if settings.freeze_backbone:
        freeze_except(network, keep=keep)
    info["masked_head_params"] = masked
    info["trainable"] = trainable_parameter_count(network)
    return info


def slot_index(cfg: Any, slot: str) -> int:
    """The global index of head slot ``slot`` (its energy task without ``_energy``) in ``cfg``'s stacked heads."""
    tasks = [sl["energy_task"] for stack in (cfg.heads or {}).values() for sl in stack["slots"]]
    if f"{slot}_energy" not in tasks:
        raise ValueError(f"finetune: no head slot {slot!r} in the base ({[t.removesuffix('_energy') for t in tasks]})")
    return tasks.index(f"{slot}_energy")


def lora_variants(cfg: Any) -> list[str]:
    """The LoRA variants a construction record carries (``variants.<name>.lora`` set)."""
    variants = getattr(cfg, "variants", None) if not isinstance(cfg, dict) else cfg.get("variants")
    return sorted(n for n, v in (variants or {}).items() if (v or {}).get("lora"))


def refuse_lora_variant_base(path: str, cfg: Any) -> None:
    """A full fine-tune's base must carry no LoRA variant: the backbone trains, so every adapter trained against it would no longer
    serve what it was trained for. The 1-slot cut of the preset (the adapter folded in) is the base to use."""
    lv = lora_variants(cfg)
    if lv:
        raise ValueError(
            f"training.finetune.freeze_backbone=false: the base {path} carries LoRA variants {lv} (a release file); a full fine-tune "
            "trains the backbone those adapters were trained against. Cut the preset to fine-tune first (scripts/cut_release_slot.py "
            "<release file> <preset> <out> --full, its adapter folded in) and use the cut as training.finetune.base.checkpoint."
        )


def apply_finetune(
    train_model: torch.nn.Module, run_config: Any, settings: FinetuneSettings, *, rank: int = 0
) -> dict[str, Any]:
    """Load the base model into ``train_model.potential`` (built from the extended run config; ``run_config`` is its config,
    ``train_model.config``) and set up the PEFT + freeze."""
    network = train_model.potential
    base_cfg, base_state, base_source = _load_base(settings.base_checkpoint)
    if not settings.freeze_backbone:
        refuse_lora_variant_base(settings.base_checkpoint, base_cfg)
    # the base's presets / variants / isolated-atom references travel into every checkpoint of the run (chi.export.serving_metadata)
    remember_source(train_model, base_source)
    n_base = slot_count(base_cfg.heads)
    n_new = slot_count(run_config.heads)
    if n_new < n_base or (n_new == n_base and not settings.into):
        raise ValueError(
            f"finetune: the run config has {n_new} head slots but the base model already has {n_base}: add the new "
            "level of theory as a supervision group AFTER the base groups"
        )
    rep = transfer_base_state(network, base_state, base_cfg, run_config)
    info: dict[str, Any] = {"n_base_slots": n_base, "n_new_slots": n_new - n_base, "transfer": rep}
    if settings.embedding_init_from:
        info["embedding_rows_initialised"] = init_new_group_rows(
            network, base_state, base_cfg, run_config, settings.embedding_init_from
        )
    del base_state
    # new slot i (global slot n_base + i) starts as a COPY of this base slot's head rows
    inits = [settings.init_from, *settings.extra_init_from]
    tasks = [sl["energy_task"] for stack in base_cfg.heads.values() for sl in stack["slots"]]
    for i, init in enumerate(inits):
        if not init:
            continue
        want = f"{init}_energy"
        if want not in tasks:
            raise ValueError(
                f"finetune new slot {i}: init_from={init!r}: no base slot with energy task {want!r} ({tasks})"
            )
        copy_slot_rows(network, tasks.index(want), n_base + i)
        info.setdefault("init_from_slots", {})[n_base + i] = tasks.index(want)
    info.update(configure_trainable(network, settings, base_cfg, n_base))
    if settings.adapter_weights:
        info["adapter_weights"] = load_adapter_weights(
            train_model, settings.adapter_weights, use_ema=settings.adapter_use_ema
        )
    if rank == 0:
        logger.info(
            "finetune: %d base slots + %d new; LoRA %s; trainable %.2fM of %.1fM",
            n_base,
            n_new - n_base,
            "off" if settings.lora is None else f"r={settings.lora.rank} on {info.get('lora_modules', 0)} linears",
            info["trainable"] / 1e6,
            sum(p.numel() for p in network.parameters()) / 1e6,
        )
    return info


def load_adapter_weights(train_model: torch.nn.Module, path: str, *, use_ema: bool = True) -> dict[str, Any]:
    """Load the trainable tensors of an adapter-only checkpoint (``<iter dir>/state.pt``) into the freshly built train module, with NO
    optimizer / RNG / scheduler restore (so any GPU count): the raw weights first, then the EMA shadow over the ``requires_grad``
    parameters in order."""
    from chi.trainers.shared.checkpoint_layout import (
        join_train_state,  # lazy: checkpoint_layout -> optim -> this module
    )

    f = os.path.join(path, "state.pt") if os.path.isdir(path) else path
    state = torch.load(f, map_location="cpu", weights_only=True)
    res = train_model.load_state_dict(join_train_state(state["model"], state.get("loss_state") or {}), strict=False)
    if res.unexpected_keys:
        raise KeyError(f"adapter weights {f} have keys the model lacks: {res.unexpected_keys[:5]}")
    out: dict[str, Any] = {"file": f, "raw_tensors": len(state["model"]), "ema": False}
    if use_ema:
        shadow = state.get("ema_shadow")
        params = [p for p in train_model.parameters() if p.requires_grad]
        if shadow is None or len(shadow) != len(params):
            raise KeyError(
                f"adapter weights {f}: ema_shadow has {None if shadow is None else len(shadow)} tensors for {len(params)} "
                "trainable parameters"
            )
        with torch.no_grad():
            for p, t in zip(params, shadow, strict=True):
                p.copy_(t.to(p.device, p.dtype))
        out["ema"] = True
    return out


def file_sha256(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def adapter_checkpoint_info(settings: FinetuneSettings) -> dict[str, Any]:
    """What an adapter-only checkpoint records about its base: the native checkpoint path and the sha256 of the file."""
    return {
        "base_checkpoint": settings.base_checkpoint,
        "base_checkpoint_sha256": file_sha256(settings.base_checkpoint),
        "lora": None
        if settings.lora is None
        else {
            # the release spec (rank, alpha, targets, per_target) plus every field that shapes the adapter in a run: the export
            # rebuilds the same structure from it (chi.export.finetune_variant)
            **settings.lora.spec(),
            "dropout": settings.lora.dropout,
            "heads": None if settings.lora.heads is None else list(settings.lora.heads),
            "head_dim": settings.lora.head_dim,
        },
        "freeze_backbone": settings.freeze_backbone,
        "into": settings.into,
        "base_release": settings.base_release,
        "base_preset": settings.base_preset,
    }


# ------------------------------------------------------------------------------------------------- element references of new slots
def _trimmed_ls(x: torch.Tensor, y: torch.Tensor, n_atoms: torch.Tensor, *, iters: int = 0, n_sigma: float = 5.0):
    """Least squares ``y ~ x @ ref`` in fp64 by ``torch.linalg.lstsq`` (SVD driver, minimum-norm for absent elements): NO normal
    equations and no ridge (energies are all-electron-scale, ~1e5-1e6 eV per heavy atom, and a ridge relative to the mean diagonal
    shrinks a rare element's reference by ``lambda / (lambda + diag_j)``). ``iters > 0`` adds iterative OUTLIER trimming (frames more
    than ``n_sigma`` robust sigmas from the median per-atom residual are dropped from the next solve); the default fits every finite
    frame. Returns ``(ref, keep_mask, robust_sigma_per_atom)`` (sigma = 1.4826 x MAD of the per-atom residual of the kept frames)."""
    n_el = x.shape[1]
    keep = torch.isfinite(y) & (n_atoms > 0)
    xd = x.double()
    ref = torch.zeros(n_el, dtype=torch.float64)
    sigma = float("nan")
    for it in range(iters + 1):
        ref = torch.linalg.lstsq(xd[keep], y[keep].unsqueeze(1), driver="gelsd").solution.squeeze(1)
        r = (y - xd @ ref) / n_atoms.clamp(min=1)
        med = r[keep].median()
        sigma = 1.4826 * float((r[keep] - med).abs().median())
        if it < iters:
            keep = torch.isfinite(r) & (n_atoms > 0) & ((r - med).abs() <= n_sigma * max(sigma, 1e-6))
    return ref, keep, sigma


def _fit_diagnostics(
    x: torch.Tensor, y: torch.Tensor, n: torch.Tensor, ref: torch.Tensor, old: list[float] | None
) -> dict[str, Any]:
    """Per-element frame counts, fitted vs table references, and the residual distribution of frames with vs without Z > 36."""
    xd = x.double()
    r = (y - xd @ ref) / n.clamp(min=1)
    med = r.median()
    sig = 1.4826 * float((r - med).abs().median())
    heavy = (x[:, 37:] > 0).any(1) if x.shape[1] > 37 else torch.zeros(x.shape[0], dtype=torch.bool)

    def dist(m: torch.Tensor) -> dict[str, float]:
        if not bool(m.any()):
            return {"frames": 0}
        rr = r[m]
        return {
            "frames": int(m.sum()),
            "median_meV": 1000.0 * float(rr.median()),
            "robust_sigma_meV": 1000.0 * 1.4826 * float((rr - rr.median()).abs().median()),
            "max_abs_meV": 1000.0 * float((rr - med).abs().max()),
        }

    elems = []
    for z in range(x.shape[1]):
        cnt = int((x[:, z] > 0).sum())
        if cnt:
            elems.append(
                {"Z": z, "frames": cnt, "fitted": float(ref[z]), "table": (None if old is None else float(old[z]))}
            )
    return {
        "robust_sigma_meV": 1000.0 * sig,
        "frames_over_10_sigma": int(((r - med).abs() > 10 * max(sig, 1e-6)).sum()),
        "with_Z_gt_36": dist(heavy),
        "without_Z_gt_36": dist(~heavy),
        "elements": elems,
    }


def fit_element_refs(
    train_model: torch.nn.Module,
    run_cfg: Any,
    model_config: Any,
    *,
    out_dir: str,
    max_frames: int,
    device: Any,
    batches: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Per-element references of the NEW slot(s), one vector per reference group (``ref_groups`` of each slot; a dataset outside every
    group has its own): ``E_dft - E_net = sum_Z n_Z ref_Z`` over the first ``max_frames`` frames of the shuffled train mixture
    (``batches``: packed ``ChiBatch`` objects; default the run's train :class:`~chi.trainers.toolkit.stream.ChiDataStream`; ``model_config``:
    the network's config, ``train_model.config``), by fp64 least squares (:func:`_trimmed_ls`, SVD, no ridge, no trimming), with the network as
    initialised (copied head rows, NO element references on the new slots). With several new slots (``extra_slots``) every dataset is
    fitted against ITS slot's energy task and a reference group never spans two slots. Writes ``<out_dir>/refs_<dataset>.json``
    (``new_slot.element_refs.<ds>: <path>``) and returns per-group fit statistics (robust per-atom sigma, kept fraction, and what
    SHARING a vector costs each member)."""
    from chi.config.finetune import slot_dicts

    network = train_model.potential
    slots = slot_dicts(run_cfg)
    # the fit needs the new slots WITHOUT element references: a Hydra dict override ({}) only MERGES into the root's tables
    for grp in network.heads.values():
        refs = getattr(getattr(getattr(grp, "energy_transform", None), "element_references", None), "refs_table", None)
        if refs is not None and refs.shape[0] and float(refs[-len(slots) :].abs().sum()) != 0.0:
            raise RuntimeError(
                "fit_element_refs: a new slot still has element references (delete them with ~training.finetune.new_slot.element_refs)"
            )
    if batches is None:
        from chi.trainers.toolkit.stream import ChiDataStream

        batches = ChiDataStream(run_cfg, split="train")
    names = {i: n for n, i in dataset_key_to_id_from_config(network.config).items()}
    task_of: dict[str, str] = {}  # dataset -> the energy task of ITS new slot (<slot name>_energy)
    groups_of: dict[str, str] = {}
    for sl in slots:
        for d in sl["datasets"]:
            task_of[d] = f"{sl['name']}_energy"
        for g, members in (sl.get("ref_groups") or {}).items():
            if len({task_of.get(d) for d in members}) > 1:
                raise ValueError(f"ref_groups {g!r} spans several new slots")
            groups_of.update(dict.fromkeys(members, g))
    ds_new = list(task_of)
    pool = {d: groups_of.get(d, d) for d in ds_new}
    n_el = int(network.config.max_num_elements)
    train_model.to(device).eval()
    cols: dict[str, dict[str, list]] = {d: {"x": [], "y": [], "n": []} for d in ds_new}
    seen = 0
    for batch in batches:
        batch = batch.to(device)
        with torch.no_grad():
            den = train_model.denormalize_predictions(train_model(batch), batch)
        sid, z, valid = batch.sample_id.long(), batch.atomic_numbers.long(), batch.atom_mask
        n_s = batch.targets[next(iter(task_of.values()))].reshape(-1).shape[0]
        counts = torch.zeros(n_s, n_el, dtype=torch.float64, device=z.device)
        idx = (sid.clamp(min=0) * n_el + z.clamp(max=n_el - 1))[valid]
        counts.view(-1).index_add_(0, idx, torch.ones(idx.shape[0], dtype=torch.float64, device=z.device))
        for did in batch.dataset_id[:n_s].unique().tolist():
            d = names.get(int(did))
            if d not in cols:
                continue
            e_net = den[task_of[d]]["energy"].double().reshape(-1)  # the dataset's OWN slot
            y = batch.targets[task_of[d]].double().reshape(-1)
            ok = torch.isfinite(y) & torch.isfinite(e_net) & (batch.natoms[:n_s] > 0)
            m = ok & (batch.dataset_id[:n_s] == did)
            if not bool(m.any()):
                continue
            cols[d]["x"].append(counts[m].cpu().to(torch.int16))
            cols[d]["y"].append((y[m] - e_net[m]).cpu())
            cols[d]["n"].append(counts[m].sum(1).cpu())
            seen += int(m.sum())
        if seen >= max_frames:
            break
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    for d, c in cols.items():
        if not c["x"]:
            raise RuntimeError(f"fit_element_refs: no frames of {d} in the first {seen} train frames")
        data[d] = (torch.cat(c["x"]), torch.cat(c["y"]), torch.cat(c["n"]))
    stats: dict[str, Any] = {}
    for g in sorted(set(pool.values())):
        members = [d for d in ds_new if pool[d] == g]
        x = torch.cat([data[d][0] for d in members])
        y = torch.cat([data[d][1] for d in members])
        n = torch.cat([data[d][2] for d in members])
        ref, keep, sigma = _trimmed_ls(x, y, n)
        tables = run_cfg.data.get("element_refs") or {}
        old_tab = [float(v) for v in tables[members[0]]] if members[0] in tables else None
        diag = _fit_diagnostics(x, y, n, ref, old_tab)
        with open(os.path.join(out_dir, f"fit_diag_{g}.json"), "w") as f:
            json.dump(diag, f)
        stats[g] = {
            "datasets": members,
            "frames": int(x.shape[0]),
            "kept_fraction": float(keep.float().mean()),
            "robust_sigma_per_atom_meV": 1000.0 * sigma,
            "median_abs_per_atom_before_eV": float((y / n.clamp(min=1)).abs().median()),
            "frames_over_10_sigma": diag["frames_over_10_sigma"],
            "with_Z_gt_36": diag["with_Z_gt_36"],
            "without_Z_gt_36": diag["without_Z_gt_36"],
        }
        for d in members:
            with open(os.path.join(out_dir, f"refs_{d}.json"), "w") as f:
                json.dump([float(v) for v in ref], f)
        if len(members) > 1:
            # what SHARING one reference vector costs: per member, the robust per-atom residual of its own fit vs the pooled vector
            stats[g]["sharing_cost_meV_per_atom"] = {}
            for d in members:
                xd, yd, nd = data[d]
                _own, kd, own_sigma = _trimmed_ls(xd, yd, nd)
                r_pool = (yd - xd.double() @ ref) / nd.clamp(min=1)
                med = r_pool[kd].median()
                pool_sigma = 1.4826 * float((r_pool[kd] - med).abs().median())
                stats[g]["sharing_cost_meV_per_atom"][d] = {
                    "own_fit_robust_sigma": 1000.0 * own_sigma,
                    "pooled_fit_robust_sigma": 1000.0 * pool_sigma,
                }
    return stats
