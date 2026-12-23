# SPDX-License-Identifier: Apache-2.0
"""A fine-tune's adapter-only checkpoint (LoRA, or head-only: a new slot with the backbone frozen) -> a native Chi checkpoint that
serves it (release format 2).

A run with ``training.finetune.lora`` saves adapter-only checkpoints (``<iter dir>/state.pt``): the trainable tensors (the LoRA
``A`` / ``B`` of every adapted linear, the new head slot's rows, the new embedding-group rows), the saved construction (``chi_config``,
the EXTENDED model: the base slots plus the new one, with the base's presets carried) and the adapter record (``adapter_only``: the
base checkpoint, its sha256, the LoRA spec, the freeze settings). :func:`export_finetune_variant` writes ONE native file holding:

* the base network (grown by the new slot of a new-slot fine-tune), with the adapted linears' weights the BASE weights (never folded);
* a LoRA variant ``variants[<name>] = {lora: {rank, alpha, targets[, per_target]}, slot, datasets, embedding_group, sha256, trained,
  eval[, owns_slot: false]}`` whose adapters sit in the model's variant store (``ChiModel.variants``): an OWNING variant for a new-slot
  fine-tune, a REPLACING one (no datasets of its own) for an adapter trained on datasets the base already serves;
* the base presets unchanged plus the variant's preset(s) (exclusive: ``ChiModel.select_preset`` serves them from a copy with the
  adapter folded in, ``fold_adapters``).

:func:`export_lora_onto_release` writes a fine-tune of a 1-slot cut BACK onto the full release file as a replacing variant preset of
the cut slot: every release tensor and preset unchanged, one variant + one preset added. A cut of a LoRA-served preset trained on the
backbone with that preset's adapter folded in (two stages): the variant is the two adapters combined (``combine_stage_adapters`` on
disjoint modules; on shared modules :func:`stack_adapters`, the rank-concatenated adapter, exact in exact arithmetic).

:func:`export_lora_merged` writes the other form: ONE standalone native file of the run's own construction with the adapter folded
into the weights (``fold_adapters``, on the CPU: the op order of the serving fold). It is the export of a fine-tune of a 1-slot base
cut from a release file (:mod:`chi.export.release_slot`): with ``preset=`` it carries ONE plain preset (a copy of the preset the base was cut for) and is served by that name; without, it is a format-1 file served by dataset NAME.

The rebuild of the train network (:func:`rebuild_train_model`) is the run's own: the saved construction, the base transferred by
:func:`chi.finetune.new_slot.transfer_base_state`, the PEFT structure of :func:`chi.finetune.finetune.configure_trainable` from the saved
adapter record, then the saved trainable tensors. The same rebuild serves as "the train network with LoRA" that the exported variant
preset must reproduce.

Which weights: every export and the rebuild take ``weights`` = ``"ema"`` (the EMA shadow the run kept, the default of the exports) or
``"raw"`` (the optimizer's last weights). The training network holds the raw weights; a served fine-tune carries the EMA shadow unless
exported with ``weights="raw"``. ``"ema"`` on a run that kept no EMA refuses (:class:`ExportWeightsError`); nothing falls back. The
export lines name the weights exported.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from nvalchemi_models.models.chi import ChiConfig, ChiModel
from nvalchemi_models.models.chi.training import (
    ChiRuntimeOptions,
    LoRAConfig,
    build_training_potential,
    combine_stage_adapters,
    fold_adapters,
    lora_state_dict,
    training_runtime,
)

from chi.export.serving_metadata import dataset_names, slot_names
from chi.finetune.finetune import (
    FinetuneSettings,
    configure_trainable,
    file_sha256,
    load_adapter_weights,
    load_base,
    slot_count,
)
from chi.finetune.new_slot import transfer_base_state
from chi.trainers.toolkit.model import ChiTrainModel


WEIGHTS = ("ema", "raw")  # the EMA shadow the run kept | the optimizer's last weights


class ExportWeightsError(ValueError):
    """The asked weight set is not in the adapter checkpoint (``weights="ema"`` on a run that kept no EMA shadow), or is unknown."""


__all__ = [
    "ExportReport",
    "MergedReport",
    "export_lora_merged",
    "export_lora_onto_release",
    "stack_adapters",
    "export_finetune_variant",
    "lora_settings",
    "plain_network_state",
    "read_adapter_checkpoint",
    "rebuild_train_model",
    "set_variant_adapters",
]

logger = logging.getLogger(__name__)

_PARAMETRIZED = ".parametrizations.weight.original"
_RELEASE_KEYS = ("format_version", "presets", "variants", "iso_atom_refs")


@dataclass
class ExportReport:
    """What :func:`export_finetune_variant` wrote."""

    path: str
    variant: str
    preset: str
    slot: str
    datasets: list[str]
    embedding_group: str | None
    adapters: int  # adapted linears
    base_checkpoint: str
    ema: bool
    lines: list[str] = field(default_factory=list)
    presets: list[str] = field(default_factory=list)
    owns_slot: bool = True


def read_adapter_checkpoint(path: str | os.PathLike) -> dict[str, Any]:
    """The ``state.pt`` of an adapter-only iter dir (or the file itself), checked to be a single-network adapter-only checkpoint (a LoRA
    fine-tune, or a head-only one: ``adapter_only.lora`` null)."""
    f = Path(path) / "state.pt" if Path(path).is_dir() else Path(path)
    state = torch.load(f, map_location="cpu", weights_only=True)
    adapter = state.get("adapter_only")
    if adapter is None:
        raise ValueError(
            f"{f} is not an adapter-only checkpoint (no adapter_only record): a full save holds the whole network"
        )
    record = state.get("chi_config")
    if not isinstance(record, Mapping) or "heads" not in record:
        raise ValueError(
            f"{f}: no single-network construction record (chi_config); a multi-student checkpoint is not exported here"
        )
    state["_file"] = str(f)
    return state


def lora_settings(adapter: Mapping[str, Any], base_checkpoint: str | None = None) -> FinetuneSettings:
    """The fine-tune settings an adapter record was saved with (what rebuilds the run's PEFT structure)."""
    return FinetuneSettings(
        base_checkpoint=str(base_checkpoint or adapter["base_checkpoint"]),
        lora=None if adapter.get("lora") is None else LoRAConfig.from_cfg(dict(adapter["lora"])),
        freeze_backbone=bool(adapter.get("freeze_backbone", True)),
    )


def _need_lora(adapter: Mapping[str, Any], form: str) -> None:
    """The folding exports (``--merged``, ``--onto-release``) fold an adapter: a run that trained none is the head-only form."""
    if adapter.get("lora") is None:
        raise ValueError(
            f"the run trained no LoRA adapter (a head-only fine-tune of a new slot): {form} folds an adapter; export it without "
            f"{form} (export_finetune_variant writes its slot as a head-only variant)"
        )


def _direct_forces(cfg: Mapping[str, Any]) -> bool:
    return any("direct" in str((spec or {}).get("kind", "")) for spec in (cfg.get("heads") or {}).values())


def rebuild_train_model(
    adapter_dir: str | os.PathLike,
    *,
    base_checkpoint: str | None = None,
    runtime: ChiRuntimeOptions | None = None,
    weights: str,
    device: torch.device | str = "cpu",
    check_sha: bool = True,
) -> tuple[ChiTrainModel, dict[str, Any]]:
    """The run's train network with its LoRA adapter (if it trained one), rebuilt from an adapter-only checkpoint and its base: ``(train model, state.pt)``.
    ``runtime`` defaults to the training runtime of the bf16 line (``training_runtime()``); the head kind sets ``direct_forces``.
    ``weights``: ``"ema"`` (the run's EMA shadow; refuses when it kept none) or ``"raw"``."""
    if weights not in WEIGHTS:
        raise ExportWeightsError(f"weights={weights!r}: one of {WEIGHTS}")
    state = read_adapter_checkpoint(adapter_dir)
    if weights == "ema" and state.get("ema_shadow") is None:
        raise ExportWeightsError(
            f"adapter checkpoint {adapter_dir} has no EMA shadow (the run kept no EMA): export it with weights='raw' (--weights raw)"
        )
    adapter = state["adapter_only"]
    settings = lora_settings(adapter, base_checkpoint)
    want = adapter.get("base_checkpoint_sha256")
    if check_sha and want and file_sha256(settings.base_checkpoint) != want:
        raise ValueError(
            f"base checkpoint {settings.base_checkpoint} is not the file the adapter was trained on (sha256 differs from the "
            f"adapter record's {want[:12]}...)"
        )
    record = dict(state["chi_config"])
    cfg = ChiConfig(**record)
    if runtime is None:
        runtime = training_runtime(direct_forces=_direct_forces(record), use_compile=False)
    network = build_training_potential(cfg, runtime, device=torch.device(device))
    base_cfg, base_state = load_base(settings.base_checkpoint)
    transfer_base_state(network, base_state, base_cfg, cfg)
    del base_state
    configure_trainable(network, settings, base_cfg, slot_count(base_cfg.heads))
    train_model = ChiTrainModel(network).to(device)
    load_adapter_weights(train_model, state["_file"], use_ema=weights == "ema")
    state["_ema"] = weights == "ema"
    return train_model.eval(), state


def plain_network_state(network: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The network's state under the native keys with the LoRA structure removed: each adapted linear's ``weight`` is its BASE weight
    (``<linear>.parametrizations.weight.original``), the adapter tensors are left out (:func:`lora_state_dict` holds them)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in network.state_dict().items():
        if ".parametrizations.weight." in k:
            if k.endswith(_PARAMETRIZED):
                out[k[: -len(_PARAMETRIZED)] + ".weight"] = v.detach().cpu().clone()
            continue
        out[k] = v.detach().cpu().clone()
    return out


def set_variant_adapters(model: ChiModel, variant: str, adapters: Mapping[str, torch.Tensor]) -> None:
    """Copy an adapter (``{<module path>.lora_A / .lora_B: tensor}``, :func:`lora_state_dict`) into ``model``'s store of ``variant``.

    The ONE place that writes the store's layout. It is stated in the docstring of ``VariantAdapters`` (``nvalchemi_models.models.chi.model``):
    one float32 buffer per adapter tensor, named by the key with every ``.`` replaced by ``/``, on the child module ``variant`` of
    ``model.variants`` (state key ``variants.<variant>.<module/path/lora_A>``); ``model.variants.adapters(variant)`` reads it back
    under the dotted keys. The set of keys must equal the store's (built from the variant's ``lora`` spec on this model)."""
    holder = getattr(model.variants, variant)
    store = model.variants.adapters(variant)
    missing, extra = sorted(set(store) - set(adapters)), sorted(set(adapters) - set(store))
    if missing or extra:
        raise KeyError(
            f"variant {variant!r}: the adapter does not fit the store of its lora spec: missing {missing[:4]}, unexpected {extra[:4]} "
            f"({len(missing)} / {len(extra)})"
        )
    with torch.no_grad():
        for k, v in adapters.items():
            buf = holder.get_buffer(k.replace(".", "/"))
            if tuple(buf.shape) != tuple(v.shape):
                raise ValueError(f"variant {variant!r}: {k} has shape {tuple(v.shape)}, the store {tuple(buf.shape)}")
            buf.copy_(v.to(buf.device, buf.dtype))


_SLOT_STACK = (
    "gate_W",
    "up_W",
    "down_W",
    "down_b",
    "coefficients",
)  # dim 0 = head slot (the release format's growth rules)


def _slot_datasets(record: Mapping[str, Any], slot: str) -> list[str]:
    return next(
        list(s.get("datasets") or [])
        for spec in (record.get("heads") or {}).values()
        for s in spec.get("slots") or []
        if str(s.get("energy_task", "")).removesuffix("_energy") == slot
    )


def _group_of(record: Mapping[str, Any], dataset: str) -> str:
    return str((record.get("dataset_embedding_groups") or {}).get(dataset, dataset))


def _base_rows(plain: dict[str, torch.Tensor], base_state: Mapping[str, torch.Tensor], n_base: int, *, restore: bool):
    """The base-owned part of every tensor the run carries over unchanged: tensors of the base's shape whole, and the base slots' rows
    of the slot-stacked head tensors. Remapped-by-name tensors (the per-dataset tables, the embedding rows of a grown namespace) are not
    compared here (transfer_base_state's own tests cover them). Returns ``{key: max |diff|}`` of the differing ones; with ``restore`` the
    base values are written back into ``plain`` (an EMA shadow drifts by rounding on parameters that never moved)."""
    diffs: dict[str, float] = {}
    for k, v in plain.items():
        b = base_state.get(k)
        if b is None:
            continue
        if tuple(b.shape) == tuple(v.shape):
            sel = (slice(None),)
        elif (
            k.rsplit(".", 1)[-1] in _SLOT_STACK
            and v.ndim
            and v.shape[0] > n_base
            and tuple(v.shape[1:]) == tuple(b.shape[1:])
        ):
            sel = (slice(0, n_base),)
        else:
            continue
        got = v[sel]
        want = b.to(got.dtype)
        if not torch.equal(got, want):
            diffs[k] = float((got.double() - want.double()).abs().max())
            if restore:
                v[sel] = want
    return diffs


def own_identity(
    record: Mapping[str, Any], base_model_id: str | None, *, name: str, version: int = 0, size: str | None = None
) -> dict[str, str]:
    """The identity of a fine-tuned file: ``model_id = <name>-<version>-<size>-<cons|direct>`` (the model package's
    ``model_identity`` validates it), ``size`` defaulting to the base release's. A fine-tune is NOT the released model: an id equal to
    the base release's is refused."""
    from nvalchemi_models.models.chi._presets import model_identity

    if not name:
        raise ValueError("name= is required: the fine-tune's own model name (never the base release's)")
    if size is None:
        if base_model_id is None:
            raise ValueError("size= is needed: no base release identity to take the size from")
        size = str(base_model_id).split("-")[2]
    kind = "direct" if _direct_forces(record) else "cons"
    ident = model_identity(f"{name}-{int(version)}-{size}-{kind}")
    if base_model_id is not None and ident["model_id"] == base_model_id:
        raise ValueError(
            f"model_id {ident['model_id']!r} is the base release's: give the fine-tune its own name / version"
        )
    return ident


def _provenance(trained: Any, base_model_id: str | None, base_file: str) -> str:
    """The variant's ``trained`` text with the base release it is a fine-tune of (id + file sha256)."""
    note = f"fine-tune of {base_model_id} (sha256 {file_sha256(base_file)})"
    return f"{trained}; {note}" if trained else note


def export_finetune_variant(
    adapter_dir: str | os.PathLike,
    out_path: str | os.PathLike,
    *,
    variant: str,
    theory: str,
    preset: str | None = None,
    presets: Mapping[str, Mapping[str, Any]] | None = None,
    replaces: str | None = None,
    domain: str = "periodic",
    charge_spin: bool = False,
    base_checkpoint: str | None = None,
    weights: str = "ema",
    trained: Any = "",
    eval: Any = "",  # noqa: A002 -- the release format's field name
    name: str,
    version: int = 0,
    size: str | None = None,
) -> ExportReport:
    """Write the native checkpoint serving the fine-tune in ``adapter_dir`` as variant ``variant``: a LoRA variant, or for a run that
    trained no LoRA (``training.finetune.lora`` off, backbone frozen: the new slot's head rows and embedding rows only) a HEAD-ONLY
    variant (``lora`` null, no adapter tensors; the release format's owning variant whose rows are its whole content).

    Two kinds, read off the saved construction against the base:

    * a NEW-SLOT fine-tune (the run grew the base by one head slot owning new datasets, e.g. a new level of theory): an owning variant
      (its slot, its datasets, its embedding group when it has one) and one preset per new embedding group: ``presets`` =
      ``{name: {"datasets": [...], "theory": ..., "domain": ..., "charge_spin": ...}}`` (omitted keys take ``theory`` / ``domain`` /
      ``charge_spin``), or a single preset ``preset`` (default: the variant's name) over every new dataset when they share one group;
    * an ADAPTER-ONLY fine-tune on datasets the base already serves (``training.finetune.new_slot.into``: no new slot): a replacing
      variant (``owns_slot: false``, no datasets of its own) with one preset ``preset`` re-serving the datasets of the base preset
      ``replaces`` (its slot, embedding group, domain and charge / spin; ``theory`` is the variant's). LoRA only: without an adapter
      such a run trains nothing (the base slots are masked), and it is refused.

    The frozen base rows must come out of the run bitwise the base's: on the raw weights a difference refuses; on the EMA shadow
    (``weights="ema"``, the default; ``"raw"`` the optimizer's last weights) they are restored from the base and the drift is logged. The file gets
    its OWN identity (:func:`own_identity` from ``name`` / ``version`` / ``size``); the base's id + file sha256 go into the variant's
    ``trained`` text and the export lines. The serving record is the base file's. The file is reloaded and checked before returning."""
    train_model, state = rebuild_train_model(adapter_dir, base_checkpoint=base_checkpoint, weights=weights)
    ema = bool(state.get("_ema"))
    adapter = state["adapter_only"]
    base_path = str(base_checkpoint or adapter["base_checkpoint"])
    base = ChiModel.from_checkpoint(base_path, device="cpu")
    base_rec = base.config.model_dump()
    base_state = {k: v.detach().cpu() for k, v in base.potential.state_dict().items()}
    record = copy.deepcopy(dict(state["chi_config"]))
    lora = None if adapter.get("lora") is None else LoRAConfig.from_cfg(dict(adapter["lora"]))
    variants = dict(record.get("variants") or {})
    table = dict(record.get("presets") or {})
    if variant in variants:
        raise ValueError(f"variant {variant!r} already exists in the record ({sorted(variants)})")
    base_slots = slot_names(base_rec)
    new_slots = [s for s in slot_names(record) if s not in set(base_slots)]
    new_presets: dict[str, dict[str, Any]] = {}
    if not new_slots:
        new_ds = sorted(set(dataset_names(record)) - set(dataset_names(base_rec)))
        if new_ds:
            raise ValueError(
                f"the run adds datasets {new_ds} to a base slot (a riding variant): not exported here; train them in a new slot"
            )
        if lora is None:
            raise ValueError(
                "the run trained no LoRA adapter and adds no head slot: nothing to export (a fine-tune on the base's datasets needs "
                "training.finetune.lora; a head-only fine-tune trains a new slot)"
            )
        if replaces is None or replaces not in table:
            raise ValueError(
                f"an adapter-only fine-tune on the base's datasets exports as a replacing variant: name the base preset it re-serves "
                f"(replaces=, one of {sorted(table)})"
            )
        rp = table[replaces]
        if rp.get("variant") is not None:
            raise ValueError(f"replaces={replaces!r} is itself a variant preset; name a base preset")
        slot = str(rp["slot"])
        var_datasets: list[str] = []
        group = None
        pname = preset or variant
        new_presets[pname] = {
            **{k: copy.deepcopy(v) for k, v in rp.items() if k != "route"},
            "theory": theory,
            "variant": variant,
        }
        owns = False
    elif len(new_slots) == 1:
        slot = new_slots[0]
        var_datasets = sorted(set(_slot_datasets(record, slot)) - set(dataset_names(base_rec)))
        if not var_datasets:
            raise ValueError(f"the new slot {slot!r} adds no dataset over the base")
        groups = sorted({_group_of(record, d) for d in var_datasets})
        group = groups[0] if len(groups) == 1 else None
        if presets is None:
            if len(groups) > 1:
                raise ValueError(
                    f"the new datasets {var_datasets} sit in {len(groups)} embedding groups {groups}: name one preset per group (presets=)"
                )
            presets = {preset or variant: {"datasets": var_datasets}}
        covered: list[str] = []
        for pname, spec in presets.items():
            ds = sorted(spec.get("datasets") or [])
            bad = [d for d in ds if d not in var_datasets]
            pg = sorted({_group_of(record, d) for d in ds})
            if not ds or bad or len(pg) != 1:
                raise ValueError(
                    f"preset {pname!r}: datasets {ds} must be new datasets of the slot ({var_datasets}) in ONE embedding group (got {pg})"
                )
            covered += ds
            new_presets[pname] = {
                "slot": slot,
                "datasets": ds,
                "embedding_group": pg[0],
                "domain": spec.get("domain", domain),
                "charge_spin": bool(spec.get("charge_spin", charge_spin)),
                "theory": spec.get("theory", theory),
                "dispersion": "none",
                "variant": variant,
            }
        if sorted(covered) != var_datasets:
            raise ValueError(
                f"the presets cover {sorted(covered)}; every new dataset {var_datasets} needs exactly one"
            )
        owns = True
    else:
        raise ValueError(
            f"the run adds {len(new_slots)} head slots {new_slots}: one variant owns at most one new slot"
        )
    clash = sorted(set(new_presets) & set(table))
    if clash:
        raise ValueError(f"preset name(s) {clash} already exist in the record ({sorted(table)})")
    spec_v: dict[str, Any] = {
        "lora": None if lora is None else lora.spec(),
        "slot": slot,
        "datasets": list(var_datasets),
        "embedding_group": group,
        "sha256": None,
        "trained": _provenance(trained, base_rec.get("model_id"), base_path),
        "eval": eval,
    }
    if not owns:
        spec_v["owns_slot"] = False
    variants[variant] = spec_v
    table.update(new_presets)
    record.update(format_version=2, variants=variants, presets=table)
    ident = own_identity(record, base_rec.get("model_id"), name=name, version=version, size=size)
    record.update(ident)
    network = train_model.potential
    plain = plain_network_state(network)
    adapters = {} if lora is None else lora_state_dict(network)
    drift = _base_rows(plain, base_state, len(base_slots), restore=ema)
    if drift and not ema:
        worst = sorted(drift.items(), key=lambda kv: -kv[1])[:4]
        raise ValueError(
            f"the run changed frozen base rows ({len(drift)} tensors, worst {worst}): not a fine-tune of this base"
        )
    # the base file's serving record travels with it (linear_gemm_impl, precision class, served preset): a default ChiServing
    # would serve the decoder linears on another GEMM than the base does
    out = ChiModel(ChiConfig(**record), serving=base.serving, device="cpu")
    out.potential.load_state_dict(plain, strict=True)
    if lora is not None:
        set_variant_adapters(out, variant, adapters)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.save_checkpoint(out_path)
    # the file round-trips: base state, adapters, serving record
    back = ChiModel.from_checkpoint(str(out_path), device="cpu")
    if back.serving != base.serving:
        raise RuntimeError(f"{out_path}: the serving record {back.serving} is not the base's {base.serving}")
    bad = [k for k, v in plain.items() if not torch.equal(back.potential.state_dict()[k].cpu(), v)]
    if lora is not None:
        got = back.variants.adapters(variant)
        bad += [k for k, v in adapters.items() if not torch.equal(got[k].cpu(), v.float())]
    if bad:
        raise RuntimeError(f"{out_path}: the reloaded file differs from what was written under {bad[:4]} ({len(bad)})")
    kind = "owning slot" if owns else f"replacing (re-serves {replaces!r})"
    adapted = (
        "head-only (no LoRA: the slot's rows)"
        if lora is None
        else f"LoRA r{lora.rank} alpha {lora.alpha} on {len(adapters) // 2} linears"
    )
    lines = [
        f"variant {variant!r} [{kind}]: slot {slot!r}, datasets {var_datasets}, embedding group {group!r}, {adapted}; "
        f"presets {sorted(new_presets)} ({theory}); base {base_path}; "
        f"weights {'ema (the EMA shadow)' if ema else 'raw'}",
        f"frozen base rows: {'bitwise the base' if not drift else f'{len(drift)} tensors restored from the base (EMA drift max {max(drift.values()):.3e})'}",
        f"base presets kept: {sorted(p for p in table if p not in new_presets)}",
    ]
    for line in lines:
        logger.info(line)
    return ExportReport(
        path=str(out_path),
        variant=variant,
        preset=sorted(new_presets)[0],
        slot=slot,
        datasets=list(var_datasets),
        embedding_group=group,
        adapters=len(adapters) // 2,
        base_checkpoint=base_path,
        ema=ema,
        lines=lines,
        presets=sorted(new_presets),
        owns_slot=owns,
    )


@dataclass
class MergedReport:
    """What :func:`export_lora_merged` wrote."""

    path: str
    adapters: int  # folded linears
    base_checkpoint: str
    model_id: str
    base_model_id: str | None
    ema: bool
    slots: list[str]
    lines: list[str] = field(default_factory=list)


def export_lora_merged(
    adapter_dir: str | os.PathLike,
    out_path: str | os.PathLike,
    *,
    base_checkpoint: str | None = None,
    weights: str = "ema",
    name: str,
    version: int = 0,
    size: str | None = None,
    preset: str | None = None,
    preset_like: str | tuple[str, str] | None = None,
    theory: str | None = None,
) -> MergedReport:
    """Write the run's network with its LoRA adapter FOLDED into the weights as one standalone native checkpoint (the run's saved
    construction, the base file's serving record). The frozen base rows must come out of the run bitwise the base's (raw weights; the
    EMA shadow's drift is restored from the base, as in :func:`export_finetune_variant`). The file is reloaded and checked: its state is
    exactly the folded state.

    The carried release metadata is dropped (a LoRA preset would serve from an empty adapter store, and the other slots' presets would
    serve a backbone the fine-tune moved). With ``preset`` the file carries ONE plain preset of that name (no variant): a copy of
    ``preset_like``, a preset of the run's carried record (its name) or of a release file (``(release file, preset name)``: the preset
    a 1-slot base was cut for), so the file is served by preset name (``ChiModel.select_preset``) and asking it for any other preset
    raises, listing this one. Without ``preset`` the file is format 1, served by dataset NAME.

    Identity: the file is NOT the released model, so it never carries the base's identity. ``name`` (required, ``[a-z][a-z0-9]*``) and
    ``version`` give ``model_id = <name>-<version>-<size>-<cons|direct>``; ``size`` defaults to the size field of the base release's
    ``model_id`` (the ``preset_like`` release, else the run's carried record, else the base file). The base's identity goes to the
    export lines only."""
    train_model, state = rebuild_train_model(adapter_dir, base_checkpoint=base_checkpoint, weights=weights)
    ema = bool(state.get("_ema"))
    adapter = state["adapter_only"]
    _need_lora(adapter, "--merged")
    base_path = str(base_checkpoint or adapter["base_checkpoint"])
    base = ChiModel.from_checkpoint(base_path, device="cpu")
    base_state = {k: v.detach().cpu() for k, v in base.potential.state_dict().items()}
    record = copy.deepcopy(dict(state["chi_config"]))
    # the merged file is format 1: a carried preset table would serve LoRA presets from an EMPTY adapter store, and its base presets
    # name slots the folded weights no longer serve as trained (the adapter moved the backbone under every slot)
    carried = copy.deepcopy(record.get("presets") or {})
    dropped = sorted(carried)
    for k in _RELEASE_KEYS:
        record.pop(k, None)
    serving = base.serving.model_copy(update={"preset": preset})
    if preset is not None:
        if isinstance(preset_like, tuple):
            like_rec = ChiModel.from_checkpoint(preset_like[0], device="cpu").config.model_dump()
            like = (like_rec.get("presets") or {}).get(preset_like[1])
        else:
            like_rec = state["chi_config"]
            like = carried.get(preset_like) if preset_like else None
        if like is None:
            raise ValueError(
                f"preset={preset!r} needs preset_like: a preset of the run's record ({sorted(carried)}) or (release file, name)"
            )
        spec_p = {k: copy.deepcopy(v) for k, v in like.items() if k not in ("route", "variant")}
        spec_p.update(variant=None, theory=theory or like.get("theory", ""))
        missing = sorted(set(spec_p.get("datasets") or []) - set(record.get("dataset_list") or []))
        if spec_p.get("slot") not in slot_names(record) or missing:
            raise ValueError(
                f"preset {preset!r}: slot {spec_p.get('slot')!r} / datasets {missing} are not served by the run's network"
            )
        record.update(format_version=2, presets={preset: spec_p})
    else:
        like_rec = {}
    base_ident = next(
        (
            r.get("model_id")
            for r in (like_rec, state["chi_config"], base.config.model_dump())
            if r and r.get("model_id")
        ),
        None,
    )  # the preset's release, else the run's carried record, else the base file the run fine-tuned
    ident = own_identity(record, base_ident, name=name, version=version, size=size)
    record.update(ident)
    network = train_model.potential
    plain = plain_network_state(network)
    adapters = {k: v.detach().cpu() for k, v in lora_state_dict(network).items()}
    drift = _base_rows(plain, base_state, slot_count(base.config.heads), restore=ema)
    if drift and not ema:
        worst = sorted(drift.items(), key=lambda kv: -kv[1])[:4]
        raise ValueError(
            f"the run changed frozen base rows ({len(drift)} tensors, worst {worst}): not a fine-tune of this base"
        )
    spec = dict(adapter["lora"])
    folded = fold_adapters(
        plain, adapters, rank=int(spec["rank"]), alpha=float(spec["alpha"]), per_target=spec.get("per_target")
    )
    out = ChiModel(ChiConfig(**record), serving=serving, device="cpu")
    out.potential.load_state_dict(plain, strict=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.save_checkpoint(out_path)
    back = ChiModel.from_checkpoint(str(out_path), device="cpu")
    if back.serving != serving:
        raise RuntimeError(f"{out_path}: the serving record {back.serving} is not the one written {serving}")
    got = back.potential.state_dict()
    bad = [k for k, v in plain.items() if not torch.equal(got[k].cpu(), v)]
    if bad:
        raise RuntimeError(f"{out_path}: the reloaded file differs from what was written under {bad[:4]} ({len(bad)})")
    slots = slot_names(record)
    lines = [
        f"merged export {ident['model_id']}: LoRA r{spec['rank']} alpha {spec['alpha']} folded into {len(folded)} linears; slots "
        f"{slots}; base {base_path} (release identity {base_ident}); weights {'ema (the EMA shadow)' if ema else 'raw'}",
        f"frozen base rows: {'bitwise the base' if not drift else f'{len(drift)} tensors restored from the base (EMA drift max {max(drift.values()):.3e})'}",
        (f"one plain preset {preset!r} (served by preset name)" if preset else "format 1 (served by dataset name)")
        + (f"; dropped the carried presets {dropped}" if dropped else ""),
    ]
    for line in lines:
        logger.info(line)
    return MergedReport(
        path=str(out_path),
        adapters=len(folded),
        base_checkpoint=base_path,
        model_id=ident["model_id"],
        base_model_id=base_ident,
        ema=ema,
        slots=slots,
        lines=lines,
    )


def _lora_rank_alpha(spec: Mapping[str, Any]) -> tuple[LoRAConfig, set[str]]:
    cfg = LoRAConfig.from_cfg(dict(spec))
    if cfg.heads is not None:
        raise ValueError(f"a head-restricted adapter (heads={cfg.heads}) is not combined here")
    return cfg, set(cfg.targets)


def stack_adapters(
    stage1: tuple[Mapping[str, Any], Mapping[str, torch.Tensor]],
    stage2: tuple[Mapping[str, Any], Mapping[str, torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """ONE adapter equal (in exact arithmetic) to stage 1 then stage 2 on the SAME modules: per module, ``A = [A1; A2]`` and
    ``B = [s1 B1 | s2 B2]`` at rank ``r1 + r2`` with ``alpha = rank`` (scale 1), so ``B A = s1 B1 A1 + s2 B2 A2``; a module only one stage
    adapts keeps its pair, ``B`` scaled, at that stage's rank. Returns ``(adapters, spec)`` (``spec``: the variant's lora spec, every
    target in ``per_target``). The fold of the result rounds once where the two stages rounded twice (fp32 ulps of the weights)."""
    (spec1, ad1), (spec2, ad2) = stage1, stage2
    c1, t1 = _lora_rank_alpha(spec1)
    c2, t2 = _lora_rank_alpha(spec2)

    def mods(ad: Mapping[str, torch.Tensor]) -> set[str]:
        return {k.rsplit(".lora_", 1)[0] for k in ad if k.endswith((".lora_A", ".lora_B"))}

    m1, m2 = mods(ad1), mods(ad2)
    out: dict[str, torch.Tensor] = {}
    per: dict[str, dict[str, Any]] = {}
    for m in sorted(m1 | m2):
        t = m.rsplit(".", 1)[-1]
        parts = []
        for c, ad, inside in ((c1, ad1, m in m1), (c2, ad2, m in m2)):
            if inside:
                r, a = c.rank_alpha(t)
                parts.append((ad[f"{m}.lora_A"].float(), ad[f"{m}.lora_B"].float() * (float(a) / int(r))))
        a_cat = torch.cat([p[0] for p in parts], 0)
        b_cat = torch.cat([p[1] for p in parts], 1)
        rank = int(a_cat.shape[0])
        if per.setdefault(t, {"rank": rank, "alpha": float(rank)})["rank"] != rank:
            raise ValueError(
                f"target {t!r}: its modules are adapted by different stages (rank {per[t]['rank']} vs {rank})"
            )
        out[f"{m}.lora_A"], out[f"{m}.lora_B"] = a_cat, b_cat
    first = sorted(per)[0]
    spec = {"rank": per[first]["rank"], "alpha": per[first]["alpha"], "targets": sorted(t1 | t2),
            "per_target": {t: per[t] for t in sorted(per)}}  # fmt: skip
    return out, spec


@dataclass
class ReleaseExportReport:
    """What :func:`export_lora_onto_release` wrote."""

    path: str
    variant: str
    preset: str
    slot: str
    cut_preset: str
    combined: str  # "single" | "combine" (disjoint stages) | "stacked" (rank-concatenated)
    model_id: str
    base_model_id: str | None
    adapters: int
    ema: bool
    lines: list[str] = field(default_factory=list)


def export_lora_onto_release(
    adapter_dir: str | os.PathLike,
    release_file: str,
    out_path: str | os.PathLike,
    *,
    cut_preset: str,
    variant: str,
    preset: str,
    theory: str | None = None,
    weights: str = "ema",
    trained: Any = "",
    eval: Any = "",  # noqa: A002 -- the release format's field name
    name: str,
    version: int = 0,
    size: str | None = None,
) -> ReleaseExportReport:
    """Write ``release_file`` plus the LoRA fine-tune in ``adapter_dir`` (trained on the 1-slot cut of ``cut_preset``,
    :mod:`chi.export.release_slot`) as the replacing variant ``variant`` served by the new preset ``preset`` (a copy of ``cut_preset``:
    its slot, datasets, embedding group, domain; ``theory`` defaults to its own).

    Checked: the adapter's base is exactly the cut of ``cut_preset`` of this release (bitwise); the run trained the adapter only (the
    slot's head rows and the base backbone bitwise the cut's; on the EMA shadow its drift is ignored, the rows are the release's anyway);
    the written file reloads with every release tensor, variant and preset bitwise unchanged."""
    from chi.export.release_slot import cut_slot
    from chi.export.serving_metadata import carry_serving_metadata

    train_model, state = rebuild_train_model(adapter_dir, weights=weights)
    ema = bool(state.get("_ema"))
    adapter = state["adapter_only"]
    _need_lora(adapter, "--onto-release")
    cut_path = str(adapter["base_checkpoint"])
    cut_state, _, info = cut_slot(release_file, cut_preset)
    cut = ChiModel.from_checkpoint(cut_path, device="cpu")
    cut_sd = {k: v.detach().cpu() for k, v in cut.potential.state_dict().items()}
    bad = sorted(
        k
        for k in set(cut_sd) | set(cut_state)
        if k not in cut_sd or k not in cut_state or not torch.equal(cut_sd[k], cut_state[k])
    )
    if bad:
        raise ValueError(
            f"the adapter's base {cut_path} is not the cut of preset {cut_preset!r} of {release_file} (differs under {bad[:4]}, {len(bad)})"
        )
    network = train_model.potential
    plain = plain_network_state(network)
    drift = _base_rows(plain, cut_sd, 1, restore=False)
    if drift and not ema:
        worst = sorted(drift.items(), key=lambda kv: -kv[1])[:4]
        raise ValueError(
            f"the run changed rows of the cut ({len(drift)} tensors, worst {worst}): only the adapter exports onto the release"
        )
    ad2 = {k: v.detach().cpu() for k, v in lora_state_dict(network).items()}
    spec2 = dict(adapter["lora"])
    release = ChiModel.from_checkpoint(release_file, device="cpu")
    rec = release.config.model_dump()
    rel_sd = {k: v.detach().cpu() for k, v in release.potential.state_dict().items()}
    v1 = info["folded_variant"]
    if v1 is None:
        adapters, spec, how = ad2, LoRAConfig.from_cfg(spec2).spec(), "single"
    else:
        spec1 = dict(rec["variants"][v1]["lora"])
        ad1 = {k: v.detach().cpu() for k, v in release.variants.adapters(v1).items()}
        shared = {k.rsplit(".lora_", 1)[0] for k in ad1} & {k.rsplit(".lora_", 1)[0] for k in ad2}
        if shared:
            adapters, spec = stack_adapters((spec1, ad1), (spec2, ad2))
            how = "stacked"
        else:
            # stage 2 trained on the teacher + stage 1 folded: the cut's backbone (checked bitwise inside)
            _, adapters, spec = combine_stage_adapters(rel_sd, (spec1, ad1), cut_sd, (spec2, ad2))
            how = "combine"
    variants = dict(rec.get("variants") or {})
    table = dict(rec.get("presets") or {})
    if variant in variants or preset in table:
        raise ValueError(f"variant {variant!r} / preset {preset!r} already exist in the release")
    # the release's own serving metadata, through the by-name carry rules (nothing is dropped: the namespace is the release's)
    carried = carry_serving_metadata(rec, release.config, saved_variants=set(variants), strict=True, log=logger.info)
    src = table[info["preset"]]
    base_spec = {k: copy.deepcopy(v) for k, v in src.items() if k not in ("route", "variant")}
    new_variant = {"lora": spec, "slot": info["slot"], "datasets": [], "embedding_group": None, "sha256": None,
                   "trained": _provenance(trained, rec.get("model_id"), release_file), "eval": eval, "owns_slot": False}  # fmt: skip
    record = {**rec, **carried}
    ident = own_identity(rec, rec.get("model_id"), name=name, version=version, size=size)
    record.update(ident)
    record["variants"] = {**dict(carried.get("variants") or {}), variant: new_variant}
    record["presets"] = {
        **dict(carried["presets"]),
        preset: {**base_spec, "theory": theory or src.get("theory", ""), "variant": variant},
    }
    out = ChiModel(ChiConfig(**record), serving=release.serving, device="cpu")
    out.potential.load_state_dict(rel_sd, strict=True)
    for name in variants:
        if (variants[name] or {}).get("lora") is not None:
            set_variant_adapters(out, name, release.variants.adapters(name))
    set_variant_adapters(out, variant, adapters)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.save_checkpoint(out_path)
    back = ChiModel.from_checkpoint(str(out_path), device="cpu")
    got = {k: v.cpu() for k, v in back.state_dict().items()}
    want = {k: v.cpu() for k, v in release.state_dict().items()}
    bad = sorted(k for k, v in want.items() if k not in got or not torch.equal(got[k], v))
    new_ad = back.variants.adapters(variant)
    bad += sorted(k for k, v in adapters.items() if not torch.equal(new_ad[k].cpu(), v.float()))
    old_presets = back.config.presets
    bad += sorted(f"preset {n}" for n, p in table.items() if old_presets.get(n) != p)
    bad += sorted(f"variant {n}" for n, v in variants.items() if back.config.variants.get(n) != v)
    if bad or back.serving != release.serving:
        raise RuntimeError(
            f"{out_path}: the release did not survive the export unchanged ({bad[:4]}, {len(bad)}; serving {back.serving})"
        )
    lines = [
        f"variant {variant!r} [replacing, {how}] on slot {info['slot']!r}: preset {preset!r} = {info['preset']!r} + the fine-tune; "
        f"{len(adapters) // 2} adapted linears, spec {spec}; weights {'ema (the EMA shadow)' if ema else 'raw'}",
        f"release unchanged: {len(want)} tensors, {len(table)} presets, {len(variants)} variants bitwise",
        f"identity {ident['model_id']} (a fine-tune of {rec.get('model_id')}, recorded in the variant's trained text)",
    ]
    for line in lines:
        logger.info(line)
    return ReleaseExportReport(path=str(out_path), variant=variant, preset=preset, slot=info["slot"], cut_preset=info["preset"],
                               combined=how, model_id=ident["model_id"], base_model_id=rec.get("model_id"),
                               adapters=len(adapters) // 2, ema=ema, lines=lines)  # fmt: skip
