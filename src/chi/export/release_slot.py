# SPDX-License-Identifier: Apache-2.0
"""A released Chi checkpoint -> a 1-slot fine-tune base ("LoRA from a release file").

A LoRA fine-tune trains ONE head slot on the shared backbone; the other slots of a release file are not needed (every shipped
slot and adapter was itself trained that way, the other slots frozen and outside the loss). :func:`cut_slot` keeps the backbone
and the slot that serves ``preset``, with that slot's datasets, its per-dataset normalizer / element-reference rows and its
embedding-group rows, and returns a plain (format 1) network state + construction record: the ``training.finetune.base.checkpoint``
of a 1-slot root (:func:`write_slot_base` writes it). A preset served with a LoRA adapter has the adapter folded into the backbone
first, exactly as :meth:`ChiModel.select_preset` serves it (``fold_adapters`` on the CPU). A slot whose datasets share ONE embedding
group sets ``dataset_embedding_single_group`` so the 1-group model keeps that group's trained row. The cut model serves the release
file's preset (``tests/export/test_release_slot.py``).

:func:`slot_root_files` writes the 1-slot root for a cut: the supervision group from the release file's slot spec and the cut's own
tables (so the run builds exactly the cut's rows), and the root that trains a LoRA on it.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import torch


__all__ = ["SlotCutError", "cut_slot", "restrict_to_dataset", "slot_root_files", "write_slot_base"]

SLOT_STACK = ("gate_W", "up_W", "down_W", "down_b")  # dim 0 = slot
SLOT_VECTORS = ("coefficients",)  # (K,)
SLOT_DATASET_TABLES = ("mean_table", "rmsd_table", "refs_table")  # (K, D, ...), D = sorted(dataset_list)
# release metadata: not part of a fine-tune base (the export puts the release's own back, from the full release record)
RELEASE_ONLY = ("format_version", "iso_atom_refs", "model_id", "model_name", "model_version", "presets", "variants")
# derived from the dataset list: recomputed for the kept slot, never copied
DERIVED = ("num_datasets_for_embedding",)
# the record's dataset / head namespace (written into the root's data / supervision blocks, not its model block)
_NAMESPACE = (
    "construction_version",
    "dataset_list",
    "dataset_embedding_groups",
    "dataset_embedding_single_group",
    "head_group_datasets",
    "heads",
    "pbc_canonical_cell",
)
_KINDS = {
    "stacked_direct_energy_force": (True, False),
    "stacked_direct_energy_force_stress": (True, True),
    "stacked_gradient_energy_force": (False, False),
    "stacked_gradient_energy_force_stress": (False, True),
}  # stack kind -> (direct_forces, regress_stress)


class SlotCutError(ValueError):
    """The release file / preset cannot be cut (the message names the fix)."""


def _release(path: str):
    from nvalchemi_models.models.chi import ChiModel

    if not (os.path.isfile(path) and path.endswith(".safetensors")):
        raise SlotCutError(f"{path}: give the release checkpoint file itself (<dir>/model.safetensors)")
    try:
        model = ChiModel.from_checkpoint(path, device="cpu")
    except Exception as e:  # noqa: BLE001
        raise SlotCutError(f"{path}: not a readable Chi checkpoint ({type(e).__name__}: {e})") from e
    cfg = model.config.model_dump()
    if int(cfg.get("format_version") or 1) < 2 or not cfg.get("presets"):
        raise SlotCutError(
            f"{path}: not a release file (format_version 2 with presets); a plain checkpoint is already a fine-tune base"
        )
    return model, cfg


def _folded_state(model, cfg: dict, preset: str) -> tuple[dict[str, torch.Tensor], str | None]:
    """The network state that serves ``preset``: the base weights, the preset's LoRA adapter folded in (CPU, the serving fold)."""
    from nvalchemi_models.models.chi._presets import PresetError, resolve_preset
    from nvalchemi_models.models.chi.training import fold_adapters

    try:
        p = resolve_preset(cfg, preset)
    except PresetError as e:
        raise SlotCutError(f"{e} (presets of this file: {', '.join(sorted(cfg['presets']))})") from e
    state = {k: v.detach().cpu().clone() for k, v in model.potential.state_dict().items()}
    variant = p.variant if p.exclusive else None  # a base / head-only preset: no adapter
    if variant is not None:
        lora = dict(cfg["variants"][variant]["lora"])
        fold_adapters(
            state,
            {k: v.detach().cpu() for k, v in model.variants.adapters(variant).items()},
            rank=int(lora["rank"]),
            alpha=float(lora["alpha"]),
            per_target=lora.get("per_target"),
        )
    return state, variant


def cut_slot(path: str, preset: str) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """``(network state, ChiConfig dict, info)`` of the 1-slot model of ``preset`` in the release checkpoint ``path``."""
    model, cfg = _release(path)
    presets = cfg["presets"]
    hit = next((n for n in presets if n.lower() == str(preset).strip().lower()), None)
    if hit is None:
        raise SlotCutError(f"unknown preset {preset!r}; this file has: {', '.join(sorted(presets))}")
    spec = presets[hit]
    state, variant = _folded_state(model, cfg, hit)
    if len(cfg.get("heads") or {}) != 1:
        raise SlotCutError(f"{path}: {len(cfg.get('heads') or {})} head stacks; one stacked head group is supported")
    ((stack_name, stack),) = cfg["heads"].items()
    slots = stack["slots"]
    tasks = [s["energy_task"] for s in slots]
    if f"{spec['slot']}_energy" not in tasks:
        raise SlotCutError(f"preset {hit!r}: slot {spec['slot']!r} is not a head slot of {path}")
    k = tasks.index(f"{spec['slot']}_energy")
    keep = {str(d) for d in slots[k]["datasets"]}

    new = {key: copy.deepcopy(v) for key, v in cfg.items() if key not in RELEASE_ONLY + DERIVED}
    new["heads"] = {stack_name: {**copy.deepcopy(stack), "slots": [copy.deepcopy(slots[k])]}}
    new["dataset_list"] = [d for d in cfg["dataset_list"] if d in keep]
    groups = dict(cfg.get("dataset_embedding_groups") or {})
    new["dataset_embedding_groups"] = {d: g for d, g in groups.items() if d in keep} or None
    if cfg.get("head_group_datasets") is not None:
        new["head_group_datasets"] = {d: v for d, v in cfg["head_group_datasets"].items() if d in keep}
    old_ds, new_ds = sorted(set(cfg["dataset_list"])), sorted(keep)
    old_g = sorted({groups.get(d, d) for d in old_ds})
    new_g = sorted({groups.get(d, d) for d in new_ds})
    if len(new_g) == 1 and len(old_g) > 1:
        new["dataset_embedding_single_group"] = True  # keep the group's trained row
    ds_idx = torch.tensor([old_ds.index(d) for d in new_ds])
    g_idx = torch.tensor([old_g.index(g) for g in new_g])

    out: dict[str, torch.Tensor] = {}
    for key, t in state.items():
        leaf = key.rsplit(".", 1)[-1]
        if key.startswith("heads.") and leaf in SLOT_STACK + SLOT_VECTORS:
            out[key] = t[k : k + 1].clone()
        elif key.startswith("heads.") and leaf in SLOT_DATASET_TABLES:
            out[key] = t[k : k + 1].index_select(1, ds_idx).clone()
        elif key.endswith("dataset_embedding.weight"):
            out[key] = t.index_select(0, g_idx).clone()
        else:
            out[key] = t
    info = {
        "release": os.path.abspath(path),
        "preset": hit,
        "slot": spec["slot"],
        "slot_index_in_release": k,
        "folded_variant": variant,
        "train_dataset": str((spec.get("datasets") or new_ds)[0]),
        "datasets": new_ds,
        "embedding_groups": new_g,
        "single_group_table": bool(new.get("dataset_embedding_single_group")),
        "release_dataset_list": list(cfg["dataset_list"]),
        "release_embedding_groups": groups,
        "release_head": {key: v for key, v in stack.items() if key != "slots"},
        "slot_spec": copy.deepcopy(slots[k]),
        "head_group_datasets": new.get("head_group_datasets"),
        "dataset_embedding_groups": new["dataset_embedding_groups"],
        "domain": spec.get("domain"),
        "serving": model.serving.model_copy(update={"preset": None}),
        "architecture": {key: copy.deepcopy(v) for key, v in new.items() if key not in _NAMESPACE},
        "pbc_canonical_cell": bool(cfg.get("pbc_canonical_cell", False)),
    }
    return out, new, info


def write_slot_base(path: str, preset: str, out_path: str) -> dict[str, Any]:
    """Cut ``preset``'s slot out of the release checkpoint ``path`` and save it as a native checkpoint ``out_path`` (strict-loaded
    first, so every shape is checked against the 1-slot record; the release's serving record without its preset). Returns the
    cut's info."""
    from nvalchemi_models.models.chi import ChiConfig, ChiModel

    state, cfg, info = cut_slot(path, preset)
    model = ChiModel(ChiConfig(**cfg), serving=info["serving"], device="cpu")
    model.potential.load_state_dict(state, strict=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    model.save_checkpoint(out_path)
    return info


def restrict_to_dataset(path: str, dataset: str, out_path: str) -> None:
    """Rewrite the native checkpoint ``path`` (a 1-slot model, no presets) so that it holds ONLY ``dataset``, and save it as ``out_path``.

    A file without presets serves dataset id 0 of ``sorted(dataset_list)`` when the caller names none, and a cut keeps every dataset of its
    slot. A student trained on one dataset of the slot must therefore carry that dataset alone, or ``ChiPotential.from_checkpoint(path)``
    serves another dataset's normaliser, element references and embedding row. Same row selection as :func:`cut_slot`."""
    from nvalchemi_models.models.chi import ChiConfig, ChiModel

    model = ChiModel.from_checkpoint(path, device="cpu")
    cfg = model.config.model_dump()
    names = sorted(set(cfg["dataset_list"]))
    if dataset not in names:
        raise SlotCutError(f"{path}: no dataset {dataset!r} (it has {', '.join(names)})")
    ((stack_name, stack),) = cfg["heads"].items()
    if len(stack["slots"]) != 1:
        raise SlotCutError(f"{path}: {len(stack['slots'])} head slots; one slot is supported")
    keep = {dataset}
    new = {key: copy.deepcopy(v) for key, v in cfg.items() if key not in DERIVED}
    new["dataset_list"] = [d for d in cfg["dataset_list"] if d in keep]
    slot = copy.deepcopy(stack["slots"][0])
    slot["datasets"] = [dataset]
    norm = slot.get("energy_normalizer")
    if norm:  # the per-dataset statistics and element references name the datasets too: keep the one
        norm["dataset_stats"] = {d: v for d, v in (norm.get("dataset_stats") or {}).items() if d == dataset}
        norm["default_dataset"] = dataset
    refs = slot.get("energy_element_references")
    if refs:
        refs["dataset_element_references"] = {
            d: v for d, v in (refs.get("dataset_element_references") or {}).items() if d == dataset
        }
        refs["default_dataset"] = dataset
    new["heads"] = {stack_name: {**copy.deepcopy(stack), "slots": [slot]}}
    groups = dict(cfg.get("dataset_embedding_groups") or {})
    new["dataset_embedding_groups"] = {d: g for d, g in groups.items() if d in keep} or None
    if cfg.get("head_group_datasets") is not None:
        new["head_group_datasets"] = {d: v for d, v in cfg["head_group_datasets"].items() if d in keep}
    old_g = sorted({groups.get(d, d) for d in names})
    new_g = sorted({groups.get(d, d) for d in keep})
    if len(new_g) == 1 and len(old_g) > 1:
        new["dataset_embedding_single_group"] = True
    ds_idx = torch.tensor([names.index(dataset)])
    g_idx = torch.tensor([old_g.index(g) for g in new_g])
    state = {}
    for key, t in model.potential.state_dict().items():
        leaf = key.rsplit(".", 1)[-1]
        t = t.detach().cpu()
        if key.startswith("heads.") and leaf in SLOT_DATASET_TABLES:
            state[key] = t.index_select(1, ds_idx).clone()
        elif key.endswith("dataset_embedding.weight"):
            state[key] = t.index_select(0, g_idx).clone()
        else:
            state[key] = t.clone()
    out = ChiModel(ChiConfig(**new), serving=model.serving, device="cpu")
    out.potential.load_state_dict(state, strict=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.save_checkpoint(out_path)


def _yaml(obj: Any, indent: int = 0) -> str:
    """A small block-style YAML writer (dicts / lists / scalars; floats round-trip with repr)."""
    pad = "  " * indent
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            if isinstance(v, (dict, list, tuple)) and v:
                lines.append(f"{pad}{k}:\n{_yaml(v, indent + 1)}")
            else:
                lines.append(f"{pad}{k}: {_scalar(v)}")
        return "\n".join(lines)
    if isinstance(obj, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in obj):
            return f"{pad}[" + ", ".join(_scalar(v) for v in obj) + "]"
        return "\n".join(f"{pad}- " + _yaml(v, indent + 1).lstrip() for v in obj)
    return pad + _scalar(obj)


def _scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        r = repr(v)  # YAML 1.1 reads 1e-05 as a string: the mantissa always gets a dot
        if "e" in r and "." not in r.split("e")[0]:
            r = r.replace("e", ".0e", 1)
        return r
    if isinstance(v, (dict, list, tuple)):
        return "{}" if isinstance(v, dict) else "[]"
    return str(v) if isinstance(v, int) or str(v).replace("_", "").replace("-", "").isalnum() else repr(str(v))


PRECISION_CLASSES = {
    "default": "commonchem_gradft",
    "high": "commonchem_gradft_high_precision",
}  # class -> training root


def slot_root_files(
    state: dict[str, torch.Tensor],
    info: dict[str, Any],
    name: str,
    *,
    free_datasets: tuple[str, ...] = (),
    train_store: str = "/path/to/your_train_store",
    val_store: str = "/path/to/your_val_store",
    base_checkpoint: str = "/path/to/slot_base.safetensors",
    full: bool = False,
    precision_class: str | None = None,
) -> dict[str, str]:
    """The 1-slot fine-tune root for a cut (``{path relative to configs/chi/: text}``):

    * ``supervision/<name>.yaml``: ONE group, the slot's tasks and loss coefficients from the release file, its per-dataset
      normalizer stats and element references read from the cut's own tables (the run builds exactly the cut's rows);
    * ``<name>.yaml``: the root. ``data.dataset_order`` is the release file's whole dataset list (every dataset-keyed rule the
      training root inherits stays valid; the cut's datasets map into it by name), the embedding groups and head-group selection as
      in the release file, ``new_slot.into`` = the slot, the LoRA of the shipped OMol adapter, train / val stores
      ``train_store`` / ``val_store`` and the base ``base_checkpoint`` (the :func:`write_slot_base` output); the defaults are
      placeholder paths to edit, or to override on the command line (``data.catalog.<dataset>.splits.train.src=...``).

    ``full``: the root of a FULL fine-tune instead (``freeze_backbone: false``, no LoRA: the backbone and this slot train) with a lower,
    conservative learning rate; its export is one standalone file serving the preset. Both roots record the release file and preset
    (``training.finetune.base.release`` / ``.preset``), the export's preset and identity source.

    ``precision_class``: ``"default"`` (the bf16 backbone, the training root ``commonchem_gradft``) or ``"high"`` (the
    high-precision class, ``commonchem_gradft_high_precision``). ``None`` picks per mode: a LoRA root trains in the default class
    (the r2SCAN recipe gives the same test errors there, about 2.4x faster per step); a full root in the high-precision class, so
    the run starts exactly at the release (the default class rounds the backbone to bf16 before the first step).

    ``free_datasets``: release datasets left out of ``data.dataset_order`` (and of the dataset-keyed maps of the root), so that a
    ``training.finetune.new_slot`` may train a new slot on a dataset of that name (the release already serves it with another
    slot). A dataset of the cut itself cannot be freed."""
    cls = precision_class or ("high" if full else "default")
    if cls not in PRECISION_CLASSES:
        raise SlotCutError(f"precision_class {precision_class!r}: one of {sorted(PRECISION_CLASSES)}")
    free = set(free_datasets)
    unknown = sorted(free - set(info["release_dataset_list"]))
    if unknown:
        raise SlotCutError(
            f"free_datasets {unknown}: not datasets of the release file ({sorted(info['release_dataset_list'])})"
        )
    own = sorted(free & set(info["datasets"]))
    if own:
        raise SlotCutError(f"free_datasets {own}: datasets of the cut slot {info['slot']!r} itself cannot be freed")
    spec, head = info["slot_spec"], info["release_head"]
    dss = info["datasets"]  # sorted: the cut's dataset ids
    e_mean = [k for k in state if k.endswith("energy_transform.normalizer.mean_table")]
    e_rmsd = [k for k in state if k.endswith("energy_transform.normalizer.rmsd_table")]
    e_refs = [k for k in state if k.endswith("energy_transform.element_references.refs_table")]
    if not (len(e_mean) == len(e_rmsd) == 1) or len(e_refs) > 1:
        raise SlotCutError("the cut has no unique energy normalizer table")
    mean, rmsd = state[e_mean[0]][0], state[e_rmsd[0]][0]
    refs = state[e_refs[0]][0] if e_refs else None  # a slot without element references has no table
    slot = info["slot"]

    def default(key: str) -> str:
        d = (spec.get(key) or {}).get("default_dataset")
        return d if d in dss else info["train_dataset"]

    energy: dict[str, Any] = {
        "task": spec["energy_task"],
        "property": "energy",
        "level": "system",
        "loss": {
            "kind": head.get("energy_loss_kind", "per_atom_mae"),
            "coefficient": float(spec.get("energy_coef", 1.0)),
        },
        "metrics": ["mae", "per_atom_mae"],
        "normalizer": {
            "transform": (spec.get("energy_normalizer") or {}).get("transform", "arcsinh_atom"),
            "default_dataset": default("energy_normalizer"),
            "stats": {d: {"mean": float(mean[i]), "std": float(rmsd[i])} for i, d in enumerate(dss)},
        },
    }
    if refs is not None:
        energy["element_refs"] = {
            "default_dataset": default("energy_element_references"),
            "refs": {d: [float(x) for x in refs[i].tolist()] for i, d in enumerate(dss)},
        }
    outputs: dict[str, Any] = {
        "energy": energy,
        "forces": {
            "task": spec["forces_task"],
            "property": "forces",
            "level": "atom",
            "loss": {
                "kind": head.get("forces_loss_kind", "l2_norm"),
                "coefficient": float(spec.get("forces_coef", 1.0)),
                "reduction": "mean",
            },
            "metrics": ["mae", "cosine_similarity", "magnitude_error"],
        },
    }
    if spec.get("stress_task"):
        outputs["stress"] = {
            "task": spec["stress_task"],
            "property": "stress",
            "level": "system",
            "loss": {
                "kind": head.get("stress_loss_kind", "l2_norm"),
                "coefficient": float(spec.get("stress_coef", 0.01)),
            },
            "metrics": ["mae"],
        }
    sup = {"groups": [{"name": slot, "datasets": list(dss), "outputs": outputs}]}
    hdr = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Written by chi.export.release_slot.slot_root_files for preset {info['preset']!r} (slot {slot!r}): numbers from the"
        " release file.\n"
    )
    other = "high" if cls == "default" else "default"
    root_hdr = (
        hdr
        + (
            f"# Precision class: {cls} ({PRECISION_CLASSES[cls]}). For the {other} class, cut again with --precision-class {other}"
            f" (scripts/cut_release_slot.py) or set the first defaults entry to {PRECISION_CLASSES[other]}.\n"
        )
        + (
            f"# Full fine-tune: the backbone and slot {slot!r} train; scripts/export_finetune_variant.py --adapter <run>/iter_N --out"
            " <file> --name <name> writes one standalone file serving the preset. The learning rate is a conservative starting point,"
            " not tuned.\n"
            if full
            else ""
        )
    )
    finetune: dict[str, Any] = {
        "enabled": True,
        "base": {"checkpoint": base_checkpoint, "release": info["release"], "preset": info["preset"]},
    }
    if full:
        finetune["freeze_backbone"] = False
    else:
        finetune["lora"] = {
            "enabled": True,
            "rank": 64,
            "alpha": 128.0,
            "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "per_target": {t: {"rank": 51, "alpha": 102.0} for t in ("gate_proj", "up_proj", "down_proj")},
        }
    finetune.update(save_mode="adapter", new_slot={"into": slot})
    tr = info["train_dataset"]
    kind = str(head.get("kind"))
    if kind not in _KINDS:
        raise SlotCutError(f"head stack kind {kind!r}: not one of {sorted(_KINDS)}")
    direct, stress = _KINDS[kind]
    root = {
        # release_slot/reset_dataset_maps: the training root's dataset-keyed maps are nulled, so the release's maps below
        # replace them (a Hydra merge would keep the training root's entries for datasets this release file does not have)
        "defaults": [
            PRECISION_CLASSES[cls],
            {"release_slot": "reset_dataset_maps"},
            {"override supervision": name},
            "_self_",
        ],
        "model": {
            # the release's architecture (the run builds the network from the run config: it must be the base's)
            **{k: list(v) if isinstance(v, tuple) else v for k, v in info["architecture"].items()},
            "direct_forces": direct,
            "regress_stress": stress,
            "head_group_slots": None,
            "head_group_datasets": info.get("head_group_datasets") or {},
        },
        "job": {"run_name": name},
        "data": {
            "dataset_order": [d for d in info["release_dataset_list"] if d not in free],
            # the training root's per-dataset force filter names datasets outside this slot: off (the user's data is theirs to clean)
            "filters": {"fmax": None},
            "canonical_cell": bool(info["pbc_canonical_cell"]),
            "dataset_embedding_groups": {
                d: g for d, g in (info.get("release_embedding_groups") or {}).items() if d not in free
            },
            "catalog": {
                tr: {
                    "splits": {
                        "train": {"src": train_store},
                        "val": {"src": val_store},
                    }
                }
            },
            "train": {"sampling": {"type": "explicit", "entries": [{"dataset": tr, "split": "train", "weight": 1}]}},
            "val": {"sampling": {"type": "explicit", "entries": [{"dataset": tr, "split": "val", "weight": 1}]}},
        },
        "training": {
            "schedule": {
                "train_iters": 3000,
                "train_samples": None,  # one schedule stop: the iteration count
                "eval_interval": 500,
                "eval_iters": 20,
                "full_validation": False,
                "log_interval": 10,
            },
            "optimizer": {
                "lr": 1.0e-5 if full else 1.0e-4,
                "min_lr": 1.0e-6 if full else 1.0e-5,
                "lr_decay_style": "cosine",
                "lr_decay_iters": 3000,
                "lr_warmup_iters": 50,
                "weight_decay": 0.0,
            },
            "checkpoint": {"save_interval": 500, "load": None},
            "logging": {"wandb": {"enabled": False}},
            "finetune": finetune,
        },
    }
    return {
        f"supervision/{name}.yaml": "# @package supervision\n" + hdr + _yaml(sup) + "\n",
        f"{name}.yaml": root_hdr + _yaml(root) + "\n",
    }
