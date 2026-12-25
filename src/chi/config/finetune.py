# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``training.finetune.new_slot`` -> the extended run config (the finished model's supervision groups + ONE new group).

``training.finetune.new_slot``::

    name: r2scan                 # the new slot / supervision group; tasks are <name>_energy / _forces / _stress
    datasets: [matpes_r2scan, mpaloe, mad]     # ONE slot shared by several datasets (new dataset names)
    periodic: true               # the dense 30 A head group is molecular-only: periodic datasets get head groups [0]
    stress: null                 # null = follow model.regress_stress (an EFS stack needs a stress task on every slot)
    stats:        {<ds>: {mean: .., std: ..}}   # the slot's OWN energy normalizer per dataset
    element_refs: {<ds>: [per-element floats, as data.element_refs] | path to a .json list / {Z: value} dict}
    energy: {transform: arcsinh_atom|linear, coefficient: 2.0}   (defaults)
    forces: {coefficient: 4.0}   stress_cfg: {coefficient: 0.01}   (defaults; ``stress`` above is the on / off switch)
    embedding_group: <name> | {<ds>: <group>}   # the dataset-embedding row(s) of the new datasets (default: the slot name)
    into: <group name>           # no new slot: the datasets JOIN that existing supervision group (eval of an old slot on new data)

:func:`extend_run_config_for_finetune` appends the datasets to ``data.dataset_order``, maps them to the embedding group,
adds them to ``model.head_group_datasets`` (when the base uses it) and appends the supervision group, so the model builds with
``K_base + 1`` slots (``training.finetune.extra_slots: [<slot>, ...]`` -- each item the same keys as ``new_slot`` -- adds MORE new slots after it, in order: two heads, ...); the data catalog / mixture entries of the new datasets are the config's own (``data.catalog.<ds>`` ...).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict


def _num_elements(cfg: DictConfig) -> int:
    """The element count of the model's per-element tables (``model.max_num_elements``; the model package's default when the
    run config does not set it): a ``{Z: value}`` element-reference dict becomes a vector of this length."""
    n = (cfg.get("model") or {}).get("max_num_elements")
    if n is None:
        from nvalchemi_models.models.chi import ChiConfig

        n = ChiConfig.model_fields["max_num_elements"].default
    return int(n)


def _refs_vector(spec: Any, where: str, num_elements: int) -> list[float]:
    if isinstance(spec, str | Path):
        spec = json.loads(Path(spec).read_text())
    if isinstance(spec, dict) or OmegaConf.is_dict(spec):
        vec = [0.0] * num_elements
        for z, v in dict(spec).items():
            if not 0 <= int(z) < num_elements:
                raise ValueError(f"{where}: element {z} is outside the model's element table (0..{num_elements - 1})")
            vec[int(z)] = float(v)
        return vec
    vec = [float(x) for x in spec]  # the head builder checks the length against the model's element table
    return vec


def slot_dicts(cfg: DictConfig) -> list[dict[str, Any]]:
    """The new slots, in order: ``training.finetune.new_slot`` then every ``training.finetune.extra_slots`` item (resolved plain dicts)."""
    ft = cfg.training.finetune
    out = [OmegaConf.to_container(ft.new_slot, resolve=True)]
    out.extend(OmegaConf.to_container(extra, resolve=True) for extra in ft.get("extra_slots") or [])
    return out


def new_group(cfg: DictConfig, ns: dict[str, Any] | None = None) -> dict[str, Any]:
    """The supervision group dict of a new slot (default ``training.finetune.new_slot``; the shape ``derive_heads_spec`` reads)."""
    if ns is None:
        ns = OmegaConf.to_container(cfg.training.finetune.new_slot, resolve=True)
    name = ns.get("name")
    datasets = list(ns.get("datasets") or [])
    if not name or not datasets:
        raise ValueError("training.finetune.new_slot needs `name` and `datasets`")
    stats = ns.get("stats") or {}
    refs = ns.get("element_refs") or {}
    missing = [d for d in datasets if d not in stats]
    if missing:
        raise ValueError(
            f"training.finetune.new_slot.stats lacks the datasets {missing} (the slot's own energy normalizer)"
        )
    energy_cfg = ns.get("energy") or {}
    out: dict[str, Any] = {
        "energy": {
            "task": f"{name}_energy",
            "property": "energy",
            "level": "system",
            "loss": {"kind": "per_atom_mae", "coefficient": float(energy_cfg.get("coefficient", 2.0))},
            "metrics": ["mae", "per_atom_mae"],
            "normalizer": {
                "transform": energy_cfg.get("transform", "arcsinh_atom"),
                "default_dataset": datasets[0],
                "stats": {d: {"mean": float(stats[d]["mean"]), "std": float(stats[d]["std"])} for d in datasets},
            },
        },
        "forces": {
            "task": f"{name}_forces",
            "property": "forces",
            "level": "atom",
            "loss": {"kind": "l2_norm", "coefficient": float((ns.get("forces") or {}).get("coefficient", 4.0)), "reduction": "mean"},
            "metrics": ["mae", "cosine_similarity", "magnitude_error"],
        },
    }  # fmt: skip
    if refs:
        out["energy"]["element_refs"] = {
            "default_dataset": datasets[0],
            "refs": {
                d: _refs_vector(refs[d], f"new_slot.element_refs.{d}", _num_elements(cfg))
                for d in datasets
                if d in refs
            },
        }
    stress = ns.get("stress")
    if stress is None:  # follow the base stack: an EFS stack needs a stress task on EVERY slot (a NaN label is masked)
        stress = bool((OmegaConf.to_container(cfg.get("model") or {}, resolve=True)).get("regress_stress", False))
    if stress:
        out["stress"] = {
            "task": f"{name}_stress",
            "property": "stress",
            "level": "system",
            "loss": {"kind": "l2_norm", "coefficient": float((ns.get("stress_cfg") or {}).get("coefficient", 0.01))},
            "metrics": ["mae"],
        }
    return {"name": name, "datasets": datasets, "outputs": out}


def extend_run_config_for_finetune(cfg: DictConfig) -> bool:
    """Extend ``cfg`` in place for an enabled ``training.finetune`` with a ``new_slot``; returns whether it did."""
    ft = (cfg.get("training") or {}).get("finetune")
    if ft is None or not ft.get("enabled", False) or not ft.get("new_slot") or not ft.new_slot.get("datasets"):
        return False
    with open_dict(cfg):
        for ns in slot_dicts(cfg):
            _extend_one(cfg, ns)
    return True


def _extend_one(cfg: DictConfig, ns: dict[str, Any]) -> None:
    """Add ONE new slot (``ns``: the slot's plain dict) to the run config in place (the caller holds ``open_dict(cfg)``)."""
    group = new_group(cfg, ns)
    datasets = group["datasets"]
    order = [str(d) for d in cfg.data.dataset_order]
    dup = [d for d in datasets if d in order]
    if dup:
        raise ValueError(f"finetune new_slot datasets {dup} are already in data.dataset_order: they need NEW names")
    cfg.data.dataset_order = [*order, *datasets]
    emb = OmegaConf.to_container(cfg.data.get("dataset_embedding_groups") or {}, resolve=True)
    eg = ns.get("embedding_group")
    for d in datasets:
        emb[d] = str((eg.get(d) if hasattr(eg, "get") else eg) or group["name"])  # one group name, or {dataset: group}
    cfg.data.dataset_embedding_groups = emb
    model = cfg.get("model")
    if model is not None and model.get("head_group_datasets") is not None:
        groups = [0] if ns.get("periodic", False) else [0, 1]
        hgd = OmegaConf.to_container(model.head_group_datasets, resolve=True)
        hgd.update({d: list(groups) for d in datasets})
        model.head_group_datasets = hgd
    sup = OmegaConf.to_container(cfg.supervision, resolve=True)
    into = ns.get("into")
    if into:
        # no NEW slot: the datasets join an EXISTING group (its slot, normalizer cells and element references per dataset);
        # the model keeps K slots -- the "score the existing PBE slot on these sets" check, or training into an old slot
        tgt = next((g for g in sup["groups"] if g["name"] == into), None)
        if tgt is None:
            raise ValueError(f"training.finetune.new_slot.into={into!r}: no such supervision group")
        tgt["datasets"] = [*tgt["datasets"], *datasets]
        e = tgt["outputs"]["energy"]
        new_norm = group["outputs"]["energy"]["normalizer"]
        e.setdefault("normalizer", {"transform": new_norm["transform"], "default_dataset": datasets[0], "stats": {}})
        e["normalizer"]["stats"].update(new_norm["stats"])
        if "element_refs" in group["outputs"]["energy"]:
            e.setdefault("element_refs", {"default_dataset": tgt["datasets"][0], "refs": {}})["refs"].update(
                group["outputs"]["energy"]["element_refs"]["refs"]
            )
    else:
        sup["groups"] = [*sup["groups"], group]
    cfg.supervision = OmegaConf.create(sup)
