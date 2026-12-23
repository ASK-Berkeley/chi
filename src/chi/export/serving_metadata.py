# SPDX-License-Identifier: Apache-2.0
"""Serving metadata of a run's source checkpoint, carried into every checkpoint the run saves.

A release checkpoint records, next to the weights, what a user selects at inference: ``presets`` (one per physical target), ``variants``
(fine-tune heads / LoRA adapters), ``iso_atom_refs`` (isolated-atom energies per dataset) and ``format_version``. A run built from a
source checkpoint (``init_from_checkpoint``, a fine-tune base, a graft seed, a resume) would otherwise save a config without them, and a
model trained from a release would lose its presets. :func:`carry_serving_metadata` returns the release-key fields to put on the saved
record; :func:`config_record` applies them to a config dict.

The rule (every record is keyed by NAME: a preset names its slot, its datasets and its embedding group; ``iso_atom_refs`` maps dataset names):

* **identical namespace** (:func:`namespace_identical`): the run's sorted dataset list, per-dataset embedding group, and ordered head slots
  with the datasets each owns are the source's. The record is copied unchanged.
* **changed namespace** (a new slot, datasets added or removed, other supervision): a preset is kept only if its slot still exists, every one
  of its datasets still exists AND is owned by that slot, and its embedding group (if any) still exists. ``iso_atom_refs`` keeps the
  entries of the datasets that still exist, drops tables nothing references, and goes away entirely when no dataset is left.
* a preset that rides a variant is kept only if that variant's tensors are in the SAVED checkpoint (:func:`saved_variant_names`);
  otherwise the variant and its presets are dropped. The trainer saves the network's state dict only: a LoRA variant's namespaced adapters
  (``variants.<name>.``) never belong to it, so a LoRA variant is always dropped; a head-only variant's rows are rows of the stacked head
  tensors and travel with a full network save.
* every drop is ONE logged line naming what and why. With ``strict`` the save raises :class:`ServingMetadataError` instead.
* identity fields (``model_name`` / ``model_version`` / ``model_id``) are never copied: a trained model is a new model. No key is added to
  the serialized record, and the record has no field naming a source checkpoint, so none is filled.
* nothing is copied blindly: the filtered record is checked against the model package's release rules (mirrored below) and the target
  config is rebuilt with it through the package's own constructors (:func:`with_serving_metadata`).

Package rules mirrored here (copied from the model package's documented behaviour, not imported). Each mirror names the rule:
``slot_names`` = ``_presets.slot_names``; ``dataset_names`` = ``_presets.dataset_names``; ``group_names`` = ``_presets.group_names``;
``_slot_owner`` = ``_presets._slot_of_datasets``; ``_variant_replaces`` = ``_presets.variant_replaces``; ``validate_record`` =
``_presets.validate_release_config`` / ``check_iso_atom_refs`` except its "datasets in no preset" rule (a changed namespace can leave
datasets without a preset: they are reported in one line, not refused); the field tuples are ``_presets.PRESET_FIELDS`` /
``VARIANT_FIELDS`` / ``DOMAINS`` / ``DISPERSIONS`` / ``ROUTE_FIELDS``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from typing import Any


__all__ = [
    "RELEASE_CARRY_KEYS",
    "ServingMetadataError",
    "carry_serving_metadata",
    "config_record",
    "namespace_identical",
    "recall_source",
    "remember_source",
    "saved_variant_names",
    "source_record",
    "validate_record",
    "with_serving_metadata",
]

# the release keys a run carries (identity fields are not among them)
RELEASE_CARRY_KEYS = ("format_version", "variants", "presets", "iso_atom_refs")
SOURCE_ATTR = "serving_source_config"
# the config fields the namespace comparison and the carry read
_SOURCE_KEYS = ("heads", "dataset_list", "dataset_embedding_groups", *RELEASE_CARRY_KEYS)

_PRESET_FIELDS = ("slot", "datasets", "embedding_group", "domain", "charge_spin", "theory", "dispersion", "variant")
_VARIANT_FIELDS = ("lora", "slot", "datasets", "embedding_group", "sha256", "trained", "eval")
_DOMAINS = ("molecule", "periodic")
_DISPERSIONS = ("none",)
_ROUTE_FIELDS = ("plus_u", "plain", "u_metals", "anions")


class ServingMetadataError(ValueError):
    """Serving metadata that cannot be carried: a drop under ``strict``, or a carried record the model package would refuse."""


# ------------------------------------------------------------------------------------------------ name lookups (package mirrors)
def _as_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, Mapping):
        return dict(cfg)
    for method in ("to_dict", "model_dump"):
        fn = getattr(cfg, method, None)
        if callable(fn):
            return dict(fn())
    raise TypeError(f"expected a config dict or a config object with to_dict / model_dump, got {type(cfg).__name__}")


def slot_names(cfg: Mapping) -> list[str]:
    """Head slots in slot order: each slot's ``energy_task`` without ``_energy`` (mirrors ``_presets.slot_names``)."""
    out: list[str] = []
    for spec in (cfg.get("heads") or {}).values():
        for s in (spec or {}).get("slots") or []:
            out.append(str(s.get("energy_task", "")).removesuffix("_energy"))
    return out


def dataset_names(cfg: Mapping) -> list[str]:
    """``sorted(unique(dataset_list))``: the dataset-id namespace (mirrors ``_presets.dataset_names``)."""
    return sorted({str(d) for d in cfg.get("dataset_list") or []})


def group_names(cfg: Mapping) -> list[str]:
    """Sorted embedding-group names; a dataset without a group is its own group (mirrors ``_presets.group_names``)."""
    groups = cfg.get("dataset_embedding_groups") or {}
    return sorted({str(groups.get(d, d)) for d in dataset_names(cfg)})


def _slot_owner(cfg: Mapping) -> dict[str, str]:
    """``{dataset: slot name}`` over the stacked heads (mirrors ``_presets._slot_of_datasets``)."""
    out: dict[str, str] = {}
    names = slot_names(cfg)
    k = 0
    for spec in (cfg.get("heads") or {}).values():
        for s in (spec or {}).get("slots") or []:
            for d in s.get("datasets") or []:
                out[str(d)] = names[k]
            k += 1
    return out


def _variant_owns_slot(spec: Mapping) -> bool:
    return bool(spec.get("owns_slot", True))


def _variant_replaces(spec: Mapping) -> bool:
    """A replacing LoRA variant: ``lora`` set, rides a base slot, no datasets of its own (mirrors ``_presets.variant_replaces``)."""
    return spec.get("lora") is not None and not _variant_owns_slot(spec) and not spec.get("datasets")


def _slot_layout(cfg: Mapping) -> list[tuple[str, tuple[str, ...]]]:
    return [
        (str(s.get("energy_task", "")).removesuffix("_energy"), tuple(sorted(str(d) for d in s.get("datasets") or [])))
        for spec in (cfg.get("heads") or {}).values()
        for s in (spec or {}).get("slots") or []
    ]


def namespace_identical(source: Any, target: Any) -> bool:
    """Whether the run's namespace is the source's: the same sorted dataset list, the same embedding group of every dataset, and the same
    ordered head slots (name, datasets owned). Only then does a dataset id, a slot index and an embedding row mean the same thing on both
    sides."""
    a, b = _as_dict(source), _as_dict(target)
    if dataset_names(a) != dataset_names(b):
        return False
    ga, gb = a.get("dataset_embedding_groups") or {}, b.get("dataset_embedding_groups") or {}
    if any(str(ga.get(d, d)) != str(gb.get(d, d)) for d in dataset_names(a)):
        return False
    return _slot_layout(a) == _slot_layout(b)


def saved_variant_names(source_config: Any, state_keys: Iterable[str], *, full_network: bool = True) -> set[str]:
    """The source's variants whose tensors are in the saved checkpoint. A LoRA variant's tensors are the namespaced ``variants.<name>.``
    keys of the saved state; a head-only variant's are rows of the stacked head tensors, present in a full network save
    (``full_network``; an adapter-only save references its base checkpoint, which holds them)."""
    variants = _as_dict(source_config).get("variants") or {}
    keys = list(state_keys)
    out = set()
    for name, spec in variants.items():
        if spec.get("lora") is None:
            if full_network:
                out.add(name)
        elif any(k.startswith(f"variants.{name}.") for k in keys):
            out.add(name)
    return out


# ------------------------------------------------------------------------------------------------ the carry
def _variant_problem(spec: Mapping, saved: bool, t_slots: set, t_ds: set, t_groups: set, owner: Mapping) -> str | None:
    if not saved:
        return "its tensors are not in the saved checkpoint"
    gone = [d for d in spec.get("datasets") or [] if d not in t_ds]
    if gone:
        return f"datasets {gone} are not in the run's dataset_list"
    if spec.get("slot") not in t_slots:
        return f"slot {spec.get('slot')!r} is not a head slot of the run"
    moved = [d for d in spec.get("datasets") or [] if owner.get(d) != spec.get("slot")]
    if moved:
        return f"datasets {moved} are not owned by slot {spec.get('slot')!r}"
    group = spec.get("embedding_group")
    if group is not None and group not in t_groups:
        return f"embedding group {group!r} is not a group of the run"
    return None


def _preset_problem(
    spec: Mapping, variants: Mapping, t_slots: set, t_ds: set, t_groups: set, owner: Mapping
) -> str | None:
    gone = [d for d in spec.get("datasets") or [] if d not in t_ds]
    if gone:
        return f"datasets {gone} are not in the run's dataset_list"
    if spec.get("slot") not in t_slots:
        return f"slot {spec.get('slot')!r} is not a head slot of the run"
    moved = [d for d in spec.get("datasets") or [] if owner.get(d) != spec.get("slot")]
    if moved:
        return f"datasets {moved} are not owned by slot {spec.get('slot')!r} in the run"
    group = spec.get("embedding_group")
    if group is not None and group not in t_groups:
        return f"embedding group {group!r} is not a group of the run"
    if spec.get("variant") is not None and spec["variant"] not in variants:
        return f"its variant {spec['variant']!r} was dropped"
    route = spec.get("route")
    if route is not None:
        gone = [d for d in (route.get("plus_u"), route.get("plain")) if d not in t_ds]
        if gone:
            return f"route datasets {gone} are not in the run's dataset_list"
    return None


def _cross_problem(name: str, spec: Mapping, kept: Mapping, variants: Mapping) -> str | None:
    """Rules between presets: a replacing preset re-serves datasets of a kept BASE preset; ``route.plain`` is a dataset of a kept base preset."""
    base = {
        d
        for n, p in kept.items()
        if n != name and not (p.get("variant") is not None and _variant_replaces(variants.get(p["variant"]) or {}))
        for d in p.get("datasets") or []
    }
    v = spec.get("variant")
    if v is not None and _variant_replaces(variants.get(v) or {}):
        unserved = [d for d in spec.get("datasets") or [] if d not in base]
        if unserved:
            return f"a replacing preset needs its datasets {unserved} in a kept base preset"
    route = spec.get("route")
    if route is not None:
        plain_owner = next((p for n, p in kept.items() if route.get("plain") in (p.get("datasets") or [])), None)
        if plain_owner is None or plain_owner.get("variant") is not None:
            return f"route.plain {route.get('plain')!r} is no dataset of a kept base preset"
    return None


def carry_serving_metadata(
    source_config: Any,
    target_config: Any,
    *,
    saved_variants: set[str],
    strict: bool,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """The release-key fields (``format_version`` / ``variants`` / ``presets`` / ``iso_atom_refs``) the saved construction of a run holds,
    carried from ``source_config`` (a config dict, or an object with ``to_dict`` / ``model_dump``; ``None``: a run from scratch, nothing
    to carry) by the rule in the module docs. ``saved_variants``: the source variants whose tensors the save holds
    (:func:`saved_variant_names`). Each drop is one ``log`` line; with ``strict`` the drops raise :class:`ServingMetadataError` instead.
    Returns ``{}`` when nothing survives (a format-2 record needs a preset)."""
    if source_config is None:
        return {}
    src, tgt = _as_dict(source_config), _as_dict(target_config)
    if not src.get("presets"):
        lost = [k for k in ("variants", "iso_atom_refs") if src.get(k)]
        if lost:
            _emit(
                [f"serving metadata: dropped {lost}: the source has no presets (a format-2 record needs one)"],
                strict,
                log,
            )
        return {}
    identical = namespace_identical(src, tgt)
    t_slots, t_ds, t_groups, owner = (
        set(slot_names(tgt)),
        set(dataset_names(tgt)),
        set(group_names(tgt)),
        _slot_owner(tgt),
    )
    drops: list[str] = []

    variants: dict[str, Any] = {}
    for name, spec in (src.get("variants") or {}).items():
        why = _variant_problem(spec, name in saved_variants, t_slots, t_ds, t_groups, owner)
        if why:
            drops.append(f"serving metadata: dropped variant {name!r}: {why}")
        else:
            variants[name] = copy.deepcopy(spec)

    presets: dict[str, Any] = {}
    for name, spec in src["presets"].items():
        why = _preset_problem(spec, variants, t_slots, t_ds, t_groups, owner)
        if why:
            drops.append(f"serving metadata: dropped preset {name!r}: {why}")
        else:
            presets[name] = copy.deepcopy(spec)
    changed = True
    while changed:  # a dropped base preset can take a replacing or routed preset with it
        changed = False
        for name in list(presets):
            why = _cross_problem(name, presets[name], presets, variants)
            if why:
                drops.append(f"serving metadata: dropped preset {name!r}: {why}")
                del presets[name]
                changed = True

    if not presets:
        drops.append(
            "serving metadata: no preset survives: nothing is carried (the variants and iso_atom_refs of a record without presets are dropped)"
        )
        _emit(drops, strict, log)
        return {}

    iso = _filter_iso(src.get("iso_atom_refs"), t_ds, drops)
    if iso is None:
        iso_out: dict[str, Any] = {}
    else:
        iso_out = {"iso_atom_refs": iso}
    out: dict[str, Any] = {"format_version": src.get("format_version"), "presets": presets, **iso_out}
    if variants:
        out["variants"] = variants
    if out["format_version"] is None:
        out.pop("format_version")
    _emit(drops, strict, log)
    if not (identical and not drops):
        validate_record(out, tgt)
        orphans = sorted(t_ds - {d for p in presets.values() if not _is_replacing(p, variants) for d in p["datasets"]})
        if orphans:
            log(f"serving metadata: datasets {orphans} are in no carried preset")
    with_serving_metadata(target_config, out)  # the model package's own constructors accept the record
    return {k: out[k] for k in RELEASE_CARRY_KEYS if k in out}


def _is_replacing(preset: Mapping, variants: Mapping) -> bool:
    return preset.get("variant") is not None and _variant_replaces(variants.get(preset["variant"]) or {})


def _filter_iso(refs: Any, t_ds: set, drops: list[str]) -> dict[str, Any] | None:
    if not refs:
        return None
    dmap = {d: t for d, t in (refs.get("datasets") or {}).items() if d in t_ds}
    gone = sorted(d for d in (refs.get("datasets") or {}) if d not in t_ds)
    used = set(dmap.values())
    unused = sorted(t for t in (refs.get("tables") or {}) if t not in used)
    if not dmap:
        drops.append(
            f"serving metadata: dropped iso_atom_refs entirely: its datasets {gone} are not in the run's dataset_list"
            if gone
            else "serving metadata: dropped iso_atom_refs entirely: no dataset maps to a table"
        )
        return None
    if gone or unused:
        parts = []
        if gone:
            parts.append(f"datasets {gone} (not in the run's dataset_list)")
        if unused:
            parts.append(f"tables {unused} (nothing references them)")
        drops.append("serving metadata: dropped from iso_atom_refs: " + " and ".join(parts))
    return {"tables": {t: copy.deepcopy(v) for t, v in refs["tables"].items() if t in used}, "datasets": dmap}


def _emit(drops: list[str], strict: bool, log: Callable[[str], None]) -> None:
    if drops and strict:
        raise ServingMetadataError(
            "training.checkpoint.strict_serving_metadata: the source's serving metadata does not carry over unchanged:\n  "
            + "\n  ".join(drops)
        )
    for line in drops:
        log(line)


# ------------------------------------------------------------------------------------------------ validation (package mirror)
def validate_record(record: Mapping[str, Any], target: Any) -> None:
    """Check a carried record against the release rules of the model package (module docs) in the namespace of ``target``; raises
    :class:`ServingMetadataError`. Only the rule "every dataset is in a preset" is not enforced."""
    tgt = _as_dict(target)
    t_slots, t_ds, t_groups, owner = (
        set(slot_names(tgt)),
        set(dataset_names(tgt)),
        set(group_names(tgt)),
        _slot_owner(tgt),
    )

    def bad(msg: str) -> ServingMetadataError:
        return ServingMetadataError(f"carried serving metadata: {msg}")

    if record.get("format_version") != 2:
        raise bad(f"format_version {record.get('format_version')!r}: expected 2")
    variants = record.get("variants") or {}
    for name, spec in variants.items():
        missing = [f for f in _VARIANT_FIELDS if f not in spec]
        if missing:
            raise bad(f"variant {name!r}: missing {missing}")
        why = _variant_problem(spec, True, t_slots, t_ds, t_groups, owner)
        if why:
            raise bad(f"variant {name!r}: {why}")
        if not _variant_owns_slot(spec) and spec["lora"] is None:
            raise bad(f"variant {name!r}: only a LoRA variant may ride a base slot")
    taken = [s["slot"] for s in variants.values() if _variant_owns_slot(s)]
    if len(taken) != len(set(taken)):
        raise bad(f"variants share a slot: {taken}")
    presets = record.get("presets") or {}
    if not presets:
        raise bad("presets must be a non-empty mapping")
    seen: dict[str, str] = {}
    for name, spec in presets.items():
        missing = [f for f in _PRESET_FIELDS if f not in spec]
        if missing:
            raise bad(f"preset {name!r}: missing {missing}")
        why = _preset_problem(spec, variants, t_slots, t_ds, t_groups, owner)
        if why:
            raise bad(f"preset {name!r}: {why}")
        if spec["domain"] not in _DOMAINS:
            raise bad(f"preset {name!r}: domain {spec['domain']!r} not in {_DOMAINS}")
        if spec["dispersion"] not in _DISPERSIONS:
            raise bad(f"preset {name!r}: dispersion {spec['dispersion']!r} is not available")
        if spec["variant"] is not None and variants[spec["variant"]]["slot"] != spec["slot"]:
            raise bad(f"preset {name!r}: its slot is not its variant's")
        route = spec.get("route")
        if route is not None and [f for f in _ROUTE_FIELDS if f not in route]:
            raise bad(f"preset {name!r}: route needs {list(_ROUTE_FIELDS)}")
        if _is_replacing(spec, variants):
            if not spec["datasets"]:
                raise bad(f"preset {name!r}: a replacing preset needs at least one dataset")
            continue
        for d in spec["datasets"]:
            if d in seen:
                raise bad(f"dataset {d!r} is in presets {seen[d]!r} and {name!r}")
            seen[d] = name
    for name, spec in presets.items():
        why = _cross_problem(name, spec, presets, variants)
        if why:
            raise bad(f"preset {name!r}: {why}")
    clash = sorted(set(presets) & {d for d, p in seen.items() if p != d})
    if clash:
        raise bad(f"preset names {clash} are datasets of another preset")
    refs = record.get("iso_atom_refs")
    if refs is not None:
        if not isinstance(refs, Mapping) or set(refs) != {"tables", "datasets"}:
            raise bad('iso_atom_refs: a {"tables": {...}, "datasets": {...}} mapping')
        tables, dmap = refs["tables"], refs["datasets"]
        if not tables or not isinstance(dmap, Mapping):
            raise bad("iso_atom_refs: needs tables and a datasets mapping")
        outside = sorted(d for d in dmap if d not in t_ds)
        if outside:
            raise bad(f"iso_atom_refs: datasets {outside} are not in dataset_list")
        undefined = sorted({t for t in dmap.values() if t not in tables})
        if undefined:
            raise bad(f"iso_atom_refs: tables {undefined} are mapped but not defined")
        for pname, spec in presets.items():
            got = {dmap.get(d) for d in spec.get("datasets", ())}
            if len(got) > 1:
                raise bad(f"iso_atom_refs: preset {pname!r} members map to different tables {sorted(map(str, got))}")


def with_serving_metadata(target_config: Any, carried: Mapping[str, Any]) -> Any:
    """``target_config`` rebuilt with the carried release keys through the model package's own constructors (they normalise and check the
    record). A config object with ``replace`` (the network's settings) or a pydantic construction record (``ChiConfig``) is accepted; the
    config comes back unchanged when ``carried`` is empty. Raises :class:`ServingMetadataError` when the package refuses the record."""
    if not carried:
        return target_config
    try:
        replace = getattr(target_config, "replace", None)
        if callable(replace) and callable(getattr(target_config, "to_dict", None)):
            return replace(**carried)
        dump = getattr(target_config, "model_dump", None)
        if callable(dump):
            fields = {k: v for k, v in dump().items() if k not in RELEASE_CARRY_KEYS and k != "construction_version"}
            return type(target_config)(**{**fields, **copy.deepcopy(dict(carried))})
    except Exception as err:
        raise ServingMetadataError(f"the model package refused the carried serving metadata: {err}") from err
    return target_config  # a plain dict config: nothing to rebuild


# ------------------------------------------------------------------------------------------------ the saved record
_UNSET_IF_NONE = frozenset((*RELEASE_CARRY_KEYS, "model_name", "model_version", "model_id"))


def config_record(
    target_config: Any,
    source_config: Any,
    *,
    saved_variants: set[str] | None = None,
    state_keys: Iterable[str] = (),
    full_network: bool = True,
    strict: bool = False,
    log: Callable[[str], None] = lambda _msg: None,
) -> dict[str, Any]:
    """The config dict a checkpoint stores for ``target_config``: its own fields, with the release keys replaced by what is carried from
    ``source_config`` (``None``: a run from scratch, the dict is the config's own). ``saved_variants`` defaults to
    :func:`saved_variant_names` over ``state_keys``."""
    # a release key the config leaves unset is not written (the package writes them "only when set"): a model dump lists them as None
    record = {k: v for k, v in _as_dict(target_config).items() if not (k in _UNSET_IF_NONE and v is None)}
    if source_config is None:
        return record
    if saved_variants is None:
        saved_variants = saved_variant_names(source_config, state_keys, full_network=full_network)
    carried = carry_serving_metadata(
        source_config, target_config, saved_variants=saved_variants, strict=strict, log=log
    )
    for key in RELEASE_CARRY_KEYS:
        record.pop(key, None)
    record.update(carried)
    return record


def source_record(config: Any) -> dict[str, Any]:
    """The part of a config the carry reads (namespace + release keys), as plain deep-copied data."""
    d = _as_dict(config)
    return {k: copy.deepcopy(d[k]) for k in _SOURCE_KEYS if d.get(k) is not None}


def remember_source(model: Any, source_config: Any) -> None:
    """Remember the source config of ``model``'s run (the checkpoint it starts from); the checkpoint hook reads it at every save."""
    setattr(model, SOURCE_ATTR, source_record(source_config))


def recall_source(model: Any, name: str | None = None) -> dict[str, Any] | None:
    """The remembered source of ``model`` (of student ``name`` for a multi-student module); ``None``: a run from scratch."""
    students = getattr(model, "students", None)
    if name is not None and students is not None:
        model = students[name]
    return getattr(model, SOURCE_ATTR, None)
