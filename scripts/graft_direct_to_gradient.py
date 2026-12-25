# SPDX-License-Identifier: Apache-2.0
"""Warm-start a GRADIENT (conservative-force) run from a DIRECT model: a direct native checkpoint -> a gradient native checkpoint.

The gradient run loads the result as a warm start (fresh optimizer, fresh schedule)::

    python scripts/graft_direct_to_gradient.py --direct <direct.safetensors> --out <gradient.safetensors> \\
        [--config configs/chi/<gradient root>.yaml [hydra overrides ...]] [--verify]
    python -m chi.trainers.toolkit.main -c configs/chi/<gradient root>.yaml training.hooks.init_from_checkpoint=<gradient.safetensors>

THE GRADIENT CONSTRUCTION. Without ``--config`` it is the direct model's own construction with every ``stacked_direct_*`` head group
switched to the matching ``stacked_gradient_*`` kind and the forces / stress normalisers and element references of its slots
dropped (a gradient head keeps forces and stress physical); the energy normaliser (incl. ``arcsinh_atom``) is kept, so the gradient
model's energy is the direct model's. With ``--config`` it is the gradient run config's construction, which must equal that one in
every field but the head recipe (``GRAFT_ALLOWED_DIFF``) and must carry the same head groups, slots and energy tasks; the release
record's presets, iso-atom references and adapters are the direct model's in both cases (a preset's charge / spin switch changes the
backbone's function, so a training network built from a run config without it is not the served model at step 0).

THE GRAFT. Backbone, embedding and head MLP body transfer verbatim: the gradient head is the same stack with a different output
width (direct ``down_W (K, I, 10)`` = [energy | 3 forces | 6 Voigt stress], gradient ``down_W (K, I, 1)`` = [energy]), so its single
output column is the direct head's ENERGY column (channel 0). Forces and stress become ``-dE/dpos`` / ``(1/V) dE/dstrain`` of that
energy. At step 0 the ENERGY is preserved; the forces are not the direct model's (nothing in direct training tied the energy's
derivative to the force channel): energy parity is the correctness check (``--verify``), force disagreement is the training signal.

Buffers (normaliser tables, element references) are the gradient construction's own, never copied; every buffer the direct model
also has is diffed and reported. A difference in an ENERGY table is fatal (the grafted energy head would be mis-scaled) unless
``--allow-buffer-diff <substring>`` accepts it.
"""

from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass, field
from typing import Any

import torch


DIRECT_TO_GRAD = {
    "stacked_direct_energy_force": "stacked_gradient_energy_force",
    "stacked_direct_energy_force_stress": "stacked_gradient_energy_force_stress",
}
DROP_SLOT_KEYS = ("forces_normalizer", "stress_normalizer", "forces_element_references", "stress_element_references")
# construction fields the gradient run config may set differently from the direct model's
GRAFT_ALLOWED_DIFF = ("heads", "gradient_force_sigma_floor", "gradient_stress_sigma_floor")
_ENERGY_TABLE = ("energy_transform", "energy_normalizer", "element_references")
# release-record fields: the presets / iso-atom references are kept in the twin (a preset's charge / spin switch changes the
# function); only the model's name / id are dropped (the twin is not the release it came from)
_NAME_FIELDS = ("model_name", "model_version", "model_id")
_RELEASE_FIELDS = ("variants", "presets", "format_version", "iso_atom_refs", *_NAME_FIELDS)


def gradient_construction(direct: Any) -> tuple[Any, list[str]]:
    """``(the gradient twin's ChiConfig, the converted head groups)`` of a direct ChiConfig (see the module docs)."""
    from nvalchemi_models.models.chi import ChiConfig

    fields = direct.model_dump()
    for key in _NAME_FIELDS:  # the twin is a training seed, not the release it came from
        fields.pop(key, None)
    heads = copy.deepcopy(fields.get("heads") or {})
    groups: list[str] = []
    for name, spec in heads.items():
        kind = spec.get("kind")
        if kind in DIRECT_TO_GRAD:
            spec["kind"] = DIRECT_TO_GRAD[kind]
            for slot in spec.get("slots", []):
                for k in DROP_SLOT_KEYS:
                    slot.pop(k, None)
            groups.append(name)
        elif kind and str(kind).startswith("stacked_direct"):
            raise ValueError(f"head {name!r}: unknown direct kind {kind!r}")
    if not groups:
        raise ValueError("the direct model has no stacked_direct_* head group")
    fields["heads"] = heads
    return ChiConfig(**fields), groups


def _owned(slot: dict) -> list[str]:
    """The datasets a slot owns, by the model's rule: its explicit ``datasets``, else its normalisers' ``dataset_stats`` keys."""
    from chi.config.head_kinds import slot_owned_dataset_names

    stats = [(slot.get(f"{p}_normalizer") or {}).get("dataset_stats") for p in ("energy", "forces", "stress")]
    return slot_owned_dataset_names(slot.get("datasets"), stats)


def _slots(cfg: Any) -> list[tuple[str, tuple[str, ...]]]:
    return [
        (str(sl.get("energy_task")), tuple(sorted(_owned(sl))))
        for spec in (cfg.heads or {}).values()
        for sl in spec.get("slots", [])
    ]


def check_constructions(twin: Any, target: Any) -> None:
    """The gradient run's construction must be the twin's up to :data:`GRAFT_ALLOWED_DIFF`, with the same slots (energy task,
    datasets) in the same order and only gradient head kinds."""
    a, b = twin.model_dump(), target.model_dump()
    for key in _RELEASE_FIELDS:
        a.pop(key, None)
        b.pop(key, None)
    diff = sorted(k for k in set(a) | set(b) if k not in GRAFT_ALLOWED_DIFF and a.get(k) != b.get(k))
    if diff:
        raise ValueError(
            "the gradient run config differs from the direct model in "
            + ", ".join(f"{k}: {a.get(k)!r} -> {b.get(k)!r}" for k in diff)
        )
    if _slots(twin) != _slots(target):
        raise ValueError(f"head slots differ: direct {_slots(twin)} vs gradient run {_slots(target)}")
    bad = [n for n, s in (target.heads or {}).items() if str(s.get("kind", "")).startswith("stacked_direct")]
    if bad:
        raise ValueError(f"the gradient run config still has direct head groups {bad}")


def head_renames(twin: Any, target: Any) -> dict[str, str]:
    """``{direct head group: gradient run head group}``. A run config names its head stack from its supervision spec (a gradient
    run's ``grad_efs_stack``), the direct model keeps its own name (``efs_stack``); a direct and a gradient stack never have the same
    key set, so ``align_head_names`` cannot pair them. The groups pair in order, each with the same slots."""
    a, b = list((twin.heads or {}).items()), list((target.heads or {}).items())

    def slots(spec: dict) -> list:
        return [(str(sl.get("energy_task")), tuple(sorted(_owned(sl)))) for sl in spec.get("slots", [])]

    if len(a) != len(b) or any(slots(sa) != slots(sb) for (_, sa), (_, sb) in zip(a, b, strict=True)):
        raise ValueError(f"head groups differ: direct {[n for n, _ in a]} vs gradient run {[n for n, _ in b]}")
    return {s: t for (s, _), (t, _) in zip(a, b, strict=True) if s != t}


def _rename_head(key: str, renames: dict[str, str]) -> str:
    name, _, rest = key.removeprefix("heads.").partition(".")
    return f"heads.{renames[name]}.{rest}" if key.startswith("heads.") and name in renames else key


@dataclass
class GraftReport:
    copied: list[str] = field(default_factory=list)
    sliced: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)  # direct-only tensors (force / stress transforms)
    fresh: list[str] = field(default_factory=list)  # gradient-only tensors, kept as built
    buffer_diff: list[str] = field(
        default_factory=list
    )  # buffers in both whose values differ (the gradient one is kept)
    renamed_heads: dict[str, str] = field(default_factory=dict)


def graft_state(
    direct_state: dict[str, torch.Tensor],
    network: torch.nn.Module,
    *,
    allow_buffer_diff: tuple[str, ...] = (),
    heads: dict[str, str] | None = None,
) -> tuple[dict[str, torch.Tensor], GraftReport]:
    """The gradient ``network``'s state dict with the direct weights grafted in (see the module docs); ``heads`` renames the direct
    head groups to the network's (:func:`head_renames`). Raises on a shape that has no graft rule, on a missing parameter and on an
    energy-table difference not in ``allow_buffer_diff``."""
    from chi.finetune.init import align_head_names

    rep = GraftReport()
    own = network.state_dict()
    # every name of a parameter, the tied aliases included (the embedding's group envelopes live under two names): a tied alias
    # listed as a buffer would keep its fresh value and, loaded after the copied name, overwrite the trained tensor
    params = {n for n, _ in network.named_parameters(remove_duplicate=False)}
    if heads:
        src, rep.renamed_heads = {_rename_head(k, heads): v for k, v in direct_state.items()}, dict(heads)
    else:
        src, rep.renamed_heads = align_head_names(direct_state, own.keys())
    out: dict[str, torch.Tensor] = {}
    for key, dst in own.items():
        if key not in src:
            if key in params:
                raise KeyError(f"graft: the direct model has no parameter {key!r}")
            out[key] = dst.clone()
            rep.fresh.append(key)
            continue
        s = src[key]
        if key not in params:  # a buffer: the gradient construction's own
            out[key] = dst.clone()
            if s.shape != dst.shape or not torch.equal(s.to(dst.dtype), dst):
                rep.buffer_diff.append(key)
                energy = any(t in key for t in _ENERGY_TABLE) and ".forces_" not in key and ".stress_" not in key
                if energy and not any(a in key for a in allow_buffer_diff):
                    raise ValueError(
                        f"graft: energy table {key!r} differs between the direct model and the gradient construction"
                    )
            continue
        if s.shape == dst.shape:
            out[key] = s.to(dst.dtype).clone()
            rep.copied.append(key)
        elif key.endswith((".head.down_W", ".head.down_b")) and s.shape[:-1] == dst.shape[:-1] and dst.shape[-1] == 1:
            out[key] = s[..., :1].to(dst.dtype).clone()  # the ENERGY column
            rep.sliced.append(key)
        else:
            raise ValueError(f"graft: {key}: direct {tuple(s.shape)} vs gradient {tuple(dst.shape)} (no graft rule)")
    rep.dropped = sorted(k for k in src if k not in own)
    return out, rep


def synthetic_batch(cfg: Any, device: Any, *, seed: int = 1):
    """One pack of two non-periodic samples (28 / 30 atoms, elements 1..8) of the first dataset that a slot owns."""
    from nvalchemi_models.models.chi.training import ChiBatch

    names = sorted(cfg.dataset_list)
    owned = [d for _t, ds in _slots(cfg) for d in ds if d in names]
    name = owned[0] if owned else names[0]
    g = torch.Generator().manual_seed(seed)
    sizes, n = (28, 30), 64
    zs = torch.zeros(1, n, dtype=torch.long)
    pos = torch.zeros(1, n, 3)
    mask = torch.zeros(1, n, dtype=torch.bool)
    sid = torch.full((1, n), -1, dtype=torch.long)
    off = 0
    for i, m in enumerate(sizes):
        zs[0, off : off + m] = torch.randint(1, 9, (m,), generator=g)
        pos[0, off : off + m] = torch.rand(m, 3, generator=g) * 9.0
        mask[0, off : off + m] = True
        sid[0, off : off + m] = i
        off += m
    s = len(sizes)
    fields = {
        "atomic_numbers": zs,
        "pos": pos,
        "atom_mask": mask,
        "sample_id": sid,
        "fixed": torch.zeros(1, n, dtype=torch.long),
        "batch": torch.zeros(1, n, dtype=torch.long),
        "natoms": torch.tensor(sizes),
        "sample_mask": torch.ones(s, dtype=torch.bool),
        "cell": (300.0 * torch.eye(3)).repeat(
            s, 1, 1
        ),  # the 300 A cell of a non-periodic sample (the data path's convention)
        "pbc": torch.zeros(s, 3, dtype=torch.bool),
        "charge": torch.zeros(s),
        "spin": torch.ones(s),
        "dataset_id": torch.full((s,), names.index(name), dtype=torch.long),
    }
    return ChiBatch(
        **{k: v.to(device) for k, v in fields.items()}, num_packs=1, num_samples=s, meta={"dataset_name": [name] * s}
    )


def energies(model: Any, batch: Any, *, with_hidden: bool = False):
    """``{energy task: (S,) eV}`` of a ChiModel's network on ``batch`` (denormalised, every slot); with ``with_hidden`` also the
    backbone's node representations."""
    net = model.potential.eval()
    with torch.no_grad():
        out = net(batch)
        den = net.denormalize_predictions(out, batch)
    e = {t: den[t]["energy"].detach().double().reshape(-1) for t, _ in _slots(model.config) if t in den}
    return (e, out["node_reps"].detach().double()) if with_hidden else e


def verify(direct: Any, gradient: Any, device: Any, *, rtol: float = 1e-5) -> tuple[bool, list[str]]:
    """Energy parity of the direct and the grafted gradient model on one synthetic batch (per energy task: max relative difference;
    ``bitwise`` when equal), the same dataset BY NAME on both sides."""
    import dataclasses

    batch = synthetic_batch(gradient.config, device)
    name = batch.meta["dataset_name"][0]
    ids = torch.full_like(batch.dataset_id, sorted(direct.config.dataset_list).index(name))
    batch_d = dataclasses.replace(batch, dataset_id=ids)
    (e_d, h_d), (e_g, h_g) = (
        energies(direct.to(device), batch_d, with_hidden=True),
        energies(gradient.to(device), batch, with_hidden=True),
    )
    m = batch.atom_mask
    dh = float((h_d[m] - h_g[m]).abs().max())
    # only the slot that OWNS the batch's dataset is checked: the others are off-slot outputs (a routed head leaves them unset)
    owner = {t for t, ds in _slots(gradient.config) if name in ds}
    ok = bool(owner)
    lines = [f"backbone node representations: max |diff| {dh:.3e} (max |h| {float(h_d[m].abs().max()):.3e})"]
    if not owner:
        lines.append(f"no slot owns {name}")
    for task in sorted(e_g):
        a, b = e_d[task], e_g[task]
        rel = float(((a - b).abs() / a.abs().clamp_min(1e-12)).max())
        good = rel <= rtol or task not in owner
        ok &= good
        lines.append(
            f"{task}{' (owner)' if task in owner else ' (off-slot, not checked)'}: "
            f"{'bitwise' if torch.equal(a, b) else f'max rel {rel:.2e}'} {'OK' if good else 'FAIL'} "
            f"(direct {[round(float(x), 6) for x in a]}, gradient {[round(float(x), 6) for x in b]} eV)"
        )
    return ok, lines


def record_lines(direct: Any, gradient: Any) -> tuple[bool, list[str]]:
    """The serving record (presets, variants, isolated-atom references, format version), like with like: every key the GRADIENT checkpoint
    carries is compared with the DIRECT model's own record (the record the graft carried); the presets the graft
    dropped are listed. The energy parity above never reads the record (it runs the networks by dataset id), so this is the check that the
    two sides name the same presets, slots and datasets."""
    from chi.export.serving_metadata import source_record

    want = source_record(direct.config)
    got = source_record(gradient.config)
    ok, lines = True, []
    for key in ("format_version", "presets", "variants", "iso_atom_refs"):
        if key not in got:
            continue
        if key in ("presets", "variants"):
            same = all(want.get(key, {}).get(n) == spec for n, spec in got[key].items())
        elif key == "iso_atom_refs":
            same = all(want[key]["datasets"].get(d) == t for d, t in got[key]["datasets"].items())
        else:
            same = want.get(key) == got[key]
        ok &= same
        lines.append(f"record {key}: {'same as the direct model' if same else 'DIFFERS from the direct model'}")
    lost = sorted(set(want.get("presets") or {}) - set(got.get("presets") or {}))
    lines.append(f"record presets carried {sorted(got.get('presets') or {})}, dropped {lost}")
    return ok, lines


def graft(
    direct_path: str,
    out_path: str,
    *,
    run_cfg: Any = None,
    allow_buffer_diff: tuple[str, ...] = (),
    device: Any = "cpu",
    check: bool = False,
    strict_serving_metadata: bool = False,
) -> tuple[GraftReport, list[str]]:
    """Write the gradient native checkpoint of ``direct_path`` to ``out_path``. Returns the report and, with ``check``, the energy
    parity lines (raises when parity fails). The direct model's serving record (presets, head-only variants, isolated-atom references) is
    carried by name onto the gradient checkpoint (:mod:`chi.export.serving_metadata`; the namespace is the direct model's); a LoRA variant's adapters are not part of the graft, so such a variant and its presets are dropped, each with one log
    line. The seed then passes the record on to every run that starts from it."""
    from nvalchemi_models.models.chi import ChiConfig, ChiModel

    from chi.export.serving_metadata import (
        carry_serving_metadata,
        saved_variant_names,
        source_record,
        with_serving_metadata,
    )

    direct = ChiModel.from_checkpoint(direct_path, device="cpu")
    twin, _groups = gradient_construction(direct.config)
    target, heads = twin, {}
    if run_cfg is not None:
        from chi.config.runconfig import make_model_config
        from chi.trainers.toolkit.model_build import split_model_config

        construction, _rest, _loss = split_model_config(make_model_config(run_cfg))
        # the release record's presets / iso-atom references / adapters come from the direct model (a run config has none)
        construction.update({k: getattr(twin, k) for k in _RELEASE_FIELDS if k not in _NAME_FIELDS})
        target = ChiConfig(**construction)
        check_constructions(twin, target)
        heads = head_renames(twin, target)
    source = source_record(direct.config)
    carried = carry_serving_metadata(
        source,
        target,
        saved_variants=saved_variant_names(source, direct.potential.state_dict().keys(), full_network=True),
        strict=strict_serving_metadata,
        log=lambda line: print(line, file=sys.stderr),
    )
    target = with_serving_metadata(target, carried)
    # the direct file's serving record travels with it (linear_gemm_impl, precision class): a default ChiServing would serve the
    # decoder linears on another GEMM; the served preset only when it survived the carry
    serving = direct.serving
    if serving.preset is not None and serving.preset not in (target.presets or {}):
        serving = serving.model_copy(update={"preset": None})
    gradient = ChiModel(target, serving=serving, device="cpu")
    state, rep = graft_state(
        direct.potential.state_dict(), gradient.potential, allow_buffer_diff=allow_buffer_diff, heads=heads
    )
    gradient.potential.load_state_dict(state, strict=True)
    lines: list[str] = []
    if check:
        ok, lines = verify(direct, gradient, device)
        rec_ok, rec_lines = record_lines(direct, gradient)
        ok, lines = ok and rec_ok, lines + rec_lines
        if not ok:
            raise ValueError("graft: energy parity failed: " + "; ".join(lines))
    gradient.to("cpu").save_checkpoint(out_path)
    return rep, lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direct", required=True, help="the direct model's native checkpoint")
    ap.add_argument("--out", required=True, help="the gradient native checkpoint to write")
    ap.add_argument("--config", help="the gradient run's root config (its construction must match the twin's)")
    ap.add_argument("--allow-buffer-diff", action="append", default=[], metavar="SUBSTRING")
    ap.add_argument("--verify", action="store_true", help="energy parity of direct vs gradient on one synthetic batch")
    ap.add_argument(
        "--strict-serving-metadata",
        action="store_true",
        help="refuse (instead of logging a drop) when the direct model's presets / variants / iso refs do not carry over unchanged",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("overrides", nargs="*", help="hydra overrides of --config")
    a = ap.parse_args()
    run_cfg = None
    if a.config:
        import os

        from hydra import compose, initialize_config_dir

        from chi.config.runconfig import build_resolved_config

        root = os.path.abspath(a.config)
        with initialize_config_dir(config_dir=os.path.dirname(root), version_base=None):
            raw = compose(config_name=os.path.splitext(os.path.basename(root))[0], overrides=a.overrides)
        run_cfg = build_resolved_config(raw, world_size=1)
    rep, lines = graft(
        a.direct,
        a.out,
        run_cfg=run_cfg,
        allow_buffer_diff=tuple(a.allow_buffer_diff),
        device=a.device,
        check=a.verify,
        strict_serving_metadata=a.strict_serving_metadata,
    )
    print(
        f"graft: {len(rep.copied)} copied, {len(rep.sliced)} sliced to the energy column {rep.sliced}, {len(rep.dropped)} direct-only "
        f"dropped, {len(rep.fresh)} gradient-only kept, buffers differing {rep.buffer_diff}, heads renamed {rep.renamed_heads}"
    )
    for line in lines:
        print(f"verify {line}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
