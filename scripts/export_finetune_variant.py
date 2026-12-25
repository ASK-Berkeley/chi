# SPDX-License-Identifier: Apache-2.0
"""Export a fine-tune (an adapter-only checkpoint of ``training.finetune``) as a native Chi checkpoint that serves it as a variant
preset (``chi.export.finetune_variant.export_finetune_variant``): a LoRA variant, or for a run without LoRA (a new slot trained with the
backbone frozen) a head-only variant (the slot's rows, no adapter).

A new-slot fine-tune (a new level of theory; with or without LoRA)::

    python scripts/export_finetune_variant.py --adapter <run>/iter_0002000 --out r2scan.safetensors --name myr2scan \\
        --variant r2scan_lora --theory r2scan --preset r2scan-matpes:matpes_r2scan,mpaloe --preset r2scan-mad:mad_r2scan

(one ``--preset name:dataset,...`` per embedding group of the new datasets; a single group may omit it: the preset is the variant's
name). An adapter-only fine-tune on datasets the base already serves (``new_slot.into``)::

    python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 --out omol_lora.safetensors --name myomol \\
        --variant omol_lora --theory omega_b97m_v --replaces omol --preset omol-lora

A fine-tune of a 1-slot base cut from a release file (``scripts/cut_release_slot.py``) exports as ONE standalone file with the
adapter folded into the weights, carrying ONE plain preset (a copy of the release preset the base was cut for), served by that name::

    python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 --out tuned.safetensors --merged --name mytuned \
        --preset omol-ft --preset-like <release>/model.safetensors:omol

(without ``--preset`` the file has no presets and is served by dataset NAME, never by an integer id)

or back onto the FULL release file as a replacing variant preset of the cut slot (every release preset unchanged; a cut of a LoRA-served
preset exports the two stages combined)::

    python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 --out release_plus.safetensors \
        --onto-release <release>/model.safetensors --cut-preset omol --variant omol_ft --preset omol-ft

A FULL fine-tune (``training.finetune.freeze_backbone: false``, the root ``scripts/cut_release_slot.py --full`` writes) exports with no
mode flag as ONE standalone file of the whole trained network serving ONE preset (no other preset of the release: they moved with the
backbone); ``--preset`` / ``--preset-like`` default to the release preset the base was cut for (a new slot: the slot's name, and
``--theory`` is required)::

    python scripts/export_finetune_variant.py --adapter <run>/iter_0003000 --out tuned.safetensors --name mytuned

The base is the checkpoint the run fine-tuned (the adapter record's path; ``--base`` overrides it, its sha256 must match). Weights:
``--weights ema`` (default) exports the run's EMA shadow and refuses a run that kept none; ``--weights raw`` exports the optimizer's
last weights (what the training network holds). The export lines name the weights written.
"""

from __future__ import annotations

import argparse
import logging
import sys


def _presets(items: list[str]) -> tuple[str | None, dict | None]:
    """``--preset name`` (one preset) or ``--preset name:ds,ds`` (one per embedding group)."""
    if not items:
        return None, None
    if len(items) == 1 and ":" not in items[0]:
        return items[0], None
    out = {}
    for item in items:
        name, _, ds = item.partition(":")
        if not ds:
            raise SystemExit(f"--preset {item!r}: with several presets each is name:dataset,dataset")
        out[name] = {"datasets": [d for d in ds.split(",") if d]}
    return None, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="the fine-tune's adapter-only iter dir (holds state.pt)")
    ap.add_argument("--out", required=True, help="the native checkpoint to write (.safetensors)")
    ap.add_argument(
        "--merged", action="store_true", help="one standalone file, the adapter folded in (no variant / presets)"
    )
    ap.add_argument(
        "--onto-release", help="the release file the 1-slot base was cut from (writes it back with the variant)"
    )
    ap.add_argument("--name", help="the fine-tune's model name ([a-z][a-z0-9]*; never the release's), no default")
    ap.add_argument("--version", type=int, default=0, help="the fine-tune's model version")
    ap.add_argument("--size", help="the size field of the model_id (default: the base release's)")
    ap.add_argument(
        "--preset-like", help="with --merged --preset: <release file>:<preset>, or a preset of the run's record"
    )
    ap.add_argument("--cut-preset", help="with --onto-release: the preset the base was cut for")
    ap.add_argument("--variant")
    ap.add_argument("--theory", help="the level of theory of the variant's preset(s)")
    ap.add_argument(
        "--preset", action="append", default=[], help="name, or name:dataset,... (repeat per embedding group)"
    )
    ap.add_argument("--replaces", help="the base preset an adapter-only fine-tune on base datasets re-serves")
    ap.add_argument(
        "--domain",
        choices=("periodic", "molecule"),
        help="the new-slot preset's domain (default periodic; a full fine-tune: the cut preset's)",
    )
    ap.add_argument("--charge-spin", action="store_true", help="the new-slot preset takes charge / spin")
    ap.add_argument("--base", help="the base checkpoint (default: the adapter record's)")
    ap.add_argument(
        "--weights",
        choices=("ema", "raw"),
        default="ema",
        help="ema: the run's EMA shadow (default; refuses a run without one); raw: the optimizer's last weights",
    )
    ap.add_argument("--trained", default="", help="the variant's `trained` note")
    args = ap.parse_args(argv)
    if not args.name:
        ap.error(
            "--name is required: the fine-tune's own model name (model_id <name>-<version>-<size>-<kind>; never the base's)"
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from chi.export.finetune_variant import (
        export_finetune_variant,
        export_full_finetune,
        export_lora_merged,
        is_full_finetune,
        read_adapter_checkpoint,
    )

    if is_full_finetune(read_adapter_checkpoint(args.adapter)["adapter_only"]) and not args.onto_release:
        if len(args.preset) > 1 or (args.preset and ":" in args.preset[0]):
            ap.error("a full fine-tune serves one preset: at most one --preset <name>")
        if args.variant or args.replaces:
            ap.error("a full fine-tune exports a standalone file: --variant / --replaces do not apply")
        rep = export_full_finetune(args.adapter, args.out, base_checkpoint=args.base, weights=args.weights,
                                   preset=args.preset[0] if args.preset else None, preset_like=args.preset_like,
                                   theory=args.theory, domain=args.domain,
                                   charge_spin=True if args.charge_spin else None, name=args.name, version=args.version,
                                   size=args.size)  # fmt: skip
        print("\n".join(rep.lines))
        print(f"wrote {rep.path}")
        return 0
    if args.merged:
        if len(args.preset) > 1:
            ap.error("--merged takes at most one --preset")
        like = args.preset_like
        if like and ":" in like and like.split(":", 1)[0].endswith(".safetensors"):
            like = tuple(like.split(":", 1))
        rep = export_lora_merged(args.adapter, args.out, base_checkpoint=args.base, weights=args.weights,
                                 preset=args.preset[0] if args.preset else None, preset_like=like, theory=args.theory,
                                 name=args.name, version=args.version, size=args.size)  # fmt: skip
        print("\n".join(rep.lines))
        print(f"wrote {rep.path}")
        return 0
    if args.onto_release:
        if not (args.cut_preset and args.variant and args.preset and len(args.preset) == 1):
            ap.error("--onto-release needs --cut-preset, --variant and one --preset")
        from chi.export.finetune_variant import export_lora_onto_release

        rep = export_lora_onto_release(args.adapter, args.onto_release, args.out, cut_preset=args.cut_preset,
                                       variant=args.variant, preset=args.preset[0], theory=args.theory, name=args.name,
                                       version=args.version, size=args.size,
                                       weights=args.weights, trained=args.trained)  # fmt: skip
        print("\n".join(rep.lines))
        print(f"wrote {rep.path}")
        return 0
    if not (args.variant and args.theory):
        ap.error("--variant and --theory are required (or --merged)")
    preset, presets = _presets(args.preset)
    rep = export_finetune_variant(
        args.adapter,
        args.out,
        variant=args.variant,
        theory=args.theory,
        preset=preset,
        presets=presets,
        replaces=args.replaces,
        domain=args.domain or "periodic",
        charge_spin=args.charge_spin,
        base_checkpoint=args.base,
        weights=args.weights,
        trained=args.trained,
        name=args.name,
        version=args.version,
        size=args.size,
    )
    print("\n".join(rep.lines))
    print(f"wrote {rep.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
