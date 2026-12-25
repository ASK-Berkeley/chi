# SPDX-License-Identifier: Apache-2.0
"""A released Chi checkpoint -> the 1-slot fine-tune base of one preset (``chi.export.release_slot``), and its 1-slot root.

    python scripts/cut_release_slot.py <release>/model.safetensors omol <out>/omol_slot.safetensors \\
        [--root-name local_omol_lora --configs configs/chi]

The base keeps the backbone and the slot that serves the preset (a LoRA-served preset with its adapter folded in). With
``--root-name`` the 1-slot supervision group and root are written under ``--configs`` (``supervision/<name>.yaml``, ``<name>.yaml``);
they compose with that tree's groups. Name them ``local_*``: git ignores ``configs/chi/local_*.yaml`` and
``configs/chi/supervision/local_*.yaml``, so a generated root is not committed by accident.
Train it with the root (the root's ``training.finetune.base.checkpoint`` is already ``<out>``; stores: ``--train-store`` / ``--val-store`` or edit the root), then export the adapter with
``scripts/export_finetune_variant.py --merged --preset <name> --preset-like <release>:<preset>`` (served by that preset name).

``--full`` writes the root of a FULL fine-tune instead (``training.finetune.freeze_backbone: false``: the backbone and the slot train,
no LoRA). Export it with ``scripts/export_finetune_variant.py --adapter <run>/iter_N --out <file> --name <name>``: one standalone file
serving the preset (named as the release's unless ``--preset``), and no other preset of the release.

``--precision-class``: the class the root trains in. A LoRA root defaults to ``default`` (the bf16 backbone: the backbone is rounded
to bf16 before the first step, so the run starts near, not at, the release); a ``--full`` root to ``high`` (it starts exactly at
the release). ``--precision-class high`` gives a LoRA root the high-precision class.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release_file")
    ap.add_argument("preset")
    ap.add_argument("out", help="the 1-slot native checkpoint to write (.safetensors)")
    ap.add_argument("--root-name", help="also write the 1-slot root + supervision group under this name")
    ap.add_argument("--configs", default="configs/chi", help="the config tree the root files go to")
    ap.add_argument(
        "--free-datasets",
        default="",
        help="comma-separated release datasets left out of the root's dataset list, so a new slot can train on a dataset of that "
        "name (e.g. matpes_r2scan for a new r2SCAN slot)",
    )
    ap.add_argument("--train-store", help="the root's train Zarr store (default: a placeholder path to edit)")
    ap.add_argument("--val-store", help="the root's val Zarr store (default: a placeholder path to edit)")
    ap.add_argument(
        "--full", action="store_true", help="with --root-name: the root of a full fine-tune (backbone + slot train)"
    )
    ap.add_argument(
        "--precision-class",
        choices=("default", "high"),
        help="with --root-name: the precision class the root trains in (default: 'default', the bf16 backbone, for a LoRA root; "
        "'high' for a --full root, so the run starts exactly at the release)",
    )
    a = ap.parse_args(argv)
    if a.full and not a.root_name:
        ap.error("--full writes the full fine-tune root: give --root-name")
    from nvalchemi_models.models.chi._presets import PresetError

    from chi.export.release_slot import SlotCutError, cut_slot, slot_root_files, write_slot_base

    try:
        info = write_slot_base(a.release_file, a.preset, a.out)
    except (
        SlotCutError,
        PresetError,
    ) as e:  # a preset the cut cannot take: the message names the reason and the presets
        print(f"error: {e}", file=sys.stderr)
        return 2
    keys = (
        "preset",
        "slot",
        "slot_index_in_release",
        "folded_variant",
        "datasets",
        "embedding_groups",
        "single_group_table",
    )
    print(json.dumps({k: info[k] for k in keys}, indent=1))
    if a.root_name:
        state, _, info = cut_slot(a.release_file, a.preset)
        paths = {"train_store": a.train_store, "val_store": a.val_store, "base_checkpoint": a.out}
        free = tuple(d for d in a.free_datasets.split(",") if d)
        files = slot_root_files(
            state,
            info,
            a.root_name,
            full=a.full,
            free_datasets=free,
            precision_class=a.precision_class,
            **{k: v for k, v in paths.items() if v},
        )
        for rel, text in files.items():
            path = os.path.join(a.configs, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
            print(f"wrote {path}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
