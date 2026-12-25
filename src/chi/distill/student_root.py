# SPDX-License-Identifier: Apache-2.0
"""The training root of one preset of a released model, for on-policy distillation.

``scripts/cut_release_slot.py --root-name`` writes the root of a LoRA fine-tune: it keeps the release's whole dataset list and
dataset-embedding groups, because the fine-tune loader maps the cut onto them by name. ``init_from_checkpoint`` takes a file of the run's
own construction, so the on-policy root lists only the datasets and groups the cut keeps, and has no ``training.finetune`` block.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


STUDENT_CONFIG = "local_student"  # the config group entry the generated root is written as (its on-policy roots list it in `defaults`)


def write_student_root(
    release_file: str, preset: str, out_dir: str, *, name: str = STUDENT_CONFIG, configs: str = "configs/chi"
) -> dict[str, Any]:
    """Write the 1-slot base checkpoint ``<out_dir>/<preset>_slot.safetensors`` and the root ``<configs>/<name>.yaml`` (+ its supervision
    group) of ``preset`` of the release file. Returns the cut's info (preset, slot, datasets, embedding groups) and the two paths."""
    from chi.export.release_slot import cut_slot, slot_root_files, write_slot_base

    base = str(Path(out_dir) / f"{preset}_slot.safetensors")
    os.makedirs(out_dir, exist_ok=True)
    write_slot_base(release_file, preset, base)
    state, _, info = cut_slot(release_file, preset)
    files = slot_root_files(state, info, name, base_checkpoint=base)
    for rel, text in files.items():
        if rel == f"{name}.yaml":
            text = _on_policy_root(text, info, name)
        path = Path(configs) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    # a config merge unions dict keys, and the inherited rules name datasets of the full training root: reset them first
    (Path(configs) / f"{name}_reset.yaml").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# The dataset rules of the inherited root name datasets this student does not have; the root composed after this file sets them.\n"
        "model:\n  head_group_datasets: null\ndata:\n  dataset_embedding_groups: null\n"
    )
    return {
        "preset": info["preset"],
        "slot": info["slot"],
        "datasets": info["datasets"],
        "embedding_groups": info["embedding_groups"],
        "train_dataset": info["train_dataset"],
        "base": base,
        "root": str(Path(configs) / f"{name}.yaml"),
    }


def _on_policy_root(text: str, info: dict[str, Any], name: str) -> str:
    root = yaml.safe_load(text)
    defaults = root["defaults"]
    defaults.insert(1, f"{name}_reset")  # before the `override` entries, which must end the list
    root["data"]["dataset_order"] = list(info["datasets"])
    root["data"]["dataset_embedding_groups"] = dict(info.get("dataset_embedding_groups") or {})
    root["training"].pop("finetune", None)
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    return (
        header
        + "# On-policy distillation root: the cut's own datasets and embedding groups, no fine-tune block.\n"
        + yaml.safe_dump(root, sort_keys=False)
    )
