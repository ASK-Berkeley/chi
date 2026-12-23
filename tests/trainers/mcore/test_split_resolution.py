# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-entry ``split:`` resolution for mixture entries (mcore reader path).

``resolve_entry_catalog_split`` is the seam ``build_split_dataset`` resolves each
entry through — the entry's own ``split:`` wins over the stream key (matching
``chi.data.microbatch``), so distinct splits read distinct catalog splits instead
of ``splits.val`` repeatedly. Megatron-free: the helper lives in
``chi.config.runconfig``.
"""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from chi.config.runconfig import derive_eval_group_map, resolve_entry_catalog_split


def _catalog_entry(dataset: str, split_names: list[str]):
    return OmegaConf.create({"splits": {s: {"src": f"/data/{dataset}_{s}", "sample_n": 5} for s in split_names}})


def test_entry_split_defaults_to_stream_key():
    entry = OmegaConf.create({"dataset": "omol", "weight": 1.0})
    catalog_entry = _catalog_entry("omol", ["train", "val"])
    entry_split, catalog_split = resolve_entry_catalog_split(entry, catalog_entry, dataset="omol", stream_key="val")
    assert entry_split == "val"
    assert catalog_split.src == "/data/omol_val"


def test_entry_split_wins_over_stream_key():
    """Two val entries for the SAME dataset with distinct ``split:`` resolve
    distinct catalog splits — not ``splits.val`` twice."""
    catalog_entry = _catalog_entry("omol", ["val", "val_biomolecules", "val_metal_complexes"])
    srcs = []
    for split in ("val_biomolecules", "val_metal_complexes"):
        entry = OmegaConf.create({"dataset": "omol", "split": split})
        entry_split, catalog_split = resolve_entry_catalog_split(
            entry, catalog_entry, dataset="omol", stream_key="val"
        )
        assert entry_split == split
        srcs.append(str(catalog_split.src))
    assert srcs == ["/data/omol_val_biomolecules", "/data/omol_val_metal_complexes"]


def test_missing_catalog_split_names_dataset_and_split():
    entry = OmegaConf.create({"dataset": "omol", "split": "val_uhs_ood"})
    catalog_entry = _catalog_entry("omol", ["train", "val"])
    with pytest.raises(ValueError, match=r"data\.catalog\.omol\.splits\.val_uhs_ood\.src"):
        resolve_entry_catalog_split(entry, catalog_entry, dataset="omol", stream_key="val")


def test_split_without_src_rejected():
    catalog_entry = OmegaConf.create({"splits": {"val": {"src": None}}})
    entry = OmegaConf.create({"dataset": "omol"})
    with pytest.raises(ValueError, match=r"data\.catalog\.omol\.splits\.val\.src"):
        resolve_entry_catalog_split(entry, catalog_entry, dataset="omol", stream_key="val")


def test_reader_labels_agree_with_derive_eval_group_map():
    """The reader-side ``{dataset}_{entry_split}`` labels (what
    ``build_split_dataset`` stamps as eval_groups) must equal the static
    ``derive_eval_group_map`` grid — the DP-symmetric metric key set."""
    entries = [
        {"dataset": "omol", "split": "val"},
        {"dataset": "omol", "split": "val_biomolecules"},
        {"dataset": "omol", "split": "train_sample"},
        {"dataset": "opoly"},  # defaults to the stream key
    ]
    catalog = {
        "omol": _catalog_entry("omol", ["val", "val_biomolecules", "train_sample"]),
        "opoly": _catalog_entry("opoly", ["val"]),
    }
    run_cfg = OmegaConf.create(
        {
            "data": {
                "catalog": catalog,
                "val": {"sampling": {"type": "temperature", "temperature": 1.0, "entries": entries}},
            }
        }
    )
    labels = []
    for entry in run_cfg.data.val.sampling.entries:
        name = str(entry["dataset"])
        entry_split, _ = resolve_entry_catalog_split(entry, run_cfg.data.catalog[name], dataset=name, stream_key="val")
        labels.append(f"{name}_{entry_split}")
    grid = derive_eval_group_map(run_cfg, split="val")
    assert sorted(labels) == sorted(lbl for lbls in grid.values() for lbl in lbls)
    assert grid == {
        "omol": ["omol_train_sample", "omol_val", "omol_val_biomolecules"],
        "opoly": ["opoly_val"],
    }
