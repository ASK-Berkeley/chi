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

"""Per-entry ``split:`` resolution in ``MicrobatchStream`` reader construction.

Regression: ``catalog_entry.splits.get(key)`` used the stream split for every
entry, so a val mixture fanning one dataset across catalog splits collapsed onto
``splits["val"]`` (extra splits built no readers). The fix resolves each entry's
own ``split:`` (defaulting to the stream key), so distinct splits build distinct
readers while train and single-val mixtures stay byte-identical.
"""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf


pytest.importorskip("zarr")

from chi.data.microbatch import MicrobatchStream  # noqa: E402

from .test_zarr_reader import build_store  # noqa: E402


_SPLITS = ("val", "val_biomolecules", "val_metal_complexes", "train")


def _catalog_entry(tmp_path, dataset: str, split_names) -> dict:
    """One catalog entry whose ``splits`` dict carries each named split: a tiny synthetic Zarr store per split, named
    like the release's suffixless dirs (``zarr.json`` marks it; ported off Arrow shards)."""
    splits = {}
    for split in split_names:
        assert split in _SPLITS, split
        splits[split] = {"src": str(build_store(tmp_path / f"{dataset}_{split}"))}
    return {"splits": splits}


def _run_cfg(*, catalog, dataset_order, split, entries, sampling_type="explicit"):
    return OmegaConf.create(
        {
            "data": {
                "catalog": catalog,
                "dataset_order": dataset_order,
                "packing": {
                    "max_atoms_per_rank": 8,
                    "max_atoms_per_pack": 8,
                    "min_atoms": 0,
                    "max_samples_per_batch": None,
                },
                "loader": {
                    "num_workers": 0,
                    "pin_memory": False,
                    "prefetch_factor": None,
                    "persistent_workers": False,
                },
                split: {
                    "sampling": {"type": sampling_type, "entries": entries},
                    "augment_rotation": False,
                },
            },
            "job": {"seed": 0},
            "training": {"schedule": {"full_validation": False}},
        }
    )


class _StubChiConfig:
    """Stand-in for the packing config; ``MicrobatchStream.__init__`` only stores it
    (collate never runs here), so ``heads`` alone skips the ``make_model_config``
    import."""

    heads: dict = {}


def _build_stream(run_cfg, split):
    return MicrobatchStream(
        run_cfg,
        split=split,
        num_replicas=1,
        rank=0,
        model_config=_StubChiConfig(),
    )


def test_val_mixture_fans_one_dataset_across_distinct_splits(tmp_path):
    """A val mixture with two entries for the SAME dataset but different splits
    builds two readers with distinct srcs — not splits["val"] twice."""
    catalog = {
        "omol": _catalog_entry(tmp_path, "omol", ["val", "val_biomolecules", "val_metal_complexes"]),
    }
    entries = [
        {"dataset": "omol", "split": "val_biomolecules", "weight": 1.0},
        {"dataset": "omol", "split": "val_metal_complexes", "weight": 1.0},
    ]
    run_cfg = _run_cfg(
        catalog=catalog,
        dataset_order=["omol"],
        split="val",
        entries=entries,
    )

    stream = _build_stream(run_cfg, "val")
    srcs = [r.src for r in stream.dataset.readers]

    # Two distinct readers (one per entry split), not the same src twice.
    assert len(srcs) == 2
    assert len(set(srcs)) == 2
    assert srcs[0].endswith("omol_val_biomolecules")
    assert srcs[1].endswith("omol_val_metal_complexes")
    # The numeric dataset_id stays the base dataset id for BOTH readers.
    assert stream.dataset.dataset_ids == [0, 0]


def test_val_entry_without_split_defaults_to_stream_key(tmp_path):
    """An entry omitting ``split:`` resolves to the stream split (``val``) —
    the single-val mixture path stays byte-identical (no regression of the multi-process trainer path)."""
    catalog = {"omol": _catalog_entry(tmp_path, "omol", ["val", "val_biomolecules"])}
    entries = [{"dataset": "omol", "weight": 1.0}]
    run_cfg = _run_cfg(
        catalog=catalog,
        dataset_order=["omol"],
        split="val",
        entries=entries,
    )

    stream = _build_stream(run_cfg, "val")
    srcs = [r.src for r in stream.dataset.readers]

    assert len(srcs) == 1
    assert srcs[0].endswith("omol_val")  # splits["val"], NOT val_biomolecules


def test_train_entry_split_train_resolves_to_train_split(tmp_path):
    """Train entries carry ``split: train`` (== the stream key), so the resolved
    catalog split is the train dir — unchanged from the pre-fix behavior."""
    catalog = {"opoly": _catalog_entry(tmp_path, "opoly", ["train", "val"])}
    entries = [{"dataset": "opoly", "split": "train", "weight": 1.0}]
    run_cfg = _run_cfg(
        catalog=catalog,
        dataset_order=["opoly"],
        split="train",
        entries=entries,
    )

    stream = _build_stream(run_cfg, "train")
    srcs = [r.src for r in stream.dataset.readers]

    assert len(srcs) == 1
    assert srcs[0].endswith("opoly_train")


def test_missing_resolved_split_names_the_entry_split(tmp_path):
    """An entry naming a split absent from the catalog errors loudly, naming the
    RESOLVED split (the entry's own), not the stream key."""
    catalog = {"omol": _catalog_entry(tmp_path, "omol", ["val"])}
    entries = [{"dataset": "omol", "split": "val_nonexistent", "weight": 1.0}]
    run_cfg = _run_cfg(
        catalog=catalog,
        dataset_order=["omol"],
        split="val",
        entries=entries,
    )

    with pytest.raises(ValueError, match="val_nonexistent"):
        _build_stream(run_cfg, "val")
