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

"""Epoch-count resume cache fingerprint (``MicrobatchStream._cached_epoch_counts``).

The fingerprint must cover the mixture identity (dataset order, sampling entries,
per-reader real sizes), not just seed + packing budgets — else a length-preserving
mixture edit silently reuses stale counts and resumes at the wrong position.
"""

from __future__ import annotations

import copy
import json

from omegaconf import OmegaConf

from chi.data.microbatch import MicrobatchStream


class _MetadataOnlyDataset:
    """natoms metadata only, plus the reader-identity surface."""

    def __init__(self, natoms, real_sizes=None):
        self.natoms = list(natoms)
        if real_sizes is not None:
            self.real_sizes = list(real_sizes)

    def __len__(self):
        return len(self.natoms)

    def get_metadata(self, attr, idx):
        assert attr == "natoms"
        return [self.natoms[i] for i in idx]


_BASE_CFG = {
    "data": {
        "dataset_order": ["ds_a", "ds_b"],
        "packing": {
            "max_atoms_per_rank": 4,
            "max_atoms_per_pack": 4,
            "min_atoms": 0,
            "max_samples_per_batch": None,
        },
        "train": {
            "sampling": {
                "mode": "manual",
                "entries": [
                    {"dataset": "ds_a", "ratio": 1.0},
                    {"dataset": "ds_b", "ratio": 2.0},
                ],
            }
        },
    },
    "job": {"seed": 0},
}

_NATOMS = [1, 3, 2, 1, 4, 2, 3, 1, 2, 4]


def _bare_stream(cfg_dict, *, cache, real_sizes=(6, 4)):
    """MicrobatchStream with only the attrs the count-cache path reads."""
    stream = object.__new__(MicrobatchStream)
    stream.run_cfg = OmegaConf.create(cfg_dict)
    stream.split = "train"
    stream.dataset = _MetadataOnlyDataset(_NATOMS, real_sizes=real_sizes)
    stream.num_replicas = 2
    stream.rank = 0
    stream.epoch = 0
    stream._start_global_batch = 0
    stream._epoch_counts_cache = str(cache)
    return stream


def _write(stream, counts=None):
    _, fingerprint = stream._cached_epoch_counts()
    stream._write_epoch_counts(dict(counts or {0: 5, 1: 6}), fingerprint)


def test_roundtrip_same_config(tmp_path):
    cache = tmp_path / "epoch_batch_counts.json"
    stream = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache)
    _write(stream)
    counts, _ = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache)._cached_epoch_counts()
    assert counts == {0: 5, 1: 6}


def test_length_preserving_sampling_edit_invalidates(tmp_path):
    cache = tmp_path / "epoch_batch_counts.json"
    _write(_bare_stream(copy.deepcopy(_BASE_CFG), cache=cache))
    edited = copy.deepcopy(_BASE_CFG)
    # Swap the ratios: same entry count, same datasets, different mixture.
    edited["data"]["train"]["sampling"]["entries"][0]["ratio"] = 2.0
    edited["data"]["train"]["sampling"]["entries"][1]["ratio"] = 1.0
    counts, _ = _bare_stream(edited, cache=cache)._cached_epoch_counts()
    assert counts == {}


def test_dataset_order_change_invalidates(tmp_path):
    cache = tmp_path / "epoch_batch_counts.json"
    _write(_bare_stream(copy.deepcopy(_BASE_CFG), cache=cache))
    edited = copy.deepcopy(_BASE_CFG)
    edited["data"]["dataset_order"] = ["ds_a", "ds_c"]
    counts, _ = _bare_stream(edited, cache=cache)._cached_epoch_counts()
    assert counts == {}


def test_reader_real_size_change_invalidates(tmp_path):
    # Virtual length preserved (len_dataset wouldn't catch it), real sizes moved.
    cache = tmp_path / "epoch_batch_counts.json"
    _write(_bare_stream(copy.deepcopy(_BASE_CFG), cache=cache, real_sizes=(6, 4)))
    counts, _ = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache, real_sizes=(5, 5))._cached_epoch_counts()
    assert counts == {}


def test_legacy_sidecar_missing_new_fields_is_stale(tmp_path):
    """Pre-fingerprint-extension sidecars must be rebuilt (cheap), not trusted."""
    cache = tmp_path / "epoch_batch_counts.json"
    stream = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache)
    _write(stream)
    payload = json.loads(cache.read_text())
    for key in ("dataset_order", "sampling", "reader_real_sizes"):
        payload["fingerprint"].pop(key)
    cache.write_text(json.dumps(payload))
    counts, _ = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache)._cached_epoch_counts()
    assert counts == {}


def test_index_cache_key_change_invalidates(tmp_path, monkeypatch):
    """The shared index and the inline packer give different counts -- the fingerprint carries the index key."""
    cache = tmp_path / "epoch_batch_counts.json"
    a = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache)
    monkeypatch.setattr(a, "_index_cache_location", lambda: (None, None), raising=False)
    _write(a)
    b = _bare_stream(copy.deepcopy(_BASE_CFG), cache=cache)
    monkeypatch.setattr(b, "_index_cache_location", lambda: ("/idx/k1", "k1"), raising=False)
    counts, fingerprint = b._cached_epoch_counts()
    assert counts == {} and fingerprint["index_cache_key"] == "k1"


def test_resume_counts_read_meta_json_first(tmp_path, monkeypatch):
    """With a shared index the resume walk reads each epoch's count from its meta.json (as the multi-process trainer does) and
    never builds a sampler -- which would stage the epoch's whole index into /dev/shm just to count it."""
    import chi.data.index_cache as index_cache

    stream = _bare_stream(copy.deepcopy(_BASE_CFG), cache=tmp_path / "epoch_batch_counts.json")
    monkeypatch.setattr(stream, "_index_cache_location", lambda: ("/idx/k1", "k1"), raising=False)
    seen = []

    def fake_read(cache_dir, epoch, *, fingerprint_source=None):
        seen.append((cache_dir, epoch, fingerprint_source is stream.dataset))
        return {0: 7, 1: 9}[epoch]

    def no_build(*_args, **_kwargs):
        raise AssertionError("the resume walk built a sampler (would stage the epoch index)")

    monkeypatch.setattr(index_cache, "read_cached_num_batches", fake_read)
    monkeypatch.setattr(stream, "_build_sampler", no_build, raising=False)
    stream._start_global_batch = 10  # epoch 0 serves ceil(7 / 2) * 2 = 8
    stream._resolve_resume_position()
    assert (stream.epoch, stream._start_global_batch) == (1, 2)
    assert seen == [("/idx/k1", 0, True), ("/idx/k1", 1, True)]
    payload = json.loads((tmp_path / "epoch_batch_counts.json").read_text())
    assert payload["counts"] == {"0": 7, "1": 9}
