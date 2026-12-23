# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``MultiToolkitDataset.__getitems__`` — the batched fetch path.

``torch``'s map-style fetcher prefers ``__getitems__`` over per-index
``__getitem__`` whenever the loader is driven by a ``batch_sampler``, which is how
Chi builds it. It must be indistinguishable from the per-sample path, and it must
route each index to the right reader: a batch spans readers, and the results come
back grouped by reader, so the un-grouping is where an ordering bug would hide.
"""

from __future__ import annotations

import numpy as np
import torch

from chi.data.multi_dataset import MultiToolkitDataset


class _FakeReader:
    """Per-sample reader with no batch support (the ArrowReader shape)."""

    def __init__(self, natoms: list[int], tag: float) -> None:
        self.natoms = np.asarray(natoms, dtype=np.int64)
        self.tag = tag

    def __len__(self) -> int:
        return len(self.natoms)

    def _load_sample(self, index: int) -> dict[str, torch.Tensor]:
        n = int(self.natoms[index])
        # Encode (reader, index) in the values so misrouting is visible.
        return {
            "positions": torch.full((n, 3), self.tag + index, dtype=torch.float32),
            "atomic_numbers": torch.ones((n,), dtype=torch.long),
            "cell": torch.eye(3, dtype=torch.float32).reshape(1, 3, 3),
            "pbc": torch.zeros((1, 3), dtype=torch.bool),
            "charge": torch.zeros((1, 1), dtype=torch.float32),
            "spin": torch.ones((1, 1), dtype=torch.float32),
        }


class _BatchReader(_FakeReader):
    """Reader exposing ``_load_many_samples`` (the ZarrReader shape)."""

    def __init__(self, natoms: list[int], tag: float) -> None:
        super().__init__(natoms, tag)
        self.batch_calls: list[list[int]] = []

    def _load_many_samples(self, indices):
        self.batch_calls.append([int(i) for i in indices])
        return [self._load_sample(int(i)) for i in indices]


def _positions(entry) -> torch.Tensor:
    return entry[0]["positions"]


def test_matches_per_sample_path():
    readers = [_FakeReader([2, 3, 4], 100.0), _FakeReader([5, 6], 200.0)]
    ds = MultiToolkitDataset(readers, [0, 1], [1.0, 1.0])
    idxs = [4, 0, 2, 1, 3, 0]
    batched = ds.__getitems__(idxs)
    for got, idx in zip(batched, idxs, strict=True):
        assert torch.equal(_positions(got), _positions(ds[idx]))
        assert got[1] == ds[idx][1]


def test_uses_reader_batch_api_once_per_reader():
    readers = [_BatchReader([2, 3, 4], 100.0), _BatchReader([5, 6], 200.0)]
    ds = MultiToolkitDataset(readers, [0, 1], [1.0, 1.0])
    # Interleaved across readers: reader 0 owns 0..2, reader 1 owns 3..4.
    ds.__getitems__([3, 1, 4, 0])
    assert readers[0].batch_calls == [[1, 0]]
    assert readers[1].batch_calls == [[0, 1]]


def test_batch_reader_result_order_survives_grouping():
    readers = [_BatchReader([2, 3, 4], 100.0), _BatchReader([5, 6], 200.0)]
    ds = MultiToolkitDataset(readers, [0, 1], [1.0, 1.0])
    idxs = [3, 1, 4, 0, 2]
    for got, idx in zip(ds.__getitems__(idxs), idxs, strict=True):
        assert torch.equal(_positions(got), _positions(ds[idx]))


def test_stamps_dataset_id_like_getitem():
    readers = [_BatchReader([2], 100.0), _BatchReader([3], 200.0)]
    ds = MultiToolkitDataset(readers, [7, 9], [1.0, 1.0])
    got = ds.__getitems__([0, 1])
    assert int(got[0][0]["dataset_id"].reshape(-1)[0]) == 7
    assert int(got[1][0]["dataset_id"].reshape(-1)[0]) == 9


def test_single_index_and_empty():
    ds = MultiToolkitDataset([_BatchReader([2, 3], 100.0)], [0], [1.0])
    assert len(ds.__getitems__([1])) == 1
    assert ds.__getitems__([]) == []


class _RngReader(_BatchReader):
    """Reader whose samples carry a field a transform can perturb."""


def test_build_runs_in_request_order_not_reader_order():
    """Sample transforms consume RNG, so `_build` must follow the REQUESTED order.

    Grouping the raw I/O by reader is fine, but building in that grouped order
    hands each sample a different draw than the per-index `__getitem__` path
    would for the same seed -- a silent change to seeded augmentation.
    """
    seen: list[float] = []

    def transform(data_dict, generator=None):
        # Record the order in which the shared RNG is consumed.
        seen.append(float(data_dict["positions"][0, 0]))
        return data_dict

    readers = [_RngReader([2, 3, 4], 100.0), _RngReader([5, 6], 200.0)]
    ds = MultiToolkitDataset(readers, [0, 1], [1.0, 1.0], transforms=(transform,))
    idxs = [3, 1, 4, 0, 2]  # deliberately interleaves the two readers
    ds.__getitems__(idxs)
    expected = [200.0, 100.0 + 1, 200.0 + 1, 100.0, 100.0 + 2]
    assert seen == expected, "transforms ran in reader-grouped order, not request order"


def test_sample_rotation_is_keyed_on_the_index_not_the_stream():
    """A sample's transform RNG depends on (seed, epoch, global index) only: the same index draws the same rotation
    whatever was built before it (a worker's history, a resume offset) and whether it comes through ``__getitem__``
    or ``__getitems__``; another index, epoch or seed draws another."""
    from chi.data.transforms import rotation_transform

    def make(seed=5):
        readers = [_RngReader([2, 3, 4], 100.0), _RngReader([5, 6], 200.0)]
        return MultiToolkitDataset(readers, [0, 1], [1.0, 1.0], transforms=(rotation_transform,), seed=seed)

    def pos(ds, idx):
        return ds[idx][0]["positions"].clone()

    fresh = make()
    ref = pos(fresh, 3)
    warm = make()
    for i in (0, 4, 1, 2, 0):  # a worker that built other samples first, as after a resume at another offset
        warm[i]
    assert torch.equal(pos(warm, 3), ref)
    batched = make().__getitems__([4, 3, 0])
    assert torch.equal(batched[1][0]["positions"], ref)
    other_epoch = make()
    other_epoch.set_augmentation_epoch(1)
    assert not torch.equal(pos(other_epoch, 3), ref)
    assert not torch.equal(pos(make(seed=6), 3), ref)
