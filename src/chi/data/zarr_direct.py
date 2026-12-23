# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct shard reads for the packed Chi Zarr arrays.

Why this exists
---------------
A shuffled training batch touches roughly one inner chunk per sample per packed
array, and ``zarr-python``'s read path costs ~1 ms of *CPU* per chunk request
before any bytes are decoded: the asyncio event loop, the codec pipeline's
per-chunk coroutines, a ``pathlib`` open per chunk, and the shard index re-read
per request. That per-chunk overhead, not decompression, dominates a batch read, so with many
ranks per node the loader becomes CPU-bound.

:class:`DirectArray` reads the same bytes with none of that machinery: the shard
index is read once per shard and cached, chunks are fetched with one
``os.pread`` each on a cached descriptor, and decoded with ``numcodecs.blosc``
(the very codec zarr uses). Output is bit-identical to ``array.oindex[rows]`` --
``tests/data/test_zarr_direct.py`` pins that on a synthetic store (a one-off check confirmed it on real
stores).

Scope (anything else reports ``supported = False`` and the caller keeps zarr):
2-D arrays; outer codec ``sharding_indexed`` whose inner codecs are
``bytes`` (little-endian) then ``blosc``; index codecs ``bytes`` + ``crc32c``
with ``index_location: end``; the default chunk-key encoding (``c/<i>/<j>``);
shard and chunk widths equal to the array width.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np


__all__ = ["DirectArray"]

_LOG = logging.getLogger(__name__)
_MAX_UINT64 = np.uint64(2**64 - 1)
DEFAULT_THREADS = 4  # data.loader.zarr_threads
DEFAULT_MAX_FDS = 256  # data.loader.zarr_max_open_files


def _crc32c_fn():
    with contextlib.suppress(Exception):
        import google_crc32c  # type: ignore[import-not-found]

        return google_crc32c.value
    return None


_CRC32C = _crc32c_fn()

# One bounded decode/IO pool per PROCESS, shared by every DirectArray, recreated after a
# fork. A pool per array would multiply the thread count by the number of readers and arrays
# in every loader worker, and enough workers per node exhaust the thread limit (zarr's own IO
# thread could not start either, so the fallback would not help). Shared, the node runs
# (worker processes x threads) pool threads.
_POOL_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None
_POOL_PID = -1


def _shared_executor(threads: int) -> ThreadPoolExecutor | None:
    """The process-wide pool (``None`` for ``threads <= 1`` = read inline)."""
    if threads <= 1:
        return None
    global _POOL, _POOL_PID
    pid = os.getpid()
    with _POOL_LOCK:
        if _POOL is None or pid != _POOL_PID:
            # After a fork the inherited object references the parent's dead threads;
            # never shut it down (join would hang), just drop it.
            _POOL = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="chi-zarr-direct")
            _POOL_PID = pid
        return _POOL


_ZARR_DTYPES = {
    "bool": "|b1",
    "int8": "|i1",
    "uint8": "|u1",
    "int16": "<i2",
    "uint16": "<u2",
    "int32": "<i4",
    "uint32": "<u4",
    "int64": "<i8",
    "uint64": "<u8",
    "float16": "<f2",
    "float32": "<f4",
    "float64": "<f8",
}


class DirectArray:
    """Row-gather over one sharded 2-D Zarr v3 array via ``pread`` + blosc.

    Args:
        array_dir: Directory holding the array's ``zarr.json`` and ``c/`` tree.
        threads: Size of the process-wide decode/IO pool shared by all arrays
            (``data.loader.zarr_threads``, default 4; the first array to read sizes
            it). ``pread`` and blosc both release the GIL. ``1`` reads inline.
        max_fds: Shard descriptors kept open per array (``data.loader.zarr_max_open_files``,
            default 256, LRU).
    """

    def __init__(self, array_dir: str, *, threads: int | None = None, max_fds: int | None = None) -> None:
        self.array_dir = str(array_dir)
        self.supported = False
        self.reason = ""
        self._threads = int(threads if threads is not None else DEFAULT_THREADS)
        self._max_fds = int(max_fds if max_fds is not None else DEFAULT_MAX_FDS)
        self._fds: OrderedDict[int, int] = OrderedDict()
        self._index_cache: dict[int, np.ndarray | None] = {}
        self._lock = threading.Lock()
        try:
            self._parse(json.load(open(os.path.join(self.array_dir, "zarr.json"))))
        except FileNotFoundError:
            self.reason = "no zarr.json"
        except Exception as e:  # noqa: BLE001
            self.reason = f"{type(e).__name__}: {e}"

    # -- metadata -------------------------------------------------------------

    def _parse(self, meta: dict[str, Any]) -> None:
        if meta.get("zarr_format") != 3 or meta.get("node_type") != "array":
            self.reason = "not a zarr v3 array"
            return
        shape = tuple(int(s) for s in meta["shape"])
        if len(shape) != 2:
            self.reason = f"rank {len(shape)} array; only 2-D supported"
            return
        dtype_name = meta["data_type"]
        if isinstance(dtype_name, dict):
            dtype_name = dtype_name.get("name")
        if dtype_name not in _ZARR_DTYPES:
            self.reason = f"unsupported data_type {dtype_name!r}"
            return
        codecs = list(meta.get("codecs") or [])
        if len(codecs) != 1 or codecs[0].get("name") != "sharding_indexed":
            self.reason = "outer codec is not sharding_indexed"
            return
        sconf = codecs[0]["configuration"]
        inner = list(sconf.get("codecs") or [])
        names = [c.get("name") for c in inner]
        if names != ["bytes", "blosc"]:
            self.reason = f"inner codecs {names}; expected ['bytes', 'blosc']"
            return
        endian = (inner[0].get("configuration") or {}).get("endian", "little")
        if endian != "little":
            self.reason = "big-endian bytes codec"
            return
        inames = [c.get("name") for c in sconf.get("index_codecs") or []]
        if inames != ["bytes", "crc32c"]:
            self.reason = f"index codecs {inames}; expected ['bytes', 'crc32c']"
            return
        if sconf.get("index_location", "end") != "end":
            self.reason = "index_location is not 'end'"
            return
        cke = meta.get("chunk_key_encoding") or {"name": "default"}
        if cke.get("name") != "default":
            self.reason = f"chunk_key_encoding {cke.get('name')!r}"
            return
        self._sep = (cke.get("configuration") or {}).get("separator", "/")
        grid = meta["chunk_grid"]
        if grid.get("name") != "regular":
            self.reason = "chunk_grid is not regular"
            return
        shard_shape = tuple(int(s) for s in grid["configuration"]["chunk_shape"])
        chunk_shape = tuple(int(s) for s in sconf["chunk_shape"])
        width = shape[1]
        if shard_shape[1] != width or chunk_shape[1] != width:
            self.reason = "shard/chunk width differs from the array width"
            return
        if shard_shape[0] % chunk_shape[0] != 0:
            self.reason = "shard rows not a multiple of chunk rows"
            return
        self.shape = shape
        self.width = width
        self.dtype = np.dtype(_ZARR_DTYPES[dtype_name])
        self.fill_value = meta.get("fill_value", 0)
        self.shard_rows = shard_shape[0]
        self.chunk_rows = chunk_shape[0]
        self.chunks_per_shard = self.shard_rows // self.chunk_rows
        self.index_nbytes = self.chunks_per_shard * 16 + 4  # (offset, nbytes) u64 pairs + crc32c
        self.chunk_nbytes = self.chunk_rows * self.width * self.dtype.itemsize
        self.supported = True

    # -- descriptors / index ----------------------------------------------------

    def _shard_path(self, shard: int) -> str:
        return os.path.join(self.array_dir, "c", f"{shard}{self._sep}0")

    def _fd(self, shard: int) -> int | None:
        """Open (or reuse) the shard file; ``None`` when the shard has no file (all fill)."""
        with self._lock:
            fd = self._fds.get(shard)
            if fd is not None:
                self._fds.move_to_end(shard)
                return fd
        try:
            fd = os.open(self._shard_path(shard), os.O_RDONLY)
        except FileNotFoundError:
            return None
        with self._lock:
            other = self._fds.get(shard)
            if other is not None:  # lost a race; keep the first
                os.close(fd)
                self._fds.move_to_end(shard)
                return other
            self._fds[shard] = fd
            while len(self._fds) > self._max_fds:
                _, old = self._fds.popitem(last=False)
                os.close(old)
        return fd

    def _shard_index(self, shard: int) -> np.ndarray | None:
        with self._lock:
            if shard in self._index_cache:
                return self._index_cache[shard]
        fd = self._fd(shard)
        if fd is None:
            index = None
        else:
            size = os.fstat(fd).st_size
            if size < self.index_nbytes:
                raise OSError(f"{self._shard_path(shard)}: {size} bytes, smaller than its shard index")
            buf = os.pread(fd, self.index_nbytes, size - self.index_nbytes)
            if len(buf) != self.index_nbytes:
                raise OSError(f"{self._shard_path(shard)}: short read of the shard index")
            if _CRC32C is not None:
                want = int.from_bytes(buf[-4:], "little")
                got = int(_CRC32C(buf[:-4]))
                if want != got:
                    raise OSError(f"{self._shard_path(shard)}: shard index crc32c mismatch")
            index = np.frombuffer(buf[:-4], dtype="<u8").reshape(self.chunks_per_shard, 2)
        with self._lock:
            self._index_cache[shard] = index
        return index

    # -- chunks -----------------------------------------------------------------

    def _fill_chunk(self) -> np.ndarray:
        return np.full((self.chunk_rows, self.width), self.fill_value, dtype=self.dtype)

    def _chunk(self, shard: int, inner: int) -> np.ndarray:
        """Decode one inner chunk to a ``(chunk_rows, width)`` array."""
        index = self._shard_index(shard)
        if index is None:
            return self._fill_chunk()
        offset, nbytes = index[inner]
        if offset == _MAX_UINT64 or nbytes == _MAX_UINT64:
            return self._fill_chunk()
        fd = self._fd(shard)
        if fd is None:  # file vanished after the index was cached
            return self._fill_chunk()
        raw = os.pread(fd, int(nbytes), int(offset))
        if len(raw) != int(nbytes):
            raise OSError(f"{self._shard_path(shard)}: short chunk read")
        from numcodecs import blosc

        out = blosc.decompress(raw)
        arr = np.frombuffer(out, dtype=self.dtype)
        if arr.size != self.chunk_rows * self.width:
            raise ValueError(
                f"{self._shard_path(shard)} chunk {inner}: decoded {arr.size} elements, "
                f"expected {self.chunk_rows * self.width}"
            )
        return arr.reshape(self.chunk_rows, self.width)

    def _executor(self) -> ThreadPoolExecutor | None:
        return _shared_executor(self._threads)

    # -- public -----------------------------------------------------------------

    def take_rows(self, rows: np.ndarray) -> np.ndarray:
        """Gather ``rows`` (any order, duplicates allowed) into ``(len(rows), width)``.

        Bit-identical to ``zarr_array.oindex[rows]`` for the supported layouts.
        """
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        out = np.empty((rows.size, self.width), dtype=self.dtype)
        if rows.size == 0:
            return out
        if rows.min() < 0 or rows.max() >= self.shape[0]:
            raise IndexError(f"row index out of range for array of {self.shape[0]} rows")
        shard = rows // self.shard_rows
        inner = (rows % self.shard_rows) // self.chunk_rows
        local = rows % self.chunk_rows
        key = shard * self.chunks_per_shard + inner
        order = np.argsort(key, kind="stable")
        key_sorted = key[order]
        bounds = np.flatnonzero(np.diff(key_sorted)) + 1
        starts = np.concatenate(([0], bounds))
        stops = np.concatenate((bounds, [key_sorted.size]))
        groups = [order[a:b] for a, b in zip(starts, stops, strict=True)]
        uniq = key_sorted[starts]
        pairs = [(int(k // self.chunks_per_shard), int(k % self.chunks_per_shard)) for k in uniq]

        pool = self._executor()
        if pool is None or len(pairs) < 2:
            chunks = [self._chunk(s, i) for s, i in pairs]
        else:
            chunks = list(pool.map(lambda p: self._chunk(*p), pairs))
        for chunk, g in zip(chunks, groups, strict=True):
            out[g] = chunk[local[g]]
        return out

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()

    def __del__(self) -> None:  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()
