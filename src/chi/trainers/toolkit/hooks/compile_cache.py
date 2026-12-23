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

"""A persistent torch.compile cache for resume chains.

Every chain segment is a fresh process on possibly different nodes, so Inductor's node-local cache never helps the next
segment. This module persists torch's "mega-cache" (``torch.compiler.save_cache_artifacts`` / ``load_cache_artifacts``: the
Inductor FX-graph entries, their kernel bundles and the autotune results) as ONE file per local rank on a shared file system:

* location ``<cache_root>/<key>/mega-<local rank>.bin``; ``<key>`` hashes the torch / triton / CUDA versions, the device, the
  model config, the trainer settings and the world size (:func:`compile_cache_key`);
* one file per LOCAL rank, because Inductor's FX-graph key carries the input device index: rank 0's graphs only hit on
  cuda:0. The ranks of node 0 (global rank < local world size) each publish their own file, once (a private tmp file, then an
  atomic ``os.replace``; a reader sees the old file or the new one, never a partial one), and only when it is missing or the
  new blob is larger; the same local rank of any other node hits the same graphs, so the files serve every node;
* every segment, local rank 0 of each node reads all the files (read-only) and loads them into the node's Inductor cache
  before the first compile; the other local ranks wait on the ``.ready`` / ``.absent`` / ``.failed`` markers because the
  ranks of a node share that directory.

No rank ever writes into the shared directory during compile: compile writes stay node-local. A stale, foreign or unreadable
file is ignored with a log line, never an error: the run just compiles cold. The cache keys on the graph inside torch, so a
changed model yields a miss, not a stale hit; the ``<key>`` only decides whether a file is tried.

The process topology is passed in (``local_rank``, ``local_world_size``, ``job_id``); the module reads no environment.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import socket
import struct
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nvalchemi.hooks import TrainContext
from nvalchemi.training import TrainingStage


__all__ = [
    "CompileCacheHook",
    "compile_cache_key",
    "compile_cache_payload",
    "compile_cache_summary",
    "stage_compile_cache",
]

logger = logging.getLogger(__name__)

_FILE = "mega-{}.bin"
_GLOB = "mega-*.bin"
_MAGIC = b"CHIMEGA1\n"
_READY_MARKER = ".ready"
_ABSENT_MARKER = ".absent"
_FAILED_MARKER = ".failed"
MARKER_TIMEOUT_S = 1800.0
SAVE_AFTER_STEPS = 10  # first save: this many steps into the segment (the first steps compile the regions + Adam)
CHECK_EVERY_STEPS = 10  # then check for newly compiled graphs (the first validation's) at this cadence


def default_stage_root() -> str:
    """The node-local directory the staging markers live under, when the caller names none."""
    return os.path.join(tempfile.gettempdir(), "chi_compile_cache")


def _touch(path: str) -> None:
    with open(path, "w"):
        pass


def _await_marker(ready: str, absent: str, failed: str, *, timeout_s: float = MARKER_TIMEOUT_S) -> str:
    """Block until local rank 0 signals ``ready`` / ``absent``; raise if it signals ``failed`` or the wait times out."""
    deadline = time.monotonic() + timeout_s
    while True:
        if os.path.exists(ready):
            return "ready"
        if os.path.exists(absent):
            return "absent"
        if os.path.exists(failed):
            raise RuntimeError(f"local rank 0 failed to stage the compile cache ({failed} present)")
        if time.monotonic() > deadline:
            raise TimeoutError(f"no compile-cache staging marker appeared within {timeout_s:.0f} s")
        time.sleep(0.2)


def _plain(value: Any) -> Any:
    """A JSON-stable copy of ``value`` (unknown leaves stringified)."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def compile_cache_payload(
    config: Any, *, world_size: int, settings: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Everything that decides whether another process's compiled graphs are the same ones.

    Args:
        config: The training model's config (``train_model.config``): ``config.to_dict()`` is the model part of the key.
        world_size: Number of ranks.
        settings: Further trainer settings that change the compiled graphs (precision, packing size, ...), plain values.
    """
    import torch

    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton_version = "none"
    dev = "cpu"
    if torch.cuda.is_available():
        dev = f"{torch.cuda.get_device_name()}:{torch.cuda.get_device_capability()}"
    return {
        "torch": torch.__version__,
        "triton": triton_version,
        "cuda": str(torch.version.cuda),
        "device": dev,
        "world_size": int(world_size),
        "model": _plain(config.to_dict()),
        "settings": _plain(dict(settings or {})),
    }


def compile_cache_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _read(path: str) -> tuple[dict[str, Any], bytes] | None:
    with open(path, "rb") as f:
        raw = f.read()
    if not raw.startswith(_MAGIC):
        return None
    (n,) = struct.unpack("<Q", raw[len(_MAGIC) : len(_MAGIC) + 8])
    off = len(_MAGIC) + 8
    header = json.loads(raw[off : off + n].decode("utf-8"))
    return header, raw[off + n :]


def stage_compile_cache(
    cache_root: str | None,
    payload: dict[str, Any],
    *,
    local_rank: int = 0,
    job_id: str = "local",
    stage_root: str | None = None,
) -> str | None:
    """Load the persisted mega-cache into this node's Inductor cache. Call on EVERY rank, before the first compile.

    Returns the directory ``<cache_root>/<key>`` (for :class:`CompileCacheHook`), or ``None`` when the cache is off.
    ``stage_root`` is the node-local marker root (scoped by ``job_id``). Never raises: a miss / mismatch / unreadable file is logged and the segment compiles cold.
    """
    if not cache_root:
        return None
    import torch

    key = compile_cache_key(payload)
    key_dir = os.path.join(cache_root, key)
    stage = os.path.join(stage_root or default_stage_root(), job_id, key)
    ready, absent, failed = (os.path.join(stage, m) for m in (_READY_MARKER, _ABSENT_MARKER, _FAILED_MARKER))
    if local_rank == 0:
        t0 = time.perf_counter()
        os.makedirs(stage, exist_ok=True)
        outcome = _ABSENT_MARKER
        try:
            files = sorted(Path(key_dir).glob(_GLOB)) if os.path.isdir(key_dir) else []
            if not files:
                others = len(list(Path(cache_root).glob("*/" + _GLOB))) if os.path.isdir(cache_root) else 0
                logger.info(
                    "compile cache: no file for key %s under %s (%d file(s) of other keys there: a different torch / "
                    "config / world size): compiling cold.",
                    key,
                    cache_root,
                    others,
                )
            else:
                n_ok = nbytes = 0
                for src in files:
                    got = _read(str(src))
                    if got is None or got[0].get("key") != key or got[0].get("torch") != torch.__version__:
                        logger.warning("compile cache: %s is not a usable cache file for key %s; ignored.", src, key)
                        continue
                    torch.compiler.load_cache_artifacts(got[1])
                    n_ok += 1
                    nbytes += len(got[1])
                logger.info(
                    "compile cache: loaded %d / %d file(s) (%.1f MB, key %s) from %s into the node-local Inductor "
                    "cache in %.1f s",
                    n_ok,
                    len(files),
                    nbytes / 1e6,
                    key,
                    key_dir,
                    time.perf_counter() - t0,
                )
                if n_ok:
                    outcome = _READY_MARKER
        except Exception:
            logger.warning("compile cache: loading from %s failed; compiling cold.", key_dir, exc_info=True)
            outcome = _FAILED_MARKER
        _touch(os.path.join(stage, outcome))
    else:
        try:
            _await_marker(ready, absent, failed)
        except Exception as exc:  # the wait itself must not fail the run
            logger.warning("compile cache: node-local staging wait ended (%s); compiling without it.", exc)
    return key_dir


def compile_cache_summary() -> str:
    """This process's Inductor cache counters and torch's compile-time breakdown (for the exit log)."""
    from torch._dynamo.utils import compile_times, counters

    ind = {k: v for k, v in counters["inductor"].items() if "cache" in k}
    return f"inductor cache counters {ind}; compile times:\n{compile_times(repr='str', aggregate=True)}"


class CompileCacheHook:
    """The ranks of node 0 publish their mega-cache file after the first optimizer steps of the segment, and again when
    newer graphs appeared (the first validation's), only if the blob grew. Everything else is a no-op."""

    frequency = 1
    stage = None  # dispatched via _runs_on_stage

    _STAGES = frozenset({TrainingStage.AFTER_BATCH})

    def __init__(
        self,
        key_dir: str,
        payload: dict[str, Any],
        *,
        rank: int = 0,
        local_rank: int = 0,
        local_world_size: int = 1,
        save_after: int = SAVE_AFTER_STEPS,
    ) -> None:
        self.key_dir = key_dir
        self.payload = payload
        self.save_after = int(save_after)
        self._steps = 0
        self._prev: int | None = None
        self._done_once = False
        # the ranks of node 0 publish, one file each (see the module docstring)
        self.publisher = int(rank) < int(local_world_size)
        self.path = os.path.join(key_dir, _FILE.format(local_rank))

    def _runs_on_stage(self, stage: TrainingStage) -> bool:
        return stage in self._STAGES

    def __call__(self, ctx: TrainContext, stage: TrainingStage) -> None:
        if not self.publisher or stage is not TrainingStage.AFTER_BATCH:
            return
        step = int(ctx.step_count)
        if step == self._prev:
            return  # a micro-batch inside an accumulation window
        self._prev = step
        self._steps += 1
        if self._steps < self.save_after or (self._steps - self.save_after) % CHECK_EVERY_STEPS:
            return
        try:
            self.publish()
        except Exception:
            logger.warning("compile cache: publishing failed; the run continues.", exc_info=True)

    def publish(self) -> bool:
        """Serialize this process's artifacts; atomically replace this rank's ``mega-<local rank>.bin`` if it is missing or smaller. True if written."""
        import torch
        from torch.compiler._cache import CacheArtifactManager

        if self._done_once and not CacheArtifactManager.need_serialize():
            return False
        got = torch.compiler.save_cache_artifacts()
        self._done_once = True
        if got is None:
            logger.info("compile cache: nothing to save (no compiled artifacts recorded).")
            return False
        blob, _info = got
        dst = self.path
        have = -1
        if os.path.isfile(dst):
            old = _read(dst)
            have = len(old[1]) if old is not None else -1
        if len(blob) <= have:
            logger.info(
                "compile cache: %s already holds %d B >= this process's %d B; not rewritten.", dst, have, len(blob)
            )
            return False
        header = dict(self.payload, key=compile_cache_key(self.payload), written=time.strftime("%Y-%m-%dT%H:%M:%S"))
        hdr = json.dumps(header, sort_keys=True, default=str).encode("utf-8")
        os.makedirs(self.key_dir, exist_ok=True)
        tmp = f"{dst}.tmp.{socket.gethostname()}.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(_MAGIC + struct.pack("<Q", len(hdr)) + hdr + blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)  # atomic: readers see the old file or this one
        logger.info("compile cache: published %s (%.1f MB, step %s)", dst, len(blob) / 1e6, self._prev)
        return True
