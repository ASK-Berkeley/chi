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

"""Shared-memory staging + the multi-rank builder handshake.

LOCAL_RANK 0 stages one epoch's ``(flat_index, offsets)`` into node-local shared
memory and signals a ``.ready``/``.absent``/``.failed`` marker; peers poll
``_await_marker`` and ``mmap`` the shared copy. On a cache miss the injected
``builder`` (``index_kernels.build_index``) runs once per node and persists to
``cache_dir``. Numba-free (the build is the injected ``builder``).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .. import startup
from .index_cache import (
    _FLAT_NAME,
    _META_NAME,
    _OFFSETS_NAME,
    SharedIndexUnavailable,
    _fingerprint_matches,
    _local_topology,
    _SharedBatchIndex,
    epoch_dir,
)


__all__ = ["cleanup_job_shm", "load_shared_index", "save_index"]

_READY_MARKER = ".ready"

_ABSENT_MARKER = ".absent"

_FAILED_MARKER = ".failed"

# Builder-liveness marker: touched by _builder_prepare on entry and removed once a
# terminal marker is decided. Probing ranks use its freshness to tell "builder in
# flight, keep waiting" from "nobody building, fail fast" — see _await_marker.
_BUILDING_MARKER = ".building"

# Default root for the node-local copy (``cluster.sampler_index_root``): set it to local NVMe so the large
# sampler mmap doesn't share /dev/shm with DataLoader and NCCL IPC files. Job
# scoping prevents collisions and lets the atexit sweep reclaim the whole tree.
DEFAULT_STAGING_ROOT = "/dev/shm/sampler_index"


def staging_root_of(run_cfg: Any) -> str:
    """``cluster.sampler_index_root`` of a run config (absent or empty: :data:`DEFAULT_STAGING_ROOT`)."""
    return str((run_cfg.get("cluster") or {}).get("sampler_index_root") or DEFAULT_STAGING_ROOT)


# How long a non-builder rank waits for LOCAL_RANK 0 to finish the node-local copy.
_HANDSHAKE_TIMEOUT_S = 1800.0

_HANDSHAKE_POLL_S = 0.5

# How long a PROBING rank (rank-divergent count probe) polls before demanding a
# fresh .building marker as evidence of a builder in flight. A probe may wait for
# markers NOBODY will ever write, so it must fail fast instead of sleeping into the
# other ranks' collective watchdog. See _await_marker.
_PROBE_GRACE_S = 30.0


def _entry_complete(entry_dir: str) -> bool:
    """All three files of a persisted epoch entry are present (the trainer's minimum for a cache hit)."""
    return all(os.path.exists(os.path.join(entry_dir, name)) for name in (_FLAT_NAME, _OFFSETS_NAME, _META_NAME))


def _same_build(entry_dir: str, meta: dict[str, Any]) -> bool:
    """A complete entry whose ``meta.json`` equals ours: the SAME seeded build persisted by a
    concurrent writer (drop our copy). A stale / malformed entry differs and must be replaced."""
    if not _entry_complete(entry_dir):
        return False
    try:
        with open(os.path.join(entry_dir, _META_NAME)) as f:
            on_disk = json.load(f)
    except (OSError, ValueError):
        return False
    return on_disk == json.loads(json.dumps(meta, sort_keys=True))


def save_index(
    cache_dir: str,
    epoch: int,
    flat: np.ndarray,
    offsets: np.ndarray,
    meta: dict[str, Any],
    *,
    key_fields: dict[str, Any] | None = None,
) -> str:
    """Write ``flat_index`` / ``offsets`` / ``meta.json`` for one epoch, atomically.

    Safe under CONCURRENT builders: on a multi-node cache miss every node's LOCAL_RANK 0
    builds the same (seeded) epoch and persists it here at the same time. Each writer uses
    a PRIVATE ``<out>.tmp.<host>.<pid>`` staging dir -- a shared ``<out>.tmp`` let several
    builders clobber each other's partial writes and could leave an
    entry with ``flat_index.npy`` + ``meta.json`` but no ``offsets.npy`` that the trainer
    then rejected on every later segment. The first atomic swap wins; a writer that finds a
    complete entry already in place drops its copy (identical content), and a partial entry
    (an interrupted writer) is moved aside, never deleted in place under a reader.

    ``key_fields`` (:func:`~chi.data.index_cache.cache_key_fields`) are written once to ``<cache_dir>/key.json``, so a
    later miss can name the fields that differ from this entry.
    """
    out_dir = epoch_dir(cache_dir, epoch)
    if key_fields is not None:
        _write_key_fields(cache_dir, key_fields)
    tag = f"{socket.gethostname()}.{os.getpid()}"
    tmp_dir = f"{out_dir}.tmp.{tag}"
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    np.save(os.path.join(tmp_dir, _FLAT_NAME), flat)
    np.save(os.path.join(tmp_dir, _OFFSETS_NAME), offsets)
    with open(os.path.join(tmp_dir, _META_NAME), "w") as f:
        json.dump(meta, f, sort_keys=True, indent=2)
    if _same_build(out_dir, meta):  # another builder won: same seed, same bytes
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return out_dir
    stale = None
    if os.path.isdir(out_dir):  # partial or stale entry: move aside (atomic), remove after the swap
        stale = f"{out_dir}.stale.{tag}"
        try:
            os.replace(out_dir, stale)
        except FileNotFoundError:
            stale = None
    try:
        os.replace(tmp_dir, out_dir)  # atomic dir swap
    except OSError:
        if not _same_build(out_dir, meta):
            raise
        shutil.rmtree(tmp_dir, ignore_errors=True)  # lost the swap to an identical entry
    if stale is not None:
        shutil.rmtree(stale, ignore_errors=True)
    return out_dir


def load_shared_index(
    cache_dir: str,
    epoch: int,
    *,
    cache_key: str,
    num_virtual: int | None = None,
    reader_fingerprint: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
    builder: Callable[[], tuple[np.ndarray, np.ndarray, dict[str, Any]]] | None = None,
    probe: bool = False,
    staging_root: str | None = None,
    key_fields: dict[str, Any] | None = None,
) -> _SharedBatchIndex | None:
    """Load the precomputed epoch index into node-local storage and ``mmap`` it.

    ``LOCAL_RANK 0`` stages this epoch's arrays into a job-scoped local dir and
    signals ``.ready`` (or ``.absent``); every rank then ``mmap``s the shared copy —
    one physical copy per node. Staging prefers the precomputed ``cache_dir``; on a
    miss (or ``num_virtual`` / ``reader_fingerprint`` mismatch) it builds once via
    ``builder`` and persists. ``reader_fingerprint`` may be a zero-arg callable,
    resolved lazily on rank 0's staging path only. Returns ``None`` (all ranks agree
    via the marker) only when there is no precomputed index *and* no ``builder``. If
    staging raises, rank 0 leaves a ``.failed`` marker and re-raises; peers see it and
    raise :class:`SharedIndexUnavailable` immediately.

    ``staging_root``: the node-local root (``cluster.sampler_index_root``; ``None``: :data:`DEFAULT_STAGING_ROOT`).
    ``key_fields``: the fields the cache key hashes; saved with a built entry and compared on a miss.

    ``probe=True`` marks a rank-divergent COUNT PROBE: the wait fails fast after
    ``_PROBE_GRACE_S`` unless a fresh ``.building`` marker shows a builder in flight
    (the probing rank may be the only one here). ITERATION callers keep ``probe=False``.
    """
    local_rank, _ = _local_topology()
    root = staging_root or DEFAULT_STAGING_ROOT
    shm_dir = os.path.join(root, _job_id(), cache_key, f"e{int(epoch)}")
    ready = os.path.join(shm_dir, _READY_MARKER)
    absent = os.path.join(shm_dir, _ABSENT_MARKER)
    failed = os.path.join(shm_dir, _FAILED_MARKER)
    building = os.path.join(shm_dir, _BUILDING_MARKER)

    if local_rank == 0:
        _builder_prepare(cache_dir, epoch, shm_dir, num_virtual, reader_fingerprint, builder, key_fields, root)

    state = _await_marker(ready, absent, failed, building, probe=probe)
    if state != "ready":
        return None
    flat = np.load(os.path.join(shm_dir, _FLAT_NAME), mmap_mode="r")
    offsets = np.load(os.path.join(shm_dir, _OFFSETS_NAME), mmap_mode="r")
    return _SharedBatchIndex(flat, offsets)


def _builder_prepare(
    cache_dir: str,
    epoch: int,
    shm_dir: str,
    num_virtual: int | None,
    reader_fingerprint: dict[str, Any] | Callable[[], dict[str, Any]] | None,
    builder: Callable[[], tuple[np.ndarray, np.ndarray, dict[str, Any]]] | None,
    key_fields: dict[str, Any] | None = None,
    root: str = DEFAULT_STAGING_ROOT,
) -> None:
    """LOCAL_RANK 0: stage arrays into node-local storage and mark the outcome.

    Uses the precomputed ``cache_dir`` when present and consistent; otherwise builds
    once, persists to ``cache_dir`` (best effort), then copies to shm.

    EVERY exit leaves a marker for peers polling ``_await_marker``: ``.ready`` /
    ``.absent`` on the decided paths, ``.failed`` on ANY staging error. Without one,
    a fast rank-0 failure blocks peers for the full handshake timeout — long enough
    to exceed the collective timeout and turn a disk hiccup into a hard abort.
    """
    ready = os.path.join(shm_dir, _READY_MARKER)
    absent = os.path.join(shm_dir, _ABSENT_MARKER)
    failed = os.path.join(shm_dir, _FAILED_MARKER)
    building = os.path.join(shm_dir, _BUILDING_MARKER)
    if os.path.exists(ready) or os.path.exists(absent):
        return  # already decided this epoch in this run
    # A fresh attempt owns the outcome: drop any stale .failed from a previous
    # attempt so peers wait on THIS attempt's marker.
    with contextlib.suppress(OSError):
        os.remove(failed)
    # Liveness marker, touched BEFORE any expensive work: a fresh .building tells
    # probing peers "builder in flight, keep the full deadline". Best effort.
    with contextlib.suppress(OSError):
        os.makedirs(shm_dir, exist_ok=True)
        _touch(building)
    try:
        # the start-up stage line: global rank 0 logs the cache decision and the seconds (chi.startup)
        with startup.stage("sampler index", f"epoch {epoch}, cache {cache_dir}") as out:
            _stage_epoch(cache_dir, epoch, shm_dir, num_virtual, reader_fingerprint, builder, key_fields)
            out["detail"] = _staged_summary(shm_dir, root)
    except BaseException:
        # Best effort: if the staging dir itself is broken (makedirs failed) there
        # is nowhere to put the marker and peers fall back to the handshake timeout.
        with contextlib.suppress(OSError):
            os.makedirs(shm_dir, exist_ok=True)
            _touch(failed)
        raise
    finally:
        # Drop the liveness marker AFTER the terminal marker (which _await_marker
        # checks first) so a later run's probe can't mistake this finished attempt
        # for an in-flight build.
        with contextlib.suppress(OSError):
            os.remove(building)


def _stage_epoch(
    cache_dir: str,
    epoch: int,
    shm_dir: str,
    num_virtual: int | None,
    reader_fingerprint: dict[str, Any] | Callable[[], dict[str, Any]] | None,
    builder: Callable[[], tuple[np.ndarray, np.ndarray, dict[str, Any]]] | None,
    key_fields: dict[str, Any] | None = None,
) -> None:
    """Staging body of ``_builder_prepare``; may raise (the caller marks ``.failed``)."""
    ready = os.path.join(shm_dir, _READY_MARKER)
    absent = os.path.join(shm_dir, _ABSENT_MARKER)

    _purge_other_epochs(os.path.dirname(shm_dir), keep=os.path.basename(shm_dir))
    os.makedirs(shm_dir, exist_ok=True)

    if callable(reader_fingerprint):
        # Lazy fingerprint: resolved here (the only consuming path) so it runs on
        # LOCAL_RANK 0 only, and at most once per process with a memoizing callable.
        reader_fingerprint = reader_fingerprint()
    src = epoch_dir(cache_dir, epoch)
    problem = cache_miss_reason(cache_dir, epoch, num_virtual, reader_fingerprint, key_fields)
    if problem is None:
        startup.note(f"sampler index: loading from cache {src}")
    else:
        if builder is None:
            _touch(absent)
            return
        # every node's LOCAL_RANK 0 logs its miss (a node can miss alone, e.g. on a node-local cache dir)
        print(
            f"[chi sampler index] building epoch {epoch} on this node ({problem}); it is saved to {src} for later runs.",
            flush=True,
        )
        startup.note(f"sampler index: building ({problem})")
        flat, offsets, meta = builder()
        try:
            save_index(cache_dir, epoch, flat, offsets, meta, key_fields=key_fields)
        except OSError as exc:  # shared-filesystem unwritable -> stage straight to shm instead
            print(
                f"[chi sampler index] could not save the index to {cache_dir} ({exc}); staged to this node only, "
                "so the next run builds it again.",
                flush=True,
            )
            _stage_arrays_to_shm(shm_dir, flat=flat, offsets=offsets)
            _touch(ready)
            return
        del flat, offsets

    # Copy shared-filesystem -> shm via tmp+rename so a reader never sees a half-written array.
    for name in (_FLAT_NAME, _OFFSETS_NAME):
        tmp = os.path.join(shm_dir, name + ".tmp")
        shutil.copyfile(os.path.join(src, name), tmp)
        os.replace(tmp, os.path.join(shm_dir, name))
    _touch(ready)


def _cache_entry_ok(src: str, num_virtual: int | None, reader_fingerprint: dict[str, Any] | None = None) -> bool:
    """True iff ``src`` holds a complete index matching the live dataset (:func:`_entry_problem` finds nothing)."""
    return _entry_problem(src, num_virtual, reader_fingerprint) is None


def cache_miss_reason(
    cache_dir: str,
    epoch: int,
    num_virtual: int | None,
    reader_fingerprint: dict[str, Any] | None = None,
    key_fields: dict[str, Any] | None = None,
) -> str | None:
    """Why the persisted index of ``epoch`` under the keyed ``cache_dir`` cannot be used, or ``None`` when it can.

    A key with nothing cached names the closest cached configuration under the same base directory and the key fields
    that differ from it (read from each entry's ``key.json``); an entry that is there but stale names the dataset field
    that changed.
    """
    if not os.path.isdir(cache_dir):
        return _key_miss_reason(cache_dir, key_fields)
    return _entry_problem(epoch_dir(cache_dir, epoch), num_virtual, reader_fingerprint)


def _entry_problem(src: str, num_virtual: int | None, reader_fingerprint: dict[str, Any] | None = None) -> str | None:
    """What makes the entry at ``src`` unusable, or ``None``.

    Freshness checks from ``meta.json``: total ``num_virtual`` plus the per-reader
    fingerprint (:func:`dataset_reader_fingerprint`). Legacy entries missing the
    per-reader fields are ACCEPTED with a warning on the weaker ``num_virtual``-only
    check (rebuilding a multi-10-GB index over a metadata gap isn't worth it).
    """
    if not os.path.isdir(src):
        return f"no entry for epoch {os.path.basename(src).lstrip('e')} at {src}"
    missing = [name for name in (_FLAT_NAME, _OFFSETS_NAME) if not os.path.exists(os.path.join(src, name))]
    if missing:
        return f"the entry at {src} is incomplete: {', '.join(missing)} missing"
    if num_virtual is None and not reader_fingerprint:
        return None
    try:
        with open(os.path.join(src, _META_NAME)) as f:
            meta = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return f"the entry at {src} has no readable {_META_NAME} ({exc.__class__.__name__})"
    if num_virtual is not None and int(meta.get("num_virtual", -1)) != int(num_virtual):
        return f"the dataset changed: the cached index covers {meta.get('num_virtual')} samples, the dataset now has {num_virtual}"
    if not _fingerprint_matches(meta, reader_fingerprint, os.path.join(src, _META_NAME)):
        changed = sorted(key for key, value in (reader_fingerprint or {}).items() if meta.get(key) != value)
        return f"the dataset changed: {', '.join(changed) or 'the reader fingerprint'} differ from the cached index"
    return None


_KEY_NAME = "key.json"


def _write_key_fields(cache_dir: str, key_fields: dict[str, Any]) -> None:
    """``<cache_dir>/key.json`` once, atomically (several builders may race; they write the same content)."""
    path = os.path.join(cache_dir, _KEY_NAME)
    if os.path.exists(path):
        return
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(key_fields, f, sort_keys=True, indent=2)
    os.replace(tmp, path)


def _key_miss_reason(cache_dir: str, key_fields: dict[str, Any] | None) -> str:
    """No entry for this key: compare ``key_fields`` with the ``key.json`` of every other key under the same base."""
    base = os.path.dirname(os.path.normpath(cache_dir))
    key = os.path.basename(os.path.normpath(cache_dir))
    try:
        others = sorted(name for name in os.listdir(base) if os.path.isdir(os.path.join(base, name)))
    except OSError:
        others = []
    if not others:
        return f"no cached index for key {key} under {base}: nothing is cached there yet"
    best: tuple[int, str, list[str]] | None = None
    for name in others:
        try:
            with open(os.path.join(base, name, _KEY_NAME)) as f:
                theirs = json.load(f)
        except (OSError, ValueError):
            continue
        ours = json.loads(json.dumps(key_fields or {}, sort_keys=True))
        differ = sorted(k for k in set(ours) | set(theirs) if ours.get(k) != theirs.get(k))
        changes = [f"{k} {_short(theirs.get(k))} -> {_short(ours.get(k))}" for k in differ]
        if best is None or len(differ) < best[0]:
            best = (len(differ), name, changes)
    if best is None or key_fields is None:
        return f"no cached index for key {key} under {base}; {len(others)} other key(s) cached there"
    return (
        f"no cached index for key {key} under {base}; the closest cached key {best[1]} differs in {'; '.join(best[2])}"
    )


def _short(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _staged_summary(shm_dir: str, root: str) -> str:
    """``<batches> batches, <GB> GB staged to <root>`` of a staged epoch (empty when nothing was staged)."""
    try:
        offsets = np.load(os.path.join(shm_dir, _OFFSETS_NAME), mmap_mode="r")
        size = os.path.getsize(os.path.join(shm_dir, _FLAT_NAME)) + offsets.nbytes
    except (OSError, ValueError):
        return ""
    return f"{offsets.shape[0] - 1:,} batches, {size / 1024**3:.1f} GB staged to {root}"


def _stage_arrays_to_shm(shm_dir: str, *, flat: np.ndarray, offsets: np.ndarray) -> None:
    for name, arr in ((_FLAT_NAME, flat), (_OFFSETS_NAME, offsets)):
        final = os.path.join(shm_dir, name)  # ends in .npy
        tmp = final + ".tmp.npy"  # ends in .npy so np.save writes exactly this path
        np.save(tmp, arr)
        os.replace(tmp, final)


def _await_marker(ready: str, absent: str, failed: str, building: str, *, probe: bool = False) -> str:
    """Block until the builder signals (``ready``/``absent``); time out loudly.

    ``failed`` (touched by ``_builder_prepare`` when staging raised) fails the wait
    IMMEDIATELY: rank 0 hits the sampler's collective fallback as soon as it re-raises,
    so peers must too — waiting the full timeout can exceed the collective timeout and
    hard-abort the job.

    ``probe=True`` marks a rank-divergent count probe, which may wait for markers
    NOBODY will ever write. So it raises after ``_PROBE_GRACE_S`` unless a FRESH
    ``building`` marker (mtime younger than ``_HANDSHAKE_TIMEOUT_S``; staler = crashed
    builder) shows a build in flight — once seen it keeps the full deadline.
    ``probe=False`` always keeps the full deadline.
    """
    start = time.monotonic()
    deadline = start + _HANDSHAKE_TIMEOUT_S
    grace_deadline = start + _PROBE_GRACE_S
    builder_in_flight = False
    while True:
        if os.path.exists(ready):
            return "ready"
        if os.path.exists(absent):
            return "absent"
        if os.path.exists(failed):
            raise SharedIndexUnavailable(
                f"LOCAL_RANK 0 failed to stage the shared index ({failed} present); "
                f"see its log for the original staging error."
            )
        if probe and not builder_in_flight:
            builder_in_flight = _building_marker_fresh(building)
            if not builder_in_flight and time.monotonic() > grace_deadline:
                raise SharedIndexUnavailable(
                    f"no builder in flight for the shared index: neither a terminal "
                    f"marker (.ready/.absent/.failed) nor a fresh {building} appeared "
                    f"within {_PROBE_GRACE_S:.0f}s. This count probe is likely running "
                    f"on a subset of ranks whose node's LOCAL_RANK 0 never entered "
                    f"staging, so nothing will ever write {ready}; failing fast "
                    f"instead of sleeping into the other ranks' collective watchdog."
                )
        if time.monotonic() > deadline:
            raise SharedIndexUnavailable(
                f"Timed out after {_HANDSHAKE_TIMEOUT_S:.0f}s waiting for LOCAL_RANK 0 "
                f"to stage the shared index marker ({ready})."
            )
        time.sleep(_HANDSHAKE_POLL_S)


def _building_marker_fresh(building: str) -> bool:
    """True iff the ``.building`` marker exists and is younger than the handshake timeout.

    An older mtime is a crashed builder from a previous run (a live one would have
    timed out peers by now), so it must not extend a probe's wait.
    """
    try:
        age = time.time() - os.stat(building).st_mtime
    except OSError:
        return False
    return age < _HANDSHAKE_TIMEOUT_S


def cleanup_job_shm(staging_root: str | None = None) -> None:
    """Remove this job's node-local index segments under ``staging_root`` (call from an atexit hook)."""
    shutil.rmtree(os.path.join(staging_root or DEFAULT_STAGING_ROOT, _job_id()), ignore_errors=True)


def _job_id() -> str:
    return os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID") or "local"


def _touch(path: str) -> None:
    with open(path, "w") as f:
        f.write("")


def _purge_other_epochs(key_dir: str, *, keep: str) -> None:
    """Drop sibling ``e*`` dirs so /dev/shm holds at most the current epoch."""
    if not os.path.isdir(key_dir):
        return
    for name in os.listdir(key_dir):
        if name != keep and name.startswith("e"):
            shutil.rmtree(os.path.join(key_dir, name), ignore_errors=True)
