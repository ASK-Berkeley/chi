# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep only the last N training checkpoints. EMA sidecars are never touched.

Neither the multi-process trainer nor the toolkit prunes, so every ``iter_*`` ever written survives; a large run fills a quota with
checkpoints, and a full quota does not fail cleanly: it surfaces as truncated ``torch.save`` output that reads like
checkpoint corruption.

**Layout, and the one thing that makes this safe.** ``iter_*`` exists at TWO levels::

    <root>/iter_0001274000/        <- training checkpoint   (pruned)
    <root>/ema/iter_0001274000/     <- EMA sidecar           (NEVER pruned)

Only the top level is scanned -- ``ema`` is a sibling directory, not a parent of the names matched here -- so EMA
history survives pruning in full: it is the small artefact, and the one to evaluate and export from.

Guards, because this is the only code that deletes anything:

* opt-in (``keep_last_n=None`` disables it entirely);
* the iteration named by ``latest_checkpointed_iteration.txt`` is ALWAYS kept, even if it is not among the newest N, so
  the marker can never dangle;
* ``iter_<digits>`` exactly -- a directory whose name does not match is never a deletion candidate;
* symlinks are never followed or removed;
* prune runs only AFTER a successful save, so a crash mid-save cannot leave a run with nothing to resume;
* rank-gated by the caller -- many ranks racing to ``rmtree`` the same tree would half-delete it.

``keep_last_n`` interacts with rewinding: stepping back one checkpoint after a bad step needs at least two kept, and 3 is
the practical floor.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path


__all__ = [
    "EMA_SUBDIR",
    "MARKER",
    "find_prunable_checkpoints",
    "is_megatron_iter_dir",
    "megatron_iter_dirs",
    "prune_old_checkpoints",
    "read_marker_iteration",
    "refuse_megatron_dir",
]

_ITER_RE = re.compile(r"^iter_(\d+)$")
MARKER = "latest_checkpointed_iteration.txt"
# EMA lives under this sibling directory and is deliberately out of scope: the Megatron-Core trainer writes its sidecar at
# <save>/ema/iter_<N>/rank_00000.pt (chi.trainers.mcore.training_features._ema_shared_path).
EMA_SUBDIR = "ema"

# Files only a checkpoint dir of the other trainer holds (torch_dist: common.pt + metadata.json; legacy torch: mp_rank_*/).
# A toolkit iter dir holds state.pt (single file).
_MEGATRON_FILES = ("common.pt", "metadata.json")


def read_marker_iteration(root: Path) -> int | None:
    """The iteration ``latest_checkpointed_iteration.txt`` points at, or None."""
    marker = Path(root) / MARKER
    try:
        text = marker.read_text().strip()
    except OSError:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def is_megatron_iter_dir(path: Path | str) -> bool:
    """True when ``path`` is an iteration dir of the other trainer's checkpoint layout."""
    path = Path(path)
    if not path.is_dir():
        return False
    if any((path / name).is_file() for name in _MEGATRON_FILES):
        return True
    return any(child.name.startswith("mp_rank_") for child in path.iterdir())


def megatron_iter_dirs(root: Path | str) -> list[Path]:
    """The top-level ``iter_*`` dirs of ``root`` that are checkpoints of the other trainer, sorted."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        child
        for child in root.iterdir()
        if _ITER_RE.match(child.name) and not child.is_symlink() and is_megatron_iter_dir(child)
    )


def refuse_megatron_dir(iter_dir: Path | str) -> None:
    """Raise when a toolkit restore is pointed at a checkpoint directory of the other trainer."""
    if is_megatron_iter_dir(iter_dir):
        raise ValueError(
            f"{iter_dir} is a checkpoint of the Megatron-Core trainer (common.pt / metadata.json), not a toolkit one. Export its "
            "weights with scripts/export_mcore_checkpoint.py and start from the native file with "
            "training.hooks.init_from_checkpoint (weights only: the optimizer and scheduler state do not carry over)."
        )


def find_prunable_checkpoints(root: Path | str, keep_last_n: int, *, keep_every: int | None = None) -> list[Path]:
    """Top-level ``iter_*`` dirs to delete, oldest first. Pure; deletes nothing.

    ``keep_every`` additionally keeps every checkpoint whose iteration is a multiple of it FOREVER: the rolling window
    of ``keep_last_n`` plus a sparse permanent ladder, so a long run can be rewound or exported from without keeping
    every save.

    Split from :func:`prune_old_checkpoints` so the selection can be tested, and logged, without a filesystem mutation.
    """
    if keep_last_n is None:
        return []
    if keep_last_n < 1:
        raise ValueError(f"keep_last_n must be >= 1 (got {keep_last_n!r}); use null to disable pruning")
    if keep_every is not None and keep_every < 1:
        raise ValueError(f"keep_every_n_iters must be >= 1 (got {keep_every!r}); use null to keep none")
    root = Path(root)
    if not root.is_dir():
        return []

    found: list[tuple[int, Path]] = []
    for child in root.iterdir():
        # `iterdir` is NOT recursive, so <root>/ema/iter_* is unreachable from here; the name check is the second
        # line of defence. Symlinks are skipped outright: `is_dir()` FOLLOWS them, so a linked `iter_*` would become a
        # deletion candidate pointing at data outside this tree. Never follow a link when the operation is a delete.
        if child.is_symlink() or not child.is_dir():
            continue
        m = _ITER_RE.match(child.name)
        if not m:
            continue
        # An EMPTY iter_* dir is not a checkpoint but a pre-created save target; counting it would push a REAL
        # checkpoint out of the keep window.
        try:
            if not any(child.iterdir()):
                continue
        except OSError:
            continue
        found.append((int(m.group(1)), child))
    found.sort()

    keep_iters = {it for it, _ in found[-keep_last_n:]}
    if keep_every:
        keep_iters |= {it for it, _ in found if it % keep_every == 0}
    marker = read_marker_iteration(root)
    if marker is not None:
        keep_iters.add(marker)  # never orphan the marker
    return [p for it, p in found if it not in keep_iters]


def prune_old_checkpoints(
    root: Path | str,
    keep_last_n: int | None,
    *,
    keep_every: int | None = None,
    dry_run: bool = False,
    log=print,
    refuse_megatron: bool = False,
) -> list[Path]:
    """Delete all but the newest ``keep_last_n`` top-level ``iter_*`` dirs (and, with ``keep_every``, all iterations that
    are multiples of it).

    Returns what was (or would be) removed. Call ONLY on rank 0, and only after the save that produced the newest
    checkpoint has completed. ``refuse_megatron`` (the toolkit's prune): raise instead of pruning a dir that holds
    the multi-process trainer ``iter_*`` checkpoints.
    """
    if keep_last_n is None:
        return []
    if refuse_megatron:
        megatron = megatron_iter_dirs(root)
        if megatron:
            raise RuntimeError(
                f"refusing to prune {root}: it holds checkpoints of the other trainer ({[p.name for p in megatron[:3]]}); "
                "a toolkit run never prunes a run directory of the other trainer."
            )
    victims = find_prunable_checkpoints(root, keep_last_n, keep_every=keep_every)
    if not victims:
        return []
    kept = sorted({p.name for p in Path(root).iterdir() if _ITER_RE.match(p.name)} - {p.name for p in victims})
    verb = "would prune" if dry_run else "pruning"
    # Log what SURVIVES as well as what goes: an audit trail that only names the deletions cannot be checked later.
    log(
        f"[ckpt-retention] {verb} {len(victims)} checkpoint(s) "
        f"({victims[0].name}..{victims[-1].name}); keeping {len(kept)}: {kept}"
        f"{f' (newest {keep_last_n} + every {keep_every} iters)' if keep_every else ''}. "
        f"EMA sidecars under {EMA_SUBDIR}/ are untouched."
    )
    if dry_run:
        return victims
    removed = []
    for path in victims:
        try:
            shutil.rmtree(path)
            removed.append(path)
        except OSError as exc:  # a failed prune must never take the run down
            log(f"[ckpt-retention] WARNING: could not remove {path}: {exc}")
    return removed
