# SPDX-License-Identifier: Apache-2.0
"""Retention: what is pruned, what is never touched, and the multi-process-trainer-dir refusals."""

from __future__ import annotations

from pathlib import Path

import pytest

from chi.trainers.shared.checkpoint_retention import (
    EMA_SUBDIR,
    MARKER,
    find_prunable_checkpoints,
    is_megatron_iter_dir,
    megatron_iter_dirs,
    prune_old_checkpoints,
    read_marker_iteration,
    refuse_megatron_dir,
)


def _make(root: Path, steps: list[int], *, marker: int | None = None) -> None:
    for s in steps:
        d = root / f"iter_{s:07d}"
        d.mkdir(parents=True)
        (d / "state.pt").write_bytes(b"x")
    if marker is not None:
        (root / MARKER).write_text(f"{marker}\n")


def _names(paths: list[Path]) -> list[str]:
    return [p.name for p in paths]


def test_keeps_newest_n_and_deletes_oldest_first(tmp_path):
    _make(tmp_path, [1, 2, 3, 4, 5], marker=5)
    assert _names(find_prunable_checkpoints(tmp_path, 2)) == ["iter_0000001", "iter_0000002", "iter_0000003"]


def test_marker_iteration_is_always_kept(tmp_path):
    _make(tmp_path, [1, 2, 3, 4, 5], marker=1)
    assert "iter_0000001" not in _names(find_prunable_checkpoints(tmp_path, 2))


def test_keep_every_ladder(tmp_path):
    _make(tmp_path, [10, 20, 25, 30, 40, 45], marker=45)
    victims = _names(find_prunable_checkpoints(tmp_path, 1, keep_every=20))
    assert victims == ["iter_0000010", "iter_0000025", "iter_0000030"]


def test_empty_iter_dir_is_not_a_checkpoint(tmp_path):
    _make(tmp_path, [1, 2, 3], marker=3)
    (tmp_path / "iter_0000004").mkdir()
    # the empty dir neither counts toward the window nor is a candidate
    assert _names(find_prunable_checkpoints(tmp_path, 2)) == ["iter_0000001"]


def test_ema_sidecar_and_other_names_are_never_candidates(tmp_path):
    _make(tmp_path, [1, 2, 3], marker=3)
    _make(tmp_path / EMA_SUBDIR, [1, 2])
    (tmp_path / "iter_notanumber").mkdir()
    (tmp_path / "iter_notanumber" / "f").write_text("x")
    removed = prune_old_checkpoints(tmp_path, 1, log=lambda *_: None)
    assert _names(removed) == ["iter_0000001", "iter_0000002"]
    assert (tmp_path / EMA_SUBDIR / "iter_0000001").is_dir()
    assert (tmp_path / "iter_notanumber").is_dir()


def test_the_megatron_ema_sidecar_layout_survives_pruning(tmp_path):
    """The sidecar as the Megatron-Core trainer writes it: <save>/ema/iter_<N>/rank_00000.pt (``_ema_shared_path``)."""
    assert EMA_SUBDIR == "ema"
    _make(tmp_path, [1, 2, 3], marker=3)
    for it in (1, 2, 3):
        side = tmp_path / "ema" / f"iter_{it:07d}"
        side.mkdir(parents=True)
        (side / "rank_00000.pt").write_bytes(b"x")
    removed = prune_old_checkpoints(tmp_path, 1, log=lambda *_: None)
    assert _names(removed) == ["iter_0000001", "iter_0000002"]
    assert all((tmp_path / "ema" / f"iter_{it:07d}" / "rank_00000.pt").is_file() for it in (1, 2, 3))


def test_symlinked_iter_dir_is_skipped(tmp_path):
    _make(tmp_path, [2, 3], marker=3)
    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir()
    (outside / "keep").write_text("x")
    (tmp_path / "iter_0000001").symlink_to(outside)
    assert find_prunable_checkpoints(tmp_path, 1) == [tmp_path / "iter_0000002"]
    prune_old_checkpoints(tmp_path, 1, log=lambda *_: None)
    assert (outside / "keep").is_file()


def test_disabled_and_invalid_arguments(tmp_path):
    _make(tmp_path, [1, 2], marker=2)
    assert prune_old_checkpoints(tmp_path, None) == []
    with pytest.raises(ValueError, match="keep_last_n"):
        find_prunable_checkpoints(tmp_path, 0)
    with pytest.raises(ValueError, match="keep_every_n_iters"):
        find_prunable_checkpoints(tmp_path, 1, keep_every=0)


def test_dry_run_deletes_nothing(tmp_path):
    _make(tmp_path, [1, 2, 3], marker=3)
    victims = prune_old_checkpoints(tmp_path, 1, dry_run=True, log=lambda *_: None)
    assert len(victims) == 2 and all(p.is_dir() for p in victims)


def test_read_marker_iteration(tmp_path):
    assert read_marker_iteration(tmp_path) is None
    (tmp_path / MARKER).write_text("junk")
    assert read_marker_iteration(tmp_path) is None
    (tmp_path / MARKER).write_text("12\n")
    assert read_marker_iteration(tmp_path) == 12


def test_megatron_dirs_are_detected_and_refused(tmp_path):
    _make(tmp_path, [1, 2], marker=2)
    (tmp_path / "iter_0000002" / "common.pt").write_bytes(b"x")
    (tmp_path / "iter_0000001" / "mp_rank_00").mkdir()
    assert is_megatron_iter_dir(tmp_path / "iter_0000002")
    assert _names(megatron_iter_dirs(tmp_path)) == ["iter_0000001", "iter_0000002"]
    with pytest.raises(ValueError, match="Megatron-Core trainer.*export_mcore_checkpoint"):
        refuse_megatron_dir(tmp_path / "iter_0000002")
    with pytest.raises(RuntimeError, match="refusing to prune"):
        prune_old_checkpoints(tmp_path, 1, refuse_megatron=True, log=lambda *_: None)


def test_toolkit_dir_is_not_megatron(tmp_path):
    _make(tmp_path, [1])
    assert not is_megatron_iter_dir(tmp_path / "iter_0000001")
    refuse_megatron_dir(tmp_path / "iter_0000001")
