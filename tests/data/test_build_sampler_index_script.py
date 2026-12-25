# SPDX-License-Identifier: Apache-2.0
"""scripts/build_sampler_index.py on the tiny fixture root writes the key and the bytes the trainer's cache-miss path writes,
and ``--check`` reports the hit (exit 0) or the miss (exit 1)."""

from __future__ import annotations

import importlib.util
import os

import pytest


pytest.importorskip("zarr")
pytest.importorskip("numba")

from chi.data.microbatch import MicrobatchStream  # noqa: E402
from chi.data.shared_index_store import cleanup_job_shm  # noqa: E402
from tests.config import FIXTURE_DIR, REPO, resolve_fixture  # noqa: E402

from .test_zarr_reader import build_store  # noqa: E402


_spec = importlib.util.spec_from_file_location("build_sampler_index", REPO / "scripts" / "build_sampler_index.py")
build_sampler_index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_sampler_index)


def _overrides(tmp_path, cache: str) -> list[str]:
    return [
        f"hydra.searchpath=[file://{(REPO / 'configs' / 'chi').as_posix()}]",
        f"cluster.data_path_full={tmp_path / 'data'}",
        f"cluster.run_dir={tmp_path / 'runs'}",
        f"data.packing.index_cache_dir={tmp_path / cache}",
        f"+cluster.sampler_index_root={tmp_path / 'shm'}",
    ]


def _files(key_dir) -> dict[str, bytes]:
    names = ["key.json", "e0/flat_index.npy", "e0/offsets.npy", "e0/meta.json"]
    return {name: (key_dir / name).read_bytes() for name in names}


def _keep_d3(cfg) -> list[str]:
    """The synthetic stores carry no D3 side arrays: every training split reads its labels as stored (not in the key)."""
    out = []
    for entry in cfg.data.train.sampling.entries:
        split = str(entry.get("split", "train"))
        if cfg.data.catalog[entry["dataset"]].splits[split].get("d3_correction", "keep") != "keep":
            out.append(f"data.catalog.{entry['dataset']}.splits.{split}.d3_correction=keep")
    return out


def test_the_script_writes_the_trainers_key_and_bytes_and_check_reports_the_hit(tmp_path, capsys):
    keep = _keep_d3(resolve_fixture("tiny", _overrides(tmp_path, "trainer_cache")))
    trainer_cfg = resolve_fixture("tiny", [*_overrides(tmp_path, "trainer_cache"), *keep])
    for entry in trainer_cfg.data.train.sampling.entries:  # a small synthetic store for every training dataset
        src = trainer_cfg.data.catalog[entry["dataset"]].splits[str(entry.get("split", "train"))].src
        if not os.path.exists(src):
            build_store(src)

    # the trainer's path: its stream's sampler misses the cache, builds the index once and saves it
    stream = MicrobatchStream(trainer_cfg, split="train", num_replicas=1, rank=0, model_config={})
    try:
        stream._build_sampler(0, 0)._ensure_batches(collective=True)
    finally:
        cleanup_job_shm(str(tmp_path / "shm"))
    (trainer_key,) = os.listdir(tmp_path / "trainer_cache")

    config = str(FIXTURE_DIR / "tiny.yaml")
    script_overrides = [*_overrides(tmp_path, "script_cache"), *keep]
    assert build_sampler_index.main(["-c", config, "--check", *script_overrides]) == 1
    assert "epoch 0: not cached (no cached index for key" in capsys.readouterr().out
    assert build_sampler_index.main(["-c", config, *script_overrides]) == 0
    out = capsys.readouterr().out
    assert f"key {trainer_key}: " in out and "epoch 0: built " in out
    assert os.listdir(tmp_path / "script_cache") == [trainer_key]
    assert _files(tmp_path / "script_cache" / trainer_key) == _files(tmp_path / "trainer_cache" / trainer_key)

    assert build_sampler_index.main(["-c", config, "--check", *script_overrides]) == 0
    assert "epoch 0: cached at " in capsys.readouterr().out
