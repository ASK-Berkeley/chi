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

"""The persistent compile cache: key stability, the payload's model part from ``config.to_dict()``, atomic publish that only
grows, a stale / foreign file ignored (never an error), and the typed process topology. CPU-only."""

from __future__ import annotations

import os
import struct
from types import SimpleNamespace

import torch

from chi.trainers.toolkit.hooks import compile_cache as cc


PAYLOAD = {"torch": torch.__version__, "world_size": 32, "model": {"a": 1}, "settings": {"precision": "bf16"}}


class _Config:
    def __init__(self, **fields):
        self.fields = fields

    def to_dict(self):
        return dict(self.fields)


def test_key_is_stable_and_sensitive():
    key = cc.compile_cache_key(PAYLOAD)
    assert key == cc.compile_cache_key(dict(reversed(list(PAYLOAD.items()))))
    assert len(key) == 16
    assert key != cc.compile_cache_key({**PAYLOAD, "world_size": 8})
    assert key != cc.compile_cache_key({**PAYLOAD, "model": {"a": 2}})


def test_payload_is_built_from_the_config_dict_and_names_no_repository_state():
    p1 = cc.compile_cache_payload(_Config(width=8, layers=2), world_size=4, settings={"max_atoms": 100})
    p2 = cc.compile_cache_payload(_Config(layers=2, width=8), world_size=4, settings={"max_atoms": 100})
    assert p1 == p2 and cc.compile_cache_key(p1) == cc.compile_cache_key(p2)
    assert p1["model"] == {"layers": 2, "width": 8} and p1["world_size"] == 4 and p1["settings"] == {"max_atoms": 100}
    assert p1["torch"] == torch.__version__
    assert "git" not in p1
    assert cc.compile_cache_key(p1) != cc.compile_cache_key(
        cc.compile_cache_payload(_Config(width=9, layers=2), world_size=4)
    )
    # non-JSON leaves (a dtype, a path) hash through their string form instead of raising
    cc.compile_cache_key(cc.compile_cache_payload(_Config(dtype=torch.bfloat16), world_size=1))


def test_off_and_missing_file_are_noops(tmp_path):
    stage = str(tmp_path / "stage")
    assert cc.stage_compile_cache(None, PAYLOAD, stage_root=stage) is None
    d = cc.stage_compile_cache(
        str(tmp_path / "root"), PAYLOAD, stage_root=stage
    )  # no file: logged, returns the key dir
    assert d == str(tmp_path / "root" / cc.compile_cache_key(PAYLOAD))
    assert not os.path.exists(os.path.join(d, "mega-0.bin"))
    assert os.path.exists(os.path.join(stage, "local", cc.compile_cache_key(PAYLOAD), cc._ABSENT_MARKER))  # noqa: SLF001


def test_publish_only_grows_atomically_and_garbage_is_ignored(tmp_path, monkeypatch):
    stage = str(tmp_path / "stage")
    key_dir = str(tmp_path / "root" / cc.compile_cache_key(PAYLOAD))
    hook = cc.CompileCacheHook(key_dir, PAYLOAD)
    assert hook.publisher
    blobs = iter([(b"x" * 10, None), (b"x" * 10, None), (b"y" * 20, None)])
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: next(blobs))
    from torch.compiler._cache import CacheArtifactManager

    monkeypatch.setattr(CacheArtifactManager, "need_serialize", classmethod(lambda cls: True))
    assert hook.publish()
    dst = os.path.join(key_dir, "mega-0.bin")
    header, blob = cc._read(dst)  # noqa: SLF001
    assert blob == b"x" * 10 and header["key"] == cc.compile_cache_key(PAYLOAD)
    assert not hook.publish()  # same size: not rewritten
    assert hook.publish() and cc._read(dst)[1] == b"y" * 20  # noqa: SLF001
    assert not [p for p in os.listdir(key_dir) if ".tmp." in p]  # no temp leftovers
    # a foreign / truncated file is ignored with a log line, never raised
    with open(dst, "wb") as f:
        f.write(b"garbage")
    assert cc._read(dst) is None  # noqa: SLF001
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: (_ for _ in ()).throw(AssertionError))
    assert cc.stage_compile_cache(str(tmp_path / "root"), PAYLOAD, stage_root=stage) == key_dir
    with open(dst, "wb") as f:
        f.write(cc._MAGIC + struct.pack("<Q", 2) + b"{}")  # noqa: SLF001 -- a header of another key
    assert cc.stage_compile_cache(str(tmp_path / "root"), PAYLOAD, stage_root=stage, job_id="2") == key_dir


def test_a_valid_file_is_loaded_and_marked_ready(tmp_path, monkeypatch):
    key = cc.compile_cache_key(PAYLOAD)
    key_dir = tmp_path / "root" / key
    key_dir.mkdir(parents=True)
    hdr = b'{"key": "%s", "torch": "%s"}' % (key.encode(), torch.__version__.encode())
    (key_dir / "mega-0.bin").write_bytes(cc._MAGIC + struct.pack("<Q", len(hdr)) + hdr + b"BLOB")  # noqa: SLF001
    loaded = []
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: loaded.append(b))
    stage = str(tmp_path / "stage")
    assert cc.stage_compile_cache(str(tmp_path / "root"), PAYLOAD, stage_root=stage, job_id="9") == str(key_dir)
    assert loaded == [b"BLOB"]
    assert os.path.exists(os.path.join(stage, "9", key, cc._READY_MARKER))  # noqa: SLF001


def test_non_zero_local_rank_waits_on_the_marker_and_failure_is_not_fatal(tmp_path):
    stage = str(tmp_path / "stage")
    key = cc.compile_cache_key(PAYLOAD)
    os.makedirs(os.path.join(stage, "j", key))
    open(os.path.join(stage, "j", key, cc._FAILED_MARKER), "w").close()  # noqa: SLF001
    # the wait raises inside, the stage call logs and returns the key dir: the run compiles cold
    out = cc.stage_compile_cache(str(tmp_path / "root"), PAYLOAD, local_rank=1, job_id="j", stage_root=stage)
    assert out == str(tmp_path / "root" / key)


def test_topology_is_typed_publisher_and_file_name(tmp_path):
    kd = str(tmp_path / "k")
    node0_rank3 = cc.CompileCacheHook(kd, PAYLOAD, rank=3, local_rank=3, local_world_size=4)
    assert node0_rank3.publisher and node0_rank3.path == os.path.join(kd, "mega-3.bin")
    node1_rank5 = cc.CompileCacheHook(kd, PAYLOAD, rank=5, local_rank=1, local_world_size=4)
    assert not node1_rank5.publisher


def test_hook_publishes_after_save_after_steps_then_every_check(tmp_path, monkeypatch):
    from nvalchemi.training import TrainingStage

    hook = cc.CompileCacheHook(str(tmp_path / "k"), PAYLOAD, save_after=3)
    calls = []
    monkeypatch.setattr(hook, "publish", lambda: calls.append(hook._steps))  # noqa: SLF001
    for step in range(1, 6):
        hook(SimpleNamespace(step_count=step), TrainingStage.AFTER_BATCH)
        hook(SimpleNamespace(step_count=step), TrainingStage.AFTER_BATCH)  # a microbatch of the same step
    assert calls == [3]
    for step in range(6, 14):
        hook(SimpleNamespace(step_count=step), TrainingStage.AFTER_BATCH)
    assert calls == [3, 13]
