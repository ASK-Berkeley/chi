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

"""The per-step jsonl record (``chi.trainers.shared.jsonl``), the hook that writes it (one record per optimizer step, the
step's LR read before its first microbatch, microbatch-mean losses, per-rank batch digests) and the validation mirror."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from nvalchemi.training import TrainingStage

from chi.trainers.shared.jsonl import (
    JsonlSink,
    active_sink,
    batch_digest,
    digest_path,
    mirror_metrics,
    read_jsonl,
    step_record,
)
from chi.trainers.toolkit.hooks.jsonl_hook import JsonlStepHook


def test_step_record_schema_and_non_finite():
    r = step_record(
        step=3,
        loss=float("nan"),
        losses={"b": 1.0, "a": 2.0},
        grad_norm=None,
        lr={"decay": 1e-4},
        skipped=False,
        step_time=0.5,
    )
    assert (
        r["loss"] is None and list(r["losses"]) == ["a", "b"] and r["grad_norm"] is None and r["ema_updates"] is None
    )


def test_batch_digest_is_order_sensitive_and_none_without_sid():
    assert batch_digest({"sid": [1, 2]}) != batch_digest({"sid": [2, 1]})
    assert batch_digest(SimpleNamespace(meta={"sid": [1, 2]})) == batch_digest({"sid": [1, 2]})
    assert batch_digest(SimpleNamespace(meta={})) is None


def test_sink_round_trip_digests_per_rank_and_mirror(tmp_path):
    path = str(tmp_path / "m.jsonl")
    sink1 = JsonlSink(path, rank=1, digest_steps=2)  # a non-zero rank writes digests, no records
    sink1.write_step({"step": 1})
    for step in (101, 102, 103):
        sink1.write_digests(step, ["abc"], first_step=100)
    sink1.close()
    assert [r["step"] for r in read_jsonl(digest_path(path, 1))] == [101, 102]
    sink = JsonlSink(path, rank=0)
    assert active_sink() is sink
    sink.write_step(
        step_record(
            step=1, loss=2.0, losses={"t": 1.0}, grad_norm=0.5, lr={"decay": 1e-4}, skipped=True, step_time=1.0
        )
    )
    mirror_metrics("val", 7, {"val/x": 1.5, "val/y": float("inf"), "val/z": "n/a"})
    sink.close()
    assert active_sink() is None
    first, mirrored = read_jsonl(path)
    assert first["skipped"] is True and first["lr"] == {"decay": 1e-4}
    assert mirrored == {"kind": "val", "step": 7, "metrics": {"val/x": 1.5, "val/y": None, "val/z": None}}


class _Opt:
    def __init__(self):
        self.param_groups = [{"lr": 1e-4, "chi_group": "decay"}, {"lr": 2e-5, "chi_group": "envelope"}, {"lr": 3e-5}]


def test_hook_one_record_per_optimizer_step(tmp_path):
    path = str(tmp_path / "m.jsonl")
    sink = JsonlSink(path, rank=0, digest_steps=1)
    clip = SimpleNamespace(last_grad_norm=3.0)
    skip = SimpleNamespace(skipped_last=False)
    hook = JsonlStepHook(sink, task_names=("t1", "t2"), clip_hook=clip, skip_hook=skip, ema_updates_fn=lambda ctx: 5)
    opt = _Opt()
    ctx = SimpleNamespace(optimizers=[opt], step_count=10, losses=None, batch=None, workflow=None)
    # two microbatches per step (accumulation): the record averages them; the LR is the one before the step
    for i, (total, a, b) in enumerate([(1.0, 0.4, 0.6), (3.0, 1.4, 1.6)]):
        hook(ctx, TrainingStage.BEFORE_BATCH)
        ctx.losses = {
            "total_loss": torch.tensor(total),
            "per_component_unweighted": {"TaskLoss_0": torch.tensor(a), "TaskLoss_1": torch.tensor(b)},
        }
        ctx.batch = SimpleNamespace(meta={"sid": [i, i + 1]})
        if i == 1:
            ctx.step_count = 11
            opt.param_groups[0]["lr"] = 9.0  # the scheduler stepped after the update
        hook(ctx, TrainingStage.AFTER_BATCH)
    hook(ctx, TrainingStage.AFTER_TRAINING)
    (rec,) = read_jsonl(path)
    assert rec["step"] == 11 and rec["microbatches"] == 2 and rec["ema_updates"] == 5
    assert rec["loss"] == pytest.approx(2.0) and rec["losses"] == {"t1": pytest.approx(0.9), "t2": pytest.approx(1.1)}
    assert rec["lr"] == {"decay": 1e-4, "envelope": 2e-5, "group2": 3e-5}
    assert rec["grad_norm"] == 3.0 and rec["skipped"] is False
    (dig,) = read_jsonl(digest_path(path, 0))
    assert dig["step"] == 11 and len(dig["digests"]) == 2 and dig["digests"][0] != dig["digests"][1]
