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

"""``TraceHook``: one chrome trace per process at the configured batch, selected ranks only. CPU-only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch
from nvalchemi.training import TrainingStage

from chi.trainers.toolkit.hooks.profile import TraceHook


CPU = [torch.profiler.ProfilerActivity.CPU]


def _ctx(step):
    return SimpleNamespace(step_count=step, batch_count=step)


def _work():
    x = torch.randn(64, 64)
    return (x @ x).sum()


def test_trace_window_starts_at_trace_step_and_exports_once(tmp_path):
    hook = TraceHook(3, 2, trace_dir=str(tmp_path), rank=0, run_name="t", activities=CPU)
    # batches 1, 2 run untraced; the profiler starts after batch 2 and covers batches 3 and 4
    for step in (1, 2):
        _work()
        hook(_ctx(step), TrainingStage.AFTER_BATCH)
        assert hook.last_path is None
    assert hook._prof is not None  # noqa: SLF001
    for step in (3, 4):
        _work()
        hook(_ctx(step), TrainingStage.AFTER_BATCH)
    assert hook.last_path is not None and hook.last_path.is_file()
    assert hook.last_path.name == "t_step0000004_rank00000.pt.trace.json"
    events = json.loads(hook.last_path.read_text())
    assert isinstance(events, dict) and events.get("traceEvents")
    # one trace per process: later batches do nothing
    before = hook.last_path.stat().st_mtime
    _work()
    hook(_ctx(5), TrainingStage.AFTER_BATCH)
    assert hook._prof is None and hook.last_path.stat().st_mtime == before  # noqa: SLF001


def test_job_tag_is_part_of_the_file_name(tmp_path):
    hook = TraceHook(2, 1, trace_dir=str(tmp_path), run_name="t", activities=CPU, job_tag="77", record_shapes=True)
    for step in (1, 2):
        _work()
        hook(_ctx(step), TrainingStage.AFTER_BATCH)
    assert hook.last_path is not None and hook.last_path.name == "t_step0000002_rank00000_job77.pt.trace.json"


def test_unselected_rank_and_disabled_never_profile(tmp_path):
    hook = TraceHook(2, 1, trace_dir=str(tmp_path), rank=3, run_name="t", ranks=(0,), activities=CPU)
    for step in range(1, 6):
        hook(_ctx(step), TrainingStage.AFTER_BATCH)
    assert hook._prof is None and hook.last_path is None and not list(tmp_path.iterdir())  # noqa: SLF001
    off = TraceHook(0, 2, trace_dir=str(tmp_path), rank=0, run_name="t", ranks=(0,))
    for step in range(1, 6):
        off(_ctx(step), TrainingStage.AFTER_BATCH)
    assert off.last_path is None
    # another rank traces when it is listed
    on = TraceHook(2, 1, trace_dir=str(tmp_path), rank=3, run_name="t", ranks=(0, 3), activities=CPU)
    for step in (1, 2):
        _work()
        on(_ctx(step), TrainingStage.AFTER_BATCH)
    assert on.last_path is not None and "rank00003" in on.last_path.name


def test_close_stops_an_open_window_and_is_idempotent(tmp_path):
    hook = TraceHook(3, 2, trace_dir=str(tmp_path), rank=0, activities=CPU)
    for step in (1, 2):
        _work()
        hook(_ctx(step), TrainingStage.AFTER_BATCH)
    assert hook._prof is not None  # noqa: SLF001 -- the window is open, the run is about to end
    hook.close()
    assert hook._prof is None and hook.last_path is None  # noqa: SLF001 -- stopped, nothing exported
    hook.close()  # idempotent
    with torch.profiler.profile(activities=CPU):  # a fresh profiler can start
        _work()


def test_a_process_that_ends_inside_the_trace_window_exits_zero(tmp_path):
    """A run that ends inside the window must stop the profiler at exit, or teardown can crash the process."""
    src = Path(__file__).resolve().parents[4] / "src"
    code = textwrap.dedent(
        f"""
        import sys, types, torch
        sys.path.insert(0, {str(src)!r})
        from nvalchemi.training import TrainingStage
        from chi.trainers.toolkit.hooks.profile import TraceHook

        hook = TraceHook(3, 2, trace_dir={str(tmp_path)!r}, rank=0, activities=[torch.profiler.ProfilerActivity.CPU])
        ctx = types.SimpleNamespace(step_count=0, batch_count=0)
        for step in (1, 2):
            x = torch.randn(64, 64); (x @ x).sum()
            hook(ctx, TrainingStage.AFTER_BATCH)
        assert hook._prof is not None
        # the process ends here, one batch short of the window
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-800:])
