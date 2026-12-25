# SPDX-License-Identifier: Apache-2.0
"""chi.startup: one line at the start and one at the end of each start-up stage, the stage running now, and the first
step's split into the stages inside it and the rest."""

from __future__ import annotations

import pytest

from chi import startup


def test_stage_lines_current_stage_and_the_first_step_split(capsys, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    startup.mark_launch()
    with startup.stage("model build") as out:
        assert startup.current_stage() == "model build"
        out["detail"] = "12.0M parameters"
    assert startup.current_stage() is None
    startup.first_step_started()
    with startup.stage("sampler index", "epoch 0, cache /c"):
        pass
    startup.first_step_done()
    startup.first_step_done()  # once only
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[chi startup]")]
    assert lines[0] == "[chi startup] model build: started"
    assert lines[1].startswith("[chi startup] model build: done in ") and lines[1].endswith(" s (12.0M parameters)")
    assert lines[2] == "[chi startup] first step: started; it compiles the kernels and the step graphs"
    assert lines[3] == "[chi startup] sampler index: epoch 0, cache /c"
    assert lines[5].startswith("[chi startup] first step: done in ")
    assert "(sampler index 0.0 s, kernel and graph compilation and the step " in lines[5]
    assert lines[6].startswith("[chi startup] start-up done in ") and lines[6].endswith(" s since the trainer started")
    assert len(lines) == 7


def test_a_failed_stage_says_so_and_other_ranks_stay_silent(capsys, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    with pytest.raises(RuntimeError), startup.stage("checkpoint load", "from /x"):
        raise RuntimeError("boom")
    assert "[chi startup] checkpoint load: failed after " in capsys.readouterr().out
    assert startup.current_stage() is None
    monkeypatch.setenv("RANK", "3")
    with startup.stage("model build"):
        pass
    assert capsys.readouterr().out == ""


def test_torch_compile_seconds_reads_dynamos_timers():
    torch = pytest.importorskip("torch")
    fn = torch.compile(lambda x: x * 2 + 1, backend="eager")
    fn(torch.ones(3))
    seconds = startup.torch_compile_seconds()
    assert seconds is not None and seconds > 0
