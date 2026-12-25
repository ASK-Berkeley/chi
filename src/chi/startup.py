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

"""Start-up stage lines of a training run, shared by both trainers and the data layer.

Each stage logs one line when it starts and one when it ends, with its seconds, on global rank 0
(``[chi startup] <stage>: ...``). :func:`current_stage` names the stage running now, for the first-step notice.
:func:`first_step_done` closes the start-up: the first step's seconds, the part spent in the stages that ran inside it
(the sampler index is built lazily on the first batch), the rest as kernel and graph compilation, and the seconds since
the trainer started.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterator
from typing import Any


__all__ = [
    "current_stage",
    "first_step_done",
    "first_step_started",
    "mark_launch",
    "note",
    "stage",
    "torch_compile_seconds",
]

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"t0": time.monotonic(), "running": [], "done": [], "first_step_t0": None}


def _is_rank0() -> bool:
    return os.environ.get("RANK", "0") in ("", "0")


def _say(text: str) -> None:
    if _is_rank0():
        print(f"[chi startup] {text}", flush=True)


def note(text: str) -> None:
    """One more start-up line on global rank 0 (``[chi startup] <text>``)."""
    _say(text)


def mark_launch() -> None:
    """Start the start-up clock (the trainer's entry calls it first) and forget the stages of an earlier run."""
    with _LOCK:
        _STATE.update(t0=time.monotonic(), running=[], done=[], first_step_t0=None)


@contextlib.contextmanager
def stage(name: str, detail: str = "") -> Iterator[dict[str, str]]:
    """One start-up stage: a start line, then a line with its seconds. Set ``out["detail"]`` in the block to add the
    outcome (counts, sizes, the path) to the end line. A stage that raises logs that it failed and re-raises."""
    out: dict[str, str] = {"detail": ""}
    t = time.monotonic()
    with _LOCK:
        _STATE["running"].append(name)
    _say(f"{name}: {detail}" if detail else f"{name}: started")
    try:
        yield out
    except BaseException:
        _say(f"{name}: failed after {time.monotonic() - t:.1f} s")
        raise
    finally:
        seconds = time.monotonic() - t
        with _LOCK:
            if name in _STATE["running"]:
                _STATE["running"].remove(name)
            _STATE["done"].append((name, t, seconds))
    _say(f"{name}: done in {seconds:.1f} s" + (f" ({out['detail']})" if out["detail"] else ""))


def current_stage() -> str | None:
    """The innermost start-up stage running now, or ``None``."""
    with _LOCK:
        return _STATE["running"][-1] if _STATE["running"] else None


def first_step_started() -> None:
    """The first training step begins (its batch may still be on the way): later stages count as inside it."""
    with _LOCK:
        if _STATE["first_step_t0"] is None:
            _STATE["first_step_t0"] = time.monotonic()
    _say("first step: started; it compiles the kernels and the step graphs")


def first_step_done() -> None:
    """Close the start-up: the first step's seconds, split into the stages that ran inside it and the rest (kernel and
    graph compilation, plus the step itself); torch.compile's own seconds; the seconds since :func:`mark_launch`."""
    now = time.monotonic()
    with _LOCK:
        t1 = _STATE["first_step_t0"]
        if t1 is None:
            return
        _STATE["first_step_t0"] = None
        inside = [(name, s) for name, t, s in _STATE["done"] if t >= t1]
        t0 = _STATE["t0"]
    step = now - t1
    parts = [f"{name} {s:.1f} s" for name, s in inside]
    parts.append(f"kernel and graph compilation and the step {max(0.0, step - sum(s for _, s in inside)):.1f} s")
    dynamo = torch_compile_seconds()
    if dynamo is not None:
        parts.append(f"of which torch.compile {dynamo:.1f} s")
    _say(f"first step: done in {step:.1f} s ({', '.join(parts)})")
    _say(f"start-up done in {now - t0:.1f} s since the trainer started")


def torch_compile_seconds() -> float | None:
    """Seconds torch.compile (Dynamo + Inductor) has spent in this process, from Dynamo's own compile timers; ``None``
    when torch did not compile anything or the timers are unavailable."""
    try:
        from torch._dynamo.utils import compile_times

        # (metric names, summed seconds as strings); the top-level frame compile, as the listed timers nest inside it
        names, values = compile_times(repr="csv", aggregate=True)
        seconds = float(dict(zip(names, values, strict=True)).get("_compile.compile_inner", 0.0))
    except Exception:  # noqa: BLE001 - a log line never fails the run
        return None
    return seconds or None
