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

"""One wandb run per distillation student, with the single-model metric names.

A multi-student job of the multi-process trainer logs ``train/<student>/...`` / ``val/<student>/...`` into ONE wandb run (the multi-process trainer's, kept as the
runs use (``train/loss_<task>``, ``val/<dataset>/<metric>``, ``cutoff/lr`` ...), so student and teacher curves share panels.

``split_student_metrics`` is the pure routing rule; ``StudentRunFanout`` opens the runs (rank-0 / writer rank only, lazily,
``wandb.init(reinit="create_new")`` so the multi-process trainer's run stays alive) and ``FanoutWriter`` wraps the multi-process trainer's writer so every
existing ``writer.log(metrics, step)`` call also feeds the student runs. Stdlib-only: no torch, no multi-process-trainer imports.

Routing of one logged dict, per student ``s``:
  * ``<head>/<s>/<rest>`` (head = train | val): ``<head>/<rest>`` (the single-model key). A last segment containing
    ``distill`` moves to ``distill/<head>/<tail without 'distill_'>`` (hidden-matching loss, cosine, plain mse).
  * ``<head>/<other student>/...``: dropped.
  * numeric job-level keys (step time, throughput, memory, ``train/lr``, ``train/grad_norm``, ``cutoff/lr`` ...): copied to EVERY
    student run unchanged (they describe the shared step); ``train/distill_teacher_ms`` -> ``distill/teacher_ms``. Note the
    grad norm is the all-students norm. Non-numeric values (figures) go to the job run only.
  * the job totals ``train/loss``, ``train/loss_interval``, ``val/loss`` span all students: each student run gets its OWN sum over
    its supervised task losses instead (the hidden-matching term is excluded, as the teacher's ``train/loss`` has none).
  * ``distill/coef`` is added to a student's train dict (it is a constant of the run).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


_LOSS_TOTALS = ("train/loss", "train/loss_interval", "val/loss")
_TASK_SUFFIXES = ("_energy", "_forces", "_stress")
_ID_BAD = re.compile(r"[^A-Za-z0-9_\-]")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _add(acc: dict[str, float], key: str, value: Any) -> None:
    acc[key] = acc.get(key, 0.0) + float(value)


def _distill_key(head: str, tail: str) -> str:
    return f"distill/{head}/{tail.replace('distill_', '', 1)}"


def split_student_metrics(
    metrics: Mapping[str, Any],
    students: Sequence[str],
    *,
    distill_coef: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Route one logged metrics dict to per-student dicts (see the module docstring)."""
    names = tuple(students)
    out: dict[str, dict[str, Any]] = {s: {} for s in names}
    sup_sum: dict[str, dict[str, float]] = {s: {} for s in names}
    job: dict[str, Any] = {}
    for key, value in metrics.items():
        parts = key.split("/")
        if len(parts) >= 3 and parts[0] in ("train", "val") and parts[1] in out:
            owner, head, rest = parts[1], parts[0], parts[2:]
            tail = rest[-1]
            if "distill" in tail:
                out[owner][_distill_key(head, tail)] = value
                continue
            new_key = "/".join([head, *rest])
            out[owner][new_key] = value
            # per-student totals = sum of the student's supervised task losses (train/<s>/loss_<task>, loss_interval_<task>)
            if _is_number(value) and len(rest) == 1 and math.isfinite(float(value)):
                if head == "train" and tail.startswith("loss_interval_"):
                    _add(sup_sum[owner], "train/loss_interval", value)
                elif head == "train" and tail.startswith("loss_"):
                    _add(sup_sum[owner], "train/loss", value)
                elif head == "val" and tail.endswith(_TASK_SUFFIXES):
                    _add(sup_sum[owner], "val/loss", value)
            continue
        if key in _LOSS_TOTALS:
            continue
        if key == "train/distill_teacher_ms":
            job["distill/teacher_ms"] = value
            continue
        if "distill" in parts[-1] and _is_number(value):
            job[_distill_key(parts[0], parts[-1])] = value
            continue
        if _is_number(value):
            job[key] = value
    for s in names:
        out[s].update(sup_sum[s])
        if out[s] or job:
            merged = dict(job)
            merged.update(out[s])
            out[s] = merged
        if distill_coef is not None and "train/step" in metrics:
            out[s]["distill/coef"] = float(distill_coef)
    return {s: d for s, d in out.items() if d}


def student_run_id(prefix: str, student: str) -> str:
    """Stable wandb run id / name ``<prefix>_<student>`` (wandb ids: no slashes, <= 128 chars)."""
    return _ID_BAD.sub("_", f"{prefix}_{student}")[:128]


class StudentRunFanout:
    """Per-student wandb runs, opened lazily on the first log (call only on the wandb-writer rank)."""

    def __init__(
        self,
        students: Iterable[str],
        *,
        prefix: str,
        project: str,
        entity: str | None = None,
        save_dir: str | None = None,
        resume_same_run: bool = True,
        name_suffix: str = "",
        distill_coef: float | None = None,
        config: Mapping[str, Any] | None = None,
        wandb_module: Any = None,
        avoid_ids: Iterable[str] = (),
    ) -> None:
        self.students = tuple(students)
        self.prefix = prefix
        self.project = project
        self.entity = entity
        self.save_dir = save_dir
        self.resume_same_run = bool(resume_same_run)
        self.name_suffix = name_suffix
        self.distill_coef = distill_coef
        self.config = dict(config or {})
        self._wandb = wandb_module
        self.avoid_ids = frozenset(
            avoid_ids
        )  # the job run's id: a student run must never share it (resume=allow would merge them)
        self.runs: dict[str, Any] = {}
        self._failed = False

    def run_id(self, student: str) -> str:
        rid = student_run_id(self.prefix, student)
        return rid + "_student" if rid in self.avoid_ids else rid

    def _open(self) -> None:
        if self.runs or self._failed:
            return
        wandb = self._wandb
        if wandb is None:
            import wandb  # type: ignore[no-redef]

            self._wandb = wandb
        try:
            for s in self.students:
                rid = self.run_id(s)
                kwargs: dict[str, Any] = {
                    "project": self.project,
                    "name": rid + self.name_suffix,
                    "reinit": "create_new",  # keep the multi-process trainer's own (job) run alive: several live runs in one process
                    "config": {**self.config, "student": s},
                }
                if self.entity:
                    kwargs["entity"] = self.entity
                if self.save_dir:
                    kwargs["dir"] = self.save_dir
                if self.resume_same_run:
                    kwargs["id"] = rid  # one run across segments: resume_same_run semantics per student
                    kwargs["resume"] = "allow"
                self.runs[s] = wandb.init(**kwargs)
        except Exception as exc:  # logging must never break training
            print(f"[chi-logging] per-student wandb runs unavailable: {exc!r}", flush=True)
            self._failed = True

    def log(
        self,
        metrics: Mapping[str, Any],
        step: int | None = None,
        *,
        derive: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        """Route ``metrics`` to the student runs. ``derive(student_metrics)`` may add keys that need the stripped dict
        (e.g. the train-weighted ``val/id/*``)."""
        if not metrics:
            return
        self._open()
        if not self.runs:
            return
        for s, d in split_student_metrics(metrics, self.students, distill_coef=self.distill_coef).items():
            run = self.runs.get(s)
            if run is None:
                continue
            if derive is not None:
                d = {**d, **derive(d)}
            try:
                run.log(d, step=step) if step is not None else run.log(d)
            except Exception as exc:
                print(f"[chi-logging] student {s} wandb log failed: {exc!r}", flush=True)

    def finish(self) -> None:
        for run in self.runs.values():
            try:
                run.finish()
            except Exception as exc:
                print(f"[chi-logging] wandb run finish failed: {exc!r}", flush=True)


class FanoutWriter:
    """The multi-process trainer's wandb writer + the student fan-out. ``log`` feeds both; every other attribute is the base writer's."""

    def __init__(self, base: Any, fanout: StudentRunFanout) -> None:
        self._base = base
        self.fanout = fanout

    def log(self, metrics: Mapping[str, Any], step: int | None = None, **kwargs: Any) -> Any:
        result = self._base.log(metrics, step, **kwargs) if step is not None else self._base.log(metrics, **kwargs)
        self.fanout.log(metrics, step)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)
