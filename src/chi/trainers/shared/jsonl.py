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

"""Run records shared by the trainers (torch-free): the batch digest and the per-step jsonl record.

``batch_digest`` fingerprints what a step trained on: a sha256 over the host ``meta["sid"]`` of the batch, the
per-real-sample identities the batch packer stamps, in pack order, dropped samples included. It is host-only, so it costs
no device sync, and it reads no tensor, so the same samples give the same digest whatever device or dtype the batch lives in.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from typing import Any


__all__ = [
    "JsonlSink",
    "active_sink",
    "batch_digest",
    "digest_path",
    "mirror_metrics",
    "read_jsonl",
    "sids_digest",
    "step_record",
]

_ACTIVE: JsonlSink | None = None

# The record schema (one line per optimizer step):
#   step        the iteration the step completes
#   loss        total training loss of the step (microbatch mean, data-parallel mean)
#   losses      {task: loss} (same reduction)
#   grad_norm   the pre-clip global gradient norm
#   lr          {group: lr}: the learning rate each optimizer group stepped with
#   skipped     the step was a spike skip (a null-grad step)
#   step_time   seconds since the previous record (host clock)
#   ema_updates EMA num_updates after the step (None without EMA)


def sids_digest(sids: Iterable[int]) -> str:
    """sha256 (hex, first 16 characters) of a sample-id sequence, order included."""
    h = hashlib.sha256()
    for sid in sids:
        h.update(int(sid).to_bytes(8, "little", signed=True))
    return h.hexdigest()[:16]


def batch_digest(batch: Any) -> str | None:
    """The digest of one packed batch (a ``ChiBatch`` or its ``meta`` dict); ``None`` when it carries no ``sid``."""
    meta = batch if isinstance(batch, dict) else getattr(batch, "meta", None)
    sids = meta.get("sid") if isinstance(meta, dict) else None
    return None if sids is None else sids_digest(sids)


def _finite_or_none(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def step_record(
    *,
    step: int,
    loss: float,
    losses: Mapping[str, float],
    grad_norm: float | None,
    lr: Mapping[str, float],
    skipped: bool,
    step_time: float | None,
    ema_updates: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """One jsonl line (see the schema above). Non-finite floats become ``None`` (JSON has no NaN)."""
    return {
        "step": int(step),
        "loss": _finite_or_none(loss),
        "losses": {str(k): _finite_or_none(v) for k, v in sorted(losses.items())},
        "grad_norm": _finite_or_none(grad_norm),
        "lr": {str(k): _finite_or_none(v) for k, v in sorted(lr.items())},
        "skipped": bool(skipped),
        "step_time": _finite_or_none(step_time),
        "ema_updates": None if ema_updates is None else int(ema_updates),
        **extra,
    }


def digest_path(path: str, rank: int) -> str:
    """The per-rank batch-digest file next to the jsonl: ``<path>.digests.rank<NNN>.jsonl``."""
    return f"{path}.digests.rank{int(rank):03d}.jsonl"


class JsonlSink:
    """Rank 0 appends step records to ``path``; every rank appends its batch digests (the sids of each microbatch of
    the first ``digest_steps`` steps, in order) to its own ``digest_path`` -- no collective, no device read."""

    def __init__(self, path: str, *, rank: int, digest_steps: int = 0) -> None:
        self.path = str(path)
        self.rank = int(rank)
        self.digest_steps = int(digest_steps)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._records = open(self.path, "a") if self.rank == 0 else None  # noqa: SIM115 -- held for the run
        self._digests = (
            open(digest_path(self.path, self.rank), "a")  # noqa: SIM115
            if self.digest_steps > 0
            else None
        )
        global _ACTIVE
        _ACTIVE = self

    @property
    def writes_records(self) -> bool:
        """True on the rank that writes step records (rank 0) while the sink is open."""
        return self._records is not None

    def write_step(self, record: Mapping[str, Any]) -> None:
        if self._records is not None:
            self._records.write(json.dumps(record) + "\n")
            self._records.flush()

    def write_digests(self, step: int, digests: Iterable[str | None], *, first_step: int = 0) -> None:
        """``step`` is the run's own step; ``digest_steps`` counts from ``first_step`` (a resume's first step)."""
        if self._digests is not None and int(step) - int(first_step) <= self.digest_steps:
            self._digests.write(json.dumps({"step": int(step), "rank": self.rank, "digests": list(digests)}) + "\n")
            self._digests.flush()

    def close(self) -> None:
        global _ACTIVE
        for f in (self._records, self._digests):
            if f is not None:
                f.close()
        self._records = self._digests = None
        if _ACTIVE is self:
            _ACTIVE = None


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def active_sink() -> JsonlSink | None:
    """The process's sink (the last one built), or ``None``."""
    return _ACTIVE


def mirror_metrics(kind: str, step: int, metrics: Mapping[str, Any]) -> None:
    """Append ``{"kind", "step", "metrics"}`` to the active sink (rank 0): the validation metrics, readable without
    wandb."""
    sink = _ACTIVE
    if sink is None or not sink.writes_records or not metrics:
        return

    def num(x: Any) -> float | None:
        try:
            return _finite_or_none(x)
        except (TypeError, ValueError):
            return None

    sink.write_step({"kind": str(kind), "step": int(step), "metrics": {str(k): num(v) for k, v in metrics.items()}})
