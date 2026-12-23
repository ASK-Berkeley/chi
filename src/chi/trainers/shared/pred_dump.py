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

"""Prediction dumps for run-to-run and fp64 parity probes (torch-only).

A record is a flat ``{name: tensor | value}`` dict written with ``torch.save``:

* ``pred/<task>/<energy|forces|stress>``: the denormalized head outputs (every slot), fp64 on the host;
* ``target_ok/<task>/<kind>``: where that task's target is finite (the owning dataset's samples / atoms);
* ``batch.<field>``: ``atom_mask`` / ``natoms`` / ``sample_id`` / ``sample_mask`` / ``dataset_id`` (alignment);
* ``input/<field>``, ``input_int/<field>``, ``input_target/<task>``, ``input_meta``: the WHOLE packed ``ChiBatch``
  (positions, cell, pbc, atomic numbers, charge, spin, sample / pack layout, dataset ids, targets,
  the plain-typed meta) so :func:`batch_from_record` rebuilds it for an independent recompute (for example an fp64 reference);
* ``info/node_reps`` (optional, large): the backbone output.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch


_ALIGN_FIELDS = ("atom_mask", "natoms", "sample_id", "sample_mask", "dataset_id")
_PLAIN = (str, int, float, bool, type(None))


def flatten_predictions(den: dict[str, Any]) -> dict[str, torch.Tensor]:
    """``{"pred/<task>/<kind>": tensor}`` from a denormalized prediction dict (``task -> {kind: tensor}``)."""
    out: dict[str, torch.Tensor] = {}
    for task, val in den.items():
        if task in ("head_outputs", "__stacks__") or not isinstance(val, dict):
            continue
        for kind, t in val.items():
            if isinstance(t, torch.Tensor):
                out[f"pred/{task}/{kind}"] = t
    return out


def _target_ok(tgt: torch.Tensor, kind: str) -> torch.Tensor:
    ok = torch.isfinite(tgt)
    if kind == "energy":
        return ok.reshape(ok.shape[0], -1).all(-1)
    if kind == "stress" or ok.dim() > 2:
        return ok.all(-1)
    return ok


def _plain(value: Any) -> bool:
    if isinstance(value, _PLAIN):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in value.items())
    return False


def dump_record(den: dict[str, Any], batch: Any, *, node_reps: bool = False, inputs: bool = True) -> dict[str, Any]:
    """The record of one microbatch (see the module docstring). Host copies."""
    rec: dict[str, Any] = {}
    targets = getattr(batch, "targets", None) or {}
    for key, t in flatten_predictions(den).items():
        rec[key] = t.detach().double().cpu()
        task, kind = key.split("/")[1:]
        tgt = targets.get(task)  # batch.targets is keyed by the same task names
        if isinstance(tgt, torch.Tensor):
            rec[f"target_ok/{task}/{kind}"] = _target_ok(tgt, kind).cpu()
    if node_reps and isinstance(den.get("node_reps"), torch.Tensor):
        rec["info/node_reps"] = den["node_reps"].detach().float().cpu()
    for name in _ALIGN_FIELDS:
        t = getattr(batch, name, None)
        if isinstance(t, torch.Tensor):
            rec[f"batch.{name}"] = t.detach().cpu()
    if inputs and dataclasses.is_dataclass(batch):
        for f in dataclasses.fields(batch):
            v = getattr(batch, f.name)
            if isinstance(v, torch.Tensor):
                rec[f"input/{f.name}"] = v.detach().cpu()
            elif isinstance(v, int) and not isinstance(v, bool):
                rec[f"input_int/{f.name}"] = int(v)
        for task, t in targets.items():
            if isinstance(t, torch.Tensor):
                rec[f"input_target/{task}"] = t.detach().cpu()
        meta = getattr(batch, "meta", None) or {}
        rec["input_meta"] = {k: v for k, v in meta.items() if isinstance(k, str) and _plain(v)}
    return rec


def batch_from_record(
    rec: dict[str, Any], device: torch.device | str = "cpu", float_dtype: torch.dtype | None = None
) -> Any:
    """Rebuild the dumped ``ChiBatch`` (floating tensors cast to ``float_dtype`` when given)."""
    from nvalchemi_models.models.chi.training import ChiBatch

    def conv(t: torch.Tensor) -> torch.Tensor:
        t = t.to(device)
        return t.to(float_dtype) if float_dtype is not None and t.is_floating_point() else t

    kw: dict[str, Any] = {}
    for key, v in rec.items():
        if key.startswith("input/"):
            kw[key[len("input/") :]] = conv(v)
        elif key.startswith("input_int/"):
            kw[key[len("input_int/") :]] = v
    if "pos" not in kw:
        raise KeyError("the record carries no batch inputs (dumped by an older trainer, or inputs=False)")
    kw["targets"] = {k[len("input_target/") :]: conv(v) for k, v in rec.items() if k.startswith("input_target/")}
    kw["meta"] = dict(rec.get("input_meta", {}))
    return ChiBatch(**kw)
