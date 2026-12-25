#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct distillation -> gradient distillation: each student's DIRECT native checkpoint -> its GRADIENT twin, the warm start of
gradient distillation.

Direct distillation (``commonchem_distill_small_mid`` / ``commonchem_distill_large``) trains the students with DIRECT heads;
gradient distillation (the ``*_grad`` roots) continues them with GRADIENT heads from a fresh optimizer and schedule. The chain:

  1. the direct-distilled students as native checkpoints, one per student, each with its hidden-matching projection
     (``distill_proj.safetensors``) beside it:

     * a toolkit run: ``python scripts/export_checkpoint.py --ckpt <direct distillation run> --out <direct>``
       (``<direct>/<student>/model.safetensors`` + ``<direct>/students.json``), or let THIS TOOL do it with ``--ckpt``;
     * a Megatron-Core run: ``scripts/export_mcore_checkpoint.py`` per student;

  2. THIS TOOL: every student's direct native -> its gradient twin (``graft_direct_to_gradient.graft``: same backbone and head body,
     the energy column of the direct head, forces / stress as derivatives of the energy, energy parity checked with ``--verify``),
     the projection copied unchanged::

         python scripts/distill_direct_to_gradient.py --out <gradient> --from <direct>     # a dir holding students.json
         python scripts/distill_direct_to_gradient.py --out <gradient> small=<file> mid=<file>   # explicit natives
         python scripts/distill_direct_to_gradient.py --out <gradient> --ckpt <direct distillation toolkit run>   # export + convert

     writes ``<gradient>/<student>/model.safetensors`` (+ ``distill_proj.safetensors``) and ``<gradient>/students.json``;
  3. gradient distillation starts from it: ``python -m chi.trainers.toolkit.main -c configs/chi/<*_grad root>.yaml
     training.hooks.init_from_checkpoint=<gradient>`` (a single-student root takes ``<gradient>/<student>/model.safetensors``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import shutil
import sys
from dataclasses import dataclass, field


PROJ = "distill_proj.safetensors"
STUDENTS = "students.json"


def _graft_module():
    spec = importlib.util.spec_from_file_location(
        "graft_direct_to_gradient", pathlib.Path(__file__).with_name("graft_direct_to_gradient.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _native_file(path: str) -> str:
    """A native checkpoint file, or the ``model.safetensors`` of a student directory."""
    return os.path.join(path, "model.safetensors") if os.path.isdir(path) else path


@dataclass
class StudentConversion:
    """One student's conversion: the direct source, the gradient twin written, its projection, the graft's verify lines."""

    name: str
    direct: str
    gradient: str
    distill_proj: str | None
    sliced: list[str] = field(default_factory=list)
    verify: list[str] = field(default_factory=list)


def convert_student(
    name: str, direct: str, out_dir: str, *, verify: bool = False, device: str = "cpu"
) -> StudentConversion:
    """One student's direct native -> ``<out_dir>/<name>/model.safetensors`` (its gradient twin) and its projection beside it."""
    src = _native_file(direct)
    dst_dir = os.path.join(out_dir, name)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "model.safetensors")
    rep, lines = _graft_module().graft(src, dst, device=device, check=verify)
    proj_src = os.path.join(os.path.dirname(os.path.abspath(src)), PROJ)
    proj = None
    if os.path.exists(proj_src):
        proj = os.path.join(dst_dir, PROJ)
        shutil.copy2(proj_src, proj)
    return StudentConversion(name, src, dst, proj, sliced=list(rep.sliced), verify=list(lines))


def read_students(path: str) -> dict[str, str]:
    """``{student: native file}`` of a directory holding ``students.json`` (name -> path relative to the directory)."""
    with open(os.path.join(path, STUDENTS)) as f:
        return {k: _native_file(os.path.join(path, v)) for k, v in json.load(f).items()}


def convert_all(
    students: dict[str, str], out: str, *, verify: bool = False, device: str = "cpu"
) -> list[StudentConversion]:
    """Every student's direct native -> its gradient twin under ``out``, plus ``out/students.json``."""
    if not students:
        raise ValueError("no students to convert")
    os.makedirs(out, exist_ok=True)
    done = [convert_student(name, src, out, verify=verify, device=device) for name, src in sorted(students.items())]
    with open(os.path.join(out, STUDENTS), "w") as f:
        json.dump({c.name: os.path.join(c.name, "model.safetensors") for c in done}, f, indent=2)
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the gradient distillation warm-start directory")
    ap.add_argument("--from", dest="from_dir", help="a directory of direct-distilled natives holding students.json")
    ap.add_argument("--ckpt", help="a direct distillation toolkit run checkpoint (exported first, to <out>/direct)")
    ap.add_argument("--weights", default="ema", choices=("ema", "raw"), help="with --ckpt: the weights exported")
    ap.add_argument("--verify", action="store_true", help="energy parity of every direct student vs its gradient twin")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "students", nargs="*", help="<name>=<direct native file or student dir> (instead of --from / --ckpt)"
    )
    a = ap.parse_args()
    if sum(bool(x) for x in (a.from_dir, a.ckpt, a.students)) != 1:
        ap.error("give exactly one of --from, --ckpt or name=<native> arguments")
    if a.ckpt:
        from chi.export.checkpoint import export_toolkit_checkpoint

        direct = os.path.join(a.out, "direct")
        export_toolkit_checkpoint(a.ckpt, direct, weights=a.weights)
        students = read_students(direct)
    elif a.from_dir:
        students = read_students(a.from_dir)
    else:
        students = dict(s.split("=", 1) for s in a.students)
    for c in convert_all(students, a.out, verify=a.verify, device=a.device):
        print(
            f"{c.name}: {c.direct} -> {c.gradient} (energy column of {c.sliced}); projection {c.distill_proj or 'none'}"
        )
        for line in c.verify:
            print(f"  verify {line}")
    print(f"wrote {a.out}/{STUDENTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
