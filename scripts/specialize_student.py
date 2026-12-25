# SPDX-License-Identifier: Apache-2.0
"""Specialise a released student to one system by on-policy distillation.

    python scripts/specialize_student.py --structure my_system.extxyz --release <release>/model.safetensors --preset omat-pbe \\
        --teacher <teacher>/model.safetensors [--temperature 300] [--rounds 10] [--out specialize_run]

The student runs its own molecular dynamics from the structure, the teacher labels the frames it visits, and the student trains on
them. Writes ``<out>/student.safetensors`` (the EMA weights; serves through ``ChiPotential.from_checkpoint``). Uses every visible
GPU (``--gpus`` to limit). docs/training/on-policy-distillation.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
START_COPIES = (
    8  # start structures: copies of the user's structure, different velocity seeds (raised to a multiple of the GPUs)
)
REFERENCE_COPIES = 16  # the teacher-labelled reference set: rattled copies
RATTLE = 0.05  # Angstrom, standard deviation of the reference copies' displacement
STEPS_PER_ROUND = 20  # optimizer steps per round (training.distill.on_policy.training_steps_per_segment)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structure", required=True, help="an ASE-readable file; the first frame is the start structure")
    ap.add_argument("--release", required=True, help="the release file whose preset is the student")
    ap.add_argument("--preset", required=True, help="the release preset the student is cut from (omol, omat-pbe, ...)")
    ap.add_argument("--teacher", required=True, help="the teacher's native checkpoint")
    ap.add_argument("--temperature", type=float, default=300.0, help="K, of the student's dynamics")
    ap.add_argument("--rounds", type=int, default=10, help="rounds of generate / label / train")
    ap.add_argument("--out", default="specialize_run")
    ap.add_argument("--gpus", type=int, default=0, help="GPUs to use (default: every visible one)")
    ap.add_argument("--teacher-preset", default=None, help="the teacher's preset (default: --preset)")
    ap.add_argument(
        "override", nargs="*", help="further hydra overrides of the trainer, e.g. training.optimizer.lr=2e-5"
    )
    a = ap.parse_args(argv)

    import numpy as np
    from ase.io import read, write

    sys.path.insert(0, str(REPO / "src"))
    from chi.distill.student_root import write_student_root

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    atoms = read(a.structure, index=0)
    import torch

    gpus = a.gpus or max(1, torch.cuda.device_count())
    n_start = -(-START_COPIES // gpus) * gpus
    configs = out / "configs"
    shutil.copytree(REPO / "configs" / "chi", configs, dirs_exist_ok=True)
    info = write_student_root(a.release, a.preset, str(out), configs=str(configs))
    rng = np.random.default_rng(0)
    reference = []
    for _ in range(REFERENCE_COPIES):
        copy = atoms.copy()
        copy.positions += rng.normal(scale=RATTLE, size=copy.positions.shape)
        reference.append(copy)
    write(out / "start.extxyz", [atoms] * n_start)
    write(out / "reference.extxyz", reference)
    charge = int(atoms.info.get("charge", 0))
    multiplicity = int(atoms.info.get("multiplicity", 1))
    run = out / "run"
    overrides = [
        f"training.hooks.init_from_checkpoint={info['base']}",
        f"training.distill.teacher_export={a.teacher}",
        f"training.distill.teacher_preset={a.teacher_preset or a.preset}",
        f"training.distill.on_policy.dataset={info['train_dataset']}",
        f"training.distill.on_policy.structures.path={out / 'start.extxyz'}",
        f"training.distill.on_policy.reference.path={out / 'reference.extxyz'}",
        f"training.distill.on_policy.temperature={a.temperature}",
        f"training.distill.on_policy.charge={charge}",
        f"training.distill.on_policy.multiplicity={multiplicity}",
        f"training.schedule.train_iters={a.rounds * STEPS_PER_ROUND}",
        f"training.optimizer.lr_decay_iters={a.rounds * STEPS_PER_ROUND}",
        f"training.checkpoint.save_interval={a.rounds * STEPS_PER_ROUND}",
        f"training.checkpoint.save={run}",
        f"cluster.run_dir={out / 'runs'}",
        *a.override,
    ]
    trainer = ["-c", str(configs / "onpolicy_distill.yaml"), *overrides]
    if gpus > 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={gpus}",
            "--module",
            "chi.trainers.toolkit.main",
            *trainer,
        ]
    else:
        cmd = [sys.executable, "-m", "chi.trainers.toolkit.main", *trainer]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]))
    print(
        f"specialize_student: {len(atoms)} atoms, {n_start} start structures, {gpus} GPU(s), {a.rounds} rounds, T={a.temperature} K",
        flush=True,
    )
    rc = subprocess.run(cmd, env=env, cwd=str(REPO)).returncode
    if rc:
        print(f"specialize_student: the trainer exited with {rc}", file=sys.stderr)
        return rc
    rc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "export_checkpoint.py"),
            "--ckpt",
            str(run),
            "--out",
            str(out / "student_slot_datasets.safetensors"),
        ],
        env=env,
        cwd=str(REPO),
    ).returncode
    if rc == 0:
        # the student is trained on ONE dataset of its slot; keep that dataset alone, so that a user's `from_checkpoint(path)` with no
        # arguments serves it (a file without presets serves dataset id 0 of its list)
        from chi.export.release_slot import restrict_to_dataset

        full = out / "student_slot_datasets.safetensors"
        restrict_to_dataset(str(full), info["train_dataset"], str(out / "student.safetensors"))
        full.unlink()
        print(f"specialize_student: wrote {out / 'student.safetensors'}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
