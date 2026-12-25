# Specialize a student to your system

On-policy distillation (`scripts/specialize_student.py`, `src/chi/distill/on_policy.py`) adapts a smaller conservative student checkpoint to a specific system: the student runs Langevin MD from your structure, a frozen teacher labels visited frames, and the student updates on those labels. Use it when the teacher is too slow for long trajectories and the released student has noticeable force error on your system ([](#check-the-result)).

## Command

```bash
python scripts/specialize_student.py \
    --structure my_system.extxyz \
    --release <student-release>/model.safetensors --preset omat-pbe \
    --teacher <teacher>/model.safetensors \
    --temperature 1000 --rounds 10 --out run
```

This uses all visible GPUs (`--gpus N` limits the count) and writes EMA weights to `run/student.safetensors`, which loads directly without `preset=`:

```python
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("run/student.safetensors")
```

| Flag | Description |
|---|---|
| `--structure` | Input structure readable by ASE (first frame is used; periodic or non-periodic). Set `atoms.info["charge"]` and `atoms.info["multiplicity"]` (`2S + 1`) for charged or open-shell molecules. |
| `--release`, `--preset` | Student release file (a conservative one, e.g. `chi-0-50m-cons/model.safetensors`) and preset to cut (`omat-pbe` for periodic materials, `omol` for molecules). |
| `--teacher` | Conservative teacher `.safetensors` checkpoint (defaults to `--preset` unless `--teacher-preset` is set). |
| `--temperature` | Student Langevin temperature in K (match your target simulation temperature or set higher for broader sampling). |
| `--rounds` | Generate-label-train segments (`10` by default). |
| `--out` | Output directory receiving `student.safetensors`, `start.extxyz`, `reference.extxyz`, copied configs, and trainer checkpoints. |
| trailing args | Forwarded as Hydra overrides to `chi.trainers.toolkit.main` (e.g. `training.optimizer.lr=2e-5`). |

## How each round runs

Before training begins, `specialize_student.py` cuts a 1-slot student root (`src/chi/distill/student_root.py`, `configs/chi/onpolicy_distill.yaml`), writes `8` copies of your input structure (`start.extxyz`, rounded up to a multiple of `--gpus`), and generates `16` rattled copies (`0.05 Å` Gaussian displacement, `reference.extxyz`) labeled once by the teacher.

Each round then:

1. Propagates the starting structures for `generation_steps` (`100`) Langevin steps using the student's live weights (`StudentPropagator`).
2. Labels every `label_frequency`-th frame (`10`, giving ~10 frames per trajectory) with the teacher's energy, forces, and (for periodic cells) stress, appending them to the replay buffer.
3. Runs `training_steps_per_segment` (`20`) optimizer steps on batches mixing the replay buffer (`replay_ratio=0.75`) with the fixed `reference.extxyz` set.

Teacher forward passes dominate wall time (`~80` teacher evaluations and `20` student steps per round across all GPUs). Under multi-GPU `torchrun`, start trajectories are split evenly across ranks.

## Check the result

Evaluate on held-out frames that were not seen during training (for example, frames from an independent MD trajectory initialized with a different velocity seed):

```python
import numpy as np
from ase.io import read

from chi.inference.ase_calculator import ChiCalculator
from chi.inference.potential import ChiPotential

frames = read("held_out_frames.extxyz", index=":20")


def forces(path, **kw):
    calc = ChiCalculator(ChiPotential.from_checkpoint(path, **kw))
    out = []
    for atoms in frames:
        atoms = atoms.copy()
        atoms.calc = calc
        out.append(atoms.get_forces())
    return out


teacher = forces("teacher.safetensors", preset="omat-pbe", high_precision=True)
for name, path, kw in [
    ("released", "release.safetensors", {"preset": "omat-pbe"}),
    ("specialized", "run/student.safetensors", {}),
]:
    err = np.sqrt(np.mean([(f - t) ** 2 for f, t in zip(forces(path, **kw), teacher)]))
    print(name, "force RMSE vs teacher:", err, "eV/A")
```

## Config keys (`training.distill`)

`specialize_student.py` populates these automatically; override any key with trailing CLI arguments (default `lr=1e-5`, EMA exported):

| Key | Default | Description |
|---|---|---|
| `teacher_export`, `teacher_preset` | `null`, `null` | Teacher `.safetensors` path and preset (preset required when the teacher has multiple presets) |
| `teacher_high_precision` | `true` | Evaluate the teacher in high precision regardless of student precision class |
| `on_policy.dataset` | cut preset's dataset | Student dataset slot assigned to generated frames |
| `on_policy.structures`, `reference` | `kind: file`, `path` | Starting trajectories and fixed rattled reference set |
| `on_policy.temperature`, `timestep_fs`, `friction`, `seed` | `300.0`, `0.5`, `0.01`, `7` | Student Langevin MD parameters (K, fs, 1/fs, RNG seed) |
| `on_policy.generation_steps`, `label_frequency` | `100`, `10` | MD steps per round and teacher labeling stride |
| `on_policy.training_steps_per_segment`, `batch_size` | `20`, `4` | Student optimizer steps per round and batch size |
| `on_policy.replay_ratio`, `replay_capacity` | `0.75`, `4096` | Fraction of each batch drawn from the replay buffer and buffer capacity |
| `on_policy.charge`, `multiplicity` | `0`, `1` | Total charge and spin multiplicity (`2S + 1`), read from `atoms.info` |

## Resume and errors

Passing `training.checkpoint.load=<run>` restores student weights, optimizer state, and step counters. Trajectories and replay buffer contents are not checkpointed; the first round after resume regenerates them from `start.extxyz`.

| Error | Cause and fix |
|---|---|
| `... needs a CONSERVATIVE (gradient-head) student` | Passed a direct-force release checkpoint to `--release`; use a `*-cons` student |
| `... needs a student with ONE stacked head group` | Student checkpoint has multiple head groups |
| `training.distill.teacher_preset is required` | Multi-preset teacher checkpoint without `--teacher-preset` / `teacher_preset` |
| `... is not a dataset of the student` / `of the teacher` | `on_policy.dataset` is absent from the student or teacher dataset list |
| `... must be a multiple of the number of ranks` | Trajectory count in `structures` is not divisible by GPU count (`specialize_student.py` rounds up automatically) |
| `ConstructionMismatch` | `init_from_checkpoint` was pointed at a multi-slot release file instead of the 1-slot cut written by `specialize_student.py` |

## Limits

- Specialization targets one system (and nearby configurations) per run; train separate students for distinct systems, and verify accuracy on unrelated structures if you plan to reuse the checkpoint more broadly. More rounds reduce in-system error with diminishing returns while drifting further from general accuracy (larger students retain general accuracy longer).
- Periodic structures require a materials preset (`omat-pbe`, etc.); molecular presets reject periodic cells in the student's dense head group. Periodic frames are propagated and labeled one structure at a time.
