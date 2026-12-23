# SPDX-License-Identifier: Apache-2.0
"""The Megatron export on a REAL training checkpoint: ``chi.trainers.mcore.pretrain`` trains 2 steps of a small model on 4 ranks and saves through
its own save path (Megatron's full training state: model, optimizer, scheduler, args, plus chi's EMA sidecar), then
``scripts/export_mcore_checkpoint.py`` (the script, under torchrun, as its docstring runs it) exports it with the EMA
(default) and with ``--raw``, and every tensor of each native file equals the checkpoint's own (``_export_source.py``).

A checkpoint written from ``model.sharded_state_dict()`` alone does not carry the common state a training save does (the first
exporter strict-loaded the whole ``dist_checkpointing.load`` result and refused every real checkpoint). Needs 4 GPUs, Megatron-Core
and the CommonChem stores (``--chi-data-path``: ``chi.trainers.mcore.pretrain`` trains on them).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


pytest.importorskip("megatron.core")

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "configs" / "chi" / "commonchem.yaml"
SHAPE = [
    "model.hidden_size=768",
    "model.intermediate_size=3072",
    "model.num_hidden_layers=6",
    "model.num_attention_heads=8",
    "model.head_group_sizes=[4,4]",
    "training.logging.wandb.enabled=false",
    "training.logging.profile_trace_step=0",
    "training.schedule.log_interval=1",
    "training.schedule.eval_interval=1000000",
    "training.optimizer.lr_warmup_samples=2320",  # a short warmup (a multiple of the 4-rank global batch) so the steps move the weights
]
STEPS = 2
RANKS = 4  # the trainer's rank count (the root's batch arithmetic is checked at 4); the export runs on 1, as its docstring does


def _run(cmd: list[str], env: dict, what: str) -> str:
    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"{what} exited {r.returncode}:\n{out[-6000:]}"
    return out


def _torchrun(*argv: str, ranks: int = 1) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(ranks), *argv]


@pytest.mark.skipif(torch.cuda.device_count() < RANKS, reason=f"needs {RANKS} GPUs")
def test_export_real_pretrain_checkpoint(tmp_path, chi_data_path):
    ckpt = tmp_path / "ckpt"
    env = dict(os.environ)
    train = [
        *SHAPE,
        f"cluster.data_path_full={chi_data_path}",
        f"cluster.run_dir={tmp_path / 'run'}",
        f"training.schedule.train_iters={STEPS}",
        "training.schedule.train_samples=null",
        f"training.checkpoint.save={ckpt}",
        f"training.checkpoint.save_interval={STEPS}",
        "job.run_name=test_export_real_checkpoint",
    ]
    _run(
        _torchrun("-m", "chi.trainers.mcore.pretrain", "-c", str(ROOT), *train, ranks=RANKS),
        env,
        "chi.trainers.mcore.pretrain",
    )
    tag = f"iter_{STEPS:07d}"
    assert (ckpt / tag).is_dir(), sorted(p.name for p in ckpt.iterdir())
    assert (ckpt / "ema" / tag / "rank_00000.pt").is_file(), "no EMA sidecar written"

    files = {}
    for label, extra in (("ema", []), ("raw", ["--raw"])):
        out = tmp_path / f"{label}.safetensors"
        cmd = _torchrun(
            str(REPO / "scripts" / "export_mcore_checkpoint.py"), "--ckpt", str(ckpt), "--config", str(ROOT)
        )
        cmd += ["--iteration", str(STEPS), "--out", str(out), *extra]
        for o in SHAPE:
            cmd += ["--override", o]
        log = _run(cmd, env, f"export ({label})")
        assert out.is_file() and "[export] native checkpoint" in log, log[-3000:]
        files[label] = out

    check = [sys.executable, str(Path(__file__).with_name("_export_source.py")), str(ckpt), str(STEPS)]
    check += [str(files["ema"]), str(files["raw"]), *SHAPE]
    log = _run(check, env, "source check")
    assert "SOURCE_MATCH ema" in log and "SOURCE_MATCH raw" in log, log[-3000:]
