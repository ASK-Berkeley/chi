# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-group plumbing of the multi-process tests, without free-port races.

Picking a port with ``_free_port()`` (bind to 0, read the port, close) and handing it to the ranks as
``MASTER_PORT`` races: between the close and rank 0's ``TCPStore`` bind any other process on the node can take that port. The helpers here avoid it:

* :func:`spawn_ranks` + :func:`init_gloo`: a FILE rendezvous (``init_method="file://<fresh tmp dir>/rdzv"``), one new
  file per spawn, so there is no port to race for (gloo's own pair sockets bind to ephemeral ports chosen by the kernel);
* :func:`run_with_master_port`: for a subprocess that must rendezvous over ``MASTER_ADDR`` / ``MASTER_PORT`` (the multi-process trainer's
  ``initialize_megatron``), a fresh port per attempt and a retry when the run died of ``EADDRINUSE``.
"""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from typing import Any

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp


def spawn_ranks(fn: Callable[..., None], world: int, *args: Any) -> dict[int, str]:
    """Run ``fn(rank, world, init_method, results, *args)`` on ``world`` spawned processes and assert every rank wrote
    ``results[rank] = "ok"`` (a rank that fails writes its error string instead). ``init_method`` is a fresh file
    rendezvous for :func:`init_gloo`. Returns the ranks' results."""
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="rdzv_") as tmp, ctx.Manager() as manager:
        shared = manager.dict()
        mp.start_processes(
            fn, args=(world, f"file://{tmp}/rdzv", shared, *args), nprocs=world, join=True, start_method="spawn"
        )
        results = dict(shared)
    if any("does not support alltoall" in str(v) for v in results.values()):
        pytest.skip("this torch's gloo backend has no all_to_all (graph-parallel exchanges need it)")
    assert all(results.get(r) == "ok" for r in range(world)), results
    return results


def init_gloo(rank: int, world: int, init_method: str) -> None:
    """The gloo process group of one :func:`spawn_ranks` rank."""
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _died_of_eaddrinuse(proc: subprocess.CompletedProcess) -> bool:
    out = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    return proc.returncode != 0 and ("EADDRINUSE" in out or "ddress already in use" in out)


def run_with_master_port(
    cmd: Sequence[str], env: dict[str, str] | None = None, attempts: int = 3, **kwargs: Any
) -> subprocess.CompletedProcess:
    """``subprocess.run(cmd, capture_output=True, text=True)`` with ``MASTER_ADDR=127.0.0.1`` and a free
    ``MASTER_PORT``, re-run on a new port (up to ``attempts`` runs) when it failed with ``EADDRINUSE``: the port can be
    taken between the probe and the child's bind. Returns the last run."""
    env = dict(os.environ if env is None else env)
    for _ in range(attempts):
        env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_free_port()))
        proc = subprocess.run(list(cmd), env=env, capture_output=True, text=True, check=False, **kwargs)
        if not _died_of_eaddrinuse(proc):
            break
    return proc
