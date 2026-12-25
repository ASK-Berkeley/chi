# SPDX-License-Identifier: Apache-2.0
"""``ChiPotential.predict`` on a GPU with a native checkpoint (``--chi-checkpoint``): a forced single-call memory refusal on a small
system is served by the large-system route, and the result is the single call's within the boundary bars of ``_large_system_cells.py``
(high-precision class: energy |dE|/atom <= 1e-7 eV, forces relative L2 <= 3e-5)."""

from __future__ import annotations

import numpy as np
import pytest
import torch


pytest.importorskip("nvalchemi_models")
ase = pytest.importorskip("ase")

from chi.inference.ase_calculator import atoms_to_system  # noqa: E402
from chi.inference.potential import ChiPotential, systems_to_mapping  # noqa: E402

from .test_ase_calculator_gpu import _silicon  # noqa: E402


@pytest.fixture(scope="module")
def potential(chi_checkpoint):
    import torch.distributed as dist

    pot = ChiPotential.from_checkpoint(chi_checkpoint, preset="omat-pbe", high_precision=True)
    yield pot
    pot.release_memory()  # the route's process group must not outlive this module (later tests initialise their own)
    assert not dist.is_initialized()


class _MemoryRefusal(RuntimeError):
    code = "stage_oom"


def test_a_forced_single_call_memory_refusal_is_served_by_the_large_route(potential, monkeypatch):
    atoms = _silicon(6)  # 1728 atoms, within the single-call limit
    system = atoms_to_system(atoms)
    mapping = systems_to_mapping([system], potential.dataset_names, potential.device)
    outs = ("energy", "forces", "stress")
    want = potential.predict(mapping, outs)  # the single call
    calls = {"single": 0}
    single = ChiPotential._predict_single

    def refusing(self, *args, **kw):
        calls["single"] += 1
        raise _MemoryRefusal("forced")

    monkeypatch.setattr(ChiPotential, "_predict_single", refusing)
    try:
        got = potential.predict(mapping, outs)
    finally:
        monkeypatch.setattr(ChiPotential, "_predict_single", single)
    assert calls["single"] == 2  # refused, plans released and retried (refused again), then the large route
    n = len(atoms)
    de = abs(float(got["energy"].double().sum() - want["energy"].double().sum())) / n
    fw, fg = want["forces"].double(), got["forces"].double()
    rel = float((fg - fw).norm() / fw.norm())
    assert de <= 1e-7, f"energy differs by {de:.3e} eV/atom"
    assert rel <= 3e-5, f"forces differ by a relative L2 of {rel:.3e}"
    assert np.isfinite(got["stress"].double().cpu().numpy()).all()
    torch.cuda.synchronize()


def _route_call(potential, monkeypatch, mapping, outs):
    single = ChiPotential._predict_single

    def refusing(self, *args, **kw):
        raise _MemoryRefusal("forced")

    monkeypatch.setattr(ChiPotential, "_predict_single", refusing)
    try:
        return potential.predict(mapping, outs)
    finally:
        monkeypatch.setattr(ChiPotential, "_predict_single", single)


# max |dF| / max |F| between two large-route calls on the same structure, high-precision class, Si 1728 atoms: measured on the code
# before the group change (3 repeats on one GB300): 3.8e-5 to 4.6e-5; the bar is ~4x the largest. The default class is not asserted
# on forces here: its forces on a perfect crystal are near zero (max |F| ~0.02 eV/A), so its scatter relative to them is ~0.2.
_SECOND_CALL_DF = 2e-4


def _assert_same_call(a, b):
    torch.testing.assert_close(b["energy"], a["energy"], rtol=1e-9, atol=1e-6)
    scale = a["forces"].abs().max().item()
    torch.testing.assert_close(b["forces"], a["forces"], rtol=0.0, atol=_SECOND_CALL_DF * scale)


def _cpu_all_reduce():
    t = torch.ones(3)
    torch.distributed.all_reduce(t)  # a CPU all_reduce: what the trainers' metric reduction and ZeRO-1 do
    assert t.tolist() == [1.0, 1.0, 1.0]


def test_the_large_route_holds_its_group_until_release_memory(potential, monkeypatch):
    """Without a caller group the route creates a one-rank group at its first call and keeps it (a CPU collective works while it is
    held); ``release_memory()`` destroys it; a user's own group can then be created, used and destroyed; the next large call creates
    the route's group again and matches the first call."""
    import tempfile

    import torch.distributed as dist

    potential.release_memory()
    assert not dist.is_initialized()
    mapping = systems_to_mapping([atoms_to_system(_silicon(4))], potential.dataset_names, potential.device)
    first = _route_call(potential, monkeypatch, mapping, ("energy", "forces"))
    assert dist.is_initialized() and potential._large._owned.atexit  # held, and destroyed at exit if never released
    world = dist.group.WORLD
    _assert_same_call(first, _route_call(potential, monkeypatch, mapping, ("energy", "forces")))
    assert dist.group.WORLD is world  # the same group, not a new one per call
    _cpu_all_reduce()
    potential.release_memory()
    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", init_method=f"file://{tempfile.mkdtemp()}/rdv", rank=0, world_size=1
    )  # training after serving
    try:
        _cpu_all_reduce()
    finally:
        dist.destroy_process_group()
    again = _route_call(potential, monkeypatch, mapping, ("energy", "forces"))
    assert dist.is_initialized()
    _assert_same_call(first, again)
    potential.release_memory()
    assert not dist.is_initialized()


def test_dropping_the_large_route_destroys_its_group(potential, monkeypatch):
    import gc

    import torch.distributed as dist

    potential.release_memory()
    mapping = systems_to_mapping([atoms_to_system(_silicon(4))], potential.dataset_names, potential.device)
    _route_call(potential, monkeypatch, mapping, ("energy",))
    assert dist.is_initialized()
    potential._large = None  # the server dropped without release_memory()
    gc.collect()
    assert not dist.is_initialized()


def test_the_large_route_runs_on_the_callers_group_and_keeps_it(potential, monkeypatch):
    import tempfile

    import torch.distributed as dist

    potential.release_memory()
    dev = potential.device
    dist.init_process_group("nccl", init_method=f"file://{tempfile.mkdtemp()}/rdv", rank=0, world_size=1,
                            device_id=torch.device("cuda", dev.index if dev.index is not None else 0))  # fmt: skip
    try:
        world = dist.group.WORLD
        mapping = systems_to_mapping([atoms_to_system(_silicon(4))], potential.dataset_names, dev)
        out = _route_call(potential, monkeypatch, mapping, ("energy", "forces"))
        assert torch.isfinite(out["forces"]).all()
        potential.release_memory()
        assert dist.is_initialized() and dist.group.WORLD is world  # the caller's group, untouched
    finally:
        dist.destroy_process_group()


_EXIT_SCRIPT = """
import sys
import torch.distributed as dist
from chi.inference.ase_calculator import atoms_to_system
from chi.inference.potential import ChiPotential, systems_to_mapping
from tests.inference.test_ase_calculator_gpu import _silicon

destroy = dist.destroy_process_group


def recorded(*a, **k):
    destroy(*a, **k)
    print("DESTROYED", flush=True)


dist.destroy_process_group = recorded
pot = ChiPotential.from_checkpoint(sys.argv[1], preset="omat-pbe", high_precision=True)


class R(RuntimeError):
    code = "stage_oom"


def refusing(self, *a, **k):
    raise R("forced")


ChiPotential._predict_single = refusing
pot.predict(systems_to_mapping([atoms_to_system(_silicon(4))], pot.dataset_names, pot.device), ("energy",))
print("HELD", dist.is_initialized(), flush=True)
"""


def test_the_route_group_is_destroyed_at_exit(chi_checkpoint, tmp_path):
    """A process that serves a large system and exits without ``release_memory()`` destroys the route's group at exit."""
    import os
    import pathlib
    import subprocess
    import sys

    script = tmp_path / "exit_probe.py"
    script.write_text(_EXIT_SCRIPT)
    root = pathlib.Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run(
        [sys.executable, str(script), str(chi_checkpoint)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    marks = [line for line in run.stdout.splitlines() if line.startswith(("HELD", "DESTROYED"))]
    assert marks == ["HELD True", "DESTROYED"], run.stdout + run.stderr[-4000:]
