# SPDX-License-Identifier: Apache-2.0
"""The scripts under ``examples/``: their structure builders and helpers on the CPU; each script end to end on a GPU with a
native checkpoint (``--chi-checkpoint``), checking its RESULT line."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"chi_example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result_fields(text: str, kind: str) -> dict[str, str]:
    lines = [line for line in text.splitlines() if line.startswith(f"RESULT {kind} ")]
    assert len(lines) == 1, f"expected one 'RESULT {kind}' line, got {lines}"
    return dict(re.findall(r"(\w+)=(\S+)", lines[0]))


# ---------------------------------------------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("name, n", [("si-vacancy", 63), ("ethanol", 9)])
def test_relax_systems(name, n):
    pytest.importorskip("ase")
    relax = load("relax")
    atoms = relax.build_system(name)
    assert len(atoms) == n
    assert np.array_equal(atoms.get_positions(), relax.build_system(name).get_positions())  # seeded
    assert relax.SYSTEMS[name] in ("omat-pbe", "omol")


def test_max_force_is_the_largest_norm():
    relax = load("relax")
    assert relax.max_force([[3.0, 4.0, 0.0], [1.0, 0.0, 0.0]]) == pytest.approx(5.0)


def test_md_initial_velocities_are_stationary_and_seeded():
    pytest.importorskip("ase")
    md = load("md_nve")
    atoms = md.build_system("si64")
    v = md.initial_velocities(atoms, 300.0, 7)
    assert v.shape == (64, 3)
    assert np.abs((atoms.get_masses()[:, None] * v).sum(0)).max() < 1e-10
    assert np.array_equal(v, md.initial_velocities(atoms, 300.0, 7))


@pytest.mark.parametrize("n, world", [(512, 1), (512, 2), (512, 4), (1000, 3), (4096, 4), (300, 3)])
def test_dd_owned_blocks_partition_in_tiles(n, world):
    dd = load("dd")
    blocks = [dd.owned_block(n, world, r) for r in range(world)]
    assert blocks[0][0] == 0 and blocks[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
    assert all(lo % dd.TILE == 0 for lo, _ in blocks)


def _potential_with(presets):
    from types import SimpleNamespace

    cfg = SimpleNamespace(presets=presets)
    return SimpleNamespace(model=SimpleNamespace(potential=SimpleNamespace(config=cfg)))


def test_dd_serves_variant_presets_and_refuses_routed_and_unknown_ones():
    dd = load("dd")
    pot = _potential_with(
        {
            "omat-pbe": {"variant": None},
            "omol": {"variant": "omol_default_lora"},  # a LoRA variant: served through the ChiModel handle
            "r2scan-matpes": {"variant": "r2scan"},
            "omat-pbe-u": {"variant": "pbe-u", "route": {"U": "x"}},  # a per-element route: refused
        }
    )
    for name in ("omat-pbe", "omol", "r2scan-matpes"):
        dd.check_preset(pot, name)
    with pytest.raises(SystemExit, match=r"\+U preset"):
        dd.check_preset(pot, "omat-pbe-u")
    with pytest.raises(SystemExit, match="unknown preset"):
        dd.check_preset(pot, "nope")


@pytest.mark.parametrize("name", ["nacl", "si"])
def test_dd_systems_are_morton_sorted_supercells(name):
    dd = load("dd")
    pos, z, cell = dd.build_system(name, 4)
    assert pos.shape == (512, 3) and z.shape == (512,) and cell.shape == (3, 3)
    frac = pos @ np.linalg.inv(cell)
    assert np.array_equal(dd.morton_order(frac), np.arange(512))  # already in curve order


# ---------------------------------------------------------------------------------------------------------------- GPU


@pytest.mark.parametrize("driver", ["ase", "toolkit"])
def test_relax_runs(chi_checkpoint, driver, capsys):
    pytest.importorskip("ase")
    pytest.importorskip("nvalchemi")
    relax = load("relax")
    rc = relax.main(["--checkpoint", chi_checkpoint, "--driver", driver, "--fmax", "0.05", "--steps", "300"])
    fields = result_fields(capsys.readouterr().out, "relax")
    assert rc == 0 and fields["converged"] == "yes"
    assert float(fields["E"]) < float(fields["E0"])


@pytest.mark.parametrize("driver", ["toolkit", "ase"])
def test_md_nve_runs(chi_checkpoint, driver, capsys):
    pytest.importorskip("ase")
    pytest.importorskip("nvalchemi")
    md = load("md_nve")
    rc = md.main(["--checkpoint", chi_checkpoint, "--driver", driver, "--steps", "40"])
    fields = result_fields(capsys.readouterr().out, "md_nve")
    assert rc == 0
    assert abs(float(fields["drift"])) < 1e-2  # eV/atom/ps; high precision drifts ~1e-4 on Si64


def test_dd_two_ranks_match_single_gpu(chi_checkpoint):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(EXAMPLES / "dd.py"), "--checkpoint", chi_checkpoint]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    fields = result_fields(out.stdout, "dd")
    assert fields["world"] == "2"
    assert float(fields["dF_rel_l2"]) < 1e-4
    assert float(fields["dE"]) < 1e-5
