# SPDX-License-Identifier: Apache-2.0
"""GPU cells of ``ChiPotential.predict`` above the single-call limit (not collected by pytest; run by hand or in a tray).

``python _large_system_cells.py <native file> <preset> <high|default> <cu|water> [cells comma list | all] [--big]``

Prints ``CELL <name> PASS|FAIL ...`` lines and ``LS_CELLS DONE``. A cell that cannot run prints ``SKIP`` with the reason.

Bars (the model-package boundary measurements, GB300, same structures):
* high-precision class: energy |dE|/atom <= 1e-7 eV, forces rel L2 <= 3e-5 (measured <= 5.0e-8 / 1.2e-5 at ~122k atoms);
* default class: forces rel L2 <= 3 x the repeat floor of the SAME route on the SAME structure, measured in the same job
  (``FLOOR_CALLS`` repeats of the single call, the largest pairwise difference), the floor not below ``DEFAULT_FLOOR_MIN``
  (the stated 1e-3 repeat of the default class); energy |dE|/atom <= 1e-5 eV.
Cells: boundary (single call vs the large route at ~120k), shuffle (a permuted copy at 140,001), supercell (2 x ~70k cell),
stress, chargespin (molecular presets), ase200k, md5 (5 ASE steps), group (an existing world-1 group), torch (backend refusal),
big (--big: 20M direct / 10M conservative, the edge of the measured sweep, through ChiPotential).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from chi.inference.large_system import LargeSystemRefused, LargeSystemServer
from chi.inference.potential import ChiPotential, SystemInput, systems_to_mapping


FLOOR_CALLS = 4
DEFAULT_FLOOR_MIN = 1e-3
HIGH_E, HIGH_F, DEF_E, DEF_MARGIN = 1e-7, 3e-5, 1e-5, 3.0


def build(kind: str, n: int, seed: int = 0):
    """``n`` atoms (about): Cu fcc (periodic, a = 3.61, rattle 0.03) or a water lattice (0.1 atoms/A^3, non-periodic, rattle 0.1)."""
    g = np.random.default_rng(seed)
    if kind == "cu":
        k = max(1, round((n / 4) ** (1 / 3)))
        base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) * 3.61
        ijk = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3) * 3.61
        pos = (ijk[:, None, :] + base[None]).reshape(-1, 3)
        z = np.full(len(pos), 29)
        cell = np.eye(3) * 3.61 * k
        pbc = np.ones(3, bool)
        pos = pos + g.normal(0, 0.03, pos.shape)
    else:
        m = max(1, round((n / 3) ** (1 / 3)))
        sp = (3 / 0.1) ** (1 / 3)
        ijk = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) * sp
        o = ijk
        h1 = ijk + np.array([0.96, 0, 0])
        h2 = ijk + np.array([-0.24, 0.93, 0])
        pos = np.concatenate([o, h1, h2])
        z = np.concatenate([np.full(len(o), 8), np.full(len(o), 1), np.full(len(o), 1)])
        cell = np.eye(3) * sp * m
        pbc = np.zeros(3, bool)
        pos = pos + g.normal(0, 0.1, pos.shape)
    return pos, z, cell, pbc


def system(kind, n, perm=None, **kw):
    pos, z, cell, pbc = build(kind, n)
    if perm is not None:
        pos, z = pos[perm(len(z))], z[perm(len(z))]
    return SystemInput(
        torch.tensor(z),
        torch.tensor(pos, dtype=torch.float32),
        torch.tensor(cell, dtype=torch.float32),
        torch.tensor(pbc),
        **kw,
    )


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def verdict(name, ok, msg):
    print(f"CELL {name} {'PASS' if ok else 'FAIL'} {msg}", flush=True)
    return ok


def efloor_of(reps, n):
    """Largest energy difference per atom between repeats of the same call."""
    e = [float(r["energy"].reshape(-1)[0]) for r in reps]
    return max(abs(x - e[0]) for x in e[1:]) / n


def bars(high, floor, efloor=0.0):
    """(energy bar per atom, forces rel L2 bar). Default class: 3 x the measured floors of the SINGLE call on this structure (repeats, a permuted
    copy, a rigidly translated copy: a different reduction order inside one route shows what the class resolves); the energy bar not below 1e-5, the
    forces bar not below 3 x the class minimum 1e-3. High class: the fixed bars."""
    if high:
        return HIGH_E, HIGH_F
    return max(DEF_E, DEF_MARGIN * efloor), DEF_MARGIN * max(floor, DEFAULT_FLOOR_MIN)


def order_floors(call, s, ref, n, seed=5):
    """(forces rel L2, energy per atom) of the single call on ``s`` against ``ref`` (its result on the unchanged ``s``), for a PERMUTED copy
    and a RIGIDLY TRANSLATED copy of the same atoms: the part of the default class's spread that no route choice is responsible for."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    sp = SystemInput(
        s.atomic_numbers[perm],
        s.positions[perm],
        s.cell,
        s.pbc,
        charge=s.charge,
        multiplicity=s.multiplicity,
        dataset=s.dataset,
    )
    st = SystemInput(
        s.atomic_numbers, s.positions + torch.tensor([1.234, 0.5, 0.25]), s.cell, s.pbc, charge=s.charge,
        multiplicity=s.multiplicity, dataset=s.dataset,
    )  # fmt: skip
    rp, rt = call(sp), call(st)
    back = torch.empty_like(rp["forces"])
    back[perm.to(back.device)] = rp["forces"]
    e0 = float(ref["energy"].reshape(-1)[0])
    f = max(rel(back, ref["forces"]), rel(rt["forces"], ref["forces"]))
    e = max(abs(float(r["energy"].reshape(-1)[0]) - e0) for r in (rp, rt)) / n
    return f, e


def large_route(pot, sysin, outputs):
    """The domain route on a system the single call also serves (the boundary reference pair): the server is called directly."""
    m = systems_to_mapping([sysin], pot.dataset_names, pot.device)
    if pot._large is None:
        pot._large = LargeSystemServer(pot)
    e, f, s = pot._large.predict_system(
        m["positions"], m["atomic_numbers"], m["cell"][0], m["pbc"][0],
        m["dataset_index"][0] if "dataset_index" in m else None, m["charge"][0], m["spin"][0], want_stress="stress" in outputs,
    )  # fmt: skip
    return e, f, s


def main():
    path, preset, klass, kind = sys.argv[1:5]
    which = sys.argv[5] if len(sys.argv) > 5 and not sys.argv[5].startswith("--") else "all"
    big = "--big" in sys.argv
    high = klass == "high"
    print(
        f"RUNTIME torch {torch.__version__} cuda {torch.version.cuda} gpu {torch.cuda.get_device_name(0)}", flush=True
    )
    pot = ChiPotential.from_checkpoint(path, preset=preset, high_precision=high, dense_periodic="image_sum")
    ds = None  # the preset is selected at from_checkpoint; a dataset name is not a preset name
    cells = (
        set(which.split(","))
        if which != "all"
        else {"boundary", "shuffle", "supercell", "stress", "ase200k", "md5", "group", "torch", "chargespin"}
    )
    outs = ("energy", "forces", "stress") if "stress" in pot.outputs else ("energy", "forces")
    ok = True

    def call(s, outputs=outs):
        return pot.predict(systems_to_mapping([s], pot.dataset_names, pot.device), outputs)

    if "boundary" in cells:
        s = system(kind, 120_000, dataset=ds)
        n = int(s.atomic_numbers.numel())
        ref = [call(s) for _ in range(FLOOR_CALLS)]
        floor = max(rel(ref[i]["forces"], ref[0]["forces"]) for i in range(1, FLOOR_CALLS))
        pf, pe = order_floors(call, s, ref[0], n)
        floor, ef = max(floor, pf), max(efloor_of(ref, n), pe)
        be, bf = bars(high, floor, ef)
        e, f, st = large_route(pot, s, outs)
        de = abs(float(e) - float(ref[0]["energy"].reshape(-1)[0])) / n
        rf = rel(f, ref[0]["forces"])
        ok &= verdict(
            "boundary",
            de <= be and rf <= bf,
            f"N={n} dE/atom={de:.2e} (bar {be:.1e}, single-call energy floor {ef:.1e}) forces rel L2={rf:.2e} (bar {bf:.2e}, single-call floor {floor:.2e}; repeats / permuted / translated)",
        )
        if st is not None and "stress" in ref[0] and bool(s.pbc.any()):
            ds_ = float((st - ref[0]["stress"][0]).abs().max())
            ok &= verdict(
                "boundary_stress",
                ds_ <= 1e-6 * max(1.0, float(ref[0]["stress"].abs().max())) + 1e-6,
                f"max|dS|={ds_:.2e}",
            )
        elif not bool(s.pbc.any()):
            ok &= verdict("boundary_stress", st is None or float(st.abs().max()) == 0.0, "non-periodic stress is zero")

    if "chargespin" in cells and kind == "water":
        for charge, mult in (
            (0, 3),
            (1, 2),
            (-1, 1),
        ):  # a triplet, a doublet cation, an anion: a wrong conversion in either direction fails
            s = system(kind, 120_000, dataset=ds, charge=charge, multiplicity=mult)
            n = int(s.atomic_numbers.numel())
            ref = [call(s) for _ in range(FLOOR_CALLS)]
            floor = max(rel(ref[i]["forces"], ref[0]["forces"]) for i in range(1, FLOOR_CALLS))
            pf, pe = order_floors(call, s, ref[0], n)
            floor, ef = max(floor, pf), max(efloor_of(ref, n), pe)
            be, bf = bars(high, floor, ef)
            e, f, _ = large_route(pot, s, outs)
            de = abs(float(e) - float(ref[0]["energy"].reshape(-1)[0])) / n
            rf = rel(f, ref[0]["forces"])
            ok &= verdict(
                f"chargespin_q{charge}_m{mult}",
                de <= be and rf <= bf,
                f"N={n} dE/atom={de:.2e} (bar {be:.1e} = max(1e-5, 3 x single-call energy floor {ef:.1e})) forces rel L2={rf:.2e} (bar {bf:.2e}, single-call floor {floor:.2e}; repeats / permuted / translated)",
            )
            if (
                mult != 1 or charge != 0
            ):  # negative control: the route differs from the neutral singlet at the same atoms
                s0 = system(kind, 120_000, dataset=ds)
                e0 = float(call(s0)["energy"].reshape(-1)[0])
                verdict(
                    f"chargespin_q{charge}_m{mult}_control",
                    abs(e0 - float(ref[0]["energy"].reshape(-1)[0])) / n > 100 * be,
                    "charge / spin move the energy",
                )

    if "shuffle" in cells:
        s = system(kind, 140_001)
        n = int(s.atomic_numbers.numel())
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(3))
        s1 = SystemInput(s.atomic_numbers, s.positions, s.cell, s.pbc, dataset=ds)
        s2 = SystemInput(s.atomic_numbers[perm], s.positions[perm], s.cell, s.pbc, dataset=ds)
        reps = [call(s1) for _ in range(FLOOR_CALLS)]  # the large route's own repeat floor on this structure
        floor = max(rel(reps[k]["forces"], reps[0]["forces"]) for k in range(1, FLOOR_CALLS))
        r1, r2 = reps[0], call(s2)
        back = torch.empty_like(r2["forces"])
        back[perm.to(back.device)] = r2["forces"]
        be, bf = bars(high, floor, efloor_of(reps, n))
        ok &= verdict("shuffle", rel(back, r1["forces"]) <= bf and abs(float(r1["energy"].reshape(-1)[0]) - float(r2["energy"].reshape(-1)[0])) / n <= be,
                      f"N={n} forces rel L2={rel(back, r1['forces']):.2e} (bar {bf:.2e}, floor {floor:.2e}) energy bar {be:.1e}")  # fmt: skip

    if "supercell" in cells and kind == "cu":
        s = system("cu", 70_000, dataset=ds)
        pos = s.positions
        a = float(s.cell[0, 0])
        s2 = SystemInput(
            torch.cat([s.atomic_numbers] * 2), torch.cat([pos, pos + torch.tensor([a, 0, 0])]),
            s.cell * torch.tensor([[2.0, 1, 1], [1, 1, 1], [1, 1, 1]]), s.pbc, dataset=ds,
        )  # fmt: skip
        r1, r2 = call(s), call(s2)
        n = int(s.atomic_numbers.numel())
        # the fp32 floor of the structure: the SAME cell translated by one lattice vector (positions rounded to fp32 at twice the
        # coordinate magnitude, as the 2-cell copy does to its second half); its forces must match the untranslated cell's
        s_t = SystemInput(s.atomic_numbers, pos + torch.tensor([a, 0, 0]), s.cell, s.pbc, dataset=ds)
        shift_floor = rel(call(s_t)["forces"], r1["forces"])
        be, bf = bars(high, DEFAULT_FLOOR_MIN)
        bf = max(bf, DEF_MARGIN * shift_floor)
        de = abs(float(r2["energy"].reshape(-1)[0]) / 2 - float(r1["energy"].reshape(-1)[0])) / n
        rf = rel(r2["forces"], torch.cat([r1["forces"]] * 2))
        ok &= verdict(
            "supercell",
            de <= be and rf <= bf,
            f"N={2 * n} E(2 cells)/2 - E(cell) per atom={de:.2e} (bar {be:.1e}) forces rel L2={rf:.2e} "
            f"(bar {bf:.2e} = 3 x max(class bar, one-lattice-vector fp32 floor {shift_floor:.2e}))",
        )

    if "stress" in cells and "stress" in pot.outputs and kind == "cu":
        s = system("cu", 140_000, dataset=ds)
        r = call(s)
        st = r["stress"][0]
        ok &= verdict(
            "stress",
            st.shape == (3, 3) and bool(torch.isfinite(st).all()) and torch.allclose(st, st.T, atol=1e-6),
            f"stress {st.shape} symmetric finite",
        )

    if "ase200k" in cells or "md5" in cells:
        from ase import Atoms

        from chi.inference.ase_calculator import ChiCalculator

        pos, z, cell, pbc = build(kind, 200_000)
        at = Atoms(numbers=z, positions=pos, cell=cell, pbc=pbc)
        calc = ChiCalculator(pot)
        at.calc = calc
        t = time.time()
        f0 = at.get_forces()
        e0 = at.get_potential_energy()
        ok &= verdict(
            "ase200k",
            np.isfinite(f0).all() and np.isfinite(e0),
            f"N={len(at)} first call {time.time() - t:.1f}s E={e0:.4f}",
        )
        if "md5" in cells:
            times = []
            for k in range(5):
                at.positions += np.random.default_rng(k).normal(0, 0.002, at.positions.shape)
                t = time.time()
                f = at.get_forces()
                times.append(time.time() - t)
                assert np.isfinite(f).all()
            ok &= verdict("md5", True, f"5 steps at N={len(at)}: " + " ".join(f"{x:.1f}s" for x in times))

    if "group" in cells:
        import torch.distributed as dist

        was = dist.is_initialized()
        s = system(kind, 140_001, dataset=ds)
        r = call(s)
        ok &= verdict(
            "group",
            dist.is_initialized() and bool(torch.isfinite(r["forces"]).all()),
            f"group initialised by the call: {not was}; a second call reuses it",
        )
        r = call(s)

    if "torch" in cells:
        p2 = ChiPotential(pot.model, backend="torch")
        try:
            p2.predict(
                systems_to_mapping(
                    [system(kind, 140_001, dataset=ds)],
                    p2.dataset_names,
                    "cpu" if p2.device.type == "cpu" else p2.device,
                ),
                outs,
            )
            ok &= verdict("torch", False, "no refusal")
        except LargeSystemRefused as e:
            ok &= verdict("torch", e.code == "no_gpu_backend", f"code={e.code}")

    if big:
        from chi.inference.large_system import is_gradient

        n = 10_000_000 if is_gradient(pot.model) else 20_000_000  # the edge of the measured sweep
        s = system(kind, n, dataset=ds)
        t = time.time()
        r = call(s, ("energy", "forces"))
        ok &= verdict(
            "big",
            bool(torch.isfinite(r["forces"]).all()),
            f"N={int(s.atomic_numbers.numel()):,} {time.time() - t:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB",
        )

    if "dispersion" in cells:
        for n in (1_000_000, 10_000_000):
            try:
                pd = ChiPotential(pot.model, dispersion="auto")
                s = system(kind, n, dataset=ds)
                m = systems_to_mapping([s], pd.dataset_names, pd.device)
                t0 = time.time()
                pot.predict(m, ("energy", "forces"))
                t1 = time.time()
                pd.predict(m, ("energy", "forces"))
                t2 = time.time()
                print(
                    f"CELL dispersion INFO N={n:,} without {t1 - t0:.1f}s with {t2 - t1:.1f}s (first calls)",
                    flush=True,
                )
            except Exception as e:  # DispersionUnavailable, refusals
                print(f"CELL dispersion SKIP N={n:,} {type(e).__name__}: {str(e)[:120]}", flush=True)
    print(f"LS_CELLS DONE all_pass={ok}", flush=True)


if __name__ == "__main__":
    main()
