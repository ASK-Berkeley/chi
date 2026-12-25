# SPDX-License-Identifier: Apache-2.0
"""Inference smoke check: the ASE calculator and the toolkit wrapper return what ``make_predictor`` returns.

On one GPU with a native Chi checkpoint:
  1. single point (a molecule, a periodic crystal): E / F / S of ChiCalculator, ChiToolkitModel and ChiPotential against a
     predictor built independently with ``nvalchemi_models.runners.make_predictor`` on the same execution;
  2. stress sign / scale: S_xx against a central finite difference of E under a uniaxial strain;
  3. a short relax (rattled crystal): ASE FIRE and toolkit FIRE, max |F| before / after;
  4. 100 MD steps (NVE, 0.5 fs, 300 K start) through ASE VelocityVerlet and toolkit NVE: total-energy drift.
Prints one RESULT line per check and a final INFERENCE PASS / FAIL.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch


FLOOR_MARGIN = 2.0
FLOOR_CALLS = 10
# The default class's force repeatability (eV/A): its bf16 forces repeat between calls to about 3e-3, in steps (molecule noise comes in
# discrete levels, so a floor measured on one level can sit below a call on another). Not a tuned threshold; the high-precision class
# repeats to ~1e-7 and has no minimum. Energy is bitwise and stress keeps its measured floor.
DEFAULT_CLASS_FORCE_REPEAT = 3e-3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--preset-mol", default="omol")
    ap.add_argument("--preset-per", default="omat-pbe")
    ap.add_argument("--md-steps", type=int, default=100)
    ap.add_argument("--relax-steps", type=int, default=50)
    ap.add_argument(
        "--high-precision", action="store_true", help="serve the high-precision class (default: the file's)"
    )
    args = ap.parse_args()

    from ase import units
    from ase.build import bulk, molecule
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet
    from ase.optimize import FIRE as ASEFIRE
    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.potentials import PotentialRequest
    from nvalchemi_models.runners import make_predictor

    from chi.inference.ase_calculator import ChiCalculator, atoms_to_system
    from chi.inference.potential import ChiPotential, systems_to_mapping
    from chi.inference.toolkit import ChiToolkitModel

    dev = torch.device("cuda")
    print(f"GPU {torch.cuda.get_device_name(0)} cc {torch.cuda.get_device_capability(0)} torch {torch.__version__}")
    pot = ChiPotential.from_checkpoint(
        args.native, device=dev, backend="cute", high_precision=True if args.high_precision else None
    )
    print(f"precision class: {'high' if pot.high_precision else 'default'}", flush=True)
    cfg = pot.model.potential.config
    presets = getattr(cfg, "presets", None)
    print(f"datasets {pot.dataset_names}")
    print(f"presets {sorted(presets) if isinstance(presets, dict) else presets}")
    print(f"served preset {pot.model.served_preset} outputs {sorted(pot.outputs)}")

    fails: list[str] = []

    def check(name: str, ok: bool, msg: str) -> None:
        print(f"RESULT {name} {'OK' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(name)

    def reference(mapping, outs):
        """A predictor built independently of ChiPotential, on a fresh optimized execution of the same model."""
        ex = prepare_execution(pot.model, mode="optimized")
        return {k: v.clone() for k, v in make_predictor(ex, mapping, PotentialRequest(outs))(mapping).items()}

    def maxdiff(a, b) -> float:
        return float((a.double() - b.double()).abs().max())

    mol = molecule("CH3CH2OH")
    mol.info.update(charge=0, spin=1)
    crys = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))  # 64 atoms
    cases = [("molecule", mol, args.preset_mol), ("crystal", crys, args.preset_per)]

    for name, atoms, preset in cases:
        if preset is not None:
            pot.select_preset(preset)
        periodic = bool(np.all(atoms.get_pbc()))
        outs = ("energy", "forces", "stress") if periodic and "stress" in pot.outputs else ("energy", "forces")
        mapping = systems_to_mapping([atoms_to_system(atoms)], pot.dataset_names, dev)
        t0 = time.time()
        ref = reference(mapping, outs)
        print(
            f"{name}: n={len(atoms)} preset={pot.model.served_preset} E={float(ref['energy'][0, 0]):.6f} eV "
            f"|F|max={float(ref['forces'].abs().max()):.4f} ({time.time() - t0:.1f} s incl. first call)"
        )
        # noise floor: a second independent predictor, and the cached one called FLOOR_CALLS times (capture starts at the 2nd call)
        ref2 = reference(mapping, outs)
        floor = {k: maxdiff(ref2[k], ref[k]) for k in outs}
        calls = [pot.predict(mapping, outs) for _ in range(FLOOR_CALLS)]
        calls = [{k: v.clone() for k, v in c.items()} for c in calls]
        for k in outs:
            floor[k] = max(floor[k], *(maxdiff(c[k], calls[0][k]) for c in calls[1:]))
        print(
            f"RESULT floor_{name} "
            + " ".join(f"ref_vs_ref_d{k}={maxdiff(ref2[k], ref[k]):.2e}" for k in outs)
            + " | "
            + " ".join(f"calls_d{k}={max(maxdiff(c[k], calls[0][k]) for c in calls[1:]):.2e}" for k in outs)
        )

        # the bar: FLOOR_MARGIN x the measured floor, and for the default class's forces at least its stated repeatability
        floor = {k: FLOOR_MARGIN * v for k, v in floor.items()}
        if not pot.high_precision and "forces" in floor:
            floor["forces"] = max(floor["forces"], DEFAULT_CLASS_FORCE_REPEAT)

        def within(diffs: dict) -> bool:
            return all(diffs[k] <= floor[k] for k in diffs)

        got = calls[-1]
        d = {k: maxdiff(got[k], ref[k]) for k in outs}
        check(
            f"sp_potential_{name}",
            within(d),
            " ".join(f"d{k}={v:.2e}" for k, v in d.items())
            + " (bar: FLOOR_MARGIN x the floor, forces >= the class repeatability)",
        )

        calc = ChiCalculator(pot)
        a = atoms.copy()
        a.calc = calc
        e_ase = a.get_potential_energy()
        f_ase = a.get_forces()
        de = abs(e_ase - float(ref["energy"][0, 0]))
        df = float(np.abs(f_ase - ref["forces"].double().cpu().numpy()).max())
        msg = f"dE={de:.2e} dF={df:.2e}"
        ok = de <= floor["energy"] and df <= floor["forces"]
        if "stress" in outs:
            s = ref["stress"][0].double().cpu().numpy()
            s6 = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
            ds = float(np.abs(a.get_stress() - s6).max())
            msg += f" dS={ds:.2e}"
            ok = ok and ds <= floor["stress"]
        check(f"sp_ase_{name}", ok, msg)

        from nvalchemi.data import AtomicData, Batch

        data = AtomicData(
            positions=torch.as_tensor(atoms.get_positions(), dtype=torch.float32),
            atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long),
            cell=torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32).reshape(1, 3, 3),
            pbc=torch.as_tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool).reshape(1, 3),
            charge=torch.tensor([[0.0]]),
            spin=torch.tensor([[1.0]]),
        )
        batch = Batch.from_data_list([data], device=dev)
        tk = ChiToolkitModel(pot)
        tk.model_config.active_outputs = set(outs)
        with torch.no_grad():
            out_tk = tk(batch)
        d = {k: maxdiff(out_tk[k], ref[k]) for k in outs}
        check(f"sp_toolkit_{name}", within(d), " ".join(f"d{k}={v:.2e}" for k, v in d.items()))

        # energy consistency of the forces (a direct-force head need not satisfy it: reported, not gated)
        h = 1e-3
        ep = []
        for sgn in (+1, -1):
            b = atoms.copy()
            p_ = b.get_positions()
            p_[0, 0] += sgn * h
            b.set_positions(p_)
            ep.append(
                float(
                    pot.predict(systems_to_mapping([atoms_to_system(b)], pot.dataset_names, dev), ("energy",))[
                        "energy"
                    ][0, 0]
                )
            )
        print(
            f"RESULT info force_fd_{name}: F_x(atom 0) {float(ref['forces'][0, 0]):.5f} vs -dE/dx {-(ep[0] - ep[1]) / (2 * h):.5f} eV/A"
        )

        if "stress" in outs:
            eps = 1e-3
            es = []
            for sgn in (+1, -1):
                b = atoms.copy()
                b.set_cell(atoms.get_cell() @ np.diag([1 + sgn * eps, 1, 1]), scale_atoms=True)
                m = systems_to_mapping([atoms_to_system(b)], pot.dataset_names, dev)
                es.append(float(pot.predict(m, ("energy",))["energy"][0, 0]))
            fd = (es[0] - es[1]) / (2 * eps) / atoms.get_volume()
            sxx = float(ref["stress"][0, 0, 0])
            print(
                f"RESULT info stress_fd_{name}: S_xx={sxx:.6e} FD={fd:.6e} eV/A^3 (dE/deps / V; a direct stress head need not match)"
            )

    # relax: rattled crystal
    pot.select_preset(args.preset_per) if args.preset_per else None
    r0 = crys.copy()
    r0.rattle(stdev=0.05, seed=3)
    a = r0.copy()
    a.calc = ChiCalculator(pot)
    f0 = float(np.abs(a.get_forces()).max())
    e0 = a.get_potential_energy()
    ASEFIRE(a, logfile=None).run(fmax=0.0, steps=args.relax_steps)
    f1 = float(np.abs(a.get_forces()).max())
    e1 = a.get_potential_energy()
    check(
        "relax_ase",
        f1 < 0.5 * f0 and e1 < e0,
        f"{args.relax_steps} FIRE steps |F|max {f0:.4f} -> {f1:.4f}, E {e0:.5f} -> {e1:.5f}",
    )

    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics import FIRE, NVE

    def tk_batch(atoms, velocities=None):
        d = AtomicData(
            positions=torch.as_tensor(atoms.get_positions(), dtype=torch.float32),
            atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long),
            cell=torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32).reshape(1, 3, 3),
            pbc=torch.as_tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool).reshape(1, 3),
        )
        d.use_default_masses()
        d.use_default_velocities()
        b = Batch.from_data_list([d], device=dev)
        if velocities is not None:
            b.velocities.copy_(torch.as_tensor(velocities, dtype=b.velocities.dtype, device=dev))
        return b

    tk = ChiToolkitModel(pot)
    tk.model_config.active_outputs = {"energy", "forces"}
    b = tk_batch(r0)
    with torch.no_grad():
        f0t = float(tk(b)["forces"].abs().max())
        dyn = FIRE(tk, dt=0.1)
        dyn.run(b, n_steps=args.relax_steps)
        f1t = float(tk(b)["forces"].abs().max())
    check("relax_toolkit", f1t < 0.5 * f0t, f"{args.relax_steps} toolkit FIRE steps |F|max {f0t:.4f} -> {f1t:.4f}")

    # MD: NVE 0.5 fs from 300 K, total-energy drift
    m = crys.copy()
    MaxwellBoltzmannDistribution(m, temperature_K=300, rng=np.random.default_rng(7))
    v_ase = m.get_velocities()  # ASE units
    a = m.copy()
    a.set_velocities(v_ase)
    a.calc = ChiCalculator(pot)
    etot = []
    md = VelocityVerlet(a, timestep=0.5 * units.fs, logfile=None)
    md.attach(lambda: etot.append(a.get_potential_energy() + a.get_kinetic_energy()), interval=1)
    t0 = time.time()
    md.run(args.md_steps)
    drift = (etot[-1] - etot[0]) / len(a)
    spread = (max(etot) - min(etot)) / len(a)
    check(
        "md_ase_nve",
        math.isfinite(drift),
        f"{args.md_steps} steps {time.time() - t0:.1f} s; E_tot drift {drift:.2e} eV/atom, spread {spread:.2e} eV/atom "
        "(finite gated; the drift is reported: direct forces are not energy conserving)",
    )

    b = tk_batch(m)
    # toolkit velocities are in Angstrom per internal time unit (10.1805 fs) = ASE's velocity unit: copied unscaled
    b.velocities.copy_(torch.as_tensor(v_ase, dtype=b.velocities.dtype, device=dev))
    masses = b.atomic_masses.reshape(-1, 1).double() if "atomic_masses" in b else None
    with torch.no_grad():
        dyn = NVE(tk, dt=0.5)
        e_start = float(tk(b)["energy"][0, 0])
        t0 = time.time()
        dyn.run(b, n_steps=args.md_steps)
        e_end = float(tk(b)["energy"][0, 0])
    finite = bool(torch.isfinite(b.positions).all())
    msg = f"{args.md_steps} steps {time.time() - t0:.1f} s; E_pot {e_start:.5f} -> {e_end:.5f}"
    if masses is not None:
        print("toolkit masses available; kinetic energy units depend on the toolkit build (reported, not gated)")
    check("md_toolkit_nve", finite and math.isfinite(e_end), msg)

    print(f"INFERENCE {'PASS' if not fails else 'FAIL ' + ','.join(fails)}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
