# Precision classes

A model serves in one of two precision classes, chosen with `high_precision=` when it is loaded.

Two classes: the default class (`high_precision=False`, bf16 numerics, fast single points) and the high-precision class (`high_precision=True`). In the default class the energy repeats exactly but the forces do not.

With the small release on a GB300 GPU: one potential called repeatedly on the same input gives forces that differ by up to about 3e-3 eV/Å (preset `omat-pbe`, a 64-atom Si crystal and 27-atom periodic cells); between freshly loaded copies of the file the forces usually agree to about 1e-7 and on some copies differ by a discrete jump of about 1e-3 relative (preset `oc20`, 27-atom periodic cells).

The high-precision class repeats to about 4e-7 eV/Å. The two classes differ by about 5e-3 eV/Å in the forces and by 0.19 eV (3 meV/atom) in the total energy of the 64-atom Si crystal (3e-3 to 9e-3 eV on the 27-atom cells).

Use `high_precision=True` for relaxation, energy-conserving MD and finite differences.

`ChiPotential.from_checkpoint` (and so the ASE calculator and the toolkit model built on it) serves the default class unless you pass `high_precision=True`: its default `high_precision=None` keeps the class the checkpoint records, and the released checkpoints record the default class.
