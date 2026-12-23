# SPDX-License-Identifier: Apache-2.0
"""ASE calculator over :class:`~chi.inference.potential.ChiPotential`.

``energy`` / ``free_energy`` (eV), ``forces`` (eV/Angstrom) and, for a fully periodic structure on a model with a stress head,
``stress`` as ASE Voigt 6 (xx, yy, zz, yz, xz, xy; eV/Angstrom^3, the sign ASE uses: positive is tensile).

Charge and spin come from ``atoms.info["charge"]`` and ``atoms.info["spin"]``, or from the constructor defaults. ``spin`` here is the
spin MULTIPLICITY (2S + 1, the convention of ASE-facing calculators such as fairchem's), converted to the model's public 2S.
"""

from __future__ import annotations

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from chi.inference.potential import ChiPotential, SystemInput, systems_to_mapping


__all__ = ["ChiCalculator", "atoms_to_system"]


def atoms_to_system(
    atoms, *, charge: int | None = None, multiplicity: int | None = None, dataset: str | None = None
) -> SystemInput:
    """One ``ase.Atoms`` as a :class:`SystemInput` (multiplicity -> 2S)."""
    q = int(atoms.info.get("charge", 0) if charge is None else charge)
    m = int(atoms.info.get("spin", 1) if multiplicity is None else multiplicity)
    if m < 1:
        raise ValueError(f"spin multiplicity must be >= 1, got {m}")
    return SystemInput(
        atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.int64),
        positions=torch.as_tensor(np.asarray(atoms.get_positions()), dtype=torch.float32),
        cell=torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32),
        pbc=torch.as_tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool),
        charge=q,
        spin=m - 1,
        dataset=dataset,
    )


class ChiCalculator(Calculator):
    """ASE calculator of one Chi model.

    Args:
        potential: A :class:`ChiPotential` (``ChiPotential.from_checkpoint(path, preset=...)``).
        dataset: Dataset name of every structure (``None``: the served preset's default).
        charge / multiplicity: Defaults when ``atoms.info`` has no ``charge`` / ``spin``.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        potential: ChiPotential,
        *,
        dataset: str | None = None,
        charge: int | None = None,
        multiplicity: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.potential = potential
        self.dataset = dataset
        self.default_charge = charge
        self.default_multiplicity = multiplicity

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        q = a.info.get("charge", self.default_charge)
        m = a.info.get("spin", self.default_multiplicity)
        system = atoms_to_system(a, charge=q, multiplicity=m, dataset=self.dataset)
        mapping = systems_to_mapping([system], self.potential.dataset_names, self.potential.device)
        want_stress = "stress" in self.potential.outputs and bool(np.all(a.get_pbc()))
        outputs = ("energy", "forces", "stress") if want_stress else ("energy", "forces")
        out = self.potential.predict(mapping, outputs)
        e = float(out["energy"].reshape(-1)[0])
        self.results["energy"] = e
        self.results["free_energy"] = e
        self.results["forces"] = out["forces"].double().cpu().numpy()
        if want_stress:
            s = out["stress"].reshape(3, 3).double().cpu().numpy()
            self.results["stress"] = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
