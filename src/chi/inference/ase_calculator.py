# SPDX-License-Identifier: Apache-2.0
"""ASE calculator over :class:`~chi.inference.potential.ChiPotential`.

``energy`` / ``free_energy`` (eV), ``forces`` (eV/Angstrom) and, for a fully periodic structure on a model with a stress head,
``stress`` as ASE Voigt 6 (xx, yy, zz, yz, xz, xy; eV/Angstrom^3, the sign ASE uses: positive is tensile).

Charge and spin come from ``atoms.info["charge"]`` and ``atoms.info["spin"]``, or from the constructor defaults. ``spin`` is the
spin MULTIPLICITY (2S + 1, the convention of ASE-facing calculators such as fairchem's), the same as ``SystemInput.multiplicity``.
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
    """One ``ase.Atoms`` as a :class:`SystemInput` (``atoms.info["spin"]`` is the multiplicity 2S + 1)."""
    q = int(atoms.info.get("charge", 0) if charge is None else charge)
    m = int(atoms.info.get("spin", 1) if multiplicity is None else multiplicity)
    return SystemInput(
        atomic_numbers=torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.int64),
        positions=torch.as_tensor(np.asarray(atoms.get_positions()), dtype=torch.float32),
        cell=torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32),
        pbc=torch.as_tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool),
        charge=q,
        multiplicity=m,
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
        self._packed: tuple[tuple, dict[str, torch.Tensor]] | None = (
            None  # (structure key, the mapping reused across calls)
        )

    def _mapping(self, atoms, charge, multiplicity) -> dict[str, torch.Tensor]:
        """The Chi mapping of ``atoms``. While the atom count, species, periodicity, charge and spin stay the same, the SAME mapping
        tensors are kept and only the positions and the cell are written into them: the model binds the caller's cell tensor, so a new
        cell tensor every step costs a rebind of the model's plan (about 0.2 s per call), whatever the system size."""
        key = (
            atoms.get_atomic_numbers().tobytes(),
            tuple(bool(x) for x in atoms.get_pbc()),
            charge,
            multiplicity,
            self.dataset,
        )
        if self._packed is not None and self._packed[0] == key:
            mapping = self._packed[1]
            positions = np.asarray(atoms.get_positions())
            cell = np.asarray(atoms.get_cell())
            # the same check systems_to_mapping makes: the model would return an answer for a non-finite input without an error
            if not np.isfinite(positions).all() or not np.isfinite(cell).all():
                what = "position" if not np.isfinite(positions).all() else "cell"
                raise ValueError(f"system 0 has a non-finite {what}")
            mapping["positions"].copy_(torch.as_tensor(positions, dtype=torch.float32))
            mapping["cell"].copy_(torch.as_tensor(cell, dtype=torch.float32).reshape(1, 3, 3))
            return mapping
        system = atoms_to_system(atoms, charge=charge, multiplicity=multiplicity, dataset=self.dataset)
        mapping = systems_to_mapping([system], self.potential.dataset_names, self.potential.device)
        self._packed = (key, mapping)
        return mapping

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        q = a.info.get("charge", self.default_charge)
        m = a.info.get("spin", self.default_multiplicity)
        mapping = self._mapping(a, q, m)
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
