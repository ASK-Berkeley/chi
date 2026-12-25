# SPDX-License-Identifier: Apache-2.0
"""The inference front ends of ``chi.inference`` on a tiny random Chi model, CPU, canonical torch path (``backend="torch"``).

``ChiPotential`` against the shared ``make_predictor``, the mapping packer, the ASE calculator, the toolkit wrapper, preset and
precision switching, and finite differences of the energy against the forces and the stress (high-precision class)."""

from __future__ import annotations

import numpy as np
import pytest
import torch


pytest.importorskip("nvalchemi_models")
ase = pytest.importorskip("ase")

from ase.calculators.calculator import PropertyNotImplementedError  # noqa: E402
from nvalchemi_models.models.chi import ChiModel  # noqa: E402
from nvalchemi_models.models.chi.checkpoint import ChiServing  # noqa: E402
from nvalchemi_models.potentials import PotentialRequest  # noqa: E402

from chi.inference.ase_calculator import ChiCalculator, atoms_to_system  # noqa: E402
from chi.inference.potential import (  # noqa: E402
    ChiPotential,
    SystemInput,
    systems_to_mapping,
    with_precision,
    with_serving,
)
from tests.finetune._tiny import tiny_config, tiny_network  # noqa: E402


EFS = ("energy", "forces", "stress")
DATASETS = ["ds_a", "ds_b"]  # sorted: the dataset_index namespace


def _slot(tag: str, ds: str) -> dict:
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "stress_task": f"{tag}_stress",
        "datasets": [ds],
        "energy_normalizer": {"transform": "linear", "default_dataset": ds, "dataset_stats": {ds: {"mean": 0.0, "std": 1.0}}},
    }  # fmt: skip


def _preset(slot: str, ds: str) -> dict:
    return {
        "slot": slot,
        "datasets": [ds],
        "embedding_group": ds,
        "domain": "periodic",
        "charge_spin": False,
        "theory": slot,
        "dispersion": "none",
        "variant": None,
    }


def _config():
    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force_stress",
            "slots": [_slot("pa", "ds_a"), _slot("pb", "ds_b")],
        }
    }
    release = {
        "format_version": 2,
        "presets": {"preset_a": _preset("pa", "ds_a"), "preset_b": _preset("pb", "ds_b")},
    }
    return tiny_config(heads, DATASETS, dataset_embedding_groups={"ds_a": "ds_a", "ds_b": "ds_b"}, **release)


def _model(high_precision: bool = False, preset: str = "preset_a") -> ChiModel:
    cfg = _config()
    net = tiny_network(cfg, seed=0)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():  # random weights everywhere, so no zero-initialised output layer makes the outputs trivial
        for p in net.parameters():
            if p.is_floating_point():
                p.add_(0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    model = ChiModel(cfg, serving=ChiServing(high_precision=high_precision, preset=preset), device="cpu")
    model.potential.load_state_dict(net.state_dict())
    return model.eval()


@pytest.fixture(scope="module")
def model() -> ChiModel:
    return _model()


@pytest.fixture(scope="module")
def potential(model) -> ChiPotential:
    return ChiPotential(model, backend="torch")


def _molecule() -> SystemInput:
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.4, 1.0, 0.1], [0.3, -0.5, 1.2], [1.8, 0.9, -0.3]])
    return SystemInput(
        atomic_numbers=torch.tensor([6, 8, 1, 1, 7]),
        positions=pos,
        cell=torch.eye(3) * 20.0,
        pbc=torch.zeros(3, dtype=torch.bool),
    )


def _crystal(strain: torch.Tensor | None = None) -> SystemInput:
    a = 4.2
    frac = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.27, 0.23, 0.26]])
    cell = torch.tensor([[a, 0.1, 0.0], [0.0, a, 0.2], [0.15, 0.0, a]], dtype=torch.float64)
    pos = frac.double() @ cell
    if strain is not None:
        t = torch.eye(3, dtype=torch.float64) + strain
        cell, pos = cell @ t, pos @ t
    return SystemInput(
        atomic_numbers=torch.tensor([14, 14, 8, 8, 6]),
        positions=pos.float(),
        cell=cell.float(),
        pbc=torch.ones(3, dtype=torch.bool),
    )


def _mapping(systems, device="cpu"):
    return systems_to_mapping(systems, DATASETS, device)


def _atoms(system: SystemInput):
    return ase.Atoms(
        numbers=system.atomic_numbers.numpy(),
        positions=system.positions.double().numpy(),
        cell=system.cell.double().numpy(),
        pbc=system.pbc.numpy(),
    )


# --------------------------------------------------------------------------------------------- 1. predict == make_predictor
def test_predict_equals_make_predictor_bitwise(model, potential):
    mapping = _mapping([_molecule(), _crystal()])
    out = potential.predict(mapping, EFS)
    ref = model.make_predictor(mapping, PotentialRequest(EFS))(mapping)
    for k in EFS:
        assert out[k].dtype == ref[k].dtype and out[k].shape == ref[k].shape
        assert torch.equal(out[k], ref[k]), k
    assert float(out["forces"].abs().max()) > 1e-4  # not a trivial (all-zero) model


def test_predict_refuses_an_output_the_model_does_not_serve(potential):
    with pytest.raises(ValueError, match="not served"):
        potential.predict(_mapping([_molecule()]), ("energy", "charges"))


# --------------------------------------------------------------------------------------------- 2. systems_to_mapping
def test_mapping_layout_and_dtypes():
    mol, cry = _molecule(), _crystal()
    m = _mapping([mol, cry])
    assert m["atomic_numbers"].dtype == torch.int32 and m["atomic_numbers"].shape == (10,)
    assert m["batch_idx"].tolist() == [0] * 5 + [1] * 5 and m["batch_idx"].dtype == torch.int32
    assert m["batch_ptr"].tolist() == [0, 5, 10] and m["batch_ptr"].dtype == torch.int32
    assert m["positions"].dtype == torch.float32 and m["positions"].shape == (10, 3)
    assert m["cell"].dtype == torch.float32 and m["cell"].shape == (2, 3, 3)
    assert m["pbc"].dtype == torch.bool and m["pbc"].tolist() == [[False] * 3, [True] * 3]
    assert m["charge"].dtype == torch.int32 and m["spin"].dtype == torch.int32
    assert "dataset_index" not in m
    named = systems_to_mapping(
        [SystemInput(**{**mol.__dict__, "dataset": "ds_b"}), SystemInput(**{**cry.__dict__, "dataset": "ds_a"})],
        DATASETS,
        "cpu",
    )
    assert named["dataset_index"].tolist() == [1, 0] and named["dataset_index"].dtype == torch.int32
    with pytest.raises(ValueError, match="unknown dataset"):
        systems_to_mapping([SystemInput(**{**mol.__dict__, "dataset": "nope"})], DATASETS, "cpu")
    with pytest.raises(ValueError, match="every system"):
        systems_to_mapping([SystemInput(**{**mol.__dict__, "dataset": "ds_a"}), cry], DATASETS, "cpu")
    with pytest.raises(ValueError):
        systems_to_mapping([], DATASETS, "cpu")


def test_batched_outputs_equal_single_system_calls(potential):
    mol, cry = _molecule(), _crystal()
    both = potential.predict(_mapping([mol, cry]), EFS)
    one = [potential.predict(_mapping([s]), EFS) for s in (mol, cry)]
    for i, single in enumerate(one):
        torch.testing.assert_close(both["energy"][i], single["energy"][0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(both["forces"][5 * i : 5 * i + 5], single["forces"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(both["stress"][i], single["stress"][0], rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------------------------- 3. ASE calculator
def test_ase_calculator_equals_the_potential_and_uses_ase_voigt(potential):
    cry = _crystal()
    atoms = _atoms(cry)
    atoms.calc = ChiCalculator(potential)
    ref = potential.predict(_mapping([atoms_to_system(atoms)]), EFS)
    assert atoms.get_potential_energy() == float(ref["energy"].reshape(-1)[0])
    assert np.array_equal(atoms.get_forces(), ref["forces"].double().numpy())
    s = ref["stress"].reshape(3, 3).double().numpy()
    voigt = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
    assert np.array_equal(atoms.get_stress(), voigt)
    full = atoms.get_stress(
        voigt=False
    )  # ASE expands its Voigt 6 back to the same 3x3 (the sign is the model's: tensile positive)
    assert np.allclose(full, 0.5 * (s + s.T))


def test_ase_molecule_has_no_stress(potential):
    atoms = _atoms(_molecule())
    atoms.calc = ChiCalculator(potential)
    ref = potential.predict(_mapping([atoms_to_system(atoms)]), ("energy", "forces"))
    assert atoms.get_potential_energy() == float(ref["energy"].reshape(-1)[0])
    assert np.array_equal(atoms.get_forces(), ref["forces"].double().numpy())
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()


def test_ase_multiplicity_is_the_systeminput_multiplicity(potential):
    atoms = _atoms(_molecule())
    atoms.info["spin"] = 3
    assert atoms_to_system(atoms).multiplicity == 3
    atoms.info["spin"] = 0
    with pytest.raises(ValueError, match="multiplicity"):
        atoms_to_system(atoms)


def _strained_atoms(step: int):
    """One ``Atoms`` per step of an NPT-like loop: the cell and the positions scaled together, the same species."""
    e = 0.004 * step
    return _atoms(_crystal(torch.diag(torch.tensor([e, -0.5 * e, 0.25 * e], dtype=torch.float64))))


def test_ase_calculator_keeps_one_mapping_while_the_structure_is_the_same(potential):
    """A new cell tensor every step makes the model rebind its plan (~0.2 s per call): the calculator writes the new positions and cell
    into the SAME tensors, and every step equals a calculator that builds a fresh mapping."""
    atoms = _strained_atoms(0)
    calc = ChiCalculator(potential)
    atoms.calc = calc
    atoms.get_potential_energy()
    ptrs = {k: v.data_ptr() for k, v in calc._packed[1].items()}
    for step in range(1, 21):
        moved = _strained_atoms(step)
        atoms.set_cell(moved.get_cell(), scale_atoms=False)
        atoms.set_positions(moved.get_positions())
        fresh = ChiCalculator(potential)
        ref = moved.copy()
        ref.calc = fresh
        assert atoms.get_potential_energy() == ref.get_potential_energy(), step
        assert np.array_equal(atoms.get_forces(), ref.get_forces()), step
        assert np.array_equal(atoms.get_stress(), ref.get_stress()), step
        assert {k: v.data_ptr() for k, v in calc._packed[1].items()} == ptrs, step


def test_ase_calculator_rebuilds_the_mapping_when_the_structure_changes(potential):
    atoms = _atoms(_crystal())
    calc = ChiCalculator(potential)
    atoms.calc = calc
    atoms.get_potential_energy()
    first = calc._packed[1]
    atoms.set_positions(atoms.get_positions() + 0.01)
    atoms.get_potential_energy()
    assert calc._packed[1] is first
    numbers = atoms.get_atomic_numbers()
    numbers[0] = 8  # species
    atoms.set_atomic_numbers(numbers)
    atoms.get_potential_energy()
    second = calc._packed[1]
    assert second is not first and second["atomic_numbers"].tolist()[0] == 8
    atoms.set_pbc([True, True, False])  # periodicity
    atoms.get_potential_energy()
    third = calc._packed[1]
    assert third is not second and third["pbc"].tolist() == [[True, True, False]]
    # spin: the mapping call alone (the test preset takes only neutral singlets and refuses the prediction)
    mapping = calc._mapping(atoms, None, 3)
    assert mapping is not third and mapping["spin"].tolist() == [2] and calc._packed[1] is mapping


def test_ase_calculator_refuses_a_non_finite_position_on_the_reused_mapping(potential):
    atoms = _atoms(_crystal())
    atoms.calc = ChiCalculator(potential)
    atoms.get_potential_energy()
    atoms.positions[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite position"):
        atoms.get_potential_energy()


# --------------------------------------------------------------------------------------------- 4. toolkit wrapper
def test_toolkit_wrapper_equals_the_potential(potential):
    pytest.importorskip("nvalchemi")
    from nvalchemi.data import AtomicData, Batch

    from chi.inference.toolkit import ChiToolkitModel

    systems = [_crystal(), _crystal(torch.diag(torch.tensor([0.01, -0.02, 0.0], dtype=torch.float64)))]
    data = [
        AtomicData(
            positions=s.positions.clone(),
            atomic_numbers=s.atomic_numbers.long(),
            cell=s.cell.reshape(1, 3, 3).clone(),
            pbc=s.pbc.reshape(1, 3).clone(),
        )
        for s in systems
    ]
    batch = Batch.from_data_list(data, device="cpu")
    wrapper = ChiToolkitModel(potential)
    with torch.no_grad():
        out = wrapper(batch)
    ref = potential.predict(_mapping(systems), EFS)
    assert set(out) == set(EFS)
    for k in EFS:
        assert torch.equal(out[k].to(ref[k].dtype), ref[k]), k
    assert wrapper.direct_derivative_keys() == {"forces", "stress"}


def test_nonfinite_inputs_raise_in_the_front_ends(potential):
    pytest.importorskip("nvalchemi")
    from nvalchemi.data import AtomicData, Batch

    from chi.inference.toolkit import ChiToolkitModel

    bad = _crystal()
    bad.positions[2, 0] = float("nan")
    with pytest.raises(ValueError, match="system 0 has a non-finite position"):
        _mapping([bad])
    cell = _crystal()
    cell.cell[1, 1] = float("inf")
    with pytest.raises(ValueError, match="system 1 has a non-finite cell"):
        _mapping([_crystal(), cell])
    data = AtomicData(positions=bad.positions.clone(), atomic_numbers=bad.atomic_numbers.long(), cell=bad.cell.reshape(1, 3, 3).clone(),
                      pbc=bad.pbc.reshape(1, 3).clone())  # fmt: skip
    batch = Batch.from_data_list([data], device="cpu")
    with torch.no_grad(), pytest.raises(ValueError, match="non-finite positions or cell"):
        ChiToolkitModel(potential, check_finite=True)(batch)


def test_the_model_package_does_not_check_a_nonfinite_position(potential):
    """Today's behaviour of the model package with a NaN position on the torch path: no error, finite energy and forces (not the clean
    structure's), non-finite stress. The front ends above refuse such inputs. This pins the current package version's behaviour and is
    expected to change when the package checks its inputs."""
    clean, bad = _mapping([_crystal()]), _mapping([_crystal()])
    bad["positions"][2, 0] = float("nan")
    ref, out = potential.predict(clean, EFS), potential.predict(bad, EFS)  # no error raised
    assert bool(torch.isfinite(out["energy"]).all()) and bool(torch.isfinite(out["forces"]).all())
    assert not bool(torch.isfinite(out["stress"]).all())
    assert not torch.equal(out["energy"], ref["energy"])


# --------------------------------------------------------------------------------------------- 5. presets and precision class
def test_select_preset_switches_the_served_head():
    pot = ChiPotential(_model(preset="preset_a"), backend="torch")
    mapping = _mapping([_crystal()])
    ea = pot.predict(mapping, EFS)["energy"].clone()
    pot.select_preset("preset_b")
    assert pot.model.served_preset == "preset_b"
    eb = pot.predict(mapping, EFS)["energy"]
    assert not torch.equal(ea, eb)
    ref_b = ChiPotential(_model(preset="preset_b"), backend="torch").predict(mapping, EFS)["energy"]
    assert torch.equal(eb, ref_b)
    with pytest.raises(ValueError, match="unknown preset"):
        pot.select_preset("no_such_preset")
    assert pot.model.served_preset == "preset_b"


def test_with_precision_keeps_weights_and_preset():
    base = _model(preset="preset_b")
    assert with_precision(base, False) is base
    hp = with_precision(base, True)
    assert hp is not base and hp.serving.high_precision and not base.serving.high_precision
    assert hp.served_preset == "preset_b" == base.served_preset
    a, b = base.state_dict(), hp.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert ChiPotential(hp, backend="torch").high_precision


def test_with_serving_dense_periodic_keeps_weights_preset_and_class():
    base = with_precision(_model(preset="preset_b"), True)
    assert with_serving(base) is base and with_serving(base, dense_periodic=base.serving.dense_periodic) is base
    img = with_serving(base, dense_periodic="image_sum")
    assert img is not base and img.serving.dense_periodic == "image_sum" and base.serving.dense_periodic != "image_sum"
    assert img.serving.high_precision and img.served_preset == "preset_b"
    a, b = base.state_dict(), img.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert ChiPotential(img, backend="torch").dense_periodic == "image_sum"
    assert with_serving(img, dense_periodic="plain").serving.dense_periodic == "plain"
    with pytest.raises(ValueError, match="dense_periodic"):
        with_serving(base, dense_periodic="images")


# --------------------------------------------------------------------------------------------- 6. finite differences
# The served energy is float64, but the per-atom energies are fp32 network outputs: between geometries 1e-4 A apart it jitters by
# ~2-3e-6 eV on this tiny model (CPU, high-precision class; measured: |F + dE/dx| x 2h stays at 2.3-3.2e-6 eV for h = 1e-3 .. 3e-5,
# the error growing as 1/h). A central FD therefore resolves the force only to ~jitter / (2h). The checks run at h = 3e-3 A (forces)
# and a 1e-3 strain (stress) and bound the error in ENERGY units, |FD - F| x 2h <= 1e-5 eV (jitter + truncation), which a wrong
# force or stress (sign, factor, missing term) exceeds by orders of magnitude.
ENERGY_JITTER_BOUND = 1e-5  # eV


@pytest.fixture(scope="module")
def hp_potential() -> ChiPotential:
    return ChiPotential(with_precision(_model(), True), backend="torch")


def _energy(pot, system) -> float:
    return float(pot.predict(_mapping([system]), ("energy",))["energy"].reshape(-1)[0])


@pytest.mark.parametrize("which", ["molecule", "crystal"])
def test_forces_are_minus_the_energy_gradient(hp_potential, which):
    system = _molecule() if which == "molecule" else _crystal()
    forces = hp_potential.predict(_mapping([system]), ("energy", "forces"))["forces"].double()
    h = 3e-3
    worst = 0.0
    for atom in range(2):
        for ax in range(3):
            plus, minus = system.positions.clone(), system.positions.clone()
            plus[atom, ax] += h
            minus[atom, ax] -= h
            step = float(plus[atom, ax]) - float(minus[atom, ax])  # the fp32 step actually taken
            de = _energy(hp_potential, SystemInput(**{**system.__dict__, "positions": plus})) - _energy(
                hp_potential, SystemInput(**{**system.__dict__, "positions": minus})
            )
            worst = max(worst, abs(-de / step - float(forces[atom, ax])) * step)
    scale = float(forces[:2].abs().max())
    print(f"FD_FORCES {which}: max |F + dE/dx| x 2h {worst:.3e} eV, max |F| {scale:.3e} eV/A")
    assert scale > 1e-3
    assert worst <= ENERGY_JITTER_BOUND


def test_stress_is_the_strain_derivative(hp_potential):
    cry = _crystal()
    stress = hp_potential.predict(_mapping([cry]), EFS)["stress"].reshape(3, 3).double()
    volume = abs(float(torch.det(cry.cell.double())))
    h = 1e-3
    fd = torch.zeros(3, 3, dtype=torch.float64)
    for i in range(3):
        for j in range(i, 3):
            e = torch.zeros(3, 3, dtype=torch.float64)
            e[i, j] = e[j, i] = h if i == j else h / 2.0  # symmetric strain: dE/dh = V s_ij for the symmetric stress
            de = _energy(hp_potential, _crystal(e)) - _energy(hp_potential, _crystal(-e))
            fd[i, j] = fd[j, i] = de / (2.0 * h * volume)
    sym = 0.5 * (stress + stress.T)
    worst = float((sym - fd).abs().max()) * 2.0 * h * volume  # in energy units, as the force check
    scale = float(sym.abs().max())
    print(f"FD_STRESS: max |S - dE/deps / V| x 2h V {worst:.3e} eV, max |S| {scale:.3e} eV/A^3")
    assert scale > 1e-5
    assert worst <= ENERGY_JITTER_BOUND


@pytest.mark.parametrize("periodic", [False, True])
def test_fp64_network_forces_are_exactly_minus_the_energy_gradient(periodic):
    """The decisive form of the FD check: the tiny gradient network upcast to fp64 (a TEST model; the serving mapping is fp32 by
    contract, so this runs the network directly). Measured: |F + dE/dx| 1.3e-8 at h = 1e-4 and ~1e-10 at 1e-5 (h^2 convergence), so
    the ~2e-6 eV jitter of the served fp32 path above comes from fp32 numerics, not from the force / energy pairing."""
    from tests.finetune._tiny import synthetic_batch

    torch.set_default_dtype(torch.float64)  # the network's own fresh tensors (image lists, embeddings) in fp64 too
    try:
        # positions drawn in fp64 (seed 3): atoms 0 / 1 have neighbours inside the cutoff, so they carry a force
        pos0 = synthetic_batch(0, "ds_a", sizes=(5,), seed=3).pos
        _fp64_network_fd(synthetic_batch, periodic, pos0)
    finally:
        torch.set_default_dtype(torch.float32)


def _fp64_network_fd(synthetic_batch, periodic, pos0):
    net = tiny_network(_config(), seed=0).double().eval()
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in net.parameters():
            if p.is_floating_point():
                p.add_(0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))

    def batch_at(pos):
        b = synthetic_batch(0, "ds_a", sizes=(5,), seed=3)
        b.pos = pos.clone()
        if periodic:
            b.cell = (torch.eye(3, dtype=torch.float64) * 9.0).reshape(1, 3, 3)
            b.pbc = torch.ones(1, 3, dtype=torch.bool)
        else:
            b.cell = b.cell.double()
        return b

    def energy(pos):
        return float(net.predict(batch_at(pos))["pa_energy"]["energy"].sum())

    out = net.predict(batch_at(pos0))
    assert out["pa_energy"]["energy"].dtype == torch.float64
    forces = out["pa_forces"]["forces"].reshape(-1, 3)[:16].detach()
    h = 1e-4
    worst = 0.0
    for a in range(2):
        for c in range(3):
            p, m = pos0.clone(), pos0.clone()
            p[0, a, c] += h
            m[0, a, c] -= h
            worst = max(worst, abs(-(energy(p) - energy(m)) / (2 * h) - float(forces[a, c])))
    assert float(forces[:2].abs().max()) > 1e-2
    assert worst <= 1e-6


# --------------------------------------------------------------------------------------------- 7. the backend choice
def test_backend_torch_serves_on_cpu(model):
    pot = ChiPotential(model, backend="torch")
    assert pot.backend == "torch"
    out = pot.predict(_mapping([_molecule()]), ("energy", "forces"))
    assert torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all()


def test_backend_cute_refuses_a_cpu_model(model):
    with pytest.raises(ValueError, match="backend='cute' requires a CUDA device"):
        ChiPotential(model)
    with pytest.raises(ValueError, match="backend='cute' requires a CUDA device"):
        ChiPotential(model, backend="cute")


@pytest.mark.parametrize("bad", ["optimized", "", "CUTE", None])
def test_unknown_backend_raises(model, bad):
    with pytest.raises(ValueError, match="'cute' or 'torch'"):
        ChiPotential(model, backend=bad)


def test_the_old_optimized_keyword_is_gone(model):
    with pytest.raises(TypeError, match="optimized"):
        ChiPotential(model, optimized=False)


# --------------------------------------------------------------------------------------------- 8. one spin convention
def test_a_doublet_is_the_same_mapping_on_all_three_routes(potential):
    pytest.importorskip("nvalchemi")
    from nvalchemi.data import AtomicData, Batch

    from chi.inference.toolkit import batch_to_mapping

    mol = _molecule()
    atoms = _atoms(mol)
    atoms.info["spin"] = 2
    via_ase = _mapping([atoms_to_system(atoms)])
    via_input = _mapping([SystemInput(**{**mol.__dict__, "multiplicity": 2})])
    data = AtomicData(
        positions=mol.positions.clone(),
        atomic_numbers=mol.atomic_numbers.long(),
        cell=mol.cell.reshape(1, 3, 3).clone(),
        pbc=mol.pbc.reshape(1, 3).clone(),
        spin=torch.tensor([[2.0]]),
    )
    via_toolkit = batch_to_mapping(Batch.from_data_list([data], device="cpu"), torch.device("cpu"))
    for m in (via_ase, via_input, via_toolkit):
        assert m["spin"].tolist() == [1] and m["spin"].dtype == torch.int32
    for k in via_input:
        assert torch.equal(via_ase[k], via_input[k]) and torch.equal(via_toolkit[k], via_input[k]), k
    assert _mapping([mol])["spin"].tolist() == [0]  # the default multiplicity 1 is the model's singlet


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_systeminput_multiplicity_must_be_an_integer_of_at_least_one(bad):
    mol = _molecule()
    with pytest.raises(ValueError, match="multiplicity"):
        SystemInput(**{**mol.__dict__, "multiplicity": bad})


def test_the_old_spin_field_is_gone():
    mol = _molecule()
    with pytest.raises(TypeError, match="spin"):
        SystemInput(**{**mol.__dict__, "spin": 1})


def _format1_model() -> ChiModel:
    """The same two-slot network without presets (a format-1 file: a from-scratch / student export)."""
    cfg = tiny_config(
        {
            "grad_stack": {
                "kind": "stacked_gradient_energy_force_stress",
                "slots": [_slot("pa", "ds_a"), _slot("pb", "ds_b")],
            }
        },
        DATASETS,
        dataset_embedding_groups={"ds_a": "ds_a", "ds_b": "ds_b"},
    )
    model = ChiModel(cfg, serving=ChiServing(high_precision=False), device="cpu")
    model.potential.load_state_dict(tiny_network(cfg, seed=0).state_dict())
    return model.eval()


def test_a_file_without_presets_needs_a_dataset_and_dataset_sets_the_default():
    from nvalchemi_models.models.chi._presets import PresetError

    model = _format1_model()
    mapping = systems_to_mapping([_molecule()], DATASETS, "cpu")
    with pytest.raises(PresetError, match=r"no presets and serves 2 datasets \(ds_a, ds_b\)"):
        ChiPotential(model, backend="torch").predict(mapping, EFS)
    import dataclasses

    named = systems_to_mapping([dataclasses.replace(_molecule(), dataset="ds_b")], DATASETS, "cpu")
    want = ChiPotential(model, backend="torch").predict(named, EFS)["energy"]
    got = ChiPotential(model, backend="torch", dataset="ds_b").predict(mapping, EFS)["energy"]
    assert torch.equal(got, want)
    with pytest.raises(ValueError, match="unknown dataset 'ds_z'"):
        ChiPotential(model, backend="torch", dataset="ds_z")
