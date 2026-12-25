# SPDX-License-Identifier: Apache-2.0
"""On-policy distillation on a tiny conservative student and a stub teacher (CPU): the settings, the structures, the propagator (the
student's own weights, forces = -dE/dx in the flat atom order) and one full generate / label / train cycle of the toolkit segment loop."""

from __future__ import annotations

import math

import pytest
import torch
from nvalchemi.data import Batch
from nvalchemi.models.base import BaseModelMixin, ModelConfig
from omegaconf import OmegaConf

from chi.distill.distill import _tensor_batch
from chi.distill.on_policy import (
    BitsTeacher,
    OnPolicyConfigError,
    SegmentProgress,
    StudentPropagator,
    parse_on_policy,
    reference_spec,
    water_boxes,
    water_droplets,
)
from tests.conftest import make_tiny_gradient_heads, make_tiny_train_model, set_seed


def _student():
    set_seed(0)
    model = make_tiny_train_model(heads=make_tiny_gradient_heads(), direct_forces=False)
    return model.eval()


def _droplets(sizes=(2, 3), dataset_id=0):
    return water_droplets(len(sizes), list(sizes), seed=3, dataset_id=dataset_id, temperature=300.0)


class _StubTeacher(torch.nn.Module, BaseModelMixin):
    """E = sum of squared coordinates / 2 per system, F = -x: a direct-force toolkit model."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            neighbor_config=None,
        )

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data, **kwargs):
        return data

    def forward(self, data, **kwargs):
        x = data.positions
        e = torch.full((data.num_graphs, 1), 1234.5678901234567, dtype=torch.float64).scatter_add_(
            0, data.batch_idx.unsqueeze(-1), (0.5 * (x * x).sum(-1, keepdim=True)).double()
        )
        return self.adapt_output({"energy": e, "forces": -x}, data)


# ---------------------------------------------------------------------------------------------------------------- settings
def test_settings_defaults_and_unknown_keys():
    s = parse_on_policy(OmegaConf.create({"generation_steps": 5, "structures": {"count": 2}}))
    assert s.generation_steps == 5 and s.structures["count"] == 2 and s.structures["kind"] == "water_droplets"
    assert s.reference["count"] == 16
    with pytest.raises(OnPolicyConfigError, match="unknown keys"):
        parse_on_policy({"generation_step": 5})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("generation_steps", 0),
        ("replay_ratio", 0.0),
        ("replay_ratio", 1.5),
        ("temperature", -1.0),
        ("multiplicity", 0),
        ("structures", {"kind": "lattice"}),
        ("structures", {"kind": "file"}),
        ("structures", {"kind": "slab"}),
    ],
)
def test_settings_refusals(key, value):
    with pytest.raises(OnPolicyConfigError):
        parse_on_policy({key: value})


def test_water_droplets_are_isolated_neutral_singlets_with_zero_momentum():
    out = _droplets((2, 3), dataset_id=0)
    assert [len(d.atomic_numbers) for d in out] == [6, 9]
    for d in out:
        assert int(d.atomic_numbers[0]) == 8 and not bool(d.atomic_numbers.eq(0).any())
        assert float(d.spin) == 1.0 and float(d.charge) == 0.0
        p = (d.velocities * d.atomic_masses[:, None]).sum(0)
        assert float(p.abs().max()) < 1e-4
    batch = Batch.from_data_list(out)
    assert batch.dataset_id.reshape(-1).tolist() == [0, 0]


def test_reference_spec_keeps_the_structures_keys_that_the_reference_leaves_null():
    s = parse_on_policy(
        {
            "structures": {"kind": "file", "path": "a.xyz", "count": 2},
            "reference": {"count": 4, "kind": None, "path": "b.xyz"},
        }
    )
    spec = reference_spec(s)
    assert spec["kind"] == "file" and spec["path"] == "b.xyz" and spec["count"] == 4


def test_counts_must_divide_by_the_number_of_ranks():
    parse_on_policy({"structures": {"count": 8}, "reference": {"count": 8}}, world_size=4)
    with pytest.raises(OnPolicyConfigError, match="multiple of the number of ranks"):
        parse_on_policy({"structures": {"count": 6}}, world_size=4)
    with pytest.raises(OnPolicyConfigError, match="reference.count"):
        parse_on_policy({"structures": {"count": 8}, "reference": {"count": 6}}, world_size=4)
    parse_on_policy({"structures": {"count": 8}, "reference": {"count": 6}, "replay_ratio": 1.0}, world_size=4)


def test_water_boxes_are_periodic_at_the_requested_density():
    boxes = water_boxes(2, [8, 27], seed=1, dataset_id=0, temperature=300.0, density=0.997)
    for d, n in zip(boxes, (8, 27)):
        assert bool(d.pbc.all()) and len(d.atomic_numbers) == 3 * n
        length = float(d.cell[0, 0, 0])
        mass = 18.01528 * n / 0.6022140857  # amu -> g/cm3 with A^3
        assert mass / length**3 == pytest.approx(0.997, rel=1e-4)
        assert float(d.positions.min()) > -2.0 and float(d.positions.max()) < length + 2.0


# ------------------------------------------------------------------------------------------------------------- propagator
def test_propagator_serves_the_student_itself_not_a_copy():
    student = _student()
    prop = StudentPropagator(student)
    assert prop.student is student
    assert any(m is student for m in prop.modules())
    own = {id(p) for p in student.parameters()}
    assert {id(p) for p in prop.parameters()} == own  # no parameter of its own, none copied


def test_propagator_uses_the_current_training_weights():
    """The weights used for generation are the training weights at the moment of the call: an optimizer-style in-place update shows."""
    student = _student()
    prop = StudentPropagator(student)
    batch = Batch.from_data_list(_droplets())
    with torch.no_grad():
        before = prop(batch)["energy"].clone()
    assert torch.isfinite(before).all()
    with torch.no_grad():
        for p in student.parameters():
            if p.dim() > 1:
                p.add_(0.05 * torch.randn_like(p))
    after = prop(batch)["energy"]
    assert not torch.allclose(before, after)
    # the same energies as the student's own forward on the same batch (not a snapshot)
    packed = student.adapt_input(_tensor_batch(batch))
    out = student.potential.predict(packed)
    own = out["energy"]["energy"][: batch.num_graphs].reshape(-1, 1).double()
    torch.testing.assert_close(after, own)


def _boxes():
    return water_boxes(2, [8, 12], seed=3, dataset_id=0, temperature=300.0)


def test_per_system_propagation_equals_one_call():
    student = _student()
    batch = Batch.from_data_list(_boxes())
    whole = StudentPropagator(student)(batch)
    split = StudentPropagator(student, per_system=True)(batch)
    torch.testing.assert_close(whole["energy"], split["energy"])
    torch.testing.assert_close(whole["forces"], split["forces"])


@pytest.mark.parametrize("make", [lambda: _droplets((2, 3)), _boxes], ids=["droplets", "periodic_boxes"])
def test_propagator_forces_are_minus_the_energy_gradient_in_flat_atom_order(make):
    student = _student()
    prop = StudentPropagator(student)
    n_atoms = sum(len(d.atomic_numbers) for d in make())  # two systems of different sizes: the flat order is tested
    f = prop(Batch.from_data_list(make()))["forces"]
    assert f.shape == (n_atoms, 3) and torch.isfinite(f).all()
    h = 1e-3
    for atom in (0, 4, 7, n_atoms - 1):
        for axis in (0, 2):
            es = []
            for sign in (+1.0, -1.0):
                b = Batch.from_data_list(make())
                b.positions[atom, axis] += sign * h
                es.append(float(prop(b)["energy"].sum()))
            fd = -(es[0] - es[1]) / (2 * h)
            assert float(f[atom, axis]) == pytest.approx(fd, rel=0.1, abs=2e-3)


def test_propagator_refuses_a_direct_force_student():
    set_seed(0)
    direct = make_tiny_train_model().eval()
    with pytest.raises(OnPolicyConfigError, match="CONSERVATIVE"):
        StudentPropagator(direct)


def test_propagator_refuses_an_unowned_dataset():
    student = _student()
    prop = StudentPropagator(student)
    batch = Batch.from_data_list(_droplets((2,), dataset_id=0))
    batch.dataset_id = torch.tensor([[7]])
    with pytest.raises((OnPolicyConfigError, IndexError)):
        prop(batch)


def test_per_system_teacher_gives_the_same_labels_as_one_call():
    teacher = _StubTeacher()
    batch = Batch.from_data_list(water_boxes(3, [8, 12], seed=2, dataset_id=0, temperature=300.0))
    whole = BitsTeacher(teacher)(batch)
    split = BitsTeacher(teacher, per_system=True)(batch)
    assert torch.equal(whole["energy_bits"], split["energy_bits"])
    torch.testing.assert_close(whole["forces"], split["forces"])
    assert split["forces"].shape == (batch.positions.shape[0], 3)


def test_teacher_is_called_with_its_own_dataset_ids_and_the_batch_is_restored():
    seen = []

    class Spy(_StubTeacher):
        def forward(self, data, **kwargs):
            seen.append(data.dataset_id.reshape(-1).tolist())
            return super().forward(data, **kwargs)

    batch = Batch.from_data_list(_droplets((2, 3), dataset_id=1))
    out = BitsTeacher(Spy(), dataset_id_map=torch.tensor([0, 5, 2]))(batch)
    assert seen == [[5, 5]] and batch.dataset_id.reshape(-1).tolist() == [1, 1]
    assert out["energy_bits"].dtype == torch.int64
    with pytest.raises(OnPolicyConfigError, match="not a dataset of the teacher"):
        BitsTeacher(Spy(), dataset_id_map=torch.tensor([0, -1, 2]))(batch)


# ------------------------------------------------------------------------------------------------------------ one full cycle
@pytest.mark.parametrize("periodic", [False, True], ids=["droplets", "periodic_boxes"])
def test_one_segment_cycle_generates_labels_trains_and_uses_live_weights(periodic):
    from nvalchemi.data.datapipes import InMemoryDataset
    from nvalchemi.dynamics.integrators.nvt_langevin import NVTLangevin
    from nvalchemi.training import OptimizerConfig, TrainingStage
    from nvalchemi.training.distillation import (
        DistillationStrategy,
        InitialStructures,
        InProcessTeacherScorer,
        OnPolicyConfig,
        TeacherSignal,
    )

    from chi.distill.distill import distill_training_fn
    from chi.trainers.toolkit.losses import build_stacked_loss_fn
    from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly

    student = _student()
    student.train()
    prop = StudentPropagator(student)
    teacher = _StubTeacher()
    progress = SegmentProgress(parse_on_policy({}))
    prop.progress = progress
    scorer = InProcessTeacherScorer(
        BitsTeacher(teacher, progress=progress),
        ["energy", "forces", TeacherSignal("energy_bits", "energy_bits", "teacher_energy_bits", "system")],
    )
    seen: dict = {"labels": [], "weights": []}

    class Probe:
        frequency = 1
        stage = TrainingStage.BEFORE_FORWARD

        def __call__(self, ctx, stage):
            seen["weights"].append(float(next(iter(student.parameters())).detach().abs().sum()))

    init = Batch.from_data_list(
        water_boxes(4, [8, 12], seed=3, dataset_id=0, temperature=300.0) if periodic else _droplets((2, 3, 2, 3))
    )
    reference = None
    cfg = OnPolicyConfig(
        dynamics=NVTLangevin(prop, dt=0.5, temperature=300.0, friction=0.01, random_seed=3),
        teacher_scorer=scorer,
        initial_structures=InitialStructures(InMemoryDataset(in_memory_batch=init)),
        replay_ratio=1.0,
        training_steps_per_segment=2,
        batch_size=2,
        generation_steps=3,
        label_frequency=1,
        replay_capacity=64,
    )
    strategy = DistillationStrategy(
        models={"student": student, "teacher": teacher},
        optimizer_configs={
            "student": [
                OptimizerConfig(
                    optimizer_cls=AdamWDecayMatrixOnly,
                    optimizer_kwargs={"lr": 1e-3, "weight_decay": 0.0, "model": student},
                )
            ]
        },
        loss_fn=build_stacked_loss_fn(student),
        training_fn=distill_training_fn,
        teacher_signals=frozenset({"energy", "forces"}),
        label_missing=True,
        num_steps=4,
        on_policy=cfg,
        reference_dataset=reference,
        devices=[torch.device("cpu")],
        hooks=[Probe(), progress.hook()],
    )
    w0 = {k: v.detach().clone() for k, v in student.state_dict().items()}
    progress.strategy = strategy
    strategy.run()
    assert (
        progress.segment == 2 and progress.generation_calls >= 6 and progress.labelled > 0 and progress.nonfinite == 0
    )
    assert strategy.step_count == 4
    assert strategy.epoch_count == 2  # two segments: generate -> label -> train, twice
    buf = strategy.replay_buffer
    assert len(buf) > 0
    assert any(not torch.equal(w0[k], v) for k, v in student.state_dict().items())  # the student trained
    assert all(math.isfinite(w) for w in seen["weights"])

    # the label that reaches the loss is the teacher's float64 energy bit for bit (fp32 would round it)
    from chi.distill.distill import as_packer_input

    items = [buf.dataset[i][0] for i in range(min(3, len(buf)))]
    batch = Batch.from_data_list(items)
    packed = student.adapt_input(as_packer_input(batch), target_source_prefix="teacher_")
    group = next(h for h in student.potential.heads.values() if hasattr(h, "energy_tasks"))
    target = packed.targets[group.energy_tasks[0]].reshape(-1)[: len(items)]
    with torch.no_grad():
        exact = torch.cat([teacher(Batch.from_data_list([d]))["energy"].reshape(-1) for d in items])
    assert target.dtype == torch.float64
    assert torch.equal(target, exact)
    assert not torch.equal(exact.float().double(), exact)  # fp32 would differ on these systems


from tests.export import test_release_slot as _rs  # noqa: E402


release = _rs.release  # the tiny release fixture (three slots)


def test_the_on_policy_roots_resolve_against_a_generated_student(tmp_path, release):
    """The roots that extend the generated student config (outside the frozen routes table and test_every_root) compose, resolve and build for
    the toolkit trainer once ``write_student_root`` has written the student root from a release file."""
    import shutil

    from hydra import compose, initialize_config_dir

    from chi.config.runconfig import build_resolved_config, make_model_config, validate_trainer_knobs
    from chi.distill.student_root import write_student_root
    from tests.config import CONFIG_DIR, generated_roots

    roots = generated_roots()
    assert roots, "no root names the generated student config"
    configs = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, configs)
    info = write_student_root(release, "omol", str(tmp_path / "out"), configs=str(configs))
    with initialize_config_dir(config_dir=configs.as_posix(), version_base=None):
        for root in roots:
            raw = compose(
                config_name=root, overrides=["cluster.data_path_full=/data", f"cluster.run_dir={tmp_path}/run"]
            )
            cfg = build_resolved_config(raw, world_size=1)
            validate_trainer_knobs(cfg, "toolkit")
            make_model_config(cfg, trainer="toolkit")
            assert list(cfg.data.dataset_order) == list(info["datasets"]), root
            assert (
                "dataset" in cfg.training.distill.on_policy
                and cfg.training.distill.on_policy.structures.kind == "file"
            ), root
