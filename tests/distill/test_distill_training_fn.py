# SPDX-License-Identifier: Apache-2.0
"""Distillation plumbing on stand-in students and teachers (no network build): the training_fn contract (projection output required, ONE
teacher forward per batch for N students), the loss bridge, the teacher look-ahead, the teacher-target losses, the projection file, the
composite of several students (losses, metrics, validation zero fill) and the warm-start rule of a resumed run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from chi.config.runconfig import validate_trainer_knobs
from chi.distill.distill import (
    DISTILL_LOSS_TASK,
    TEACHER_FORCE_TASK,
    TEACHER_STRESS_TASK,
    DistillConfig,
    DistillProjection,
    TeacherLookahead,
    TeacherOutput,
    ToolkitDistillation,
    apply_student_shape,
    distill_loss_tasks,
    load_distill_proj,
    teacher_target_losses,
    teacher_target_tasks,
)
from chi.distill.multi_student import ToolkitMultiStudent, is_multi_student, iter_students
from chi.trainers.toolkit import metrics
from chi.trainers.toolkit.losses import build_stacked_loss_fn, loss_prediction_key, stacked_task_names
from chi.trainers.toolkit.main import effective_init_from_checkpoint
from chi.trainers.toolkit.training_fn import chi_validation_fn, set_validation_zero_losses


class _Provider:
    """A teacher stand-in: one fixed hidden-state tensor, a counter of the forwards."""

    def __init__(self, hidden):
        self.hidden = hidden
        self.calls = 0

    def get(self, batch):
        self.calls += 1
        return TeacherOutput(hidden=self.hidden)


class _Student(torch.nn.Module):
    """A stand-in student: ``forward(batch, mode)`` -> loss dict + ``distill_pred`` (+ what the composite proxies)."""

    _has_gradient_head = True
    _gradient_vjp_compile = False
    embedding_shapes = {"node_embeddings": (4,)}

    def __init__(self, hs=4, ht=6):
        super().__init__()
        self.lin = torch.nn.Linear(3, hs)
        self.distill_proj = DistillProjection(hs, ht)
        self.config = SimpleNamespace(hidden_size=hs, dataset_list=["a"])
        self.model_config = SimpleNamespace(outputs={"energy"})

    def adapt_input(self, data, **kwargs):
        return data

    def forward(self, batch, mode="train", tasks=None):
        h = self.lin(batch.pos)
        return {"loss": {"energy": h.pow(2).mean()}, "distill_pred": self.distill_proj(h), "node_reps": h}

    def no_weight_decay(self):
        return ["lin.bias"]


def _batch(p=2, n=5):
    return SimpleNamespace(pos=torch.randn(p, n, 3), atom_mask=torch.ones(p, n, dtype=torch.bool))


# ------------------------------------------------------------------------------------------------------------ training_fn
def test_training_fn_adds_the_hidden_loss_and_backprops_into_the_projection():
    torch.manual_seed(0)
    dist = ToolkitDistillation(
        cfg=DistillConfig(enabled=True, teacher_path="x", coef=7.0), provider=_Provider(torch.randn(2, 5, 6))
    )
    student = _Student()
    out = dist.training_fn()(student, _batch())
    assert set(out) == {loss_prediction_key("energy"), loss_prediction_key(DISTILL_LOSS_TASK)}
    sum(out.values()).backward()
    assert student.distill_proj.weight.grad is not None and student.distill_proj.weight.grad.abs().sum() > 0
    assert out[loss_prediction_key(DISTILL_LOSS_TASK)] > 0


def test_training_fn_requires_the_projection_output():
    class NoProjection(_Student):
        def forward(self, batch, mode="train", tasks=None):
            out = super().forward(batch, mode)
            out.pop("distill_pred")
            return out

    dist = ToolkitDistillation(
        cfg=DistillConfig(enabled=True, teacher_path="x"), provider=_Provider(torch.randn(2, 5, 6))
    )
    with pytest.raises(RuntimeError, match="distill_pred"):
        dist.training_fn()(NoProjection(), _batch())


def test_multi_student_training_fn_runs_one_teacher_forward_and_one_hidden_loss_per_student():
    provider = _Provider(torch.randn(2, 5, 6))
    cfg = DistillConfig(
        enabled=True, teacher_path="x", coef=3.0, students=(("small", {"hidden_size": 4}), ("mid", {"hidden_size": 8}))
    )
    dist = ToolkitDistillation(cfg=cfg, provider=provider)
    composite = ToolkitMultiStudent({"small": _Student(4), "mid": _Student(8)})
    out = dist.training_fn()(composite, _batch())
    assert provider.calls == 1  # ONE teacher forward feeds both students
    assert set(out) == {
        loss_prediction_key(task)
        for task in ("small/energy", "mid/energy", "small/distill_hidden", "mid/distill_hidden")
    }
    sum(out.values()).backward()
    assert composite.students["small"].distill_proj.weight.grad is not None
    assert composite.students["mid"].distill_proj.weight.grad is not None
    assert set(distill_loss_tasks(cfg)) == {"small/distill_hidden", "mid/distill_hidden"}
    assert distill_loss_tasks(DistillConfig(enabled=True, teacher_path="x")) == ("distill_hidden",)


def test_the_loss_function_carries_the_extra_component():
    class _Slot:
        energy_task, forces_task, stress_task = "e", None, None

    model = SimpleNamespace(heads={"h": SimpleNamespace(slot_specs=(_Slot(),))})
    assert stacked_task_names(model) == ("e",)
    fn = build_stacked_loss_fn(model, extra_tasks=(DISTILL_LOSS_TASK,))
    components = getattr(fn, "components", None)
    if components is not None:
        assert [c.task for c in components] == ["e", DISTILL_LOSS_TASK]


# --------------------------------------------------------------------------------------------------------- config and files
@pytest.mark.parametrize("trainer", ["toolkit", "mcore"])
def test_trainer_knob_validation_accepts_single_and_multi_student_distillation(trainer):
    for students in ([{"name": "a"}], [{"name": "a"}, {"name": "b"}]):
        run_cfg = OmegaConf.create({"training": {"hooks": {"distill": {"enabled": True, "students": students}}}})
        validate_trainer_knobs(run_cfg, trainer)


def _distill_cfg(**distill):
    return OmegaConf.create(
        {"training": {"hooks": {"distill": {"enabled": True, "students": [{"name": "a"}], **distill}}}}
    )


def test_megatron_trainer_refuses_teacher_targets_and_names_the_toolkit_trainer():
    with pytest.raises(ValueError, match=r"teacher_targets=forces_stress.*chi\.trainers\.toolkit\.main"):
        validate_trainer_knobs(_distill_cfg(teacher_targets="forces_stress"), "mcore")


@pytest.mark.parametrize(
    "trainer,distill",
    [
        ("mcore", {"teacher_targets": "none"}),
        ("mcore", {}),
        ("mcore", {"enabled": False, "teacher_targets": "forces_stress"}),
        ("toolkit", {"teacher_targets": "forces_stress"}),
    ],
)
def test_teacher_targets_pass_where_a_trainer_uses_them(trainer, distill):
    validate_trainer_knobs(_distill_cfg(**distill), trainer)


def test_apply_student_shape_overrides_the_model_block_of_a_single_student_only():
    run_cfg = OmegaConf.create({"model": {"hidden_size": 8, "num_hidden_layers": 2}})
    one = DistillConfig(enabled=True, teacher_path="x", students=(("large", {"hidden_size": 16}),))
    shaped = apply_student_shape(run_cfg, one)
    assert shaped.model.hidden_size == 16 and shaped.model.num_hidden_layers == 2
    assert run_cfg.model.hidden_size == 8  # the run config itself is not modified
    assert apply_student_shape(run_cfg, DistillConfig()) is run_cfg
    two = DistillConfig(enabled=True, teacher_path="x", students=(("a", {"hidden_size": 16}), ("b", {})))
    assert apply_student_shape(run_cfg, two) is run_cfg  # a multi-student run builds one config per student


def test_the_projection_loads_from_the_file_next_to_a_checkpoint(tmp_path):
    from safetensors.torch import save_file

    student = _Student()
    w = torch.randn_like(student.distill_proj.weight)
    save_file({"weight": w}, str(tmp_path / "distill_proj.safetensors"))
    assert load_distill_proj(student, str(tmp_path))  # the checkpoint directory
    assert torch.equal(student.distill_proj.weight.detach(), w)
    other = _Student()
    assert load_distill_proj(
        other, str(tmp_path / "model.safetensors")
    )  # a checkpoint file: its directory's projection
    assert torch.equal(other.distill_proj.weight.detach(), w)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not load_distill_proj(_Student(), str(empty))
    assert not load_distill_proj(torch.nn.Linear(2, 2), str(tmp_path))  # no projection on the model


def test_a_fresh_start_warm_start_is_ignored_on_resume():
    assert effective_init_from_checkpoint("/x/init/large", None) == "/x/init/large"
    assert effective_init_from_checkpoint("/x/init/large", "") == "/x/init/large"
    assert effective_init_from_checkpoint("/x/init/large", "/ckpt/run") is None  # resume: the checkpoint wins
    assert effective_init_from_checkpoint(None, "/ckpt/run") is None
    assert effective_init_from_checkpoint(None, None) is None


# ------------------------------------------------------------------------------------------------------------- the teacher
def test_lookahead_prefetches_the_next_batch_before_yielding_the_current_one():
    class Provider:
        def __init__(self):
            self.seen = []

        def prefetch(self, batch):
            self.seen.append(batch)

    class Batch:
        def __init__(self, i):
            self.i = i

        def to(self, device, non_blocking=False):
            return self

    provider = Provider()
    lookahead = TeacherLookahead([Batch(0), Batch(1), Batch(2)], provider, "cpu")
    seen = [(b.i, [x.i for x in provider.seen]) for b in lookahead]
    # every batch (the first too) is launched on the side stream before it is yielded
    assert seen == [(0, [0, 1]), (1, [0, 1, 2]), (2, [0, 1, 2])]
    assert len(lookahead) == 3


def test_teacher_target_losses():
    p, n, k, s = 2, 4, 3, 5
    f_stack = torch.zeros(p, n, k, 3)
    f_stack[:, :, 1] = 1.0  # only slot 1 owns: forces = (1, 1, 1)
    st_stack = torch.zeros(k, s, 6)
    st_stack[1] = 0.5
    out = {"__stacks__": {"h": SimpleNamespace(forces_stack=f_stack, stress_stack=st_stack)}}
    mask = torch.ones(p, n, dtype=torch.bool)
    mask[1, 3] = False
    batch = SimpleNamespace(atom_mask=mask, sample_id=torch.tensor([[0, 0, 0, 0], [1, 1, 1, -1]]))
    teacher = TeacherOutput(hidden=torch.zeros(p, n, 2), forces=torch.zeros(p, n, 3), stress=torch.zeros(s, 6))
    cfg = DistillConfig(
        enabled=True,
        teacher_path="x",
        teacher_targets="forces_stress",
        teacher_force_coef=2.0,
        teacher_stress_coef=4.0,
    )
    got = teacher_target_losses(out, batch, teacher, cfg)
    assert torch.isclose(got[loss_prediction_key(TEACHER_FORCE_TASK)], torch.tensor(2.0 * 3**0.5))
    # only the two samples that own a real atom count; the other three of the five carry no weight
    assert torch.isclose(got[loss_prediction_key(TEACHER_STRESS_TASK)], torch.tensor(4.0 * (6 * 0.25) ** 0.5))
    assert teacher_target_tasks(cfg) == (TEACHER_FORCE_TASK, TEACHER_STRESS_TASK)
    assert teacher_target_tasks(DistillConfig(enabled=True, teacher_path="x")) == ()
    with pytest.raises(RuntimeError, match="no forces"):
        teacher_target_losses(out, batch, TeacherOutput(hidden=torch.zeros(1)), cfg)
    with pytest.raises(RuntimeError, match="forces stack"):
        teacher_target_losses({}, batch, teacher, cfg)


# --------------------------------------------------------------------------------------------------------------- composite
def test_composite_forward_namespaces_losses_and_projections():
    composite = ToolkitMultiStudent({"small": _Student(4), "mid": _Student(8)})
    out = composite(_batch(), mode="train")
    assert set(out["loss"]) == {"small/energy", "mid/energy"}
    assert set(out["distill_pred"]) == {"small", "mid"} and set(out["students"]) == {"small", "mid"}
    assert composite.config.hidden_size == 4 and composite._has_gradient_head
    assert composite.no_weight_decay() == ["students.small.lin.bias", "students.mid.lin.bias"]
    names = {n for n, _ in composite.named_parameters()}
    assert names >= {"students.small.distill_proj.weight", "students.mid.lin.weight"}
    assert is_multi_student(composite) and [n for n, _ in iter_students(composite)] == ["small", "mid"]
    assert [n for n, _ in iter_students(_Student(4))] == [None]


def test_loss_names_and_the_metric_adapter_of_a_composite(monkeypatch):
    class _Slot:
        energy_task, forces_task, stress_task = "e", "f", None

    def student():
        s = _Student(4)
        s.heads = {"h": SimpleNamespace(slot_specs=(_Slot(),))}
        return s

    composite = ToolkitMultiStudent({"a": student(), "b": student()})
    assert stacked_task_names(composite) == ("a/e", "a/f", "b/e", "b/f")
    seen = []

    def fake(model, predictions, batch, **kwargs):
        seen.append(predictions["tag"])
        return {"ds/e_mae": torch.ones(2)}

    monkeypatch.setattr(metrics, "collect_default_metric_tensors", fake)
    got = metrics.collect_metric_tensors(composite, {"students": {"a": {"tag": "A"}, "b": {"tag": "B"}}}, None)
    assert set(got) == {"a/ds/e_mae", "b/ds/e_mae"} and seen == ["A", "B"]
    single = metrics.collect_metric_tensors(_Student(4), {"tag": "S"}, None)
    assert set(single) == {"ds/e_mae"} and seen[-1] == "S"


def test_validation_zero_fills_the_distillation_components():
    class Model:
        def __call__(self, batch, mode="train"):
            return {"loss": {"small/energy": torch.tensor(2.0)}}

    batch = SimpleNamespace(atom_mask=torch.ones(1, 1, dtype=torch.bool))
    set_validation_zero_losses(("small/distill_hidden",))
    try:
        out = chi_validation_fn(Model(), batch)
    finally:
        set_validation_zero_losses(())
    assert float(out[loss_prediction_key("small/distill_hidden")]) == 0.0
    assert float(out[loss_prediction_key("small/energy")]) == 2.0
    assert loss_prediction_key("small/distill_hidden") not in chi_validation_fn(Model(), batch)
