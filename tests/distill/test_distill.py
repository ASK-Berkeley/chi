# SPDX-License-Identifier: Apache-2.0
"""Online hidden-state distillation (:mod:`chi.distill.distill`) on tiny CPU networks: the config, the loss, the projection on the
student's train module, the teacher provider (hidden states, dataset routing, a native checkpoint round trip) and the training_fn of
one and of two students."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from chi.distill.distill import (
    DISTILL_LOSS_TASK,
    ChiTeacherProvider,
    DistillConfig,
    DistillProjection,
    DistillTrainModel,
    ToolkitDistillation,
    attach_projection,
    distill_hidden_loss,
    distill_loss_tasks,
    select_packs,
)
from chi.distill.multi_student import ToolkitMultiStudent, iter_students
from chi.trainers.toolkit.losses import loss_prediction_key
from tests.finetune._tiny import (
    gradient_heads,
    slot,
    synthetic_batch,
    tiny_config,
    tiny_network,
    tiny_train_model,
)


def _hooks(**distill):
    return OmegaConf.create({"distill": {"enabled": True, "teacher_path": "/x", **distill}})


def _cfg(teacher_hidden: int = 96, **kw):
    heads = gradient_heads([slot("t", "ds")])
    return tiny_config(heads, ["ds"], **kw), tiny_config(heads, ["ds"], hidden_size=teacher_hidden)


def _batch():
    b = synthetic_batch(0, "ds", sizes=(5, 6, 4))
    b.targets.update({"t_energy": torch.zeros(b.num_samples), "t_forces": torch.zeros_like(b.pos)})
    return b


# ---------------------------------------------------------------------------------------------------------------- config
def test_config_parses_and_refuses_unknown_and_bad_values():
    cfg = DistillConfig.from_cfg(_hooks(coef=0.5, students=[{"name": "s1", "model": {"hidden_size": 32}}]))
    assert cfg.enabled and cfg.coef == 0.5 and cfg.students == (("s1", {"hidden_size": 32}),)
    with pytest.raises(ValueError, match="unknown keys"):
        DistillConfig.from_cfg(_hooks(teacher_route="eager"))
    with pytest.raises(ValueError, match="pack_fraction"):
        DistillConfig.from_cfg(_hooks(pack_fraction=0.0))
    with pytest.raises(ValueError, match="only"):
        DistillConfig.from_cfg(_hooks(students=[{"name": "s1", "model": {"max_num_elements": 3}}]))
    with pytest.raises(ValueError, match="teacher_prefetch"):
        DistillConfig.from_cfg(_hooks(teacher_targets="forces_stress", teacher_prefetch=True))
    assert not DistillConfig.from_cfg(None).enabled
    two = DistillConfig.from_cfg(_hooks(students=[{"name": "a"}, {"name": "b"}], teacher_targets="none"))
    assert distill_loss_tasks(two) == ("a/distill_hidden", "b/distill_hidden")


# -------------------------------------------------------------------------------------------------------------- the loss
def test_hidden_loss_is_one_for_the_mean_and_zero_for_a_perfect_match():
    g = torch.Generator().manual_seed(0)
    target = torch.randn(2, 8, 5, generator=g)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[1, 6:] = False
    mean = (target[mask]).mean(0)
    loss, cos, n = distill_hidden_loss(mean.expand_as(target).clone(), target, mask, kind="mse")
    assert abs(float(loss) - 1.0) < 1e-5 and int(n) == 14
    zero, cos1, _ = distill_hidden_loss(target.clone(), target, mask, kind="mse_cosine")
    assert float(zero) < 1e-6 and abs(float(cos1) - 1.0) < 1e-6
    for kind in ("mse_feat", "huber", "cosine"):
        assert float(distill_hidden_loss(target.clone(), target, mask, kind=kind)[0]) < 1e-6
    assert select_packs(4, 1.0, None, "cpu") is None
    m = select_packs(4, 0.5, torch.Generator().manual_seed(1), "cpu")
    assert int(m.sum()) == 2


@pytest.mark.parametrize("form", ["linear", "linear_bias", "mlp"])
def test_projection_forms(form):
    p = DistillProjection(4, 6, form=form, init="orthogonal")
    assert p(torch.randn(3, 4)).shape == (3, 6)
    assert {"weight"} <= set(p.state_dict())


# ------------------------------------------------------------------------------------------------- the student projection
def test_attach_projection_adds_distill_pred_and_keeps_the_native_key_layout():
    scfg, _ = _cfg()
    tm = tiny_train_model(scfg)
    before = set(tm.state_dict())
    same = attach_projection(tm, 96)
    assert same is tm and isinstance(tm, DistillTrainModel)
    assert set(tm.state_dict()) == before | {"distill_proj.weight"}
    out = tm(_batch(), mode="train")
    assert out["distill_pred"].shape[-1] == 96 and out["distill_pred"].shape[:2] == _batch().atom_mask.shape
    with pytest.raises(ValueError, match="already"):
        attach_projection(tm, 96)


# ----------------------------------------------------------------------------------------------------------- the teacher
def test_teacher_hidden_and_dataset_routing():
    _, tcfg = _cfg()
    teacher = ChiTeacherProvider(tiny_network(tcfg, seed=3).eval())
    assert teacher.hidden_size == 96
    b = _batch()
    out = teacher.get(b)
    assert out.hidden.shape == (*b.atom_mask.shape, 96) and not out.hidden.requires_grad
    teacher.check_compatible({"dataset_list": ["ds"]})
    with pytest.raises(ValueError, match="does not know"):
        teacher.check_compatible({"dataset_list": ["other"]})
    teacher.check_compatible({"dataset_list": ["a_new", "zz"]}, {"a_new": "ds", "zz": "ds"})
    view = teacher._teacher_view(synthetic_batch(1, "zz"))
    assert view.dataset_id.tolist() == [0, 0]


def test_teacher_from_a_native_checkpoint_matches_the_network(tmp_path):
    from nvalchemi_models.models.chi import ChiModel

    _, tcfg = _cfg()
    net = tiny_network(tcfg, seed=3).eval()
    served = ChiModel(tcfg, device="cpu")
    served.potential.load_state_dict(net.state_dict())
    path = tmp_path / "teacher.safetensors"
    served.save_checkpoint(path)
    teacher = ChiTeacherProvider.from_checkpoint(str(path), device="cpu", high_precision=True)
    for k, v in net.state_dict().items():
        assert torch.equal(teacher.model.state_dict()[k], v), k
    assert all(not p.requires_grad for p in teacher.model.parameters())
    assert teacher.get(_batch()).hidden.shape[-1] == 96


# ---------------------------------------------------------------------------------------------------------- the training_fn
def _distillation(teacher_net, **kw) -> ToolkitDistillation:
    cfg = DistillConfig.from_cfg(_hooks(**kw))
    return ToolkitDistillation(
        cfg=cfg, provider=ChiTeacherProvider(teacher_net), generator=torch.Generator().manual_seed(0)
    )


def test_training_fn_adds_the_hidden_loss_and_it_decreases():
    scfg, tcfg = _cfg()
    distill = _distillation(tiny_network(tcfg, seed=3).eval())
    student = attach_projection(tiny_train_model(scfg), distill.provider.hidden_size)
    fn = distill.training_fn()
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    batch = _batch()
    hidden = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        losses = fn(student, batch)
        assert loss_prediction_key(DISTILL_LOSS_TASK) in losses and loss_prediction_key("t_energy") in losses
        assert all(torch.isfinite(v) for v in losses.values())
        hidden.append(float(losses[loss_prediction_key(DISTILL_LOSS_TASK)]))
        sum(losses.values()).backward()
        opt.step()
    assert hidden[-1] < hidden[0], hidden


def test_two_students_share_one_teacher_output():
    _, tcfg = _cfg()
    distill = _distillation(
        tiny_network(tcfg, seed=3).eval(), students=[{"name": "a"}, {"name": "b", "model": {"hidden_size": 32}}]
    )
    heads = gradient_heads([slot("t", "ds")])
    students = {
        "a": attach_projection(tiny_train_model(tiny_config(heads, ["ds"]), seed=1), 96),
        "b": attach_projection(tiny_train_model(tiny_config(heads, ["ds"], hidden_size=32, head_dim=8), seed=2), 96),
    }
    composite = ToolkitMultiStudent(students)
    assert [n for n, _ in iter_students(composite)] == ["a", "b"]
    losses = distill.training_fn()(composite, _batch())
    for name in ("a", "b"):
        assert loss_prediction_key(f"{name}/{DISTILL_LOSS_TASK}") in losses
        assert loss_prediction_key(f"{name}/t_energy") in losses
    sum(losses.values()).backward()
    assert students["b"].distill_proj.weight.grad is not None
