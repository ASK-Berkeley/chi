# SPDX-License-Identifier: Apache-2.0
"""``McoreChiModel`` on a tiny CPU network: the Megatron module of the toolkit trainer's ``ChiTrainModel``.

Checks that the module registers exactly the train model's parameters, runs its forward and losses unchanged, refuses the
dtype casts and input tensors Megatron's wrappers would apply, and strips the ``potential.`` prefix for the native
checkpoint view. ``parallel_state`` is not initialised here, so the data-parallel-only check returns early.
"""

from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")
pytest.importorskip("nvalchemi_models")

from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from nvalchemi_models.models.chi.training import ChiBatch  # noqa: E402

from chi.config.runconfig import make_model_config  # noqa: E402
from chi.trainers.mcore.model import NATIVE_PREFIX, McoreChiModel, native_state_dict  # noqa: E402
from chi.trainers.toolkit.model_build import build_train_model  # noqa: E402
from tests.config import resolve_tiny  # noqa: E402


CPU = torch.device("cpu")
SIZES = (7, 9)

# the tiny fixture on the torch reference kernels in fp32 (the list kernels need a GPU)
TINY = ["training.precision.policy=fp32", "model.routes.fused_list_attention=off", "model.routes.bf16_backbone=false"]


def _tasks(heads: dict) -> list[tuple[str, str]]:
    out = []
    for spec in heads.values():
        for slot in spec.get("slots", []):
            for key, kind in (("energy_task", "energy"), ("forces_task", "forces"), ("stress_task", "stress")):
                if slot.get(key):
                    out.append((slot[key], kind))
    return out


def _batch(run_cfg, seed: int = 0) -> ChiBatch:
    """One pack of two molecules with a target for every task of the heads."""
    tasks = _tasks(dict(make_model_config(run_cfg, trainer="mcore")["heads"]))
    name = list(run_cfg.data.dataset_order)[0]
    g = torch.Generator().manual_seed(seed)
    packs, atoms, samples = 1, 16, len(SIZES)
    zs = torch.zeros(packs, atoms, dtype=torch.long)
    pos = torch.zeros(packs, atoms, 3)
    mask = torch.zeros(packs, atoms, dtype=torch.bool)
    sid = torch.full((packs, atoms), -1, dtype=torch.long)
    off = 0
    for s, n in enumerate(SIZES):
        zs[0, off : off + n] = torch.randint(1, 9, (n,), generator=g)
        pos[0, off : off + n] = torch.rand(n, 3, generator=g) * 4.0
        mask[0, off : off + n] = True
        sid[0, off : off + n] = s
        off += n
    targets = {}
    for task, kind in tasks:
        if kind == "energy":
            targets[task] = torch.randn(samples, generator=g, dtype=torch.float64)
        elif kind == "forces":
            targets[task] = torch.randn(packs, atoms, 3, generator=g)
        else:
            targets[task] = torch.full((samples, 6), float("nan"))
    return ChiBatch(
        atomic_numbers=zs,
        pos=pos,
        atom_mask=mask,
        sample_id=sid,
        fixed=torch.zeros(packs, atoms, dtype=torch.long),
        batch=torch.zeros(packs, atoms, dtype=torch.long),
        natoms=torch.tensor(SIZES),
        sample_mask=torch.ones(samples, dtype=torch.bool),
        cell=torch.eye(3).repeat(samples, 1, 1),
        pbc=torch.zeros(samples, 3, dtype=torch.bool),
        charge=torch.zeros(samples),
        spin=torch.ones(samples),
        dataset_id=torch.zeros(samples, dtype=torch.long),
        targets=targets,
        num_packs=packs,
        num_samples=samples,
        meta={"dataset_name": [name] * samples},
    )


@pytest.fixture(scope="module")
def built():
    run_cfg = resolve_tiny(TINY)
    torch.manual_seed(0)
    train_model, _, _ = build_train_model(run_cfg, device=CPU)
    tcfg = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2, use_cpu_initialization=True)
    return McoreChiModel(tcfg, train_model), train_model, run_cfg


def test_parameter_names_equal_the_train_models(built):
    model, train_model, _ = built
    names = [n for n, _ in model.named_parameters()]
    assert names == [n for n, _ in train_model.named_parameters()]
    assert names and all(n.startswith(("potential.", "group_losses.")) for n in names)
    assert list(model.state_dict()) == list(train_model.state_dict())


def test_forward_losses_equal_the_train_models(built):
    model, train_model, run_cfg = built
    batch = _batch(run_cfg)
    got = model(batch)["loss"]
    want = train_model(batch, mode="train")["loss"]
    assert got and set(got) == set(want)
    for task in want:
        assert torch.equal(got[task], want[task]), task


def test_bfloat16_and_half_are_refused(built):
    model, _, _ = built
    with pytest.raises(RuntimeError):
        model.bfloat16()
    with pytest.raises(RuntimeError):
        model.half()


def test_native_state_dict_strips_the_prefix_and_drops_the_losses(built):
    model, _, _ = built
    state = model.state_dict()
    native = native_state_dict(state)
    assert native
    assert not any(k.startswith("group_losses.") for k in native)
    assert set(native) == {k[len(NATIVE_PREFIX) :] for k in state if k.startswith(NATIVE_PREFIX)}
    assert set(native) == set(model.potential.state_dict())
    assert any(k.startswith("group_losses.") for k in state)


def test_set_input_tensor_takes_none_only(built):
    model, _, _ = built
    model.set_input_tensor(None)
    model.set_input_tensor([None])
    with pytest.raises(RuntimeError):
        model.set_input_tensor(torch.zeros(1))


def test_apply_visits_every_submodule_once(built):
    """Megatron's data-parallel wrapper calls ``module.apply(fn)`` on the whole tree: every submodule is visited."""
    model = built[0]
    seen: list[int] = []
    assert model.apply(lambda m: seen.append(id(m))) is model
    assert set(seen) == {id(m) for m in model.modules()}


def test_compute_metrics_forwards_eval_group(built, monkeypatch):
    model, train_model, _ = built
    seen = {}

    def fake(task, predictions, batch, dataset_name=None, eval_group=None):
        seen.update(task=task, dataset_name=dataset_name, eval_group=eval_group)
        return {"ok": 1}

    monkeypatch.setattr(train_model, "compute_metrics", fake)
    out = model.compute_metrics("t", {}, None, dataset_name="ds", eval_group="grp")
    assert out == {"ok": 1}
    assert seen == {"task": "t", "dataset_name": "ds", "eval_group": "grp"}
