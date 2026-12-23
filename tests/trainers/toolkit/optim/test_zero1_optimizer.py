# SPDX-License-Identifier: Apache-2.0
"""``ZeRO1AdamWDecayMatrixOnly``: the same optimizer with its state partitioned.

Pinned here (the optimizer half; the checkpoint half is in ``tests/trainers/toolkit/hooks/test_zero1_checkpoint.py``):

* the decay split survives the wrapper (matrices decay, 1-D params and the model's exemptions do not);
* ``model`` never reaches ``ZeroRedundancyOptimizer``'s ``**defaults``: they are copied into ``param_groups``, and an
  ``nn.Module`` there would end up in every ``state_dict()`` and break the ``weights_only=True`` resume load;
* a step equals the unsharded optimizer's step, at world size 1 and at world size 2 (gloo, CPU), where each rank also
  holds only its own slice of the Adam moments.
"""

from __future__ import annotations

import tempfile

import pytest


torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from chi.trainers.toolkit.optim import AdamWDecayMatrixOnly, ZeRO1AdamWDecayMatrixOnly  # noqa: E402


pytestmark = pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()), reason="torch.distributed with gloo is unavailable"
)

WORLD = 2
_IDX = torch.tensor([0, 1, 2])


@pytest.fixture(scope="module")
def gloo_pg(tmp_path_factory):
    """A world-size-1 gloo group owned by this module."""
    if dist.is_initialized():
        yield
        return
    init_file = tmp_path_factory.mktemp("zero1_pg") / "pg"
    dist.init_process_group("gloo", init_method=f"file://{init_file}", world_size=1, rank=0)
    yield
    dist.destroy_process_group()


class _Tiny(torch.nn.Module):
    """A 2-D weight, a 1-D bias, and a 2-D weight the model exempts by name."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)  # weight 2-D (decays), bias 1-D (does not)
        self.embed = torch.nn.Embedding(3, 4)  # 2-D but exempted below
        self.scale = torch.nn.Parameter(torch.ones(1))  # 1-D

    def no_weight_decay(self):
        return ["embed.weight"]

    def forward(self, x):
        return self.lin(self.embed(x)).sum() + self.scale.sum()


def _groups(opt):
    """(#params, weight_decay) per group, in order."""
    return [(len(g["params"]), g["weight_decay"]) for g in opt.param_groups]


def _train(model, opt, steps):
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        model(_IDX).backward()
        opt.step()


def test_decay_split_matches_the_unsharded_optimizer(gloo_pg):
    torch.manual_seed(0)
    model = _Tiny()
    plain = AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model)
    zero = ZeRO1AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model)

    assert _groups(zero) == _groups(plain)
    # The intended split, not merely a self-consistent one: lin.weight decays; lin.bias, scale (1-D)
    # and embed.weight (exempted) do not.
    assert _groups(plain) == [(1, 0.1), (3, 0.0)]


def test_model_does_not_leak_into_param_groups(gloo_pg):
    model = _Tiny()
    zero = ZeRO1AdamWDecayMatrixOnly(model.parameters(), lr=1e-3, weight_decay=0.1, model=model)

    for group in zero.param_groups:
        for key, value in group.items():
            if key == "params":
                continue
            assert not isinstance(value, torch.nn.Module), f"param_groups[{key!r}] holds a Module"
    assert "model" not in zero.defaults


@pytest.mark.parametrize("bucket_view", [True, False])
def test_step_matches_the_unsharded_optimizer(gloo_pg, bucket_view):
    """At world size 1 the partition is trivial, so ZeRO is a pass-through: identical updates from identical grads."""
    torch.manual_seed(0)
    ref_model, zero_model = _Tiny(), _Tiny()
    zero_model.load_state_dict(ref_model.state_dict())

    ref = AdamWDecayMatrixOnly(ref_model.parameters(), lr=1e-2, weight_decay=0.1, model=ref_model)
    zero = ZeRO1AdamWDecayMatrixOnly(
        zero_model.parameters(),
        lr=1e-2,
        weight_decay=0.1,
        model=zero_model,
        parameters_as_bucket_view=bucket_view,
    )
    _train(ref_model, ref, 3)
    _train(zero_model, zero, 3)

    for (name, a), (_, b) in zip(ref_model.named_parameters(), zero_model.named_parameters(), strict=True):
        torch.testing.assert_close(a, b, msg=f"{name} diverged between plain and ZeRO-1 AdamW")


def _world2_worker(rank, init_file, bucket_view, results):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        torch.manual_seed(0)
        ref_model, zero_model = _Tiny(), _Tiny()
        zero_model.load_state_dict(ref_model.state_dict())
        ref = AdamWDecayMatrixOnly(ref_model.parameters(), lr=1e-2, weight_decay=0.1, model=ref_model)
        zero = ZeRO1AdamWDecayMatrixOnly(
            zero_model.parameters(),
            lr=1e-2,
            weight_decay=0.1,
            model=zero_model,
            parameters_as_bucket_view=bucket_view,
        )
        assert _groups(zero) == _groups(ref) == [(1, 0.1), (3, 0.0)]

        # Both ranks see the same batch, so the replicated gradients agree and the unsharded step is the reference.
        _train(ref_model, ref, 3)
        _train(zero_model, zero, 3)
        for (name, a), (_, b) in zip(ref_model.named_parameters(), zero_model.named_parameters(), strict=True):
            torch.testing.assert_close(a, b, msg=f"rank {rank}: {name} diverged between plain and ZeRO-1 AdamW")

        # State is partitioned: this rank holds moments only for the parameters it owns.
        owned = sorted(i for i, p in enumerate(zero_model.parameters()) if p in zero.optim.state)
        results[rank] = owned
        for p, st in zero.optim.state.items():
            assert {"exp_avg", "exp_avg_sq"} <= set(st), "an owned parameter lacks its Adam moments"
            assert st["exp_avg"].shape == p.shape
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("bucket_view", [True, False])
def test_world_2_step_matches_and_state_is_partitioned(tmp_path, bucket_view):
    init_file = tempfile.mktemp(dir=tmp_path)
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_world2_worker, args=(init_file, bucket_view, results), nprocs=WORLD, join=True)
        owned = [list(results[r]) for r in range(WORLD)]
    n_params = len(list(_Tiny().parameters()))
    assert all(owned), "a rank owns no optimizer state"
    assert sorted(i for ranks in owned for i in ranks) == list(range(n_params)), "ownership is not a partition"
