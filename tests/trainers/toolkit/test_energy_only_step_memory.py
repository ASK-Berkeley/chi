# SPDX-License-Identifier: Apache-2.0
"""A gradient-head training step leaves no autograd graph behind, force step or energy-only step (CPU, tiny model).

A gradient head builds its force / stress outputs with ``autograd.grad(..., create_graph=True)`` in training mode, so every step's
outputs hang a double-backward graph that pins the decoder activations until it is consumed by ``loss.backward()`` or dropped. A
batch with no finite force / stress target (an energy-only batch) must not change that: the force loss term stays connected to the
force graph (its mask is all False, the value is zero), so the backward consumes the graph, and nothing of the trainer keeps the
step's outputs alive into the next forward (two force graphs coexisting is the out-of-memory this guards).

The step is the trainer's own: ``make_capturing_training_fn`` with a ``TrainMetricsRecorder`` (the recorder's capture is the one
place a step's full output dict outlives the step), the toolkit's ``sum(losses)`` / ``backward`` / ``optimizer.step`` order.
"""

from __future__ import annotations

import dataclasses
import gc
import types

import pytest
import torch

from chi.trainers.toolkit.metrics import TrainMetricsRecorder
from chi.trainers.toolkit.training_fn import make_capturing_training_fn
from tests.finetune._tiny import gradient_heads, slot, synthetic_batch, tiny_config, tiny_train_model


_TASK = "t"
_DATASET = "ds_a"


def _live_graph_tensors() -> list[str]:
    """Every live ``torch.Tensor`` of the process that carries a ``grad_fn`` (a non-leaf of some autograd graph), described."""
    gc.collect()
    found: list[str] = []
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor) and obj.grad_fn is not None:
                found.append(f"{tuple(obj.shape)} {obj.dtype} <- {type(obj.grad_fn).__name__}")
        except Exception:  # an object mid-teardown: not a tensor of ours
            continue
    return found


_SKIP_WALK = (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)


def _attached_tensors_reachable_from(*roots: object) -> list[str]:
    """Tensors with a ``grad_fn`` reachable from ``roots`` through containers and instance state (``gc.get_referents``: dict, list,
    tuple, set, dataclass / module ``__dict__``, optimizer state), described. Classes, functions and modules are not walked."""
    seen: set[int] = set()
    stack = list(roots)
    found: list[str] = []
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, _SKIP_WALK):
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            if obj.grad_fn is not None:
                found.append(f"{tuple(obj.shape)} {obj.dtype} <- {type(obj.grad_fn).__name__}")
            continue
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            stack.extend(getattr(obj, f.name, None) for f in dataclasses.fields(obj))
        stack.extend(gc.get_referents(obj))
    return found


def _targets(batch, *, with_forces: bool) -> None:
    g = torch.Generator().manual_seed(7)
    s = batch.num_samples
    batch.targets.update(
        {
            f"{_TASK}_energy": torch.randn(s, generator=g),
            f"{_TASK}_forces": (
                0.1 * torch.randn(batch.pos.shape, generator=g)
                if with_forces
                else torch.full_like(batch.pos, float("nan"))  # energy-only: no finite force target in the whole batch
            ),
        }
    )


def _step(model, opt, recorder, fn, seed: int, *, with_forces: bool, expect_graph_before_backward: int) -> None:
    """One toolkit-order step: zero_grad, training_fn, ``sum`` of the loss terms, backward, optimizer step. Every step-local
    reference (the returned dict, the total) dies on return, as in ``TrainingStrategy._train_batch_with_optimizers``."""
    batch = synthetic_batch(0, _DATASET, seed=seed)
    _targets(batch, with_forces=with_forces)
    opt.zero_grad(set_to_none=True)
    losses = fn(model, batch)
    total = sum(losses.values())
    # the counter is live: the step's graph (and the force leg's double-backward graph) exists before the backward
    assert len(_live_graph_tensors()) > expect_graph_before_backward
    total.backward()
    opt.step()
    force_term = losses[f"loss/{_TASK}_forces"]
    # the loss dict of the step still carries its terms after the backward (the toolkit's local until it returns); the force term
    # is connected to the force graph, so the backward consumed (freed) it: a second backward through it must refuse
    if force_term.requires_grad:
        with pytest.raises(RuntimeError, match="second time|freed"):
            force_term.backward()


def _build():
    cfg = tiny_config(gradient_heads([slot(_TASK, _DATASET)]), [_DATASET])
    model = tiny_train_model(cfg, seed=0).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    recorder = TrainMetricsRecorder(model)
    return model, opt, recorder, make_capturing_training_fn(recorder)


@pytest.mark.parametrize("sequence", [(True, False, True), (False, False, True), (False, True, False)])
def test_no_autograd_graph_survives_a_step_force_or_energy_only(sequence):
    """``sequence`` = the ``with_forces`` flag of each step. After every step (backward + optimizer step, step locals dropped) no
    tensor with a ``grad_fn`` is alive beyond the baseline taken before the first step, and none is reachable from the model,
    the recorder, the optimizer or the capturing training_fn."""
    model, opt, recorder, fn = _build()
    baseline = len(_live_graph_tensors())
    for i, with_forces in enumerate(sequence):
        _step(model, opt, recorder, fn, seed=i + 1, with_forces=with_forces, expect_graph_before_backward=baseline)
        reachable = _attached_tensors_reachable_from(model, recorder, opt, fn)
        assert not reachable, (
            f"step {i} (forces={with_forces}): graph-attached tensors held by the trainer state: {reachable}"
        )
        alive = _live_graph_tensors()
        assert len(alive) <= baseline, (
            f"step {i} (forces={with_forces}): {len(alive) - baseline} extra autograd-graph tensors alive after the step "
            f"(a force graph retained into the next forward): {alive}"
        )
    assert recorder._last is not None  # the capture of the last step is what stayed, detached
