# SPDX-License-Identifier: Apache-2.0
"""The trainer's door to the model package's direct-head step graph (CUDA graphs of the compiled train step).

The package's ``DirectStepCudaGraph`` route keeps its state on the network (``model.potential``), while the trainer holds the
training module, possibly wrapped by DDP. These wrappers find the network and call the public step-graph functions. A network
without the route (gradient heads, CPU, route off) runs the plain train step: :func:`prepare` returns the step it is given.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

from nvalchemi_models.models.chi.training import (
    begin_shared_step,
    direct_step_graph_stats_line,
    disable_direct_step_graph,
    prepare_direct_step_graph,
    recover_direct_step_graph,
    shutdown_direct_step_graph,
)

from chi.trainers.shared.distributed import unwrap_module


__all__ = [
    "begin_shared_step",
    "disable",
    "has_step_graph",
    "prepare",
    "recover",
    "shutdown",
    "stats_line",
    "train_step_of",
]

_STEPS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _potential(model: Any) -> Any:
    """The network behind a (DDP-wrapped) training module."""
    inner = unwrap_module(model)
    return getattr(inner, "potential", inner)


def has_step_graph(model: Any) -> bool:
    """True when the ``DirectStepCudaGraph`` route is applied to the model's network."""
    return getattr(_potential(model), "direct_step_graph", None) is not None


def train_step_of(model: Any) -> Callable:
    """The train step ``batch -> model(batch, mode="train")`` of ``model``, ONE function object per model: the package keys its
    compiled steps by the function, so a fresh closure per step would recompile every step."""
    step = _STEPS.get(model)
    if step is None:

        def step(batch):
            return model(batch, mode="train")

        _STEPS[model] = step
    return step


def prepare(model: Any, train_step: Callable, batch: Any, *, training: bool = True) -> Callable:
    """The function to run this step with: the compiled (graphed when the guards allow) step, or ``train_step`` itself without the
    route."""
    if not has_step_graph(model):
        return train_step
    return prepare_direct_step_graph(_potential(model), train_step, batch, training=training)


def recover(model: Any, exc: BaseException) -> bool:
    """A graph recording failure: switch the graphs off so the step reruns plain. False = not such a failure (re-raise)."""
    if not has_step_graph(model):
        return False
    return bool(recover_direct_step_graph(_potential(model), exc))


def disable(model: Any, reason: str) -> None:
    """Switch the graphs off (gradient accumulation keeps ``.grad`` across microbatches)."""
    if has_step_graph(model):
        disable_direct_step_graph(_potential(model), reason)


def shutdown(model: Any) -> None:
    """End of training: release the graph pools collectively on every rank (call on all ranks, also without the route)."""
    shutdown_direct_step_graph(_potential(model))


def stats_line(model: Any) -> str | None:
    """The log line of the graphed-step fraction, or ``None`` without the route."""
    return direct_step_graph_stats_line(_potential(model)) if has_step_graph(model) else None
