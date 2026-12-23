# SPDX-License-Identifier: Apache-2.0
"""Names in a training checkpoint: the ``potential.`` prefix, and the optimizer's group layout by parameter name.

A :class:`~chi.trainers.toolkit.model.ChiTrainModel` holds the network under ``potential``, so its parameter names read
``potential.<name>``; the loss coefficients sit beside it (``group_losses.*``). A checkpoint stores the network in the
native layout of a Chi model (``<name>``, no prefix) and the remaining tensors apart. Every name a checkpoint records
(the per-group parameter names, the adapter-only filter) is such a *checkpoint name*: :func:`checkpoint_name` strips the
prefix and leaves any other name alone.

The optimizer's param groups carry a *kind* under :data:`GROUP_KEY`, so a checkpoint's optimizer state describes its own
layout and a resume can migrate it by name when the live groups differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from chi.trainers.shared.param_groups import ENVELOPE, GROUP_KEY
from chi.trainers.toolkit.hooks._models import POTENTIAL_PREFIX, strip_potential_prefix
from chi.trainers.toolkit.optim import HEAD


__all__ = [
    "POTENTIAL_PREFIX",
    "checkpoint_name",
    "join_student_state",
    "join_train_state",
    "optimizer_groups_record",
    "optimizer_layout_tag",
    "split_student_state",
    "split_train_state",
    "student_potential_prefix",
]


def checkpoint_name(name: str) -> str:
    """``potential.<name>`` -> ``<name>``; any other name unchanged."""
    return strip_potential_prefix(name)


def split_train_state(state: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """A train model's state dict -> (the network's tensors by checkpoint name, every other tensor by its own name)."""
    potential: dict[str, torch.Tensor] = {}
    other: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith(POTENTIAL_PREFIX):
            potential[key[len(POTENTIAL_PREFIX) :]] = value
        else:
            other[key] = value
    return potential, other


def join_train_state(
    potential: Mapping[str, torch.Tensor], other: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The inverse of :func:`split_train_state`."""
    return {**{POTENTIAL_PREFIX + k: v for k, v in potential.items()}, **dict(other)}


def student_potential_prefix(name: str) -> str:
    """The state-dict prefix of student ``name``'s network inside a multi-student composite (``students.<name>.potential.``)."""
    return f"students.{name}.{POTENTIAL_PREFIX}"


def split_student_state(
    state: Mapping[str, torch.Tensor], names: Sequence[str]
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """A multi-student composite's state dict -> ({student name: that network's tensors by checkpoint name}, every other
    tensor by its own name)."""
    prefixes = {name: student_potential_prefix(name) for name in names}
    per_student: dict[str, dict[str, torch.Tensor]] = {name: {} for name in names}
    other: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for name, prefix in prefixes.items():
            if key.startswith(prefix):
                per_student[name][key[len(prefix) :]] = value
                break
        else:
            other[key] = value
    return per_student, other


def join_student_state(
    per_student: Mapping[str, Mapping[str, torch.Tensor]], other: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The inverse of :func:`split_student_state`."""
    joined = dict(other)
    for name, tensors in per_student.items():
        prefix = student_potential_prefix(name)
        joined.update({prefix + k: v for k, v in tensors.items()})
    return joined


def optimizer_layout_tag(kinds: Sequence[str]) -> str:
    """The checkpoint's ``optimizer_layout`` tag: ``"decay_nodecay_env"`` with an envelope group, ``"decay_nodecay_head"``
    with a head-lr group, else ``"decay2"`` (decay / no-decay only)."""
    if ENVELOPE in kinds:
        return "decay_nodecay_env"
    return "decay_nodecay_head" if HEAD in kinds else "decay2"


def optimizer_groups_record(opt: Any, model: torch.nn.Module) -> list[dict[str, Any]] | None:
    """``[{"kind", "names"}]`` per param group: the optimizer's layout, by checkpoint name.

    ``kind`` is the group's :data:`GROUP_KEY` tag (``None`` on an untagged optimizer). ``None`` when a param is not one of
    the model's named parameters (no name-based record possible).
    """
    names = {id(p): checkpoint_name(n) for n, p in model.named_parameters()}
    groups = []
    for g in opt.param_groups:
        if any(id(p) not in names for p in g["params"]):
            return None
        groups.append({"kind": g.get(GROUP_KEY), "names": [names[id(p)] for p in g["params"]]})
    return groups
