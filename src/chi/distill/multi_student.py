# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""N independent students in ONE toolkit model (multi-student distillation; the twin of the multi-student model of the multi-process trainer).

The toolkit's ``TrainingStrategy`` trains one ``nn.Module``; DDP, the optimizer, EMA and the checkpoint all key by parameter
name, so the composite keeps every student under ``students.<name>.`` and they share nothing but the batch (and the teacher
hidden states computed once per batch by the training_fn). ``forward`` runs each student's own ``forward(batch, mode=...)``
and returns::

    {"students": {name: that student's output}, "loss": {"<name>/<task>": scalar, ...},   # mode "train" / "eval"
     "distill_pred": {name: (P, N, H_teacher)}}                                           # students with a distill_proj

Everything the trainer reads off a single model (``_has_gradient_head``, ``_gradient_vjp_compile``,
``no_weight_decay``) is answered from the students; the students differ only in shape, so the first one speaks for all.
"""

from __future__ import annotations

from typing import Any

from nvalchemi.models.base import BaseModelMixin
from torch import nn


__all__ = ["ToolkitMultiStudent", "is_multi_student", "iter_students"]


class ToolkitMultiStudent(nn.Module, BaseModelMixin):
    """``students``: name -> :class:`~chi.trainers.toolkit.model.ChiTrainModel` (with its distillation projection when the run distils)."""

    def __init__(self, students: dict[str, nn.Module]) -> None:
        super().__init__()
        if len(students) < 1:
            raise ValueError("ToolkitMultiStudent needs at least one student")
        self.students = nn.ModuleDict(students)
        self._first_name = next(iter(students))
        # ``TrainingStrategy`` accepts only ``BaseModelMixin`` models: the composite answers the interface from the first student
        # (the students share the batch layout, the dataset namespace and the task grid; only their shape differs)
        self.model_config = self.first.model_config

    @property
    def first(self) -> nn.Module:
        return self.students[self._first_name]

    # -- what the trainer reads off "the model" -----------------------------------------------------------------------

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return self.first.embedding_shapes

    def adapt_input(self, data: Any, **kwargs: Any) -> Any:
        return self.first.adapt_input(data, **kwargs)

    def compute_embeddings(self, data: Any, **kwargs: Any) -> Any:
        return self.first.compute_embeddings(data, **kwargs)

    @property
    def config(self) -> Any:
        return self.first.config

    @property
    def dataset_list(self) -> list[str]:
        return list(self.first.config.dataset_list)

    @property
    def _has_gradient_head(self) -> bool:
        return bool(getattr(self.first, "_has_gradient_head", False))

    @property
    def _gradient_vjp_compile(self) -> bool:
        return bool(getattr(self.first, "_gradient_vjp_compile", False))

    def no_weight_decay(self) -> list[str]:
        out: list[str] = []
        for name, student in self.students.items():
            fn = getattr(student, "no_weight_decay", None)
            if fn is not None:
                out.extend(f"students.{name}.{n}" for n in fn())
        return out

    def parameter_counts(self) -> dict[str, int]:
        return {n: sum(p.numel() for p in s.parameters()) for n, s in self.students.items()}

    # -- forward ------------------------------------------------------------------------------------------------------

    def forward(self, batch: Any, mode: str = "inference", tasks: list | None = None) -> dict:
        if mode == "train":
            from nvalchemi_models.models.chi.training import begin_shared_step

            begin_shared_step()  # one cudagraph step across the students (they share the graph pool)
        outs: dict[str, Any] = {}
        losses: dict[str, Any] = {}
        preds: dict[str, Any] = {}
        for name, student in self.students.items():
            out = student(batch, mode=mode, tasks=tasks) if tasks is not None else student(batch, mode=mode)
            outs[name] = out
            if isinstance(out, dict):
                for task, value in (out.get("loss") or {}).items():
                    losses[f"{name}/{task}"] = value
                if out.get("distill_pred") is not None:
                    preds[name] = out["distill_pred"]
        merged: dict[str, Any] = {"students": outs}
        if losses:
            merged["loss"] = losses
        if preds:
            merged["distill_pred"] = preds
        return merged


def is_multi_student(model: Any) -> bool:
    """Whether ``model`` (possibly DDP / compile wrapped) is a :class:`ToolkitMultiStudent`."""
    inner = getattr(model, "module", model)
    inner = getattr(inner, "_orig_mod", inner)
    return isinstance(inner, ToolkitMultiStudent)


def iter_students(model: Any):
    """``(name, student)`` pairs of a composite; ``(None, model)`` for a single model."""
    inner = getattr(model, "module", model)
    inner = getattr(inner, "_orig_mod", inner)
    if isinstance(inner, ToolkitMultiStudent):
        yield from inner.students.items()
    else:
        yield None, model
