# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""N independent students in ONE Megatron model chunk (multi-student distillation).

Megatron sees one model: one DDP / distributed optimizer / checkpoint over the union of the students' parameters. The
students share nothing but the batch (and the teacher hidden states computed once per batch): ``forward`` returns
``{name: that student's forward output}``, parameters live under ``students.<name>.`` (state dict, optimizer, EMA, the
distributed checkpoint all key by it).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


__all__ = ["MultiStudentModel"]


class MultiStudentModel(nn.Module):
    """``students``: name -> :class:`~chi.trainers.mcore.model.McoreChiModel`."""

    def __init__(self, students: dict[str, nn.Module]) -> None:
        super().__init__()
        if not students:
            raise ValueError("MultiStudentModel needs at least one student")
        self.students = nn.ModuleDict(students)
        first = next(iter(students.values()))
        # what Megatron's wrappers (DDP / get_model_config) read from a model chunk
        self.config = first.config
        self.pre_process = True
        self.post_process = True
        self.share_embeddings_and_output_weights = False

    def forward(self, batch: Any) -> dict[str, Any]:
        out = {}
        for name, student in self.students.items():
            with torch.profiler.record_function(f"student_fwd_{name}"):  # host range for trace attribution
                out[name] = student(batch)
        return out

    def set_input_tensor(self, input_tensor: Any) -> None:
        for student in self.students.values():
            student.set_input_tensor(input_tensor)

    def bfloat16(self) -> MultiStudentModel:
        raise RuntimeError("the students keep their own dtypes: run Megatron without --bf16 / --fp16")

    def half(self) -> MultiStudentModel:
        raise RuntimeError("the students do not train in fp16")

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[Any, ...] = (),
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, student in self.students.items():
            out.update(
                student.sharded_state_dict(
                    prefix=f"{prefix}students.{name}.", sharded_offsets=sharded_offsets, metadata=metadata
                )
            )
        return out

    def parameter_counts(self) -> dict[str, int]:
        return {n: sum(p.numel() for p in s.parameters()) for n, s in self.students.items()}
