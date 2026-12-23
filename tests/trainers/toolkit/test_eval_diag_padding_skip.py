# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""``_EvalDiagRecorder`` skips wrap-padding duplicate validation batches.

The sampler's rank-equalizing repeats are flagged in ``ChiBatch.meta``
(``is_padding_duplicate``); the eval-diagnostics recorder must skip them too
(like the metric/rot-eval accumulators) or full-validation diagnostics
double-count up to ``W-1`` batches. Collective-safe: ``EvalDiagnostics.record``
has no collective (the DP ``gather`` runs once at AFTER_VALIDATION).
"""

from __future__ import annotations

from types import SimpleNamespace

from chi.trainers.toolkit.main import _EvalDiagRecorder


class _SpyDiag:
    def __init__(self):
        self.recorded = []

    def record(self, model, predictions, batch):
        self.recorded.append((model, predictions, batch))


def test_eval_diag_recorder_skips_padding_duplicates():
    diag = _SpyDiag()
    model = object()
    recorder = _EvalDiagRecorder(model, diag)

    real = SimpleNamespace(meta={"dataset_name": ["ds"]})
    dup = SimpleNamespace(meta={"is_padding_duplicate": True})
    recorder(batch=real, predictions={"t": {}}, loss=None, batch_count=0)
    recorder(batch=dup, predictions={"t": {}}, loss=None, batch_count=1)

    assert len(diag.recorded) == 1
    assert diag.recorded[0] == (model, {"t": {}}, real)


def test_eval_diag_recorder_records_batches_without_meta():
    """Batches lacking ``meta`` (or the flag) record normally — the flag is
    opt-in, stamped only by the marking loader under ``full_validation``."""
    diag = _SpyDiag()
    recorder = _EvalDiagRecorder(object(), diag)

    recorder(batch=SimpleNamespace(), predictions={}, loss=None)
    recorder(batch=SimpleNamespace(meta={"is_padding_duplicate": False}), predictions={})

    assert len(diag.recorded) == 2
