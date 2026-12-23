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

"""Unit test of the DDP hook's wrapper arguments (no process group: ``DistributedDataParallel`` is stubbed)."""

from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi")

from chi.trainers.toolkit.hooks import ddp as ddp_module  # noqa: E402
from chi.trainers.toolkit.hooks.ddp import ChiDDPHook  # noqa: E402


class _Hook(ChiDDPHook):
    def _resolve_ddp_flag(self, name, default):
        return default


def _hook(**attrs) -> ChiDDPHook:
    # built without the toolkit hook's validation: only ``_build_ddp`` is under test
    return _Hook.model_construct(static_graph=False, **attrs)


def _capture(monkeypatch):
    seen = {}

    def fake_ddp(model, **kwargs):
        seen.update(kwargs)
        return model

    monkeypatch.setattr(ddp_module.torch.nn.parallel, "DistributedDataParallel", fake_ddp)
    return seen


def test_bucket_view_on_and_default_bucket_size(monkeypatch):
    seen = _capture(monkeypatch)
    _hook()._build_ddp(torch.nn.Linear(1, 1), None)
    assert seen["gradient_as_bucket_view"] is True
    assert seen["find_unused_parameters"] is False and seen["broadcast_buffers"] is False
    assert "bucket_cap_mb" not in seen and "process_group" not in seen and "device_ids" not in seen


def test_bucket_cap_and_process_group_are_forwarded(monkeypatch):
    seen = _capture(monkeypatch)
    group = object()
    _hook(bucket_cap_mb=512, gradient_as_bucket_view=False)._build_ddp(torch.nn.Linear(1, 1), group)
    assert seen["bucket_cap_mb"] == 512 and seen["process_group"] is group
    assert seen["gradient_as_bucket_view"] is False
