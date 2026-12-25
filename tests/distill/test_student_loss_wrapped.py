# SPDX-License-Identifier: Apache-2.0
"""The teacher-label mode's student step under a data-parallel wrapper: ``adapt_input`` is called on the wrapped network
(``.module``), the forward on the wrapper itself (so DistributedDataParallel reduces the gradients), with or without a wrapper."""

from __future__ import annotations

import pytest

from chi.distill import distill


class _Net:
    def __init__(self, calls):
        self.calls = calls

    def adapt_input(self, batch, *, target_source_prefix):
        self.calls.append(("adapt", batch, target_source_prefix))
        return {"packed": batch}

    def __call__(self, packed, *, mode):
        self.calls.append(("net_forward", packed, mode))
        return {"loss": {"energy": 1.0}}


class _Wrapper:
    """A DistributedDataParallel stand-in: the network under ``.module``, no ``adapt_input`` of its own."""

    def __init__(self, module, calls):
        self.module, self.calls = module, calls

    def __call__(self, packed, *, mode):
        self.calls.append(("wrapper_forward", packed, mode))
        return self.module(packed, mode=mode)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(distill, "switches_snapshot", lambda: {})


def test_a_wrapped_student_adapts_on_the_network_and_runs_the_forward_on_the_wrapper():
    calls: list = []
    out = distill._student_loss({"student": _Wrapper(_Net(calls), calls)}, "batch")
    assert out == {"loss": {"energy": 1.0}}
    assert [c[0] for c in calls] == ["adapt", "wrapper_forward", "net_forward"]
    assert calls[0] == ("adapt", "batch", distill.TEACHER_PREFIX)
    assert calls[1] == ("wrapper_forward", {"packed": "batch"}, "train")


def test_an_unwrapped_student_is_unchanged():
    calls: list = []
    distill._student_loss({"student": _Net(calls)}, "batch")
    assert [c[0] for c in calls] == ["adapt", "net_forward"]


def test_the_training_fn_returns_the_loss_keys_for_a_wrapped_student():
    calls: list = []
    out = distill.distill_training_fn({"student": _Wrapper(_Net(calls), calls)}, "batch")
    assert list(out.values()) == [1.0]
