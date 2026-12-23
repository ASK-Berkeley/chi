# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit test for cutoff/envelope logging.

  1. ``_read_envelope`` reads the envelope's cutoff and its softplus-clamped alpha / beta; an absent
     or empty param reads as ``None``.
  2. ``_collect_cutoffs`` ``all_reduce(MAX)`` over the whole world in ONE fused collective, so a value
     held by another rank (another PP stage) reaches the writer rank.

No GPU / real dist: the collective is stubbed to record its group and simulate the world-MAX recovering a
value held by another rank.
"""

import types
from unittest import mock

import torch

import chi.trainers.mcore.mcore_logging as mlog
from chi.trainers.mcore.mcore_logging import McoreLogger, _read_envelope


class _InnerEnv:
    """Learnable-envelope stand-in holding the raw (pre-softplus) alpha/beta params."""

    def __init__(self, raw_alpha, raw_beta, min_value: float = 0.5, max_value: float = 20.0) -> None:
        self.raw_alpha_cutoff = raw_alpha
        self.raw_beta_cutoff = raw_beta
        self.min_value = min_value
        self.max_value = max_value


class _Env:
    """``EnvelopeWithCutoff`` stand-in: ``.cutoff`` plus an optional inner envelope."""

    def __init__(self, cutoff, inner=None) -> None:
        self.cutoff = cutoff
        self.envelope = inner


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def test_read_envelope_polynomial_has_no_alpha_beta() -> None:
    cutoff, alpha, beta, learnable = _read_envelope(_Env(torch.tensor([6.0]), inner=None))
    assert _close(cutoff, 6.0)
    assert alpha is None and beta is None
    assert learnable is False


def test_read_envelope_learnable_softplus_clamped() -> None:
    raw_a, raw_b = 0.25, -1.0
    env = _Env(torch.tensor([5.0]), inner=_InnerEnv(torch.tensor([raw_a]), torch.tensor([raw_b]), 0.5, 20.0))
    cutoff, alpha, beta, learnable = _read_envelope(env)
    assert learnable is True
    assert _close(cutoff, 5.0)
    exp_a = float(torch.nn.functional.softplus(torch.tensor(raw_a)).clamp(0.5, 20.0))
    exp_b = float(torch.nn.functional.softplus(torch.tensor(raw_b)).clamp(0.5, 20.0))
    assert _close(alpha, exp_a)
    assert _close(beta, exp_b)


def test_read_envelope_empty_param_reads_absent() -> None:
    cutoff, alpha, beta, learnable = _read_envelope(_Env(torch.empty(0), inner=None))
    assert cutoff is None and alpha is None and beta is None and learnable is False


def _make_inner_with_unowned_cutoffs() -> types.SimpleNamespace:
    """A 2-layer network whose envelope cutoffs are not held on this (writer) rank."""

    def _layer() -> types.SimpleNamespace:
        env = _Env(torch.empty(0), inner=None)
        return types.SimpleNamespace(self_attn=types.SimpleNamespace(envelope=env))

    return types.SimpleNamespace(model=types.SimpleNamespace(layers=[_layer(), _layer()], embed_tokens=None))


def test_iter_networks_peels_module_wrappers_and_students() -> None:
    """``iter_networks`` reaches each ``potential`` through the ``.module`` wrappers of a chunk, and through every
    student of a multi-student container; ``network_attention_layers`` lists the ``self_attn`` of each decoder layer."""
    net = _make_inner_with_unowned_cutoffs()
    wrapped = types.SimpleNamespace(module=types.SimpleNamespace(module=types.SimpleNamespace(potential=net)))
    assert mlog.iter_networks([wrapped]) == [net]
    assert mlog.iter_networks(wrapped) == [net]
    net2 = _make_inner_with_unowned_cutoffs()
    students = types.SimpleNamespace(
        students={"a": types.SimpleNamespace(potential=net), "b": types.SimpleNamespace(potential=net2)}
    )
    assert mlog.iter_networks([types.SimpleNamespace(module=students)]) == [net, net2]
    layers = mlog.network_attention_layers(net)
    assert [i for i, _ in layers] == [0, 1]
    assert all(hasattr(attn, "envelope") for _, attn in layers)


def test_log_cutoff_scalars_all_reduces_over_world_group() -> None:
    """The reduce spans the world group, so a value held by another rank reaches the writer.

    Scalars ride the TRAIN-cadence entry point (``log_cutoff_scalars`` ->
    ``_collect_cutoffs`` + ``_emit_cutoffs(scalars=True)``); the eval-cadence
    ``maybe_log_cutoffs`` emits only the figure/stdout.
    """

    world = object()  # sentinel identity for "default (world) group / no explicit group"
    reduced_groups: list = []

    def fake_all_reduce(tensor, op=None, group=world, async_op=False):
        reduced_groups.append(group)
        # One fused reduce over packed [cutoffs | alphas | betas | disp]; index 0 is
        # layer 0's cutoff. Simulate the world-MAX recovering it from the rank that holds it.
        tensor[0] = 6.0
        return None

    class _Writer:
        def __init__(self) -> None:
            self.logged: list = []

        def log(self, metrics, step) -> None:
            self.logged.append((dict(metrics), int(step)))

    writer = _Writer()
    inner = _make_inner_with_unowned_cutoffs()

    with (
        mock.patch("torch.distributed.all_reduce", fake_all_reduce),
        mock.patch.object(mlog, "_dist_ok", lambda: True),
        mock.patch.object(mlog, "_num_global_layers", lambda: 2),
        mock.patch.object(mlog, "iter_networks", lambda _model: [inner]),
        mock.patch.object(mlog, "_logger_device", lambda _m: torch.device("cpu")),
        mock.patch.object(mlog, "_wandb_writer", lambda: writer),
        mock.patch.object(mlog, "_log_cutoff_figure", lambda *a, **k: None),
    ):
        McoreLogger(cutoff_log_interval=1).log_cutoff_scalars(100, object())

    # Every collective ran over the world group — never a model-parallel/DP sub-group.
    assert reduced_groups, "expected at least one all_reduce"
    assert all(g is world for g in reduced_groups), reduced_groups
    # ONE fused reduce over packed [cutoffs | alphas | betas | disp]. Keeping this at
    # exactly 1 is load-bearing, not cosmetic: alpha/beta must not reduce behind a
    # rank-local ``has_learnable`` conditional, which can desync the ranks.
    assert len(reduced_groups) == 1, reduced_groups

    # Layer 0's value, absent locally, was recovered by the world-MAX and logged.
    assert writer.logged == [({"cutoff/layer_0": 6.0}, 100)], writer.logged


def test_maybe_log_cutoffs_gating() -> None:
    """Envelope logging fires once per eval only when enabled and a model is present.

    Stubs the two halves ``maybe_log_cutoffs`` delegates to: ``_collect_cutoffs``
    (the collective) and ``_emit_cutoffs`` (the writer), so the gate is what is
    under test rather than the gather.
    """
    calls: list = []
    payload = (object(),)  # stands in for _collect_cutoffs' return

    def _run(logger: McoreLogger, tag: str, iteration: int, model: object | None) -> None:
        with (
            mock.patch.object(logger, "_collect_cutoffs", lambda _m: payload),
            mock.patch.object(logger, "_emit_cutoffs", lambda _w, it, *a, **k: calls.append((tag, it))),
            mock.patch.object(mlog, "_wandb_writer", lambda: object()),
        ):
            logger.maybe_log_cutoffs(iteration, model)

    _run(McoreLogger(cutoff_log_interval=0), "off", 10, object())
    assert calls == [], "cutoff_log_interval=0 must disable envelope logging"

    on = McoreLogger(cutoff_log_interval=1)
    _run(on, "on", 10, None)  # no model on this rank -> skip
    _run(on, "on", 20, object())  # enabled + model -> fire
    assert calls == [("on", 20)], calls


def main() -> None:
    test_read_envelope_polynomial_has_no_alpha_beta()
    test_read_envelope_learnable_softplus_clamped()
    test_read_envelope_empty_param_reads_absent()
    test_log_cutoff_scalars_all_reduces_over_world_group()
    test_iter_networks_peels_module_wrappers_and_students()
    test_maybe_log_cutoffs_gating()
    print("OK: cutoff/envelope logging (envelope reads + one world-group MAX).")


if __name__ == "__main__":
    main()
