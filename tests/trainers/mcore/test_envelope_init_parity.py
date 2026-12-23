# SPDX-License-Identifier: Apache-2.0
"""``hooks.envelope_init`` writes the same envelope values under both trainers.

Both trainers hold the same module (``ChiTrainModel``; Megatron's ``McoreChiModel`` wraps it), so the check is the two
application paths on two identically seeded tiny models: the toolkit's (``hf_envelope_targets`` of the potential, as
``chi.trainers.toolkit.main`` applies it) and Megatron's (``TrainingFeatureManager.maybe_apply_envelope_init`` over
``_mcore_envelope_targets`` of the wrapped model). Every envelope tensor must be equal, the hook must change the init,
and it must leave every non-envelope parameter alone.

CPU only (the tiny fixture on the torch reference kernels); skipped without Megatron-Core.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")
pytest.importorskip("nvalchemi_models")

from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

from chi.config.runconfig import clear_active_run_config, set_active_run_config  # noqa: E402
from chi.trainers.mcore.model import McoreChiModel  # noqa: E402
from chi.trainers.mcore.training_features import TrainingFeatureManager  # noqa: E402
from chi.trainers.shared.envelope_init import (  # noqa: E402
    apply_envelope_init,
    hf_envelope_targets,
    read_envelope_init,
)
from chi.trainers.shared.param_groups import is_envelope_param  # noqa: E402
from chi.trainers.toolkit.model_build import build_train_model  # noqa: E402
from tests.config import resolve_tiny  # noqa: E402


SPEC = Path(__file__).resolve().parents[3] / "configs" / "chi" / "envelope_init" / "envelope_100k.json"
TINY = [
    "training.precision.policy=fp32",
    "model.routes.fused_list_attention=off",
    "model.routes.bf16_backbone=false",
    f"++training.hooks.envelope_init.from={SPEC}",
]


def _train_model(run_cfg):
    torch.manual_seed(0)
    model, _, _ = build_train_model(run_cfg, device=torch.device("cpu"))
    return model


def _toolkit_applied(run_cfg):
    model = _train_model(run_cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    applied = apply_envelope_init(read_envelope_init(SPEC), hf_envelope_targets(model.potential))
    return model, before, applied


def _mcore_applied(run_cfg):
    tcfg = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2, use_cpu_initialization=True)
    model = McoreChiModel(tcfg, _train_model(run_cfg))
    manager = SimpleNamespace(model=[model], optimizer=SimpleNamespace(), args=SimpleNamespace(iteration=0))
    set_active_run_config(run_cfg)
    try:
        TrainingFeatureManager.maybe_apply_envelope_init(manager)
    finally:
        clear_active_run_config()
    return model


@pytest.fixture(scope="module")
def run_cfg():
    return resolve_tiny(TINY)


def test_envelope_init_touches_only_envelopes(run_cfg):
    model, before, applied = _toolkit_applied(run_cfg)
    assert applied > 0
    changed = [n for n, p in model.named_parameters() if not (p.detach() == before[n]).all()]
    assert changed and all(is_envelope_param(n) for n in changed), changed


def test_toolkit_and_megatron_envelope_values_are_equal(run_cfg):
    toolkit, _, _ = _toolkit_applied(run_cfg)
    mcore = _mcore_applied(run_cfg)
    want = {n: t.detach() for n, t in toolkit.potential.state_dict().items()}
    got = {n: t.detach() for n, t in mcore.potential.state_dict().items()}
    assert want.keys() == got.keys()
    envelopes = [n for n in want if is_envelope_param(n)]
    assert envelopes
    for n in envelopes:
        assert torch.equal(want[n], got[n]), n
    # same seed, same init: everything the hook does not write is equal too
    for n in want.keys() - set(envelopes):
        assert torch.equal(want[n], got[n]), n
