# SPDX-License-Identifier: Apache-2.0
"""The toolkit's optimizer groups name the same parameters as the Megatron trainer's decisions.

Both trainers train the same module (``McoreChiModel`` wraps ``ChiTrainModel``; the parameter names are equal), so the
check is on names. Toolkit side: ``matrix_decay_param_groups`` over the train model's parameters, as ``chi.trainers.toolkit.main``
builds them. Megatron side: the per-name decisions Megatron's optimizer is configured with: ``wd_excluded`` (the
``ParamWithNamePredicate`` the training features install for a non-default ``wd_policy``) and the envelope ``ParamKey``
globs (``ENVELOPE_PARAM_GLOBS``). The optimizer itself needs a GPU and the process-global Megatron state, so it is not built here.

CPU only (the tiny fixture on the torch reference kernels); skipped without Megatron-Core.
"""

from __future__ import annotations

import fnmatch

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")
pytest.importorskip("nvalchemi_models")

from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

from chi.trainers.mcore.model import McoreChiModel  # noqa: E402
from chi.trainers.shared.param_groups import ENVELOPE_PARAM_GLOBS, GROUP_KEY, is_envelope_param  # noqa: E402
from chi.trainers.shared.wd_policy import WDPolicy, wd_excluded  # noqa: E402
from chi.trainers.toolkit.model_build import build_train_model  # noqa: E402
from chi.trainers.toolkit.optim import group_kinds, matrix_decay_param_groups  # noqa: E402
from tests.config import resolve_tiny  # noqa: E402


TINY = ["training.precision.policy=fp32", "model.routes.fused_list_attention=off", "model.routes.bf16_backbone=false"]
ENVELOPE_LR = 1.0e-3
POLICIES = [WDPolicy(), WDPolicy(norms="qk"), WDPolicy(norms="all", embeddings=False, biases=True)]


@pytest.fixture(scope="module")
def built():
    torch.manual_seed(0)
    train_model, _, _ = build_train_model(resolve_tiny(TINY), device=torch.device("cpu"))
    tcfg = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2, use_cpu_initialization=True)
    return train_model, McoreChiModel(tcfg, train_model)


def _toolkit_names(train_model, policy):
    groups = matrix_decay_param_groups(
        [p for p in train_model.parameters() if p.requires_grad],
        weight_decay=0.1,
        model=train_model,
        wd_policy=policy,
        envelope_lr=ENVELOPE_LR,
    )
    by_id = {id(p): n for n, p in train_model.named_parameters()}
    return {g[GROUP_KEY]: {by_id[id(p)] for p in g["params"]} for g in groups}


def _megatron_names(mcore_model, policy):
    """Megatron's decision per trainable parameter of the wrapper: the envelope globs first, then ``wd_excluded``."""
    out: dict[str, set[str]] = {"decay": set(), "no_decay": set(), "envelope": set()}
    for name, p in mcore_model.named_parameters():
        if not p.requires_grad:
            continue
        if any(fnmatch.fnmatch(name, glob) for glob in ENVELOPE_PARAM_GLOBS):
            out["envelope"].add(name)
        elif wd_excluded(name, p.dim(), policy):
            out["no_decay"].add(name)
        else:
            out["decay"].add(name)
    return out


def test_groups_are_decay_nodecay_envelope(built):
    train_model, _ = built
    groups = matrix_decay_param_groups(
        [p for p in train_model.parameters() if p.requires_grad],
        weight_decay=0.1,
        model=train_model,
        envelope_lr=ENVELOPE_LR,
    )
    assert group_kinds(groups) == ["decay", "no_decay", "envelope"]
    assert [g["weight_decay"] for g in groups] == [0.1, 0.0, 0.0]


@pytest.mark.parametrize("policy", POLICIES[1:], ids=["qk", "all_norms_biases"])
def test_non_default_policy_groups_have_the_names_megatron_decides(built, policy):
    train_model, mcore_model = built
    assert _toolkit_names(train_model, policy) == _megatron_names(mcore_model, policy)


def test_default_policy_envelope_and_matrix_groups(built):
    """The default policy is the shape rule minus ``no_weight_decay()`` on the toolkit; Megatron's classic rule has no
    such exemption, so the toolkit's decay group is the subset of Megatron's that the model does not exempt."""
    train_model, mcore_model = built
    toolkit = _toolkit_names(train_model, WDPolicy())
    megatron = _megatron_names(mcore_model, WDPolicy())
    exempt = set(mcore_model.no_weight_decay())
    assert toolkit["envelope"] == megatron["envelope"]
    assert toolkit["envelope"] and all(is_envelope_param(n) for n in toolkit["envelope"])
    assert toolkit["decay"] == {n for n in megatron["decay"] if n not in exempt}
    assert toolkit["decay"] | toolkit["no_decay"] | toolkit["envelope"] == {
        n for n, p in mcore_model.named_parameters() if p.requires_grad
    }
