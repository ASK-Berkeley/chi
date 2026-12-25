# SPDX-License-Identifier: Apache-2.0

"""``make_model_config`` derivation of the precision model-config field.

``precision_policy`` is derived from ``model.routes.bf16_backbone`` and ``training.precision.policy`` (the bf16 backbone when the route is on, else the policy);
a bad policy string fails before any model is built. The result is the plain field dict the trainers split into the
network's construction record, run-time options and trainer options. No data and no GPU.

The tests compose the CI-size fixture root ``tiny`` (the default root, shrunk), which turns the bf16 backbone on.
"""

from __future__ import annotations

import pytest

from chi.config.runconfig import build_resolved_config, make_model_config
from tests.config import compose_fixture, resolve_root


FP32 = "training.precision.policy=fp32"
NO_BB = (
    "model.routes.bf16_backbone=false"  # the root's bf16 backbone off: the derived policy is training.precision.policy
)
BACKBONE = "bf16-backbone-fp32-residual"


def _make(overrides: list[str] | None = None, trainer: str = "toolkit", root: str = "tiny") -> dict:
    return make_model_config(build_resolved_config(compose_fixture(root, overrides)), trainer=trainer)


def test_fp32_policy_maps_to_fp32():
    fields = _make([FP32, NO_BB])
    assert fields["precision_policy"] == "fp32"
    assert "use_compile" not in fields  # torch.compile runs inside the training routes, not as a model field


def test_scoped_policy_derives_into_the_fields():
    fields = _make(["training.precision.policy=fp32-with-bf16-attn-mlp", NO_BB])
    assert fields["precision_policy"] == "fp32-with-bf16-attn-mlp"


def test_legacy_bf16_policy_rejected():
    """The toolkit-only "bf16" autocast policy is an unknown policy."""
    with pytest.raises(ValueError, match="training.precision.policy"):
        _make(["training.precision.policy=bf16"])


def test_unknown_policy_rejected_before_model_build():
    with pytest.raises(ValueError, match="training.precision.policy"):
        _make(["training.precision.policy=fp32-bf16-attn-mlp"])


def test_unknown_trainer_rejected():
    with pytest.raises(ValueError, match="trainer"):
        _make([FP32, NO_BB], trainer="fairchem")


def test_mcore_mode_is_the_toolkit_mode():
    """mcore mode carries the toolkit's precision policy (the network's own training route): the same fields."""
    overrides = ["training.precision.policy=fp32-with-bf16-attn-mlp", NO_BB]
    fields = _make(overrides, trainer="mcore")
    assert fields["precision_policy"] == "fp32-with-bf16-attn-mlp"
    assert fields == _make(overrides)


def test_mcore_mode_validates_the_policy():
    with pytest.raises(ValueError, match="Unknown training.precision.policy"):
        _make(["training.precision.policy=bogus"], trainer="mcore")


def test_mcore_mode_matches_toolkit_on_shared_fields():
    """On the fp32 policy the two trainer modes build the identical fields."""
    assert _make([FP32, NO_BB]) == _make([FP32, NO_BB], trainer="mcore")


def test_embedding_groups_wire_through_to_the_fields():
    """The root's embedding groups reach the model fields: grouped datasets share one group name while the dataset
    list (and so ``dataset_id``) stays per dataset."""
    fields = _make([FP32, NO_BB])
    groups = fields["dataset_embedding_groups"]
    assert groups["omol_relax"] == groups["omol_biomolecules"] == "omega_b97m_v_omol"
    assert groups["salex25_pbe"] == groups["salex25_extra_pbe"] == "pbe_salex"
    assert "dataset_embedding_designated" not in fields
    assert len(fields["dataset_list"]) == len(set(fields["dataset_list"]))


# ---------------------------------------------------------------------------
# The default commonchem root itself, on both trainers (the bf16 backbone on).
# ---------------------------------------------------------------------------


def test_root_builds_on_mcore():
    fields = make_model_config(resolve_root("commonchem"), trainer="mcore")
    assert (fields["num_attention_heads"], fields["head_dim"]) == (24, 128)
    assert fields["precision_policy"] == BACKBONE


def test_root_builds_on_the_toolkit():
    run_cfg = resolve_root("commonchem")
    assert run_cfg.training.toolkit.sharding == "ddp"
    assert run_cfg.training.checkpoint.dcp_replicated is True
    fields = make_model_config(run_cfg, trainer="toolkit")
    assert fields["precision_policy"] == BACKBONE
    # the Megatron trainer runs the same policy as the network's training route
    assert make_model_config(run_cfg, trainer="mcore")["precision_policy"] == BACKBONE


def test_backbone_policy_is_the_toolkit_model_field():
    # tiny_h24 (the fused list layout) carries the root's bf16 backbone; tiny (4 heads x 32) is outside that layout
    assert _make(root="tiny_h24")["precision_policy"] == BACKBONE
    assert _make(trainer="mcore", root="tiny_h24")["precision_policy"] == BACKBONE
    assert _make()["precision_policy"] == "fp32"
    assert (
        _make(["training.precision.policy=fp32-with-bf16-attn-mlp", NO_BB])["precision_policy"]
        == "fp32-with-bf16-attn-mlp"
    )
    # the bf16 backbone is a route, not a policy string
    with pytest.raises(ValueError, match="model.routes.bf16_backbone"):
        _make([f"training.precision.policy={BACKBONE}"])
    for retired in ("bf16", "bf16-backbone", "fp32-with-bf16-attn-mlp-proj"):
        with pytest.raises(ValueError, match="Unknown training.precision.policy"):
            _make([f"training.precision.policy={retired}"])
