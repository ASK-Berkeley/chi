# SPDX-License-Identifier: Apache-2.0
"""``model.routes``: validation at config load, the defaults, and the route list ``training_routes`` builds from it."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from chi.config.runconfig import ROUTE_DEFAULTS, resolve_routes


def _routes(**routes):
    return resolve_routes(OmegaConf.create({"routes": routes}))


def test_defaults_when_the_block_is_absent():
    assert resolve_routes(OmegaConf.create({})) == ROUTE_DEFAULTS
    assert ROUTE_DEFAULTS["fused_list_attention"] == "auto" and ROUTE_DEFAULTS["double_backward"] == "auto"
    assert ROUTE_DEFAULTS["fused_norms"] == "off" and ROUTE_DEFAULTS["fused_swiglu"] == "off"
    assert ROUTE_DEFAULTS["force_vjp_cuda_graph"] is True and ROUTE_DEFAULTS["direct_step_cuda_graph"] is True
    assert ROUTE_DEFAULTS["bf16_backbone"] is False and ROUTE_DEFAULTS["compiled_force_vjp"] is False


def test_a_bare_yaml_off_arrives_as_false_and_means_off():
    assert _routes(fused_norms=False, fast_weight_gradient=None)["fused_norms"] == "off"
    assert _routes(fast_weight_gradient=None)["fast_weight_gradient"] == "off"


def test_an_unknown_key_is_refused_naming_the_allowed_set():
    with pytest.raises(ValueError, match=r"unknown model.routes key.*fused_rmsnorm.*allowed: \[.*bf16_backbone"):
        _routes(fused_rmsnorm="auto")


@pytest.mark.parametrize(
    "key,value",
    [
        ("fused_list_attention", "reference"),
        ("double_backward", "fast"),
        ("fused_norms", "reference"),
        ("fused_swiglu", "on"),
    ],
)
def test_an_unknown_mode_is_refused_naming_the_allowed_modes(key, value):
    with pytest.raises(ValueError, match=rf"model.routes.{key} must be one of"):
        _routes(**{key: value})


def test_double_backward_accepts_reference_and_the_flags_must_be_bool():
    assert _routes(double_backward="reference")["double_backward"] == "reference"
    with pytest.raises(ValueError, match="model.routes.bf16_backbone must be true or false"):
        _routes(bf16_backbone="yes")


def test_the_bf16_backbone_policy_string_is_refused_at_load():
    from chi.config.runconfig import make_model_config
    from tests.config import resolve_root

    cfg = resolve_root("commonchem_gradft")
    cfg.training.precision.policy = "bf16-backbone-fp32-residual"
    with pytest.raises(ValueError, match="model.routes.bf16_backbone"):
        make_model_config(cfg, trainer="toolkit")


torch = pytest.importorskip("torch")
pytest.importorskip("nvalchemi_models")

from nvalchemi_models.models.chi import training as T  # noqa: E402

from chi.trainers.toolkit.routes import training_routes  # noqa: E402


def _kinds(routes):
    return [type(r).__name__ for r in routes]


def test_direct_heads_on_cpu_take_the_default_routes_only():
    assert _kinds(training_routes({"routes": dict(ROUTE_DEFAULTS)}, direct_forces=True, device="cpu")) == [
        "FusedListAttention",
        "FusedImageLists",
        "FusedHeadGemm",
    ]


def test_the_route_order_is_the_packages():
    r = {
        **ROUTE_DEFAULTS,
        "bf16_backbone": True,
        "fused_norms": "auto",
        "fused_swiglu": "auto",
        "fast_weight_gradient": "auto",
        "compiled_force_vjp": True,
    }
    assert _kinds(training_routes({"routes": r}, direct_forces=False, device="cpu")) == [
        "Bf16Backbone",
        "FusedNorms",
        "FusedSwiglu",
        "FusedListAttention",
        "FusedImageLists",
        "FusedHeadGemm",
        "DoubleBackward",
        "FastWeightGradient",
        "CompiledForceVjp",
        "ForceVjpCudaGraph",
    ]


def test_gradient_heads_on_cuda_upgrade_auto_to_kernel_and_refuse_off():
    routes = training_routes({"routes": dict(ROUTE_DEFAULTS)}, direct_forces=False, device="cuda")
    assert routes[0] == T.FusedListAttention(mode="kernel")
    with pytest.raises(ValueError, match="model.routes.fused_list_attention"):
        training_routes(
            {"routes": {**ROUTE_DEFAULTS, "fused_list_attention": "off"}}, direct_forces=False, device="cuda"
        )


def test_off_means_not_passed_and_double_backward_is_for_gradient_heads_only():
    r = {**ROUTE_DEFAULTS, "fused_list_attention": "off", "fused_image_lists": "off", "fused_head_gemm": "off"}
    assert training_routes({"routes": r}, direct_forces=True, device="cpu") == []
    assert _kinds(training_routes({"routes": r}, direct_forces=False, device="cpu")) == ["DoubleBackward"]
    assert training_routes({"routes": {**r, "double_backward": "off"}}, direct_forces=False, device="cpu") == []


def test_the_bf16_backbone_is_refused_on_the_high_precision_class():
    with pytest.raises(ValueError, match="model.routes.bf16_backbone"):
        training_routes(
            {"routes": {**ROUTE_DEFAULTS, "bf16_backbone": True}},
            direct_forces=True,
            device="cpu",
            linear_gemm_impl="bf16w",
        )


def test_the_direct_step_graph_needs_cuda_and_the_flag():
    assert "DirectStepCudaGraph" in _kinds(
        training_routes({"routes": dict(ROUTE_DEFAULTS)}, direct_forces=True, device="cuda")
    )
    r = {**ROUTE_DEFAULTS, "direct_step_cuda_graph": False}
    assert "DirectStepCudaGraph" not in _kinds(training_routes({"routes": r}, direct_forces=True, device="cuda"))


def test_fused_image_lists_takes_its_mode_and_off_drops_it():
    assert ROUTE_DEFAULTS["fused_image_lists"] == "auto"
    r = {**ROUTE_DEFAULTS, "fused_image_lists": "kernel"}
    assert T.FusedImageLists(mode="kernel") in training_routes({"routes": r}, direct_forces=True, device="cpu")
    r = {**ROUTE_DEFAULTS, "fused_image_lists": "off"}
    assert "FusedImageLists" not in _kinds(training_routes({"routes": r}, direct_forces=True, device="cpu"))
    with pytest.raises(ValueError, match="fused_image_lists"):
        _routes(fused_image_lists="fast")


def test_fused_head_gemm_takes_its_mode_and_off_drops_it():
    assert ROUTE_DEFAULTS["fused_head_gemm"] == "auto"
    r = {**ROUTE_DEFAULTS, "fused_head_gemm": "kernel"}
    assert T.FusedHeadGemm(mode="kernel") in training_routes({"routes": r}, direct_forces=True, device="cpu")
    r = {**ROUTE_DEFAULTS, "fused_head_gemm": "off"}
    assert "FusedHeadGemm" not in _kinds(training_routes({"routes": r}, direct_forces=True, device="cpu"))
    with pytest.raises(ValueError, match="fused_head_gemm"):
        _routes(fused_head_gemm="fast")
