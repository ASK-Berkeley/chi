# SPDX-License-Identifier: Apache-2.0
"""Every shipped root and fixture root resolves ``model.routes`` to the routes it trained with (frozen 922153f values; the
deliberate changes: the direct distill roots now take fused_swiglu auto, and the fixture roots outside the fused list layout
(tiny: 4 heads x 32; tiny_dense: no head cutoff groups) take bf16_backbone false, the layout's default; the fine-tune
fixture takes force_vjp_cuda_graph false, a fine-tune's default)."""

from __future__ import annotations

import pytest

from chi.config.runconfig import make_model_config
from chi.distill.student_root import STUDENT_CONFIG
from tests.config import CONFIG_DIR, generated_roots, resolve_fixture, resolve_root


_KERNELS = {
    "fused_list_attention": "auto",
    "fused_image_lists": "auto",
    "fused_head_gemm": "auto",
    "double_backward": "auto",
}
_GRAPHS = {"force_vjp_cuda_graph": True, "direct_step_cuda_graph": True}
_DIRECT = {**_KERNELS, "fused_norms": "off", "fused_swiglu": "auto", "fast_weight_gradient": "off", "bf16_backbone": True,
           "compiled_force_vjp": False, **_GRAPHS}  # fmt: skip
_GRADIENT = {**_KERNELS, "fused_norms": "auto", "fused_swiglu": "auto", "fast_weight_gradient": "off", "bf16_backbone": True,
             "compiled_force_vjp": True, **_GRAPHS}  # fmt: skip
# the direct distill roots trained with fused_swiglu off; since the routes backend (Eric 12-23) they take the direct default, auto
FROZEN = {
    "commonchem": _DIRECT,
    "commonchem_distill_base": _DIRECT,
    "commonchem_distill_large": _DIRECT,
    "commonchem_distill_small_mid": _DIRECT,
    "commonchem_distill_large_grad": _GRADIENT,
    "commonchem_distill_small_mid_grad": _GRADIENT,
    "commonchem_gradft": _GRADIENT,
    "commonchem_gradft_high_precision": {**_GRADIENT, "bf16_backbone": False, "compiled_force_vjp": False},
}
FIXTURES = {
    "tiny": {**_DIRECT, "fused_list_attention": "off", "bf16_backbone": False},
    "tiny_dense": {**_DIRECT, "bf16_backbone": False},
    "tiny_h24": _DIRECT,
    "gradft_finetune": {**_GRADIENT, "force_vjp_cuda_graph": False},
}


_GENERATED_ROOTS = generated_roots()
_SHIPPED = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem not in _GENERATED_ROOTS)


def test_the_frozen_table_names_every_shipped_root():
    """Roots whose defaults name the generated student config (written by scripts/prepare_onpolicy_student.py), directly or through another such root, do not resolve as shipped and are not in the table."""
    assert sorted(FROZEN) == _SHIPPED


def test_the_generated_student_config_is_not_shipped():
    assert not (CONFIG_DIR / f"{STUDENT_CONFIG}.yaml").exists()
    assert _GENERATED_ROOTS, "no root names the generated student config: the exclusion above matches nothing"


@pytest.mark.parametrize("root", sorted(FROZEN))
def test_a_shipped_root_resolves_the_routes_it_trained_with(root):
    assert make_model_config(resolve_root(root))["routes"] == FROZEN[root]


@pytest.mark.parametrize("root", sorted(FIXTURES))
def test_a_fixture_root_resolves_its_routes(root):
    assert make_model_config(resolve_fixture(root))["routes"] == FIXTURES[root]
