# SPDX-License-Identifier: Apache-2.0
"""Trainer options -> the model package's training routes.

:func:`chi.trainers.toolkit.model_build.build_train_model` returns the model-config fields that are neither construction nor run-time
options (``trainer_options``), among them ``routes``, the validated ``model.routes`` block (:func:`chi.config.runconfig.resolve_routes`).
:func:`training_routes` turns it into the route list ``prepare_for_training`` applies, in the package's order: ``Bf16Backbone``
before ``FusedNorms``; ``FusedListAttention`` and ``DoubleBackward`` before the compiled force vjp, so that no kernel is first
resolved inside a trace.

``model.routes`` keys (``off`` or false: the route is not passed):

* ``bf16_backbone: true`` -> ``Bf16Backbone`` (refused on the high-precision class, ``model.linear_gemm_impl: bf16w``). The
  autocast-island policy ``training.precision.policy: fp32-with-bf16-attn-mlp`` is the trainer's autocast context, not a route.
* ``fused_norms`` / ``fused_swiglu``: ``auto`` / ``kernel`` add ``FusedNorms`` / ``FusedSwiglu`` in that mode (default off).
  The SwiGLU route serves the backbone MLP activation with direct-force and gradient heads alike.
* ``fused_list_attention`` (``off`` | ``auto`` | ``kernel``, default ``auto``) -> ``FusedListAttention``. The route covers the list
  attention and the layer-0 displacement moments. Gradient-force heads on CUDA take ``mode="kernel"``: their force loss is a
  double backward through the list attention, and the torch reference materialises the full pair tensors per layer (tens of GB
  at production batch). On those heads the kernel line is therefore the one training path, and ``off`` is an error, not a
  silent slow run.
* ``fused_image_lists`` (``off`` | ``auto`` | ``kernel``, default ``auto``) -> ``FusedImageLists(mode)``: the periodic image lists of
  every step on the CuTe builder (one launch per pack) instead of the torch reference loop. Process-wide; in ``auto`` a call the
  kernel does not serve keeps the torch reference and is counted in ``FusedImageLists.fallbacks()``, which the trainer logs at the
  end of a run.
* ``fused_head_gemm`` (``off`` | ``auto`` | ``kernel``, default ``auto``) -> ``FusedHeadGemm(mode)``: the stacked output heads'
  six_term GEMMs on the CuTe kernel instead of the torch reference product. Process-wide; in ``auto`` a GEMM the kernel does not
  serve keeps the reference and is counted in ``FusedHeadGemm.fallbacks()``, which the trainer logs at the end of a run.
* ``double_backward`` (``off`` | ``auto`` | ``kernel`` | ``reference``, default ``auto``) -> ``DoubleBackward(mode)``, gradient
  heads only. ``off``: the double backward takes the torch reference.
* ``fast_weight_gradient`` (``off`` | ``auto`` | ``kernel``, default off) -> ``FastWeightGradient(mode)``, the opt-in faster
  weight-gradient kernel (~4.5e-6 relative). Without it, the decoder linears take the exact fp32 matmul.
* gradient heads with ``compiled_force_vjp`` -> ``CompiledForceVjp``, plus ``ForceVjpCudaGraph`` when ``force_vjp_cuda_graph``
  (default true).
* direct heads with ``direct_step_cuda_graph`` (default true) on CUDA -> ``DirectStepCudaGraph``. The trainer drives it once per
  step with the step-graph functions of ``nvalchemi_models.models.chi.training``.
"""

from __future__ import annotations

from typing import Any

import torch
from nvalchemi_models.models.chi import training as T

from chi.config.runconfig import ROUTE_DEFAULTS


__all__ = ["routes_line", "training_routes"]


def routes_line(trainer_options: dict[str, Any]) -> str:
    """The resolved ``model.routes`` of a run as one log line (a route that is off shows as off or false)."""
    r = {**ROUTE_DEFAULTS, **(trainer_options.get("routes") or {})}
    return "model.routes: " + ", ".join(f"{k}={v}" for k, v in r.items())


def training_routes(
    trainer_options: dict[str, Any],
    *,
    direct_forces: bool,
    device: torch.device | str,
    linear_gemm_impl: str | None = None,
) -> list[Any]:
    """The routes for ``prepare_for_training(potential, routes)`` from the trainer options of :func:`build_train_model`.

    ``direct_forces``: the network's heads predict forces directly (``potential.config.direct_forces``). ``device``: the
    training device. The kernel line is required (``mode="kernel"``) only for gradient heads on CUDA.
    ``linear_gemm_impl``: the network's decoder GEMM (``potential.config.linear_gemm_impl``), to refuse the bf16 backbone on the
    high-precision class.
    """
    r = {**ROUTE_DEFAULTS, **(trainer_options.get("routes") or {})}
    gradient = not direct_forces
    cuda = torch.device(device).type == "cuda"
    routes: list[Any] = []

    if r["bf16_backbone"]:
        if linear_gemm_impl == "bf16w":
            raise ValueError(
                "model.routes.bf16_backbone is the default precision class's route; the high-precision class "
                "(model.linear_gemm_impl=bf16w) trains with model.routes.bf16_backbone=false"
            )
        routes.append(T.Bf16Backbone())
    if r["fused_norms"] != "off":
        routes.append(T.FusedNorms(mode=r["fused_norms"]))
    if r["fused_swiglu"] != "off":
        routes.append(T.FusedSwiglu(mode=r["fused_swiglu"]))

    if r["fused_list_attention"] != "off":
        routes.append(T.FusedListAttention(mode="kernel" if (gradient and cuda) else r["fused_list_attention"]))
    elif gradient and cuda:
        raise ValueError(
            "gradient-force heads train on CUDA only on the list-attention kernels: the torch reference materialises the full "
            "pair tensors per layer and runs out of memory; use model.routes.backend: cute (model.routes.backend: torch and "
            "model.routes.fused_list_attention: off turn the kernels off)"
        )

    if r["fused_image_lists"] != "off":
        routes.append(T.FusedImageLists(mode=r["fused_image_lists"]))

    if r["fused_head_gemm"] != "off":
        routes.append(T.FusedHeadGemm(mode=r["fused_head_gemm"]))

    if gradient and r["double_backward"] != "off":
        routes.append(T.DoubleBackward(mode=r["double_backward"]))
    if r["fast_weight_gradient"] != "off":
        routes.append(T.FastWeightGradient(mode=r["fast_weight_gradient"]))

    if gradient and r["compiled_force_vjp"]:
        routes.append(T.CompiledForceVjp())
        if r["force_vjp_cuda_graph"]:
            routes.append(T.ForceVjpCudaGraph())
    if direct_forces and r["direct_step_cuda_graph"] and cuda:
        routes.append(T.DirectStepCudaGraph())
    return routes
