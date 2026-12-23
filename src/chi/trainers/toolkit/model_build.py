# SPDX-License-Identifier: Apache-2.0
"""Run config -> a trainable Chi model.

:func:`make_model_config` (``chi.config.runconfig``) lists every model field the recipe sets. They split three ways:

* the construction record (:class:`~nvalchemi_models.models.chi.ChiConfig`): what the weights and the function are;
* the network's run-time options (precision line, decoder GEMM, list capacities, compile, the force / stress switches): given to
  the network AT BUILD, because its modules bind them when they are constructed (a later assignment on ``potential.config`` changes
  the record, not the modules);
* the trainer's options (precision policy, the training routes' knobs), returned to the caller, which turns them into
  ``prepare_for_training`` routes.

The heads block loses its loss keys on the way (they are the trainer's: :func:`chi.trainers.toolkit.model.split_loss_specs`).
"""

from __future__ import annotations

from typing import Any

import torch
from nvalchemi_models.models.chi import ChiConfig, ChiModel
from nvalchemi_models.models.chi.training import ChiRuntimeOptions, build_training_potential

from chi.config.runconfig import make_model_config
from chi.trainers.toolkit.model import ChiTrainModel, split_loss_specs


__all__ = ["build_train_model", "runtime_options", "split_model_config"]


def runtime_options(rest: dict[str, Any]):
    """The run-time options among the non-construction fields (``None`` values keep the package default), in the package's names."""
    fields = {}
    for key, value in rest.items():
        if key in ChiRuntimeOptions.model_fields and value is not None:
            fields[key] = value
    return ChiRuntimeOptions(**fields)


def split_model_config(fields: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``make_model_config`` output -> (construction fields, the rest, loss specs). The rest holds run-time and trainer options;
    :func:`build_train_model` separates them against the built network's run-time record."""
    fields = dict(fields)
    heads, loss_specs = split_loss_specs(fields.pop("heads") or {})
    construction = {k: v for k, v in fields.items() if k in ChiConfig.model_fields}
    construction["heads"] = heads
    rest = {k: v for k, v in fields.items() if k not in ChiConfig.model_fields}
    return construction, rest, loss_specs


def build_train_model(
    run_cfg, *, device: torch.device | str = "cuda", trainer: str = "toolkit"
) -> tuple[ChiTrainModel, ChiModel, dict[str, Any]]:
    """Build a fresh (randomly initialised) Chi network from a run config.

    Returns ``(train_model, chi_model, trainer_options)``: ``train_model`` wraps the TRAINING network (built with the run config's
    run-time options) with the losses; ``chi_model`` is the :class:`ChiModel` of the same construction, the checkpoint / serving
    object (copy the trained weights into ``chi_model.potential`` before ``save_checkpoint``); ``trainer_options`` are the
    model-config fields that are neither construction nor run-time (the caller maps them to routes).
    """
    construction, rest, loss_specs = split_model_config(make_model_config(run_cfg, trainer=trainer))
    config = ChiConfig(**construction)
    potential = build_training_potential(config, runtime_options(rest), device=torch.device(device))
    chi_model = ChiModel(config, device=torch.device(device))
    trainer_options = {k: v for k, v in rest.items() if k not in ChiRuntimeOptions.model_fields}
    train_model = ChiTrainModel(potential, loss_specs).to(device)  # the loss coefficients follow the network
    return train_model, chi_model, trainer_options
