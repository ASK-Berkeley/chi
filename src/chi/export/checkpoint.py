# SPDX-License-Identifier: Apache-2.0
"""Export a trained checkpoint to a native Chi checkpoint: one core, two front ends.

The core (trainer-neutral, imported by both front ends):

* :func:`overlay_ema` copies an EMA shadow onto the parameters it was taken over (in that order);
* :func:`write_native` writes a network state as a native checkpoint (``ChiModel(ChiConfig(**construction)).potential``, strict),
  reloads the file and checks every tensor bitwise, and writes a distillation projection beside it.

The front ends: :func:`export_toolkit_checkpoint` here (a toolkit-trainer checkpoint, ``scripts/export_checkpoint.py``) and
``scripts/export_mcore_checkpoint.py`` (a Megatron-Core checkpoint). Both export USER checkpoints; a released model is
never rewritten. The result is a native file like any other: ``ChiPotential.from_checkpoint`` serves it and
``training.hooks.init_from_checkpoint`` warm-starts a run from it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


__all__ = [
    "WEIGHTS",
    "ExportWeightsError",
    "NativeExport",
    "checkpoint_networks",
    "export_toolkit_checkpoint",
    "overlay_ema",
    "write_native",
]

WEIGHTS = ("ema", "raw")
PROJ_FILE = (
    "distill_proj.safetensors"  # the projection beside a student's native file (chi.distill.distill reads this name)
)
STUDENTS_FILE = (
    "students.json"  # {student: native file relative to the directory} (chi.distill.distill.resolve_student_init)
)


class ExportWeightsError(ValueError):
    """The weights asked for are not in the checkpoint (``"ema"`` from a run that kept no EMA) or not one of :data:`WEIGHTS`."""


@dataclass(frozen=True)
class NativeExport:
    """One written native checkpoint: its path, the record's ``model_id`` (None when it carries none), the tensors written, the
    weights (``"ema"`` / ``"raw"``) and the projection file beside it (None when there is none)."""

    path: str
    model_id: str | None
    tensors: int
    weights: str
    distill_proj: str | None


def overlay_ema(params: Sequence[torch.Tensor], shadow: Sequence[torch.Tensor]) -> int:
    """Copy ``shadow`` onto ``params`` in order (``p.copy_(s.to(p.dtype))``, no grad): the shadow is taken over the trainable
    parameters in a fixed order, so a count or shape mismatch means the parameters are not the ones it averaged, and raises.
    Returns the number of tensors copied."""
    params, shadow = list(params), list(shadow)
    if len(shadow) != len(params):
        raise RuntimeError(f"EMA shadow holds {len(shadow)} tensors, the module {len(params)} trainable parameters")
    with torch.no_grad():
        for i, (p, s) in enumerate(zip(params, shadow, strict=True)):
            if tuple(p.shape) != tuple(s.shape):
                raise RuntimeError(f"EMA shadow[{i}] shape {tuple(s.shape)} != parameter shape {tuple(p.shape)}")
            p.copy_(s.to(device=p.device, dtype=p.dtype))
    return len(shadow)


def write_native(
    construction: Mapping[str, Any],
    network_state: Mapping[str, torch.Tensor],
    out: str | os.PathLike,
    *,
    weights: str,
    distill_proj: Mapping[str, torch.Tensor] | None = None,
) -> NativeExport:
    """Write ``network_state`` (the network's tensors under the native names) as the native checkpoint FILE ``out`` of the model
    ``construction`` builds (strict), reload it and check every tensor of the reloaded network bitwise against ``network_state``
    (both names of a tied tensor included). A non-empty ``distill_proj`` (``{"weight": ...}``) goes to ``distill_proj.safetensors``
    beside the file."""
    from nvalchemi_models.models.chi import ChiConfig, ChiModel

    if weights not in WEIGHTS:
        raise ExportWeightsError(f"weights={weights!r}: one of {WEIGHTS}")
    out = Path(out)
    model = ChiModel(ChiConfig(**dict(construction)), device="cpu")
    model.potential.load_state_dict({k: v.detach().cpu() for k, v in network_state.items()}, strict=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(out)
    back = ChiModel.from_checkpoint(str(out), device="cpu").potential.state_dict()
    bad = sorted(
        k for k, v in back.items() if k in network_state and not torch.equal(v.cpu(), network_state[k].detach().cpu())
    )
    lost = sorted(set(network_state) - set(back))
    if bad or lost:
        raise RuntimeError(
            f"{out}: the reloaded file differs from the exported state under {bad[:4]} (lost {lost[:4]})"
        )
    proj_path = None
    if distill_proj:
        import safetensors.torch as st

        proj_path = str(out.parent / PROJ_FILE)
        st.save_file({k: v.detach().cpu().contiguous() for k, v in distill_proj.items()}, proj_path)
    return NativeExport(
        path=str(out),
        model_id=dict(construction).get("model_id"),
        tensors=len(back),
        weights=weights,
        distill_proj=proj_path,
    )


def _iter_dir(ckpt: str | os.PathLike) -> Path:
    """A run checkpoint dir (its marker names the latest save) or one ``iter_XXXXXXX`` dir -> the iter dir holding ``state.pt``."""
    from chi.trainers.shared.checkpoint_retention import refuse_megatron_dir
    from chi.trainers.toolkit.hooks.checkpoint import latest_checkpoint_step

    path = Path(ckpt)
    step = latest_checkpoint_step(path)
    iter_dir = path / f"iter_{step:07d}" if step is not None else path
    refuse_megatron_dir(iter_dir)
    if not (iter_dir / "state.pt").is_file():
        raise FileNotFoundError(
            f"{iter_dir} holds no state.pt: not a toolkit checkpoint (a run dir or an iter_XXXXXXX dir)"
        )
    return iter_dir


def _trainable(network: torch.nn.Module) -> list[torch.Tensor]:
    """The parameters the toolkit EMA averages, in its order (``LocalShardEMAHook``: trainable floating-point parameters)."""
    return [p for _, p in network.named_parameters() if p.requires_grad and torch.is_floating_point(p)]


def _build_network(record: Mapping[str, Any]) -> torch.nn.Module:
    from nvalchemi_models.models.chi import ChiConfig
    from nvalchemi_models.models.chi.training import build_training_potential, training_runtime

    direct = any("direct" in str((spec or {}).get("kind", "")) for spec in (record.get("heads") or {}).values())
    return build_training_potential(
        ChiConfig(**dict(record)), training_runtime(direct_forces=direct, use_compile=False), device="cpu"
    )


def export_toolkit_checkpoint(
    ckpt: str | os.PathLike, out: str | os.PathLike, *, weights: str = "ema"
) -> list[NativeExport]:
    """Export a toolkit-trainer checkpoint (``ckpt``: the run's checkpoint dir, or one ``iter_XXXXXXX`` dir) to native.

    One network: ``out`` is the native file. A multi-student (distillation) checkpoint: ``out`` is a directory that gets
    ``<out>/<student>/model.safetensors`` per student, its ``distill_proj.safetensors`` beside it when the checkpoint holds the
    student's projection, and ``<out>/students.json`` (the layout ``training.hooks.init_from_checkpoint`` reads).

    ``weights``: ``"ema"`` (default) the run's EMA shadow, refused when the run kept none; ``"raw"`` the optimizer's last weights.
    The shadow is overlaid on the network rebuilt from the checkpoint's own construction record: it covers the trainable
    parameters in the trainer's order (a multi-student run: every student's network, then its projection), so a run whose
    trainable set differs from the full network (count or shape) raises instead of writing a mixed file. An adapter-only
    checkpoint (a ``training.finetune`` run, LoRA or head-only) is refused: ``scripts/export_finetune_variant.py`` exports it. The construction is written as
    the checkpoint recorded it (no new identity: this is the run's own model, not a release)."""
    if weights not in WEIGHTS:
        raise ExportWeightsError(f"weights={weights!r}: one of {WEIGHTS}")
    iter_dir = _iter_dir(ckpt)
    state = torch.load(iter_dir / "state.pt", map_location="cpu", weights_only=True)
    if state.get("adapter_only") is not None:
        raise ValueError(
            f"{iter_dir} is an adapter-only checkpoint (a training.finetune run): export it with scripts/export_finetune_variant.py"
        )
    nets = checkpoint_networks(state, weights, where=str(iter_dir))
    if None in nets:
        record, network, proj = nets[None]
        return [write_native(record, network.state_dict(), out, weights=weights, distill_proj=proj or None)]
    out = Path(out)
    written = [
        write_native(
            record, network.state_dict(), out / name / "model.safetensors", weights=weights, distill_proj=proj or None
        )
        for name, (record, network, proj) in nets.items()
    ]
    with open(out / STUDENTS_FILE, "w") as f:
        json.dump({name: f"{name}/model.safetensors" for name in nets}, f, indent=2)
    return written


def checkpoint_networks(
    state: Mapping[str, Any], weights: str, *, where: str = "checkpoint"
) -> dict[str | None, tuple[dict, torch.nn.Module, dict[str, torch.Tensor]]]:
    """The networks of a toolkit ``state.pt`` with the chosen weights: ``{None: (record, network, projection)}`` for one network,
    ``{student: ...}`` for a multi-student run (in the checkpoint's student order). Each network is rebuilt from its construction
    record and loaded strictly; ``weights="ema"`` overlays the shadow (one network: its trainable parameters; a multi-student run:
    each student's network, then its projection, the composite's order); the projection is ``{"weight": ..., "bias": ...}``."""
    shadow = state.get("ema_shadow")
    if weights == "ema" and shadow is None:
        raise ExportWeightsError(
            f"{where} has no EMA shadow (the run kept no EMA): export it with weights='raw' (--weights raw)"
        )
    potential = state["model"]
    other = state.get("loss_state") or {}
    records = state.get("chi_config")
    per_student = bool(potential) and all(isinstance(v, Mapping) for v in potential.values())
    if not per_student:
        network = _build_network(records)
        network.load_state_dict(potential, strict=True)
        if weights == "ema":
            overlay_ema(_trainable(network), shadow)
        proj = {k[len("distill_proj.") :]: v for k, v in other.items() if k.startswith("distill_proj.")}
        return {None: (dict(records), network, proj)}
    names = list(potential)
    if not isinstance(records, Mapping) or sorted(records) != sorted(names):
        raise ValueError(
            f"{where}: per-student chi_config {sorted(records or {})} does not match the students {names}"
        )
    nets: dict[str | None, tuple[dict, torch.nn.Module, dict[str, torch.Tensor]]] = {}
    for name in names:
        network = _build_network(records[name])
        network.load_state_dict(potential[name], strict=True)
        prefix = f"students.{name}.distill_proj."
        proj = {k[len(prefix) :]: v.clone() for k, v in other.items() if k.startswith(prefix)}
        nets[name] = (dict(records[name]), network, proj)
    if weights == "ema":  # the composite's trainable parameters: each student's network, then its projection
        params: list[torch.Tensor] = []
        for _, network, proj in nets.values():
            params += _trainable(network)
            # the projection's weight, then its bias (nn.Linear registration order)
            params += [proj[k] for k in ("weight", "bias") if k in proj]
        overlay_ema(params, shadow)
    return nets
