# SPDX-License-Identifier: Apache-2.0
"""Distillation of a Chi teacher into one or several smaller Chi students.

Two modes:

* **Online hidden-state distillation** (``training.hooks.distill``, shared with the multi-process trainer). A frozen teacher (a native
  Chi checkpoint, direct or gradient) runs under ``no_grad`` on the SAME packed ``ChiBatch`` the student sees, and the student's
  final hidden states (per real atom) are matched to the teacher's through a learned projection ``distill_proj``
  (``Linear(h_student -> h_teacher, no bias)`` by default)::

      loss = coef * mean_atoms,features((proj(h_s) - h_t)^2) / var(h_t)          (``loss: mse``)

  The projection lives on the student's train module (:func:`attach_distill_projection`), so DDP, the optimizer, EMA and the
  checkpoint carry it; the train forward returns ``out["distill_pred"]`` and :meth:`ToolkitDistillation.training_fn` adds
  ``coef * distill_hidden_loss(...)`` to the supervised losses as one more ``loss/distill_hidden`` component. With
  ``teacher_targets: forces_stress`` the student's forces / stress are also trained toward the teacher's (both conservative).
* **Teacher labels** (``training.distill.teacher_export``, the toolkit ``DistillationStrategy``). A served teacher (a native
  checkpoint through :class:`chi.inference.toolkit.ChiToolkitModel`) labels the toolkit batches with ``teacher_energy`` /
  ``teacher_forces``; the student's loss is its own stacked loss with those labels as the targets
  (``adapt_input(batch, target_source_prefix="teacher_")``).

The teacher is reached only through the :class:`TeacherProvider` interface (``get(batch) -> TeacherOutput``), so several students
fed by one teacher reuse the cached output: ``consumers`` says how many ``get`` calls a batch's output survives.

Process-wide state: the training networks bind the list-attention line, its capacity and the cutoff taper at build, so a teacher
and a student of different precision classes share one process. ``kernel_impl`` is read from the process at every call (one value
for both). A SERVED teacher (the teacher-label mode) writes its kernel switches into the process and the student's gradient-head
double backward through the displacement moments reads the process precision line: :func:`check_switch_agreement` refuses that
mix.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import nn

from chi.trainers.toolkit.losses import loss_prediction_key
from chi.trainers.toolkit.model import ChiTrainModel


__all__ = [
    "DISTILL_LOSSES",
    "DISTILL_LOSS_TASK",
    "DISTILL_SIGNALS",
    "PROJ_FORMS",
    "PROJ_INITS",
    "TEACHER_FORCE_TASK",
    "TEACHER_PREFIX",
    "TEACHER_STRESS_TASK",
    "ChiTeacherProvider",
    "DistillConfig",
    "DistillProjection",
    "DistillTrainModel",
    "TeacherLookahead",
    "TeacherOutput",
    "TeacherProvider",
    "ToolkitDistillation",
    "apply_distill_meta",
    "apply_student_shape",
    "attach_distill_projection",
    "attach_projection",
    "check_switch_agreement",
    "distill_hidden_loss",
    "distill_loss_tasks",
    "distill_training_fn",
    "distill_validation_fn",
    "load_distill_proj",
    "load_students_from_checkpoints",
    "load_teacher",
    "resolve_student_init",
    "select_packs",
    "student_run_cfg",
    "switches_snapshot",
    "teacher_target_losses",
    "teacher_target_tasks",
    "validate_distill_config",
    "write_distill_meta",
]

logger = logging.getLogger(__name__)

DISTILL_LOSSES = ("mse", "cosine", "mse_cosine", "mse_feat", "huber")
PROJ_FORMS = ("linear", "linear_bias", "mlp")
PROJ_INITS = ("normal", "orthogonal")
_KNOWN_KEYS = (
    "teacher_high_precision",
    "teacher_targets",
    "teacher_force_coef",
    "teacher_stress_coef",
    "enabled",
    "teacher_path",
    "coef",
    "pack_fraction",
    "loss",
    "eps",
    "teacher_prefetch",
    "export_teacher_hidden",
    "students",
    "proj",
    "proj_init",
    "teacher_dataset_map",
    "wandb_student_runs",
    "wandb_run_prefix",
)
# shape knobs a student may override; the head count (with its group split) is the speed tier's list-head lever
STUDENT_MODEL_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "head_group_sizes",
)
PROJ_FILE = "distill_proj.safetensors"


# ---------------------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class DistillConfig:
    """``training.hooks.distill`` (absent / ``enabled: false`` = no distillation)."""

    enabled: bool = False
    teacher_path: str | None = None  # a native Chi checkpoint
    # teacher_targets: "none" (hidden matching only) | "forces_stress": ALSO train the (gradient) student's forces / stress toward
    # the (gradient) teacher's conservative ones; the coefs scale the two terms
    teacher_targets: str = "none"
    # the teacher's precision class: false = the default bf16 line, true = the high-precision six-term list line (bf16-weight
    # decoder linears)
    teacher_high_precision: bool = False
    teacher_force_coef: float = 1.0  # per-atom L2 norm of (F_student - F_teacher), eV/A
    teacher_stress_coef: float = 0.01  # per-sample L2 norm of the Voigt-6 difference, eV/A^3
    coef: float = 1.0  # weight of the hidden-matching loss next to the supervised losses
    pack_fraction: float = 1.0  # fraction of each batch's packs the loss covers (1.0 = every pack)
    loss: str = "mse"  # mse (variance-normalised) | mse_feat | huber | cosine | mse_cosine (their sum)
    eps: float = 1e-6  # the variance floor
    teacher_prefetch: bool = False  # run the teacher one step ahead on a side CUDA stream
    # tools only: with ``enabled: false``, build ``distill_proj`` of this teacher width WITHOUT loading a teacher, so a distilled run's
    # checkpoint (which carries the projection) loads into the train module
    export_teacher_hidden: int = 0
    # multi-student (one teacher forward per batch, N students in ONE process): ``((name, {hidden_size, ...}), ...)``. Empty = the
    # single student of the run's ``model`` block.
    students: tuple = ()
    # the projection: linear (no bias, default) | linear_bias | mlp (Linear -> SiLU -> Linear(h_t, h_t)); init of the (first)
    # weight: normal (std 1/sqrt(h_student), default) | orthogonal
    proj: str = "linear"
    proj_init: str = "normal"
    # teacher-side dataset routing ``{student dataset name: teacher dataset name}``: the students may train on datasets the frozen
    # teacher does not know; the teacher's batch carries the mapped dataset id (its embedding row, head slot, normalizer stats and
    # element references), the students keep their own
    teacher_dataset_map: tuple = ()
    # one wandb run per student, named ``<wandb_run_prefix>_<student>``, with the single-model metric names
    wandb_student_runs: bool = True
    wandb_run_prefix: str = "distill"

    @classmethod
    def from_cfg(cls, hooks: Any) -> DistillConfig:
        """Read ``hooks.distill`` from a DictConfig / dict (or ``hooks`` None); unknown keys raise."""
        raw = hooks.get("distill") if hooks is not None else None
        if raw is None:
            return cls()
        raw = dict(raw)
        unknown = sorted(set(raw) - set(_KNOWN_KEYS))
        if unknown:
            raise ValueError(f"training.hooks.distill: unknown keys {unknown}; known: {list(_KNOWN_KEYS)}")
        cfg = cls(**{k: raw[k] for k in raw if k in _KNOWN_KEYS})
        cfg = dataclasses.replace(
            cfg,
            enabled=bool(cfg.enabled),
            coef=float(cfg.coef),
            pack_fraction=float(cfg.pack_fraction),
            loss=str(cfg.loss),
            eps=float(cfg.eps),
            teacher_path=None if cfg.teacher_path in (None, "") else str(cfg.teacher_path),
            teacher_prefetch=bool(cfg.teacher_prefetch),
            teacher_targets=str(cfg.teacher_targets),
            teacher_high_precision=bool(cfg.teacher_high_precision),
            teacher_force_coef=float(cfg.teacher_force_coef),
            teacher_stress_coef=float(cfg.teacher_stress_coef),
            export_teacher_hidden=int(cfg.export_teacher_hidden),
            students=_parse_students(cfg.students),
            wandb_student_runs=bool(cfg.wandb_student_runs),
            wandb_run_prefix=str(cfg.wandb_run_prefix),
            proj=str(cfg.proj),
            proj_init=str(cfg.proj_init),
            teacher_dataset_map=tuple(
                sorted((str(k), str(v)) for k, v in dict(cfg.teacher_dataset_map or {}).items())
            ),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.students and not (self.enabled or self.export_teacher_hidden > 0):
            raise ValueError(
                "training.hooks.distill.students needs enabled=true (or export_teacher_hidden > 0 for tools)"
            )
        if self.proj not in PROJ_FORMS or self.proj_init not in PROJ_INITS:
            raise ValueError(
                f"training.hooks.distill.proj / proj_init must be in {PROJ_FORMS} / {PROJ_INITS}, "
                f"got {self.proj!r} / {self.proj_init!r}"
            )
        if not self.enabled:
            return
        if not self.teacher_path:
            raise ValueError("training.hooks.distill.enabled=true requires training.hooks.distill.teacher_path")
        if not (math.isfinite(self.coef) and self.coef > 0.0):
            raise ValueError(f"training.hooks.distill.coef must be a positive number, got {self.coef}")
        if not (0.0 < self.pack_fraction <= 1.0):
            raise ValueError(f"training.hooks.distill.pack_fraction must be in (0, 1], got {self.pack_fraction}")
        if self.loss not in DISTILL_LOSSES:
            raise ValueError(f"training.hooks.distill.loss must be one of {DISTILL_LOSSES}, got {self.loss!r}")
        if self.teacher_targets not in ("none", "forces_stress"):
            raise ValueError(
                f"training.hooks.distill.teacher_targets must be none | forces_stress, got {self.teacher_targets!r}"
            )
        if self.teacher_targets != "none" and self.teacher_prefetch:
            raise ValueError(
                "training.hooks.distill.teacher_targets=forces_stress runs the teacher's force backward in the step: "
                "set teacher_prefetch=false"
            )
        if not (self.eps > 0.0):
            raise ValueError(f"training.hooks.distill.eps must be > 0, got {self.eps}")


def validate_distill_config(run_cfg: Any) -> DistillConfig:
    """The distillation config of a composed run config, validated against the rest of the run (TP = PP = CP = 1: the teacher is
    co-located and unsharded; no DeNS force input). Returns the (possibly disabled) :class:`DistillConfig`."""
    training = run_cfg.get("training") if hasattr(run_cfg, "get") else None
    hooks = training.get("hooks") if training is not None else None
    cfg = DistillConfig.from_cfg(hooks)
    if not cfg.enabled:
        return cfg
    par = (training.get("parallel") if training is not None else None) or {}
    for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"):
        if int(par.get(name, 1) or 1) != 1:
            raise ValueError(f"training.hooks.distill needs {name}=1 (the teacher is co-located, unsharded)")
    model = run_cfg.get("model") or {}
    if float(model.get("dens_sigma", 0.0) or 0.0) > 0.0:
        raise ValueError("training.hooks.distill is not combined with DeNS (model.dens_sigma > 0)")
    return cfg


def _parse_students(raw: Any) -> tuple:
    """``students: [{name, model: {...}}]`` -> a validated tuple of ``(name, model_overrides_dict)``."""
    if not raw:
        return ()
    out, seen = [], set()
    for entry in raw:
        entry = dict(entry)
        unknown = sorted(set(entry) - {"name", "model"})
        if unknown:
            raise ValueError(f"training.hooks.distill.students: unknown keys {unknown} (known: name, model)")
        name = str(entry.get("name", ""))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ("loss", "interval"):
            raise ValueError(
                f"training.hooks.distill.students: bad student name {name!r} ([A-Za-z0-9_-]+, not 'loss')"
            )
        if name in seen:
            raise ValueError(f"training.hooks.distill.students: duplicate student name {name!r}")
        seen.add(name)
        model = {str(k): v for k, v in dict(entry.get("model") or {}).items()}
        bad = sorted(set(model) - set(STUDENT_MODEL_KEYS))
        if bad:
            raise ValueError(
                f"training.hooks.distill.students[{name}].model: only {list(STUDENT_MODEL_KEYS)} may differ between "
                f"students (they share the batch and the geometry); got {bad}"
            )
        out.append((name, model))
    return tuple(out)


DISTILL_META = "distill_meta.json"
_META_KEYS = ("proj", "proj_init")


def write_distill_meta(save_dir: Any, cfg: DistillConfig) -> None:
    """Record the architecture-bearing distillation knobs (the projection form / init) beside the checkpoints
    (``<save>/distill_meta.json``) so an export rebuilds the right ``distill_proj``. An existing file that disagrees (a resume with
    another projection form) raises: the checkpoint would not load into it."""
    if not save_dir or not cfg.enabled:
        return
    meta = {k: getattr(cfg, k) for k in _META_KEYS}
    path = os.path.join(str(save_dir), DISTILL_META)
    if int(os.environ.get("RANK", "0")) == 0:
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
            if {k: old.get(k) for k in _META_KEYS} != meta:
                raise ValueError(
                    f"{path} records {old} but this run configures {meta}: the checkpoints would not load"
                )
            return
        os.makedirs(str(save_dir), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(meta, f)
        os.replace(tmp, path)  # atomic: no other rank ever sees a half-written file (only rank 0 touches the file)


def apply_distill_meta(run_cfg: Any, ckpt_dir: Any) -> dict | None:
    """Export side: if ``<ckpt_dir>/distill_meta.json`` exists, set ``training.hooks.distill.{proj, proj_init}`` of ``run_cfg`` from
    it (the checkpoint's truth wins over the config / overrides). Returns the meta or None."""
    from omegaconf import open_dict

    path = os.path.join(str(ckpt_dir), DISTILL_META)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        meta = json.load(f)
    with open_dict(run_cfg):
        if run_cfg.training.hooks.get("distill") is None:
            run_cfg.training.hooks.distill = {}
        for k in _META_KEYS:
            if k in meta:
                run_cfg.training.hooks.distill[k] = meta[k]
    return meta


def resolve_student_init(src: Any) -> dict[str, str]:
    """``training.hooks.init_from_checkpoint`` of a multi-student run -> ``{student: native checkpoint}``: a mapping, or a directory
    holding ``students.json`` (name -> path relative to the directory)."""
    if isinstance(src, dict) or hasattr(src, "items"):
        return {str(k): str(v) for k, v in dict(src).items()}
    with open(os.path.join(str(src), "students.json")) as f:
        return {k: os.path.join(str(src), v) for k, v in json.load(f).items()}


def _proj_file(checkpoint: str) -> str:
    """The projection's file next to a checkpoint (a native file or its directory)."""
    d = checkpoint if os.path.isdir(checkpoint) else os.path.dirname(os.path.abspath(checkpoint))
    return os.path.join(d, PROJ_FILE)


def load_students_from_checkpoints(composite: Any, src: Any, run_cfg: Any, copy_fn: Any) -> dict[str, int]:
    """Warm-start a multi-student model: each student's native checkpoint (the network state of ``ChiModel.from_checkpoint``) through
    ``copy_fn(state, student, student_run_cfg) -> int`` (tensors copied), plus its ``distill_proj.safetensors`` into
    ``student.distill_proj`` when both exist. The student run configs carry the run's ``students`` overrides. Returns
    ``{name: tensors copied}``."""
    import safetensors.torch as st
    from nvalchemi_models.models.chi import ChiModel

    dirs = resolve_student_init(src)
    overrides = dict(DistillConfig.from_cfg(run_cfg.training.hooks).students)
    missing = sorted(set(composite.students) - set(dirs))
    if missing:
        raise ValueError(f"init_from_checkpoint: no checkpoint for students {missing} (have {sorted(dirs)})")
    counts: dict[str, int] = {}
    for name, student in composite.students.items():
        state = ChiModel.from_checkpoint(dirs[name], device="cpu").potential.state_dict()
        counts[name] = int(copy_fn(state, student, student_run_cfg(run_cfg, overrides[name])))
        proj_path = _proj_file(dirs[name])
        proj = getattr(student, "distill_proj", None)
        if proj is not None and os.path.exists(proj_path):
            w = st.load_file(proj_path)["weight"]
            if tuple(w.shape) != tuple(proj.weight.shape):
                raise ValueError(
                    f"init_from_checkpoint[{name}]: distill_proj {tuple(w.shape)} != {tuple(proj.weight.shape)}"
                )
            with torch.no_grad():
                proj.weight.copy_(w.to(proj.weight))
    return counts


def student_run_cfg(run_cfg: Any, model_overrides: dict) -> Any:
    """A copy of the run config whose ``model`` block carries one student's overrides."""
    from omegaconf import OmegaConf

    return OmegaConf.merge(run_cfg, {"model": dict(model_overrides)})


# -------------------------------------------------------------------------------------------------------------- the loss
def select_packs(
    num_packs: int, fraction: float, generator: torch.Generator | None, device: Any
) -> torch.Tensor | None:
    """``(P,)`` bool mask of the packs the loss covers: ``None`` for ``fraction >= 1`` (every pack), else ``ceil(fraction * P)``
    packs drawn without replacement from ``generator`` (a CPU generator; the mask moves to ``device``). A host-side draw, no device
    sync."""
    if fraction >= 1.0 or num_packs <= 0:
        return None
    k = max(1, math.ceil(fraction * num_packs))
    chosen = torch.randperm(num_packs, generator=generator)[:k]
    mask = torch.zeros(num_packs, dtype=torch.bool)
    mask[chosen] = True
    return mask.to(device)


def distill_hidden_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    kind: str = "mse",
    pack_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The hidden-matching loss over the real atoms of the covered packs (no host sync: weights, not indexing).

    ``pred`` / ``target``: ``(P, N, H)`` (the projected student hidden, with grad; the teacher hidden, no grad); ``atom_mask``:
    ``(P, N)`` real atoms; ``pack_mask``: ``(P,)`` covered packs (None = all). Returns ``(loss, cos, n_atoms)``:

    * ``mse``: ``mean((pred - target)^2) / var(target)`` where ``var`` is the mean squared deviation of the target from its
      per-feature mean over the covered atoms (a scalar, detached): 1.0 = no better than predicting the per-feature mean, 0 = perfect;
    * ``mse_feat``: the same with a PER-FEATURE variance (each teacher feature divided by its own variance over the covered atoms,
      detached): the massive-activation features of the teacher stop dominating, every feature counts equally;
    * ``huber``: smooth-L1 (delta 1) of the residual divided by the scalar teacher std (outlier-robust, linear tails);
    * ``cosine``: ``1 - mean_atoms cos(pred, target)``;
    * ``mse_cosine``: their sum;
    * ``cos`` (detached): the mean cosine over the covered atoms, reported for every ``kind``;
    * ``n_atoms``: the covered atom count (0-d tensor); a rank without covered atoms returns a zero loss with a graph.
    """
    if pred.shape != target.shape:
        raise ValueError(f"distill: student {tuple(pred.shape)} vs teacher {tuple(target.shape)} hidden shapes differ")
    if kind not in DISTILL_LOSSES:
        raise ValueError(f"distill loss must be one of {DISTILL_LOSSES}, got {kind!r}")
    w = atom_mask.bool()
    if pack_mask is not None:
        w = w & pack_mask.bool().view(-1, 1)
    w = w.to(torch.float32)
    n = w.sum()
    n_safe = n.clamp(min=1.0)
    wv = w.unsqueeze(-1)
    pred = pred.float()
    target = target.float()
    hidden = pred.shape[-1]
    cos = (pred * target).sum(-1) / (pred.norm(dim=-1) * target.norm(dim=-1)).clamp(min=1e-12)
    cos_mean = (cos * w).sum() / n_safe
    loss = pred.new_zeros(())
    if kind in ("mse", "mse_cosine"):
        mean_t = (target * wv).sum(dim=(0, 1)) / n_safe
        var = (((target - mean_t) ** 2) * wv).sum() / (n_safe * hidden)
        err = (((pred - target) ** 2) * wv).sum() / (n_safe * hidden)
        loss = loss + err / (var.detach() + eps)
    if kind == "mse_feat":
        mean_t = (target * wv).sum(dim=(0, 1)) / n_safe
        var_f = (((target - mean_t) ** 2) * wv).sum(dim=(0, 1)) / n_safe  # (H,)
        err_f = (((pred - target) ** 2) * wv).sum(dim=(0, 1)) / n_safe
        loss = loss + (err_f / (var_f.detach() + eps)).mean()
    if kind == "huber":
        mean_t = (target * wv).sum(dim=(0, 1)) / n_safe
        std = ((((target - mean_t) ** 2) * wv).sum() / (n_safe * hidden)).detach().sqrt() + eps
        r = (pred - target) / std
        a = r.abs()
        h = torch.where(a <= 1.0, 0.5 * r * r, a - 0.5)
        loss = loss + (h * wv).sum() / (n_safe * hidden)
    if kind in ("cosine", "mse_cosine"):
        loss = loss + (1.0 - cos_mean)
    return loss, cos_mean.detach(), n.detach()


# ---------------------------------------------------------------------------------------------------- the projection
class DistillProjection(nn.Module):
    """The student's final hidden (after the final norm) -> the teacher's width, in fp32. Forms (``proj``): ``linear`` =
    ``Linear(h_student -> h_teacher, bias=False)`` (``weight``), ``linear_bias`` (+ ``bias``), ``mlp`` = ``weight`` then SiLU then
    ``out_weight`` (``h_teacher x h_teacher``). A plain submodule of the student's train module (the toolkit trainer) or of its last
    pipeline stage (the multi-process trainer), so the gradient sync, the optimizer, EMA and the checkpoint carry it."""

    def __init__(self, student_hidden: int, teacher_hidden: int, form: str = "linear", init: str = "normal") -> None:
        super().__init__()
        if form not in PROJ_FORMS or init not in PROJ_INITS:
            raise ValueError(f"DistillProjection: form {form!r} / init {init!r} not in {PROJ_FORMS} / {PROJ_INITS}")
        self.student_hidden = int(student_hidden)
        self.teacher_hidden = int(teacher_hidden)
        self.form = form
        self.weight = nn.Parameter(torch.empty(self.teacher_hidden, self.student_hidden, dtype=torch.float32))
        if init == "orthogonal":
            nn.init.orthogonal_(self.weight, gain=(self.teacher_hidden / self.student_hidden) ** 0.5)
        else:
            nn.init.normal_(self.weight, mean=0.0, std=self.student_hidden**-0.5)
        self.register_parameter("bias", None)
        if form in ("linear_bias", "mlp"):
            self.bias = nn.Parameter(torch.zeros(self.teacher_hidden, dtype=torch.float32))
        self.register_parameter("out_weight", None)
        if form == "mlp":
            self.out_weight = nn.Parameter(torch.empty(self.teacher_hidden, self.teacher_hidden, dtype=torch.float32))
            nn.init.normal_(self.out_weight, mean=0.0, std=self.teacher_hidden**-0.5)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # fp32 matmul with fp32 weights regardless of the module's cast (a mixed-precision wrapper may have cast the weight)
        with torch.autocast(device_type="cuda", enabled=False):
            bias = None if self.bias is None else self.bias.float()
            y = torch.nn.functional.linear(hidden.float(), self.weight.float(), bias)
            if self.out_weight is not None:
                y = torch.nn.functional.linear(torch.nn.functional.silu(y), self.out_weight.float())
            return y

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[Any, ...] = (),
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        """Replicated (no TP axis) sharded tensors for the multi-process trainer distributed checkpointing."""
        from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint

        return make_sharded_tensors_for_checkpoint(
            self.state_dict(prefix="", keep_vars=True), prefix, {}, sharded_offsets
        )


class DistillTrainModel(ChiTrainModel):
    """A student's :class:`~chi.trainers.toolkit.model.ChiTrainModel` with its hidden-matching projection ``distill_proj``: the train / eval
    forwards add ``out["distill_pred"] = distill_proj(out["node_reps"])`` (``(P, N, H_teacher)``, fp32). Made from a built train
    module by :func:`attach_projection` (the state-dict layout stays ``potential.*`` + ``group_losses.*``, plus ``distill_proj.*``)."""

    distill_proj: DistillProjection

    def _train_forward(self, data) -> dict:
        out = super()._train_forward(data)
        out["distill_pred"] = self.distill_proj(out["node_reps"])
        return out

    def _eval_forward(self, data, tasks) -> dict:
        out = super()._eval_forward(data, tasks)
        out["distill_pred"] = self.distill_proj(out["node_reps"])
        return out


def attach_projection(
    train_model: ChiTrainModel, teacher_hidden: int, *, form: str = "linear", init: str = "normal"
) -> DistillTrainModel:
    """Give ``train_model`` (built by :func:`~chi.trainers.toolkit.model_build.build_train_model`) a ``distill_proj`` of width
    ``hidden_size -> teacher_hidden``, in place: the module becomes a :class:`DistillTrainModel` (the same object, the same
    parameters; only the train / eval forwards gain ``out["distill_pred"]``). Before the optimizer, DDP or compile see it."""
    if not isinstance(train_model, ChiTrainModel):
        raise TypeError(f"attach_projection needs a ChiTrainModel, got {type(train_model).__name__}")
    if isinstance(train_model, DistillTrainModel):
        raise ValueError("this train module already has a distill_proj")
    ref = next(train_model.potential.parameters())
    proj = DistillProjection(int(train_model.config.hidden_size), int(teacher_hidden), form=form, init=init).to(
        ref.device
    )
    train_model.__class__ = DistillTrainModel  # adds behaviour only: DistillTrainModel defines no state of its own
    train_model.distill_proj = proj
    return train_model


def attach_distill_projection(distill: ToolkitDistillation | None, train_model: ChiTrainModel) -> ChiTrainModel:
    """The trainer's hook: ``train_model`` with the projection of ``distill`` (the teacher's width, the configured form / init);
    unchanged without a distillation."""
    if distill is None:
        return train_model
    return attach_projection(
        train_model, distill.provider.hidden_size, form=distill.cfg.proj, init=distill.cfg.proj_init
    )


def load_distill_proj(model: Any, checkpoint: str) -> bool:
    """Load the ``distill_proj.safetensors`` next to ``checkpoint`` (a native checkpoint file or its directory) into
    ``model.distill_proj``. Returns whether a file was found."""
    import safetensors.torch as st

    proj = getattr(model, "distill_proj", None)
    path = _proj_file(str(checkpoint))
    if proj is None or not os.path.exists(path):
        return False
    state = st.load_file(path)
    keys = set(proj.state_dict())
    state = {k.removeprefix("distill_proj."): v for k, v in state.items()}
    missing = keys - set(state)
    if missing:
        raise ValueError(f"{path}: distill_proj keys missing {sorted(missing)} (file has {sorted(state)})")
    proj.load_state_dict({k: state[k] for k in keys})
    return True


# ------------------------------------------------------------------------------------------------------ the teacher
@dataclass
class TeacherOutput:
    """What one teacher forward hands a consumer. ``hidden``: ``(P, N, H_t)`` the teacher's final-norm output on the batch's own
    pack layout (fp32, no grad); ``forces`` / ``stress``: the teacher's conservative forces ``(P, N, 3)`` (eV/A) and Voigt-6 stress
    ``(S, 6)`` (eV/A^3) when asked for."""

    hidden: torch.Tensor
    forces: torch.Tensor | None = None
    stress: torch.Tensor | None = None


class TeacherProvider(Protocol):
    """The frozen teacher as the trainers see it: ``hidden_size`` and ``get(batch) -> TeacherOutput``."""

    hidden_size: int

    def get(self, batch: Any) -> TeacherOutput: ...


def _summed_stacks(out: dict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The physical forces / stress of a forward: the routed stacks summed over head slots (off-slot channels are structurally zero,
    so the sum IS the owning slot's)."""
    f = s = None
    for stacked in (out.get("__stacks__") or {}).values():
        fs = getattr(stacked, "forces_stack", None)
        if fs is not None:
            f = fs.sum(dim=-2) if f is None else f + fs.sum(dim=-2)
        ss = getattr(stacked, "stress_stack", None)
        if ss is not None:
            s = ss.sum(dim=0) if s is None else s + ss.sum(dim=0)
    return f, s


def _field(cfg: Any, name: str, default: Any = None) -> Any:
    return cfg.get(name, default) if isinstance(cfg, Mapping) else getattr(cfg, name, default)


class ChiTeacherProvider:
    """A frozen teacher network from a native Chi checkpoint.

    The checkpoint's construction record is rebuilt as a TRAINING network (``build_training_potential``) in the teacher's precision
    class and holds the checkpoint's weights, in eval mode, with no parameter gradients; on CUDA it runs the list-attention kernels
    (the ``FusedListAttention`` route). ``get(batch)`` returns the hidden states of the network's final norm (``node_representations``,
    the registered force vjp bypassed) or, with ``teacher_forces``, one full forward that also gives the conservative forces / stress.
    ``prefetch(batch)`` starts the next batch's forward on a side CUDA stream (``teacher_prefetch``)."""

    def __init__(
        self,
        network: nn.Module,
        *,
        prefetch: bool = False,
        teacher_forces: bool = False,
        consumers: int = 1,
    ) -> None:
        self.model = network
        self.hidden_size = int(network.config.hidden_size)
        self.dataset_list = sorted(set(network.config.dataset_list or []))
        self.teacher_forces = bool(teacher_forces)
        self.consumers = max(1, int(consumers))
        self.prefetch_enabled = bool(prefetch) and torch.cuda.is_available()
        self._side = torch.cuda.Stream() if self.prefetch_enabled else None
        self._pending: dict[int, list] = {}
        self._cache: dict[int, list] = {}
        self._dataset_lut: torch.Tensor | None = None
        self._dataset_map: dict[str, str] = {}

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        *,
        device: Any,
        high_precision: bool = False,
        prefetch: bool = False,
        teacher_forces: bool = False,
        consumers: int = 1,
    ) -> ChiTeacherProvider:
        from nvalchemi_models.models.chi import ChiModel
        from nvalchemi_models.models.chi.training import (
            ChiRuntimeOptions,
            FusedListAttention,
            build_training_potential,
            prepare_for_training,
            round_weights_to_bf16_,
            training_runtime,
        )

        device = torch.device(device)
        served = ChiModel.from_checkpoint(path, device="cpu")
        loaded = served.potential.config
        high = bool(high_precision)
        # the teacher's own run-time record (forces / stress switches, capacities) in the requested precision class
        keep = {
            k: getattr(loaded, k)
            for k in ChiRuntimeOptions.model_fields
            if k not in ("kernel_precision", "linear_gemm_impl")
        }
        runtime = training_runtime(high_precision=high, **{k: v for k, v in keep.items() if v is not None})
        network = build_training_potential(served.config, runtime, device=device)
        network.load_state_dict(served.potential.state_dict(), strict=True)
        del served
        if not high:
            round_weights_to_bf16_(network)  # the bf16 line serves bf16 weights
        network.eval()
        for p in network.parameters():
            p.requires_grad_(False)
        if device.type == "cuda":
            prepare_for_training(network, [FusedListAttention(mode="auto")])
        return cls(network, prefetch=prefetch, teacher_forces=teacher_forces, consumers=consumers)

    # -- compatibility with the students ---------------------------------------------------------------------------------
    def check_compatible(self, student_config: Any, dataset_map: Any = None) -> None:
        """The teacher and the student share the batch's dataset-id namespace BY NAME, through ``dataset_map`` (``{student dataset:
        teacher dataset}``): every student dataset, mapped, must be one the teacher knows (its embedding row, owning head slot,
        normalizer stats and element references). The teacher's batch carries the mapped dataset id (:meth:`_teacher_view`); the
        students keep their own. ``student_config``: the student's model fields (a mapping or a config with ``dataset_list``)."""
        dmap = {str(k): str(v) for k, v in dict(dataset_map or {}).items()}
        ours, theirs = sorted(set(_field(student_config, "dataset_list") or [])), self.dataset_list
        stray = sorted(k for k in dmap if k not in ours)
        if stray:
            raise ValueError(f"distill: teacher_dataset_map keys {stray[:8]} are not datasets of the student config")
        unknown = sorted(n for n in ours if dmap.get(n, n) not in theirs)
        if unknown:
            raise ValueError(
                "distill: the teacher does not know these student datasets (after teacher_dataset_map): "
                f"{unknown[:8]}; map them to a teacher dataset or stop (the teacher knows {len(theirs)} datasets)"
            )
        index = {n: i for i, n in enumerate(theirs)}
        lut = [index[dmap.get(n, n)] for n in ours]
        self._dataset_map = dmap
        self._dataset_lut = None if lut == list(range(len(lut))) else torch.tensor(lut, dtype=torch.long)
        if os.environ.get("RANK", "0") == "0":
            unused = sorted(set(theirs) - {dmap.get(n, n) for n in ours})
            logger.info(
                "distill dataset routing: %d student datasets -> teacher ids; map %s; id table %s; teacher-only datasets: %s",
                len(ours),
                dmap or "{}",
                "identity" if self._dataset_lut is None else "remapped",
                unused,
            )

    def _teacher_view(self, batch: Any) -> Any:
        """The batch as the TEACHER sees it: ``dataset_id`` translated through the routing table (identity: the batch itself)."""
        if self._dataset_lut is None:
            return batch
        ids = batch.dataset_id
        table = self._dataset_lut.to(ids.device)
        mapped = torch.where(ids >= 0, table[ids.long().clamp(min=0)], ids.long()).to(ids.dtype)
        return dataclasses.replace(batch, dataset_id=mapped)

    # -- the forward -------------------------------------------------------------------------------------------------------
    def _compute(self, batch: Any) -> TeacherOutput:
        from nvalchemi_models.models.chi.training import node_representations, without_force_vjp

        view = self._teacher_view(batch)
        with torch.profiler.record_function("distill_teacher"):
            if not self.teacher_forces:
                with torch.no_grad():
                    return TeacherOutput(hidden=node_representations(self.model, view).float())
            with without_force_vjp(self.model):
                out = self.model(view)  # a gradient head runs its own force autograd (no create_graph in eval)
            f, s = _summed_stacks(out)
            return TeacherOutput(
                hidden=out["node_reps"].detach().float(),
                forces=None if f is None else f.detach().float(),
                stress=None if s is None else s.detach().float(),
            )

    def prefetch(self, batch: Any) -> None:
        """Start ``batch``'s teacher forward on the side stream; :meth:`get` of the same batch waits for it."""
        if not self.prefetch_enabled:
            return
        main = torch.cuda.current_stream()
        self._side.wait_stream(main)  # the batch's host->device copies were issued on the main stream
        with torch.cuda.stream(self._side):
            out = self._compute(batch)
            done = torch.cuda.Event()
            done.record(self._side)
        self._pending[id(batch)] = [batch, out, done]

    def get(self, batch: Any) -> TeacherOutput:
        key = id(batch)
        hit = self._cache.get(key)
        if hit is not None and hit[0] is batch:
            hit[2] -= 1
            if hit[2] <= 0:
                del self._cache[key]
            return hit[1]
        pend = self._pending.pop(key, None)
        if pend is not None and pend[0] is batch:
            cur = torch.cuda.current_stream()
            cur.wait_event(pend[2])  # the side stream's forward finished before anything of ours reads it
            out = pend[1]
            for t in (out.hidden, out.forces, out.stress):
                if t is not None:
                    t.record_stream(cur)
        else:
            out = self._compute(batch)
        if self.consumers > 1:
            self._cache = {k: v for k, v in self._cache.items() if v[0] is batch}  # older batches are done
            self._cache[key] = [batch, out, self.consumers - 1]
        return out


# -------------------------------------------------------------------------------------------- online distillation (toolkit)
DISTILL_LOSS_TASK = "distill_hidden"
TEACHER_FORCE_TASK = "distill_forces"
TEACHER_STRESS_TASK = "distill_stress"


def apply_student_shape(run_cfg: Any, dcfg: DistillConfig) -> Any:
    """The run config with the (single) student's ``model`` overrides applied; unchanged for a multi-student config (the trainer
    builds one config per student)."""
    if not dcfg.students or len(dcfg.students) > 1:
        return run_cfg
    return student_run_cfg(run_cfg, dict(dcfg.students[0][1]))


@dataclass
class ToolkitDistillation:
    """Process state of one online distillation run: validated config, teacher provider, pack-selection generator."""

    cfg: DistillConfig
    provider: ChiTeacherProvider
    generator: torch.Generator = field(default_factory=torch.Generator)

    @classmethod
    def setup(cls, run_cfg: Any, model_fields: Any, device: Any) -> ToolkitDistillation | None:
        """Load the frozen teacher (``None`` unless ``training.hooks.distill.enabled``) and check it against the student's model
        fields (``make_model_config(run_cfg)``). The student's projection is attached after the student is built
        (:func:`attach_distill_projection`)."""
        cfg = validate_distill_config(run_cfg)
        if not cfg.enabled:
            return None
        provider = ChiTeacherProvider.from_checkpoint(
            cfg.teacher_path,
            device=device,
            high_precision=cfg.teacher_high_precision,
            prefetch=cfg.teacher_prefetch,
            teacher_forces=cfg.teacher_targets == "forces_stress",
            consumers=1,  # one get() per step feeds every student (training_fn)
        )
        provider.check_compatible(model_fields, dict(cfg.teacher_dataset_map))
        rank = int(os.environ.get("RANK", "0"))
        gen = torch.Generator().manual_seed(20261106 + rank)
        if rank == 0:
            logger.info(
                "distillation: teacher %s (hidden %d, high high high high high high high high precision %s) -> student hidden %s; coef=%g loss=%s pack_fraction=%g",
                cfg.teacher_path,
                provider.hidden_size,
                cfg.teacher_high_precision,
                _field(model_fields, "hidden_size"),
                cfg.coef,
                cfg.loss,
                cfg.pack_fraction,
            )
        return cls(cfg=cfg, provider=provider, generator=gen)

    def wrap_stream(self, stream: Any, device: Any) -> Any:
        """``stream`` with a one-batch look-ahead that launches the teacher for batch k+1 on the side CUDA stream while the student
        works on batch k (``teacher_prefetch``); the stream unchanged when prefetch is off."""
        if not self.provider.prefetch_enabled:
            return stream
        return TeacherLookahead(stream, self.provider, device)

    def training_fn(self, recorder: Any = None):
        """The toolkit ``training_fn``: teacher hidden (no grad) -> student forward + loss -> + ``coef * hidden loss``."""
        cfg = self.cfg

        def fn(model: Any, batch: Any) -> dict[str, torch.Tensor]:
            from chi.trainers.toolkit.step_graph import prepare as prepare_step_graph
            from chi.trainers.toolkit.step_graph import recover as recover_step_graph
            from chi.trainers.toolkit.step_graph import train_step_of

            teacher_out = self.provider.get(batch)
            step = train_step_of(model)
            with torch.profiler.record_function("chi::forward_and_loss"):
                try:
                    out = prepare_step_graph(model, step, batch)(
                        batch
                    )  # direct heads: the graphed or plain train forward
                except RuntimeError as exc:  # a graph recording failure: rerun this step plain
                    if not recover_step_graph(model, exc):
                        raise
                    out = prepare_step_graph(model, step, batch)(batch)
            losses = out.get("loss") if isinstance(out, dict) else None
            if not losses:
                raise RuntimeError("model(batch, mode='train') returned no per-task losses under out['loss']")
            if recorder is not None:
                recorder.capture(out, batch)
            result = {loss_prediction_key(task): value for task, value in losses.items()}
            # multi-student: ONE teacher output feeds every student's projection (own pack selection per student)
            preds = out.get("distill_pred")
            named = (
                {f"{n}/{DISTILL_LOSS_TASK}": p for n, p in preds.items()}
                if isinstance(preds, dict)
                else {DISTILL_LOSS_TASK: preds}
            )
            if any(p is None for p in named.values()):
                raise RuntimeError(
                    "distillation is on but the student returned no out['distill_pred'] (no distill_proj?)"
                )
            for task, pred in named.items():
                pack_mask = select_packs(
                    batch.atom_mask.shape[0], cfg.pack_fraction, self.generator, batch.atom_mask.device
                )
                with torch.profiler.record_function("chi::distill_hidden_loss"):
                    d_loss, _cos, _ = distill_hidden_loss(
                        pred, teacher_out.hidden, batch.atom_mask, kind=cfg.loss, pack_mask=pack_mask, eps=cfg.eps
                    )
                result[loss_prediction_key(task)] = cfg.coef * d_loss
            if cfg.teacher_targets == "forces_stress":
                if isinstance(preds, dict):
                    raise NotImplementedError("teacher_targets=forces_stress is single-student only")
                result.update(teacher_target_losses(out, batch, teacher_out, cfg))
            return result

        return fn


class TeacherLookahead:
    """Iterable wrapper: yields the stream's batches (already on ``device``) and, before yielding batch k, starts the teacher forward
    of batch k+1 on the provider's side stream. Everything else (``len``, attributes) forwards to the wrapped stream."""

    def __init__(self, stream: Any, provider: ChiTeacherProvider, device: Any) -> None:
        self._stream = stream
        self._provider = provider
        self._device = device

    def __iter__(self):
        it = iter(self._stream)
        try:
            nxt = next(it).to(self._device, non_blocking=True)
        except StopIteration:
            return
        self._provider.prefetch(nxt)
        while True:
            cur = nxt
            try:
                nxt = next(it).to(self._device, non_blocking=True)
            except StopIteration:
                nxt = None
            if nxt is not None:
                self._provider.prefetch(nxt)
            yield cur
            if nxt is None:
                return

    def __len__(self) -> int:
        return len(self._stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def distill_loss_tasks(cfg: DistillConfig) -> tuple[str, ...]:
    """The pass-through loss task names the training_fn adds: ``distill_hidden`` (single student) or one
    ``<student>/distill_hidden`` per student (multi-student), plus the teacher-target terms."""
    if len(cfg.students) > 1:
        names = tuple(f"{n}/{DISTILL_LOSS_TASK}" for n, _ in cfg.students)
    else:
        names = (DISTILL_LOSS_TASK,)
    return (*names, *teacher_target_tasks(cfg))


def teacher_target_tasks(cfg: DistillConfig) -> tuple[str, ...]:
    """Extra pass-through loss tasks this config adds next to ``distill_hidden``."""
    return (TEACHER_FORCE_TASK, TEACHER_STRESS_TASK) if cfg.teacher_targets == "forces_stress" else ()


def teacher_target_losses(
    out: dict, batch: Any, teacher_out: TeacherOutput, cfg: DistillConfig
) -> dict[str, torch.Tensor]:
    """``teacher_targets: forces_stress``: the student's conservative forces / stress toward the teacher's. Both sides are the routed
    stacks summed over head slots. Forces: mean over real atoms of ``||F_s - F_t||_2`` (eV/A); stress: mean over real samples of the
    Voigt-6 ``||S_s - S_t||_2`` (eV/A^3). Atoms / samples with a non-finite student value are skipped; the terms carry
    ``teacher_force_coef`` / ``teacher_stress_coef``."""
    if teacher_out.forces is None:
        raise RuntimeError(
            "teacher_targets=forces_stress but the teacher returned no forces (a teacher without a forces stack?)"
        )
    f_s, s_s = _summed_stacks(out)
    if f_s is None:
        raise RuntimeError(
            "teacher_targets=forces_stress needs a student with a forces stack (gradient or direct EFS heads)"
        )
    mask = batch.atom_mask
    diff = (f_s.float() - teacher_out.forces).norm(dim=-1)
    ok = mask & torch.isfinite(diff)
    n_atoms = ok.sum().clamp(min=1)
    result = {
        loss_prediction_key(TEACHER_FORCE_TASK): cfg.teacher_force_coef * (diff.nan_to_num() * ok).sum() / n_atoms
    }
    if s_s is not None and teacher_out.stress is not None:
        sample_ok = torch.zeros(teacher_out.stress.shape[0], dtype=torch.bool, device=mask.device)
        sid = batch.sample_id[mask].long()
        sample_ok[sid.clamp(min=0)] = True  # samples that own at least one real atom
        sd = (s_s.float() - teacher_out.stress).norm(dim=-1)
        sok = sample_ok & torch.isfinite(sd)
        result[loss_prediction_key(TEACHER_STRESS_TASK)] = (
            cfg.teacher_stress_coef * (sd.nan_to_num() * sok).sum() / sok.sum().clamp(min=1)
        )
    else:
        result[loss_prediction_key(TEACHER_STRESS_TASK)] = diff.new_zeros(())
    return result


# ------------------------------------------------------------------------------------- teacher labels (DistillationStrategy)
TEACHER_PREFIX = "teacher_"
# the signals the stacked energy / force (and stress, when the heads carry it) tasks read
DISTILL_SIGNALS: tuple[str, ...] = ("energy", "forces")


def switches_snapshot() -> dict[str, Any]:
    """The process-wide kernel switches as they are now (``kernel_impl``, ``kernel_precision``, ``list_attn_capacity``,
    ``attn_cutoff_delta``), for the log lines; ``{}`` when the model package does not expose them."""
    try:
        from nvalchemi_models.models.chi.training import kernel_switches
    except ImportError:
        return {}
    return dict(kernel_switches())


def check_switch_agreement(student_config: Any, teacher: Any, *, allow: bool = False) -> dict[str, tuple[Any, Any]]:
    """``{switch: (student, process)}`` for every process-wide switch a SERVED teacher (:func:`load_teacher`) leaves set that the
    student would read: the list-attention precision line when the student has gradient heads (their double backward through the
    displacement moments reads the process line). The student's own modules carry their list-attention line, capacity and cutoff
    taper. Raises on a difference unless ``allow``. ``student_config``: the student network's config (``train_model.config``)."""
    del teacher  # its switches are the process's after the load: compared through switches_snapshot()
    process = switches_snapshot()
    diff: dict[str, tuple[Any, Any]] = {}
    gradient = not bool(getattr(student_config, "direct_forces", True))
    if gradient and "kernel_precision" in process:
        mine = getattr(student_config, "kernel_precision", None)
        if mine is not None and mine != process["kernel_precision"]:
            diff["kernel_precision"] = (mine, process["kernel_precision"])
    if diff and not allow:
        raise ValueError(
            "the served teacher set the process-wide kernel switches, and the student's gradient-head double backward reads "
            "them: "
            + ", ".join(f"{k}: student={s!r} process={t!r}" for k, (s, t) in diff.items())
            + ". Use a teacher of the student's precision class, or label offline in a separate process; "
            "training.distill.allow_switch_mismatch=true overrides this for diagnostics only."
        )
    return diff


_FIRST_STEP_LOGGED = False


def _student_loss(models: Mapping[str, Any], batch: Any) -> dict[str, Any]:
    global _FIRST_STEP_LOGGED
    student = models["student"]
    if not _FIRST_STEP_LOGGED:
        _FIRST_STEP_LOGGED = True
        logger.info("kernel switches at the first distillation step: %s", switches_snapshot())
    packed = student.adapt_input(batch, target_source_prefix=TEACHER_PREFIX)
    out = student(packed, mode="train")
    losses = out.get("loss") if isinstance(out, dict) else None
    if not losses:
        raise RuntimeError(
            "student(batch, mode='train') returned no per-task losses under out['loss']; distillation needs at least one "
            "stacked head task."
        )
    return out


def distill_training_fn(models: Mapping[str, Any], batch: Any) -> dict[str, torch.Tensor]:
    """Student forward + its own per-task losses against the ``teacher_*`` labels (``loss/<task>`` keys)."""
    out = _student_loss(models, batch)
    return {loss_prediction_key(task): value for task, value in out["loss"].items()}


def distill_validation_fn(models: Mapping[str, Any], batch: Any) -> dict[str, Any]:
    """Validation forward: the loss keys PLUS the predictions dict."""
    out = _student_loss(models, batch)
    merged = dict(out)
    merged.update({loss_prediction_key(task): value for task, value in out["loss"].items()})
    return merged


def load_teacher(
    checkpoint: str,
    *,
    device: str | torch.device,
    high_precision: bool = True,
    wrapper: dict | None = None,
):
    """The frozen labelling teacher: a served toolkit model over a native checkpoint (a gradient model for conservative forces)."""
    from chi.inference.potential import ChiPotential
    from chi.inference.toolkit import ChiToolkitModel

    if wrapper:
        raise ValueError(f"training.distill.wrapper: no wrapper options are supported, got {sorted(wrapper)}")
    potential = ChiPotential.from_checkpoint(
        checkpoint, device=device, optimized=True, high_precision=bool(high_precision)
    )
    teacher = ChiToolkitModel(potential)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher.eval()
