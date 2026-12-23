# SPDX-License-Identifier: Apache-2.0
"""Training losses of the stacked head groups of a Chi network.

The model package (``nvalchemi_models.models.chi``) ships the head groups with their prediction path, normalisers, element references
and transforms, and no loss. The loss is the trainer's: :class:`GroupLoss` holds the per-property :class:`BatchedLoss` modules of ONE
head group (built from the run config's slot specs: loss kind and per-slot coefficient) and computes that group's per-task losses from
its stacked predictions, reading the group's own transforms, tasks and (gradient heads) loss sigma tables. The formulas are the ones
the published recipes trained with.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from chi.trainers.shared import distributed as dist_utils


__all__ = ["BatchedLoss", "GroupLoss", "free_atom_mask", "voigt6_to_mandel"]


class BatchedLoss(nn.Module):
    """Stacked DDP-aware multi-task loss for K slots sharing ``loss_kind`` — one
    batched compute (one ``(K,)`` all-reduce, one per-slot coefficient multiply).

    ``loss_kind``:
    - ``"per_atom_mae"``: ``|pred/n - target/n|`` (energy); ``(K, S)``. ``n`` is
        the heavy-atom (Z>1) count when the caller supplies ``natoms_heavy``
        (H-rich systems are not down-weighted), else the atom count.
    - ``"l2_norm"``: ``||pred - target||_2`` on the trailing dim (forces);
        ``(K, P*N, C)``.

    The reduction is the mean with a GLOBAL denominator: sum every position, divide
    by ONE count shared by all slots, so slot k's contribution scales with ITS SHARE
    of the batch (the sampling mixture is the cross-head weighting).
    ``mean_over_positions`` picks the count, and picking wrong is a silent
    ``<natoms>``-fold error in the loss scale:

    - ``False`` (default): divide by ``batch_size``. Correct when ``loss_pos``
      holds one entry per SAMPLE — energy ``(K, S)`` and Voigt-stress ``(K, S)``.
    - ``True``: divide by the mask-weighted count of contributing (slot, POSITION)
      pairs, the batch's supervised atom count under routing ("one atom, one
      vote"). Required when ``loss_pos`` holds one entry per ATOM — forces
      ``(K, P*N)``.

    The DDP contract: the local sum is scaled by ``world_size / all_reduce(denom)``,
    so after DDP's gradient averaging the result is exactly the global ratio
    ``sum(all ranks) / denom(all ranks)``.
    """

    def __init__(
        self,
        num_slots: int,
        loss_kind: Literal["per_atom_mae", "l2_norm"],
        coefficients: torch.Tensor | None = None,
        mean_over_positions: bool = False,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.loss_kind = loss_kind
        self.mean_over_positions = mean_over_positions
        if coefficients is None:
            coefficients = torch.ones(num_slots)
        coefficients = torch.as_tensor(coefficients, dtype=torch.float32)
        if coefficients.shape != (num_slots,):
            raise ValueError(f"coefficients shape {tuple(coefficients.shape)} != ({num_slots},)")
        self.register_buffer("coefficients", coefficients)

    def _elementwise_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        natoms_per_position: torch.Tensor,
    ) -> torch.Tensor:
        """Per-position loss tensor (no reduction).

        Shapes:
        - ``per_atom_mae``: pred/target ``(K, S)`` → loss ``(K, S)``.
        - ``l2_norm``: pred/target ``(K, M, C)`` → loss ``(K, M)``.
        """
        target = torch.nan_to_num(target, posinf=0.0, neginf=0.0)
        if self.loss_kind == "per_atom_mae":
            err = pred / natoms_per_position - target / natoms_per_position
            return err.abs()
        if self.loss_kind == "l2_norm":
            # L2 norm on the trailing component dim (rotation-invariant).
            return torch.linalg.vector_norm(pred - target, ord=2, dim=-1)
        raise ValueError(f"Unsupported loss_kind={self.loss_kind!r}")

    @staticmethod
    def nonfinite_count(pred: torch.Tensor, mult_mask: torch.Tensor) -> torch.Tensor:
        """``(K,)`` int64: supervised entries (``mult_mask``) whose prediction is not finite (any component of a vector entry). Taken
        on the prediction the loss sees, BEFORE :meth:`forward`'s ``nan_to_num`` turns a non-finite slot loss into 0: the training
        loop's non-finite guard reads it (:class:`chi.trainers.toolkit.hooks.nonfinite_hook.NonFinitePredictionHook`). Device-side, no host sync."""
        ok = torch.isfinite(pred)
        if ok.dim() > mult_mask.dim():
            ok = ok.flatten(mult_mask.dim()).all(dim=-1)
        return (mult_mask & ~ok).flatten(1).sum(dim=1)

    def _energy_denom(
        self,
        natoms: torch.Tensor,
        natoms_heavy: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-structure denominator for ``per_atom_mae``: the heavy-atom count when
        supplied, else total atoms. Keep in sync with
        chi.trainers.mcore.model.loss.MCoreBatchedLoss."""
        if self.loss_kind == "per_atom_mae" and natoms_heavy is not None:
            return natoms_heavy
        return natoms

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mult_mask: torch.Tensor,
        natoms: torch.Tensor,
        batch_size: torch.Tensor | None = None,
        natoms_heavy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``(K,)`` per-slot losses, multiplied by coefficients.

        Args:
            pred, target: stacked tensors (see ``_elementwise_loss``).
            mult_mask: bool True at valid positions — ``(K, S)`` energy,
                ``(K, P*N)`` forces.
            natoms: ``(S,)`` long, shared across slots.
            batch_size: scalar ``sample_mask.sum()``, the per-sample denominator
                (``mean_over_positions=False``).
            natoms_heavy: optional ``(S,)`` heavy-atom count (see ``_energy_denom``).
        """
        natoms_per_position = self._energy_denom(natoms, natoms_heavy).to(pred.dtype)  # (S,)

        # Per-position loss × mult_mask (zero out padding/invalid).
        loss_pos = self._elementwise_loss(pred, target, natoms_per_position)
        loss_pos = loss_pos * mult_mask.to(loss_pos.dtype)

        # No defensive ``.clone()`` on ``denom`` below: ``all_reduce`` clones
        # internally and ``denom`` only feeds non-mutating post-reduce ops.
        per_slot = loss_pos.sum(dim=tuple(range(1, loss_pos.dim())))
        if self.mean_over_positions:
            # GLOBAL count of contributing (slot, position) pairs: ONE scalar shared by
            # every slot. Under routing every sample has exactly one owning slot, so
            # this is the batch's supervised atom count.
            denom = mult_mask.to(per_slot.dtype).sum()
        else:
            # Divide by ``batch_size`` when the caller flat-pads, else by
            # ``loss.numel() / K`` per slot (the semantics of the multi-process trainer).
            denom = (
                batch_size
                if batch_size is not None
                else torch.tensor(
                    loss_pos.shape[1] if loss_pos.dim() > 1 else 1,
                    dtype=per_slot.dtype,
                    device=per_slot.device,
                )
            )

        # ``loss.compute_loss`` reduces the per-sample ``batch_size`` ONCE per step and parks the result on the tensor, so
        # the energy and stress losses (and every stack group) share one collective instead of one each. The forces
        # denominator (a mask count, known only here) keeps its own.
        global_denom = getattr(denom, "_chi_global", None) if denom is batch_size else None
        if global_denom is None:
            global_denom = dist_utils.all_reduce(denom, device=per_slot.device)
        # The floor only avoids 0/0 when nothing contributed (per_slot is 0 there too).
        global_denom = global_denom.clamp(min=1.0).to(per_slot.dtype)
        per_slot = per_slot * dist_utils.get_world_size() / global_denom

        per_slot = torch.nan_to_num(per_slot, nan=0.0, posinf=0.0, neginf=0.0)
        return per_slot * self.coefficients.to(per_slot.dtype)


# Stacked predictions container


def free_atom_mask(batch) -> torch.Tensor:
    """``(1, P, N)`` real AND free atoms (``batch.fixed == 0``): the force loss and the force metrics skip atoms fixed in the
    reference DFT."""
    return (batch.atom_mask & (batch.fixed == 0)).unsqueeze(0)


_MANDEL_SCALE = (1.0, 1.0, 1.0, 2.0**0.5, 2.0**0.5, 2.0**0.5)
_MANDEL_SCALE_CACHE: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}


def voigt6_to_mandel(stress: torch.Tensor) -> torch.Tensor:
    """``(..., 6)`` Voigt → Mandel: scale the three SHEAR components by ``√2``.

    Voigt-6 is not an orthonormal coordinate system for symmetric rank-2 tensors:
    ``‖S‖_Voigt² = Σ_i S_ii² + Σ_{i<j} S_ij²`` counts each off-diagonal once, while
    the tensor's Frobenius norm counts it TWICE
    (``‖S‖_F² = Σ_i S_ii² + 2 Σ_{i<j} S_ij²``). So a plain Euclidean norm over
    Voigt-6 is NOT invariant under ``S -> R S Rᵀ`` — rotating a structure changes
    the stress loss even though the physics is unchanged. Mandel coordinates
    ``(xx, yy, zz, √2·yz, √2·xz, √2·xy)`` restore ``‖·‖₂ = ‖S‖_F``, so both the
    magnitude-arcsinh compression (which measures ``‖·‖``) and the ``l2_norm``
    residual become rotation-invariant.

    Applied to prediction AND target inside the gradient stress loss only — it is
    a loss-side change of coordinates, never applied to a returned prediction
    (``predict`` keeps ASE-convention Voigt).
    """
    if torch.compiler.is_compiling():
        return stress * torch.tensor(_MANDEL_SCALE, dtype=stress.dtype, device=stress.device)
    # one H2D per (dtype, device): a fresh ``torch.tensor(..., device=cuda)`` is a pageable blocking copy that waits for
    # every kernel queued before it (twice per gradient step, mid-loss)
    key = (stress.dtype, stress.device)
    scale = _MANDEL_SCALE_CACHE.get(key)
    if scale is None:
        scale = _MANDEL_SCALE_CACHE[key] = torch.tensor(_MANDEL_SCALE, dtype=stress.dtype, device=stress.device)
    return stress * scale


def _stack_targets(batch, task_names, shape, device, dtype) -> torch.Tensor:
    """Stack per-slot targets from ``batch.targets`` along K; ``None``-task slots stay NaN so the ``isfinite`` mask zeros them."""
    out = torch.full(shape, float("nan"), device=device, dtype=dtype)
    for k, name in enumerate(task_names):
        if name is None:
            continue
        t = batch.targets[name].to(dtype)
        if t.dim() == 2 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        out[k] = t
    return out


def _natoms_heavy(batch) -> torch.Tensor:
    """``(S,)`` heavy-atom (Z>1) count per structure, clamp(min=1): the energy loss's per-structure denominator."""
    heavy = ((batch.atomic_numbers > 1) & batch.atom_mask).to(torch.float32)
    sid = batch.sample_id.clamp(min=0).view(-1)
    nh = torch.zeros(batch.natoms.shape[0], device=heavy.device, dtype=torch.float32)
    nh.scatter_add_(0, sid, heavy.view(-1))
    return nh.clamp(min=1)


class GroupLoss(nn.Module):
    """The losses of one stacked head group (``group``: a head group of ``ChiForAtomisticsBase.heads``; not registered here, so
    its weights stay the network's). ``gradient``: the group predicts forces / stress as autograd of the energy (Mandel stress,
    optional magnitude-arcsinh sigma tables)."""

    def __init__(
        self,
        group: nn.Module,
        *,
        energy_loss: BatchedLoss | None,
        forces_loss: BatchedLoss | None,
        stress_loss: BatchedLoss | None,
        gradient: bool,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_group", group)
        self.energy_loss = energy_loss
        self.forces_loss = forces_loss
        self.stress_loss = stress_loss
        self.gradient = bool(gradient)

    @property
    def group(self) -> nn.Module:
        return self._group

    def forward(
        self, stacked, batch, batch_size: torch.Tensor, nonfinite: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Per-task losses ``{task: scalar}`` of the group's stacked predictions. With ``nonfinite`` (a dict the caller owns) each
        task's count of non-finite predictions on its supervised entries is added under the task's name (a 0-dim int64 device
        tensor, :meth:`BatchedLoss.nonfinite_count`)."""
        g = self.group
        if stacked.energy_stack is None and stacked.forces_stack is None and stacked.stress_stack is None:
            return {}
        safe_natoms = batch.natoms.clamp(min=1)
        e = self._energy(stacked.energy_stack, batch, batch_size, safe_natoms) if g.has_energy else None
        f = self._forces(stacked.forces_stack, batch, batch_size, safe_natoms) if g.has_forces else None
        s = self._stress(stacked.stress_stack, batch, batch_size, safe_natoms) if g.has_stress else None
        out: dict[str, torch.Tensor] = {}
        for res, tasks in ((e, g.energy_tasks), (f, g.forces_tasks), (s, g.stress_tasks)):
            if res is None:
                continue
            losses, counts = res
            for k, task in enumerate(tasks):
                if task is not None:
                    out[task] = losses[k]
                    if nonfinite is not None:
                        nonfinite[task] = counts[k]
        return out

    def _energy(self, energy_stack, batch, batch_size, safe_natoms) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.group
        if g.energy_transform is None or self.energy_loss is None:
            raise RuntimeError("energy_transform and energy_loss must be set")
        targets = _stack_targets(
            batch, list(g.energy_tasks), (g.head.num_slots, batch.natoms.shape[0]), energy_stack.device, torch.float64
        )
        if g.energy_atom_transform:
            energy_stack = g.energy_transform.normalizer.norm(energy_stack, batch)
        mask = torch.isfinite(targets)
        loss = self.energy_loss(
            energy_stack,
            g.energy_transform.normalize_targets(targets, batch),
            mult_mask=mask,
            natoms=safe_natoms,
            batch_size=batch_size,
            natoms_heavy=_natoms_heavy(batch),
        )
        return loss, BatchedLoss.nonfinite_count(energy_stack, mask)

    def _forces(self, forces_stack, batch, batch_size, safe_natoms) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.group
        if self.forces_loss is None:
            raise RuntimeError("forces_loss must be set")
        K = g.head.num_slots
        P, N = batch.atom_mask.shape
        targets = _stack_targets(batch, list(g.forces_tasks), (K, P, N, 3), forces_stack.device, forces_stack.dtype)
        mask = torch.isfinite(targets).all(dim=-1) & free_atom_mask(batch)
        M = P * N
        pred = forces_stack.permute(2, 0, 1, 3).contiguous()
        sigma = getattr(g, "forces_loss_sigma", None) if self.gradient else None
        if sigma is not None:
            targets = sigma.magnitude_asinh(targets, batch)
            pred = sigma.magnitude_asinh(pred, batch)
        elif not self.gradient and g.forces_transform is not None:
            targets = g.forces_transform.normalize_targets(targets, batch)
        loss = self.forces_loss(
            pred.view(K, M, 3),
            targets.view(K, M, 3),
            mult_mask=mask.view(K, M),
            natoms=safe_natoms,
            batch_size=batch_size,
        )
        return loss, BatchedLoss.nonfinite_count(pred.view(K, M, 3), mask.view(K, M))

    def _stress(self, stress_stack, batch, batch_size, safe_natoms) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.group
        if self.stress_loss is None:
            raise RuntimeError("stress_loss must be set")
        K = g.head.num_slots
        targets = _stack_targets(
            batch, list(g.stress_tasks), (K, batch.natoms.shape[0], 6), stress_stack.device, stress_stack.dtype
        )
        mask = torch.isfinite(targets).all(dim=-1)
        if self.gradient:
            normed_t, normed_p = voigt6_to_mandel(targets), voigt6_to_mandel(stress_stack)
            sigma = getattr(g, "stress_loss_sigma", None)
            if sigma is not None:
                normed_t, normed_p = sigma.magnitude_asinh(normed_t, batch), sigma.magnitude_asinh(normed_p, batch)
        else:
            normed_t = (
                g.stress_transform.normalize_targets(targets, batch) if g.stress_transform is not None else targets
            )
            normed_p = stress_stack
        loss = self.stress_loss(normed_p, normed_t, mult_mask=mask, natoms=safe_natoms, batch_size=batch_size)
        return loss, BatchedLoss.nonfinite_count(normed_p, mask)
