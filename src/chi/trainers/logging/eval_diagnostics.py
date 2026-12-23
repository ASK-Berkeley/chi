# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Eval-time Chi diagnostics: momentum conservation + error-vs-property bars.

Shared by both trainers (torch-only). Per-LoT lifecycle: ``record`` each eval
microbatch, ``gather`` once at eval end (a collective — must run on every rank),
``log`` on the writer rank. Every public entry point is guarded so a diagnostics
failure can never break eval.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


__all__ = ["EvalDiagnostics"]

_WARNED: set[str] = set()


def _warn_once(message: str) -> None:
    if message in _WARNED:
        return
    _WARNED.add(message)
    print(f"[chi-eval-diag] {message}", flush=True)


def matplotlib_available() -> bool:
    """matplotlib is optional (not a declared dependency): figures are skipped, with one message, when it is absent."""
    import importlib.util

    if importlib.util.find_spec("matplotlib") is not None:
        return True
    _warn_once("matplotlib is not installed: diagnostic figures are skipped (pip install matplotlib to enable them)")
    return False


# Per-system property columns to bucket against.
_PROPERTIES: tuple[tuple[str, str], ...] = (
    ("natoms", "system size (atoms)"),
    ("diameter", "bbox diameter [Å]"),
    ("charge", "charge"),
    ("spin", "spin multiplicity"),
    ("cell_volume", "cell volume [Å³]"),
)
_METRICS: tuple[tuple[str, str], ...] = (
    ("energy_mae_per_atom", "energy/atom MAE [eV]"),
    ("forces_mae", "force MAE [eV/Å]"),
)
_PROP_KEYS = tuple(k for k, _ in _PROPERTIES)
_METRIC_KEYS = tuple(k for k, _ in _METRICS)
# Every per-system column carried through record -> gather -> log.
_COLUMNS = _PROP_KEYS + _METRIC_KEYS + ("net_force_norm", "net_force_norm_per_atom")


def _lot_label(forces_task: str) -> str:
    """Level-of-theory label from a forces task name (drop ``_forces``)."""
    return forces_task.removesuffix("_forces")


class EvalDiagnostics:
    """Per-LoT eval-diagnostics accumulator (momentum + error-vs-property)."""

    def __init__(self, *, enabled: bool = True, bins: int = 8) -> None:
        self.enabled = bool(enabled)
        self.bins = max(2, int(bins))
        # lot -> column -> list of per-microbatch 1-D numpy arrays.
        self._data: dict[str, dict[str, list[np.ndarray]]] = {}

    def reset(self) -> None:
        self._data = {}

    @torch.no_grad()
    def record(self, model: Any, predictions: dict[str, Any], batch: Any) -> None:
        """Accumulate this eval microbatch's per-system rows (guarded)."""
        if not self.enabled:
            return
        try:
            self._record(model, predictions, batch)
        except Exception as exc:  # diagnostics must never break eval
            _warn_once(f"record failed: {exc!r}")

    def _record(self, model: Any, predictions: dict[str, Any], batch: Any) -> None:
        # Head groups live on ``.model.heads`` for the multi-process trainer wrapper but ``.heads``
        # on the plain model (its ``.model`` is the bare backbone).
        inner = getattr(model, "model", None)
        heads = getattr(inner, "heads", None) if inner is not None else None
        if not heads:
            heads = getattr(model, "heads", None)
        if not heads or not hasattr(model, "denormalize_predictions"):
            return
        denorm = model.denormalize_predictions(predictions, batch)
        s = int(batch.num_samples)
        sid = batch.sample_id.clamp(min=0).reshape(-1)  # (P*N,) global sample idx
        amask = batch.atom_mask.reshape(-1)
        free = amask & (batch.fixed == 0).reshape(-1)
        pos = batch.pos.reshape(-1, 3).to(torch.float32)

        sample_mask = batch.sample_mask.reshape(s)
        natoms = batch.natoms.reshape(s).to(torch.float32)
        cell = batch.cell.reshape(s, 3, 3).to(torch.float32)
        cell_volume = torch.det(cell).abs()
        sys_props = {
            "natoms": natoms,
            "diameter": _bbox_diameter(pos, sid, amask, s),
            "charge": batch.charge.reshape(s).to(torch.float32),
            "spin": batch.spin.reshape(s).to(torch.float32),
            "cell_volume": cell_volume,
        }

        for head in heads.values():
            etasks = getattr(head, "energy_tasks", ()) or ()
            ftasks = getattr(head, "forces_tasks", ()) or ()
            for etask, ftask in zip(etasks, ftasks):
                self._record_slot(etask, ftask, denorm, batch, s, sid, free, sample_mask, natoms, sys_props)

    def _record_slot(
        self,
        etask: str | None,
        ftask: str | None,
        denorm: dict[str, Any],
        batch: Any,
        s: int,
        sid: torch.Tensor,
        free: torch.Tensor,
        sample_mask: torch.Tensor,
        natoms: torch.Tensor,
        sys_props: dict[str, torch.Tensor],
    ) -> None:
        if etask is None or ftask is None:
            return
        etgt = batch.targets.get(etask)
        ftgt = batch.targets.get(ftask)
        epred = denorm.get(etask, {}).get("energy")
        fpred = denorm.get(ftask, {}).get("forces")
        if etgt is None or ftgt is None or epred is None or fpred is None:
            return
        # This LoT's systems: finite energy target (others NaN by routing), not padding.
        emask = torch.isfinite(etgt.reshape(s)) & sample_mask
        if int(emask.sum()) == 0:
            return

        fpred_f = fpred.reshape(-1, 3).to(torch.float32)
        ftgt_f = ftgt.reshape(-1, 3).to(torch.float32)
        fok = torch.isfinite(ftgt_f).all(dim=-1) & free  # this LoT's free atoms
        idx_atom = sid[fok]

        # Momentum: net predicted force per system, ‖Σ F_i‖.
        net = torch.zeros(s, 3, device=fpred_f.device).index_add_(0, idx_atom, fpred_f[fok])
        net_norm = net.norm(dim=-1)

        # Force MAE per system (mean per-atom ‖ΔF‖).
        ferr = (fpred_f - ftgt_f).norm(dim=-1)
        fsum = torch.zeros(s, device=ferr.device).index_add_(0, idx_atom, ferr[fok])
        fcnt = torch.zeros(s, device=ferr.device).index_add_(0, idx_atom, torch.ones_like(ferr[fok]))
        forces_mae = fsum / fcnt.clamp(min=1.0)

        eerr = (epred.reshape(s).to(torch.float32) - etgt.reshape(s).to(torch.float32)).abs()
        energy_mae_pa = eerr / natoms.clamp(min=1.0)

        cols: dict[str, torch.Tensor] = dict(sys_props)
        cols["energy_mae_per_atom"] = energy_mae_pa
        cols["forces_mae"] = forces_mae
        cols["net_force_norm"] = net_norm
        cols["net_force_norm_per_atom"] = net_norm / natoms.clamp(min=1.0)

        idx = emask.nonzero(as_tuple=False).reshape(-1)
        store = self._data.setdefault(_lot_label(ftask), {c: [] for c in _COLUMNS})
        for col in _COLUMNS:
            store[col].append(cols[col][idx].detach().cpu().numpy().astype(np.float64))

    def gather(self, *, group: Any = None, dist_ok: bool = False) -> dict[str, dict[str, np.ndarray]]:
        """Concatenate local rows, all-gather across DP, then reset.

        Collective (``all_gather_object``) — must run on every rank. Returns merged
        ``{lot: {column: array}}``.
        """
        local = {
            lot: {c: (np.concatenate(v) if v else np.empty(0, dtype=np.float64)) for c, v in cols.items()}
            for lot, cols in self._data.items()
        }
        self.reset()
        if not (self.enabled and dist_ok):
            return local
        try:
            world = (
                torch.distributed.get_world_size(group=group)
                if group is not None
                else torch.distributed.get_world_size()
            )
            gathered: list[Any] = [None] * world
            torch.distributed.all_gather_object(gathered, local, group=group)
        except Exception as exc:  # never break eval on a gather hiccup
            _warn_once(f"gather failed: {exc!r}")
            return local
        merged: dict[str, dict[str, np.ndarray]] = {}
        for part in gathered:
            if not part:
                continue
            for lot, cols in part.items():
                dst = merged.setdefault(lot, {})
                for c, arr in cols.items():
                    dst[c] = np.concatenate([dst[c], arr]) if c in dst else arr
        return merged

    def log(self, merged: dict[str, dict[str, np.ndarray]] | None, writer: Any, iteration: int) -> None:
        """Render the momentum scalars/bar + error-vs-property figures (guarded)."""
        if writer is None or not merged:
            return
        try:
            self._log(merged, writer, int(iteration))
        except Exception as exc:  # logging must never break eval
            _warn_once(f"log failed: {exc!r}")

    def _log(self, merged: dict[str, dict[str, np.ndarray]], writer: Any, iteration: int) -> None:
        lots = sorted(merged)
        # Momentum conservation: per-LoT mean net force, as scalars + a bar.
        nf = {lot: _safe_mean(merged[lot].get("net_force_norm")) for lot in lots}
        nf_pa = {lot: _safe_mean(merged[lot].get("net_force_norm_per_atom")) for lot in lots}
        scalars: dict[str, float] = {}
        for lot in lots:
            if nf[lot] is not None:
                scalars[f"val/net_force_norm/{lot}"] = nf[lot]
            if nf_pa[lot] is not None:
                scalars[f"val/net_force_norm_per_atom/{lot}"] = nf_pa[lot]
        if scalars:
            writer.log(scalars, iteration)
        _log_net_force_bar(nf_pa, writer, iteration)

        # One figure per property, subplot per LoT, only where the property varies
        # (so charge/spin show just the LoTs that have them).
        for prop_key, prop_label in _PROPERTIES:
            _log_err_vs_property(merged, lots, prop_key, prop_label, self.bins, writer, iteration)


def _safe_mean(arr: np.ndarray | None) -> float | None:
    if arr is None or arr.size == 0:
        return None
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else None


def _bbox_diameter(pos: torch.Tensor, sid: torch.Tensor, amask: torch.Tensor, s: int) -> torch.Tensor:
    """Per-system bounding-box diagonal (a cheap, PBC-agnostic size proxy)."""
    big = torch.finfo(torch.float32).max
    mx = torch.full((s, 3), -big, device=pos.device)
    mn = torch.full((s, 3), big, device=pos.device)
    if int(amask.sum()) > 0:
        mx.index_reduce_(0, sid[amask], pos[amask], "amax", include_self=True)
        mn.index_reduce_(0, sid[amask], pos[amask], "amin", include_self=True)
    diam = (mx - mn).norm(dim=-1)
    # Empty systems keep ±big sentinels -> huge; zero them.
    diam = torch.where(torch.isfinite(diam) & (diam < 1e6), diam, torch.zeros_like(diam))
    return diam


def _property_bins(prop: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Bin a per-system property to ``(centers, bin_idx)``, or ``None``.

    ``None`` when <2 distinct values (drops the panel — keeps charge/spin to the
    LoTs that vary them). Discrete props get one bin per value; continuous ones
    quantile bins.
    """
    finite = np.isfinite(prop)
    vals = prop[finite]
    if vals.size == 0:
        return None
    uniq = np.unique(vals)
    if uniq.size < 2:
        return None  # constant -> skip
    if uniq.size <= bins:
        # Discrete: one bar per distinct value (quantiles collapse on skewed ints).
        return uniq.astype(np.float64), np.searchsorted(uniq, prop)
    edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 3:
        return None
    idx = np.clip(np.digitize(prop, edges[1:-1], right=False), 0, edges.size - 2)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, idx


def _err_vs_property_panel(
    cols: dict[str, np.ndarray], prop_key: str, bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-bin (centers, force MAE, energy/atom MAE, counts) for one LoT, or None."""
    prop = cols.get(prop_key)
    force = cols.get("forces_mae")
    energy = cols.get("energy_mae_per_atom")
    if prop is None or force is None or energy is None or prop.size == 0:
        return None
    binned = _property_bins(prop, bins)
    if binned is None:
        return None
    centers, idx = binned
    centers_out, fmeans, emeans, counts = [], [], [], []
    for b in range(centers.size):
        sel = idx == b
        n = int(sel.sum())
        if n == 0:
            continue
        fv = force[sel][np.isfinite(force[sel])]
        ev = energy[sel][np.isfinite(energy[sel])]
        centers_out.append(float(centers[b]))
        fmeans.append(float(fv.mean()) if fv.size else float("nan"))
        emeans.append(float(ev.mean()) if ev.size else float("nan"))
        counts.append(n)
    if len(centers_out) < 2:
        return None
    return np.asarray(centers_out), np.asarray(fmeans), np.asarray(emeans), np.asarray(counts)


def _subplot_grid(n: int) -> tuple[int, int]:
    cols = min(3, max(1, n))
    rows = math.ceil(n / cols)
    return rows, cols


def _log_net_force_bar(nf_pa: dict[str, float | None], writer: Any, iteration: int) -> None:
    """Bar of per-LoT mean net force per atom (momentum conservation)."""
    items = [(lot, v) for lot, v in sorted(nf_pa.items()) if v is not None]
    if not items or not matplotlib_available():
        return
    fig = None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import wandb
        from matplotlib import pyplot as plt

        labels = [lot for lot, _ in items]
        vals = [v for _, v in items]
        fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(items)), 4))
        ax.bar(range(len(items)), vals, color="tab:red")
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("mean ‖Σ F‖ / atom [eV/Å]")
        ax.set_title(f"Momentum conservation: net force per atom by LoT (step {iteration})")
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        writer.log({"eval_net_force_per_atom": wandb.Image(fig)}, iteration)
    except Exception as exc:
        _warn_once(f"net-force bar failed: {exc!r}")
    finally:
        if fig is not None:
            import matplotlib.pyplot as plt

            plt.close(fig)


def _log_err_vs_property(
    merged: dict[str, dict[str, np.ndarray]],
    lots: list[str],
    prop_key: str,
    prop_label: str,
    bins: int,
    writer: Any,
    iteration: int,
) -> None:
    """One figure per property: force MAE + energy/atom MAE as two bars per bin.

    Subplot per LoT, only where the property varies. The two metrics differ in
    units, so they share a twin y-axis (blue left = force, orange right = energy).
    """
    panels = [(lot, p) for lot in lots if (p := _err_vs_property_panel(merged[lot], prop_key, bins)) is not None]
    if not panels or not matplotlib_available():
        return
    fig = None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import wandb
        from matplotlib import pyplot as plt

        rows, ncols = _subplot_grid(len(panels))
        fig, axes = plt.subplots(rows, ncols, figsize=(5.2 * ncols, 3.4 * rows), squeeze=False)
        flat = [ax for row in axes for ax in row]
        width = 0.4
        for ax, (lot, (centers, fmeans, emeans, counts)) in zip(flat, panels):
            x = np.arange(len(centers))
            ax2 = ax.twinx()
            b1 = ax.bar(x - width / 2, fmeans, width, color="tab:blue", label="force MAE")
            b2 = ax2.bar(x + width / 2, emeans, width, color="tab:orange", label="energy/atom MAE")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{c:.3g}" for c in centers], rotation=45, ha="right", fontsize=7)
            ax.set_title(f"{lot}  (n={int(counts.sum())})", fontsize=9)
            ax.set_xlabel(prop_label, fontsize=8)
            ax.set_ylabel("force MAE [eV/Å]", fontsize=8, color="tab:blue")
            ax2.set_ylabel("energy/atom MAE [eV]", fontsize=8, color="tab:orange")
            ax.tick_params(axis="y", labelcolor="tab:blue")
            ax2.tick_params(axis="y", labelcolor="tab:orange")
            ax.grid(True, axis="y", alpha=0.3)
        flat[0].legend(handles=[b1, b2], loc="upper left", fontsize=7)
        for ax in flat[len(panels) :]:
            ax.axis("off")
        fig.suptitle(f"force & energy/atom MAE vs {prop_label} (step {iteration})")
        plt.tight_layout()
        writer.log({f"eval_err_vs_{prop_key}": wandb.Image(fig)}, iteration)
    except Exception as exc:
        _warn_once(f"err-vs-{prop_key} figure failed: {exc!r}")
    finally:
        if fig is not None:
            import matplotlib.pyplot as plt

            plt.close(fig)
