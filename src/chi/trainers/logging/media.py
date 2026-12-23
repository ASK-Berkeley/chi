# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared wandb media builders (figures) used by both trainers' loggers.

Companion to ``chi.trainers.logging.keys`` (which single-sources key formats); this
single-sources the figures so both loggers render identical media. ``writer`` is
duck-typed: anything with ``log(dict, step)``. Guarded (a plotting failure must
never break training); matplotlib is optional: imported lazily with the Agg backend, figures skipped when it is absent.
"""

from __future__ import annotations

from typing import Any

from chi.trainers.logging.eval_diagnostics import _warn_once, matplotlib_available
from chi.trainers.logging.keys import CUTOFF_FIGURE_KEY


def build_cutoff_figure(
    cutoff_list: list[tuple[int, float]],
    alpha_list: list[tuple[int, float]],
    beta_list: list[tuple[int, float]],
    disp_cutoff: float,
    *,
    iteration: int,
    groups: int = 1,
    group_labels: list[str] | None = None,
    disp_cutoffs: list[float] | None = None,
):
    """The ``cutoffs_by_layer`` matplotlib figure (cutoff + alpha / beta by layer).

    ``cutoff_list`` / ``alpha_list`` / ``beta_list`` hold ``(index, value)`` pairs. With
    ``groups == 1`` the index is the layer. With per-head cutoff groups (``groups > 1``)
    the index is the FLAT ``layer * groups + group`` position the multi-process trainer logger collects,
    and every group becomes its own series over the layer axis (the flat index must never
    reach the x axis: that drew 60 points as one sawtooth, and a later "pick the widest
    group" reduction plotted every layer at x = 19). ``disp_cutoffs`` (one per embedding
    cutoff group) draws one dashed line per group; ``disp_cutoff`` is the single-envelope
    value (or group 0) used when it is absent. Pure: the caller logs / closes the figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    groups = max(int(groups or 1), 1)
    labels = list(group_labels or [])
    while len(labels) < groups:
        labels.append(f"g{len(labels)}" if groups > 1 else "attention")

    def _split(lst: list[tuple[int, float]]) -> list[list[tuple[int, float]]]:
        # flat index -> (layer, value) per group; group 0 alone for the plain path
        out: list[list[tuple[int, float]]] = [[] for _ in range(groups)]
        for i, v in lst:
            out[i % groups].append((i // groups, v))
        return out

    cut_by_g, alpha_by_g, beta_by_g = _split(cutoff_list), _split(alpha_list), _split(beta_list)
    has_ab = bool(alpha_list)
    n_plots = 1 + has_ab
    fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]
    colors = [f"C{g}" for g in range(groups)]

    ax = axes[0]
    for g in range(groups):
        if cut_by_g[g]:
            ax.plot(
                [i for i, _ in cut_by_g[g]],
                [v for _, v in cut_by_g[g]],
                marker="o",
                linewidth=2,
                markersize=4,
                color=colors[g],
                label=labels[g],
            )
    disp_lines = list(disp_cutoffs or ([disp_cutoff] if disp_cutoff > 0 else []))
    for g, dc in enumerate(disp_lines):
        if dc > 0:
            ax.axhline(
                dc,
                color=colors[g % groups] if len(disp_lines) > 1 else "tab:red",
                linestyle="--",
                label=f"disp_embedding {labels[g]}" if len(disp_lines) > 1 else "disp_embedding",
            )
    ax.legend(fontsize=8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cutoff")
    ax.set_title(f"Learned cutoffs by layer (step {iteration})")
    ax.grid(True, alpha=0.3)
    # Values cluster tightly around the init (~6.0), tripping matplotlib's offset
    # notation ("+6" corner + tiny deltas); useOffset=False shows the absolute value.
    ax.ticklabel_format(axis="y", useOffset=False)

    if has_ab:
        ax = axes[1]
        for g in range(groups):
            tag = f" {labels[g]}" if groups > 1 else ""
            if alpha_by_g[g]:
                ax.plot(
                    [i for i, _ in alpha_by_g[g]],
                    [v for _, v in alpha_by_g[g]],
                    marker="o",
                    color=colors[g],
                    label=f"\u03b1{tag}",
                )
            if beta_by_g[g]:
                ax.plot(
                    [i for i, _ in beta_by_g[g]],
                    [v for _, v in beta_by_g[g]],
                    marker="s",
                    linestyle="--",
                    color=colors[g],
                    label=f"\u03b2{tag}",
                )
        ax.set_xlabel("Layer")
        ax.set_ylabel("Value")
        ax.set_title(f"Envelope \u03b1/\u03b2 by layer (step {iteration})")
        ax.legend(fontsize=8, ncol=max(1, groups))
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(axis="y", useOffset=False)

    plt.tight_layout()
    return fig


def log_cutoff_figure(
    writer: Any,
    iteration: int,
    cutoff_list: list[tuple[int, float]],
    alpha_list: list[tuple[int, float]],
    beta_list: list[tuple[int, float]],
    disp_cutoff: float,
    *,
    groups: int = 1,
    group_labels: list[str] | None = None,
    disp_cutoffs: list[float] | None = None,
) -> None:
    """Log the ``cutoffs_by_layer`` figure (cutoff + alpha / beta by layer) as wandb media.

    See :func:`build_cutoff_figure` for the index convention (flat ``layer * groups +
    group`` when ``groups > 1``).
    """
    if not cutoff_list or not matplotlib_available():
        return
    fig = None
    try:
        import wandb

        fig = build_cutoff_figure(
            cutoff_list,
            alpha_list,
            beta_list,
            disp_cutoff,
            iteration=iteration,
            groups=groups,
            group_labels=group_labels,
            disp_cutoffs=disp_cutoffs,
        )
        writer.log({CUTOFF_FIGURE_KEY: wandb.Image(fig)}, iteration)
    except Exception as exc:
        _warn_once(f"cutoffs_by_layer figure failed: {exc!r}")
    finally:
        # Close even if writer.log raised, else the figure leaks each interval.
        if fig is not None:
            import matplotlib.pyplot as plt

            plt.close(fig)


__all__ = ["build_cutoff_figure", "log_cutoff_figure"]
