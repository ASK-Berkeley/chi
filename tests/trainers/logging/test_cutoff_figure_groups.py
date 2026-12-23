# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``cutoffs_by_layer`` with per-head cutoff groups: one series per group over the LAYER axis.

The multi-process trainer logger collects the flat ``layer * groups + group`` index. The figure must split
it back into groups (the flat index on the x axis drew a sawtooth; a later widest-group
reduction leaked its loop variable and plotted every layer at x = 19).
"""

from chi.trainers.logging.media import build_cutoff_figure


def _flat(groups, per_group):
    # per_group[g] = list of per-layer values -> flat (layer * groups + g, value)
    out = []
    for layer in range(len(per_group[0])):
        for g in range(groups):
            out.append((layer * groups + g, per_group[g][layer]))
    return out


def test_groups_become_series_over_layers():
    import matplotlib

    matplotlib.use("Agg")
    layers = 5
    cuts = [[3.0 + 0.1 * i for i in range(layers)], [7.0 + 0.2 * i for i in range(layers)], [30.0] * layers]
    alphas = [[5.0] * layers, [6.0] * layers, [9.0] * layers]
    betas = [[4.0] * layers, [4.5] * layers, [3.0] * layers]
    fig = build_cutoff_figure(
        _flat(3, cuts),
        _flat(3, alphas),
        _flat(3, betas),
        3.8,
        iteration=1000,
        groups=3,
        group_labels=["g0 (cap 6 A)", "g1 (cap 12 A)", "g2 (cap 30 A)"],
        disp_cutoffs=[3.8, 7.4, 23.7],
    )
    try:
        ax_cut, ax_ab = fig.axes
        series = {ln.get_label(): ln for ln in ax_cut.get_lines()}
        for g, label in enumerate(["g0 (cap 6 A)", "g1 (cap 12 A)", "g2 (cap 30 A)"]):
            xs, ys = series[label].get_xdata(), series[label].get_ydata()
            assert list(xs) == list(range(layers)), (label, list(xs))
            assert list(ys) == cuts[g]
        disp = [ln for ln in ax_cut.get_lines() if ln.get_label().startswith("disp_embedding")]
        assert sorted(float(ln.get_ydata()[0]) for ln in disp) == [3.8, 7.4, 23.7]
        assert max(float(x) for ln in ax_cut.get_lines() for x in ln.get_xdata()) < layers  # never the flat index
        ab = {ln.get_label(): ln for ln in ax_ab.get_lines()}
        assert list(ab["α g2 (cap 30 A)"].get_ydata()) == [9.0] * layers
        assert list(ab["β g0 (cap 6 A)"].get_xdata()) == list(range(layers))
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)


def test_single_group_is_the_plain_layer_plot():
    import matplotlib

    matplotlib.use("Agg")
    cut = [(i, 6.0 + i) for i in range(4)]
    fig = build_cutoff_figure(cut, [(i, 7.5) for i in range(4)], [(i, 5.0) for i in range(4)], 30.0, iteration=7)
    try:
        ax = fig.axes[0]
        attn = [ln for ln in ax.get_lines() if ln.get_label() == "attention"][0]
        assert list(attn.get_xdata()) == [0, 1, 2, 3] and list(attn.get_ydata()) == [6.0, 7.0, 8.0, 9.0]
        assert [ln.get_label() for ln in ax.get_lines() if ln.get_label().startswith("disp")] == ["disp_embedding"]
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)
