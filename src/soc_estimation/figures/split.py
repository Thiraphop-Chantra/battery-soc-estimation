"""Split figures: the role of every cycle in every scheme, and the similarity evidence."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from soc_estimation.data.split import cv_folds, scheme_rows
from soc_estimation.figures.common import (
    DASH,
    WIDTH,
    Inputs,
    cell_style,
    cells,
    col,
    end_label,
    panel,
    where,
)
from soc_estimation.style import Theme

ROLE_TEXT = {
    "train": "train",
    "val": "validation",
    "test": "test",
    "buffer": "buffer (never used)",
    "purge": "purged from this fold",
    "unused": "not used by this scheme",
}
SCHEME_TEXT = {
    "main": "main",
    "temporal": "temporal",
    "cross_B0005": "cross-cell,\ntrained on B0005",
    "cross_B0007": "cross-cell,\ntrained on B0007",
}


def _role_patch(theme: Theme, role: str) -> dict:
    return {
        "facecolor": theme.role[role],
        "edgecolor": theme.bg,
        "hatch": theme.hatch.get(role),
        "hatchcolor": theme.hatch_colour(role),
        "linewidth": 0.0,
    }


def _strip(ax: Axes, y: float, roles: list[str], theme: Theme, height: float = 0.8) -> None:
    """One row of cycle cells, merged into runs of the same role."""
    start = 0
    for i in range(1, len(roles) + 1):
        if i == len(roles) or roles[i] != roles[start]:
            ax.add_patch(
                Rectangle(
                    (start + 0.5, y - height / 2),
                    i - start,
                    height,
                    **_role_patch(theme, roles[start]),
                )
            )
            start = i


def split_map(inputs: Inputs, theme: Theme) -> Figure:
    """Capacity with the test blocks, the role of each cycle per scheme, and the CV folds."""
    split = inputs.split
    fig = plt.figure(figsize=(WIDTH, 5.9), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.6, 0.9])
    ax0 = fig.add_subplot(grid[0])
    cyc = inputs.tables.cycles
    for name, (first, last) in split.spec["test_blocks"].items():
        ax0.axvspan(first - 0.5, last + 0.5, color=theme.role["test"], alpha=0.22, lw=0)
        ax0.text(
            (first + last) / 2,
            0.97,
            name,
            transform=ax0.get_xaxis_transform(),
            ha="center",
            va="top",
            color=theme.text,
            fontsize=7.5,
        )
    for name, (first, _last) in split.spec["stages"].items():
        if first > 1:
            ax0.axvline(first - 0.5, color=theme.muted, lw=0.6, ls=(0, (1, 2)))
        ax0.text(
            first + 1,
            0.04,
            name,
            transform=ax0.get_xaxis_transform(),
            color=theme.muted,
            fontsize=7,
        )
    for b in cells(inputs):
        c = where(cyc, cyc["battery"] == b).sort_values(by="cycle")
        ax0.plot(col(c, "cycle"), col(c, "capacity_ah"), lw=1.0, **cell_style(theme, b))
        end_label(ax0, float(col(c, "cycle")[-1]), float(col(c, "capacity_ah")[-1]), b, theme.text)
    ax0.set_ylabel("Capacity (Ah)")
    ax0.set_ylim(top=2.0)
    ax0.set_xlim(0.5, 168.5)
    ax0.tick_params(labelbottom=False)
    blocks, stages = list(split.spec["test_blocks"]), list(split.spec["stages"])
    panel(
        ax0,
        "a",
        f"Test blocks {blocks[0]}{DASH}{blocks[-1]}, one in each life stage "
        f"{stages[0]}{DASH}{stages[-1]}",
    )

    ax1 = fig.add_subplot(grid[1], sharex=ax0)
    labels = []
    y = 0
    for scheme in split.spec["schemes"]:
        rows = scheme_rows(split, scheme)
        ys = []
        for b in cells(inputs):
            r = where(rows, rows["battery"] == b).sort_values(by="cycle")
            _strip(ax1, y, list(col(r, "role", str)), theme)
            labels.append((y, b))
            ys.append(y)
            y -= 1
        ax1.annotate(
            str(SCHEME_TEXT.get(scheme, scheme)),
            (0, sum(ys) / len(ys)),
            xycoords=("axes fraction", "data"),
            xytext=(-36, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=theme.text,
            fontsize=8,
            annotation_clip=False,
        )
        y -= 0.4
    ax1.set_yticks([p for p, _ in labels], [t for _, t in labels])
    ax1.set_ylim(y + 0.5, 0.7)
    ax1.grid(False)
    ax1.tick_params(left=False, bottom=False, labelbottom=False)
    for side in ("left", "bottom"):
        ax1.spines[side].set_visible(False)
    panel(ax1, "b", "Final fit and test of each scheme (every test row is shared)")

    ax2 = fig.add_subplot(grid[2], sharex=ax0)
    pool = where(split.cycles, split.cycles["battery"] == cells(inputs)[0])
    main_role = dict(zip(col(pool, "cycle", int), col(pool, "main_role", str), strict=True))
    fold_labels = []
    for f, fold in enumerate(cv_folds(split, "main")):
        val = {c for _, c in fold.val}
        purge = {c for _, c in fold.purge}
        roles = []
        for c in range(1, split.spec["n_cycles"] + 1):
            if c in val:
                roles.append("val")
            elif c in purge:
                roles.append("purge")
            elif main_role[c] == "pool":
                roles.append("train")
            else:
                roles.append("unused")
        _strip(ax2, -f, roles, theme)
        fold_labels.append((-f, f"fold {f}"))
    ax2.set_yticks([p for p, _ in fold_labels], [t for _, t in fold_labels])
    ax2.set_ylim(-len(fold_labels) + 0.4, 0.6)
    ax2.grid(False)
    ax2.tick_params(left=False)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("Discharge cycle")
    panel(ax2, "c", "Main scheme: 4 purged CV folds in the pool (the same for both cells)")
    handles = [
        Patch(
            **{**_role_patch(theme, r), "edgecolor": theme.spine, "linewidth": 0.5},
            label=ROLE_TEXT[r],
        )
        for r in ("train", "val", "test", "buffer", "purge", "unused")
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    return fig


def split_similarity(inputs: Inputs, theme: Theme) -> Figure:
    """How fast cycles stop resembling each other: the evidence for 5-cycle buffers."""
    from soc_estimation.data.stats import similarity

    sim = similarity(inputs.tables)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained")
    pair = f"{cells(inputs)[0]}~{cells(inputs)[-1]}"
    for b in cells(inputs):
        s = where(sim, sim["battery"] == b)
        lag = col(s, "lag")
        style = cell_style(theme, b)
        ax.plot(
            lag,
            col(s, "v_rms_median_mv"),
            color=theme.signal["voltage"],
            linestyle=style["linestyle"],
            marker=theme.cell[b].marker,
            ms=2.8,
            lw=1.0,
            label=b,
        )
        ax2.plot(
            lag,
            col(s, "capacity_residual_autocorr"),
            color=theme.text,
            linestyle=style["linestyle"],
            marker=theme.cell[b].marker,
            ms=2.8,
            lw=1.0,
            label=b,
        )
    cross = where(sim, sim["battery"] == pair)
    gap = split_gap = inputs.split.spec["rule"]["buffer"] + 1
    for a in (ax, ax2):
        a.axvline(split_gap, color=theme.role["test"], lw=0.9, ls=(0, (4, 2)))
        a.set_xscale("log")
        a.set_xticks([1, 2, 3, 5, 6, 10, 20, 40], ["1", "2", "3", "5", "6", "10", "20", "40"])
        a.set_xlabel("Distance between two cycles (cycles)")
    ax.annotate(
        f"nearest training cycle\nto any test cycle: {gap}",
        (gap, 0.93),
        xycoords=("data", "axes fraction"),
        xytext=(5, 0),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        va="top",
    )
    v_cross = float(col(cross, "v_rms_median_mv")[0])
    ax.axhline(v_cross, color=theme.muted, lw=0.7, ls=(0, (1, 2)))
    ax.annotate(
        f"other cell,\nsame cycle: {v_cross:.0f} mV",
        (1, v_cross),
        xytext=(2, 3),
        textcoords="offset points",
        color=theme.muted,
        fontsize=7,
    )
    ax.set_ylabel("Median RMS gap of V on a SOC grid (mV)")
    ax.legend(loc="lower right", handletextpad=0.3)
    panel(ax, "a", "Discharge curves")
    r_cross = float(col(cross, "capacity_residual_autocorr")[0])
    ax2.axhline(r_cross, color=theme.muted, lw=0.7, ls=(0, (1, 2)))
    ax2.annotate(
        f"other cell, same cycle: r = {r_cross:.2f}",
        (gap + 1, r_cross),
        xytext=(2, -10),
        textcoords="offset points",
        color=theme.muted,
        fontsize=7,
    )
    ax2.axhline(0, color=theme.spine, lw=0.6)
    ax2.set_ylabel("Correlation of capacity residuals")
    lowest = float(np.nanmin(col(where(sim, sim["battery"] != pair), "capacity_residual_autocorr")))
    ax2.set_ylim(min(-0.3, lowest - 0.06), 1.0)
    panel(ax2, "b", "Capacity residuals (trend removed)")
    return fig
