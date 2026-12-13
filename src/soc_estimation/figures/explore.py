"""Sample-data figures: one discharge in detail, cycles across life, capacity, V-SOC, spread."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from soc_estimation.data.label import RATED_CAPACITY_AH, V_CUT
from soc_estimation.data.stats import EOL_AH, README_CUTOFF_V
from soc_estimation.figures.common import (
    EXAMPLE_CYCLE,
    PHASE_TEXT,
    WIDTH,
    Inputs,
    cell_style,
    cells,
    col,
    cycle_rows,
    end_label,
    phase_spans,
    stage_bands,
    where,
)
from soc_estimation.style import SIGNAL_COLUMN, SIGNAL_LABEL, Theme, ramp

SIGNALS = ("voltage", "current", "temperature", "soc")
LIFE_CYCLES = (1, 42, 84, 126, 168)  # the first cycle and the end of each life stage


def data_cycle_anatomy(inputs: Inputs, theme: Theme) -> Figure:
    """V, I, T and SOC through one discharge of each cell, with rest phases and the cutoff."""
    fig, axes = plt.subplots(
        4, 2, figsize=(WIDTH, 6.4), sharex="col", sharey="row", layout="constrained"
    )
    for j, battery in enumerate(cells(inputs)):
        g = cycle_rows(inputs.tables.rows, battery, EXAMPLE_CYCLE)
        t = col(g, "time_s") / 60
        window = col(g, "in_window", bool)
        beyond = col(g, "beyond_cutoff", bool)
        cut = int(np.flatnonzero(window)[-1])
        for i, signal in enumerate(SIGNALS):
            ax = axes[i, j]
            y = col(g, SIGNAL_COLUMN[signal])
            colour = theme.signal[signal]
            phase_spans(ax, g, theme, t)
            ax.plot(t, y, color=colour, lw=1.3)
            if signal == "voltage":
                ax.axhline(V_CUT, color=theme.muted, lw=0.7, ls=(0, (4, 3)))
                ax.annotate(
                    f"{V_CUT} V: SOC = 0",
                    (t[0], V_CUT),
                    xytext=(2, 3),
                    textcoords="offset points",
                    color=theme.muted,
                    fontsize=7,
                )
                readme = README_CUTOFF_V.get(battery, V_CUT)
                if readme != V_CUT:
                    ax.axhline(readme, color=theme.muted, lw=0.7, ls=(0, (1, 2)))
                    ax.annotate(
                        f"{readme} V: README cutoff of {battery}",
                        (t[0], readme),
                        xytext=(2, 3),
                        textcoords="offset points",
                        color=theme.muted,
                        fontsize=7,
                    )
            if signal == "current":
                phase = col(g, "phase", str)
                leader = {"arrowstyle": "-", "color": theme.muted, "lw": 0.6}
                pre, post = (
                    np.flatnonzero(phase == "pre_load"),
                    np.flatnonzero(phase == "post_load"),
                )
                ax.text(
                    float(np.mean(t)),
                    -1.0,
                    PHASE_TEXT["load"],
                    color=theme.muted,
                    fontsize=7,
                    ha="center",
                    va="center",
                )
                if pre.size:
                    ax.annotate(
                        f"{PHASE_TEXT['pre_load']} ({pre.size} samples)",
                        (t[pre[-1]], -0.3),
                        xytext=(14, 0),
                        textcoords="offset points",
                        color=theme.muted,
                        fontsize=7,
                        va="center",
                        arrowprops=leader,
                    )
                if post.size:
                    ax.annotate(
                        PHASE_TEXT["post_load"],
                        (float(np.mean(t[post])), -0.3),
                        xytext=(-22, 0),
                        textcoords="offset points",
                        color=theme.muted,
                        fontsize=7,
                        va="center",
                        ha="right",
                        arrowprops=leader,
                    )
                ax.text(
                    t[0] + 1.5, -1.7, "discharge current is negative", color=theme.muted, fontsize=7
                )
            if signal == "soc":
                ax.plot(t[cut], y[cut], "o", color=colour, ms=3.5)
                ax.annotate(
                    "SOC = 0 at the first\nsample below 2.7 V",
                    (t[cut], y[cut]),
                    xytext=(0.5, 0.55),
                    textcoords="axes fraction",
                    color=theme.text,
                    fontsize=7,
                    arrowprops={"arrowstyle": "-", "color": theme.muted, "lw": 0.6},
                )
                if beyond.any():
                    ax.plot(t[beyond], y[beyond], "x", color=theme.text, ms=3, mew=0.8)
            if j == 0:
                ax.set_ylabel(SIGNAL_LABEL[signal])
        axes[0, j].set_title(f"{battery}, discharge {EXAMPLE_CYCLE}", loc="left")
        axes[-1, j].set_xlabel("Time since the record started (min)")
    axes[3, 0].set_ylim(-0.08, 1.05)
    return fig


def data_cycles_across_life(inputs: Inputs, theme: Theme) -> Figure:
    """Voltage against delivered charge, and temperature through the load, at five ages."""
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 4.8), sharex="row", sharey="row", layout="constrained"
    )
    rows = inputs.tables.rows
    v_map, t_map = ramp(theme, "voltage"), ramp(theme, "temperature")
    for j, battery in enumerate(cells(inputs)):
        for k in LIFE_CYCLES:
            g = cycle_rows(rows, battery, k)
            load = where(g, g["phase"] == "load")
            share = (k - LIFE_CYCLES[0]) / (LIFE_CYCLES[-1] - LIFE_CYCLES[0])
            q, v = col(load, "q_ah"), col(load, "voltage_v")
            axes[0, j].plot(q, v, color=v_map(share), lw=1.2, label=str(k))
            t = (col(load, "time_s") - col(load, "time_s")[0]) / 60
            temp = col(load, "temperature_c")
            axes[1, j].plot(t, temp, color=t_map(share), lw=1.2, label=str(k))
        axes[0, j].set_title(f"{battery}", loc="left")
        axes[0, j].set_xlabel("Charge delivered (Ah)")
        axes[1, j].set_xlabel("Time under load (min)")
        axes[0, j].legend(
            title="Discharge cycle",
            loc="lower left",
            ncols=2,
            title_fontsize=7.5,
            handlelength=1.4,
            columnspacing=1.0,
        )
        axes[1, j].legend(
            title="Discharge cycle",
            loc="upper left",
            ncols=2,
            title_fontsize=7.5,
            handlelength=1.4,
            columnspacing=1.0,
        )
    axes[0, 0].set_ylabel(SIGNAL_LABEL["voltage"])
    axes[1, 0].set_ylabel(SIGNAL_LABEL["temperature"])
    return fig


def data_lifetime(inputs: Inputs, theme: Theme) -> Figure:
    """Capacity of every cycle over the test, with life stages, EOL and recovery after rests."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0), layout="constrained")
    cyc = inputs.tables.cycles
    stage_bands(ax, inputs.split.spec["stages"], theme)
    for battery in cells(inputs):
        g = where(cyc, cyc["battery"] == battery).sort_values(by="cycle")
        k, cap = col(g, "cycle", int), col(g, "capacity_ah")
        ax.plot(k, cap, lw=1.1, **cell_style(theme, battery))
        end_label(ax, k[-1], cap[-1], battery, theme.text)
    ax.set_ylim(1.25, 1.97)
    ax.axhline(EOL_AH, color=theme.muted, lw=0.7, ls=(0, (4, 3)))
    ax.annotate(
        f"end of life: {EOL_AH} Ah ({100 * EOL_AH / RATED_CAPACITY_AH:.0f} % of the rated "
        f"{RATED_CAPACITY_AH:g} Ah)",
        (2, EOL_AH),
        xytext=(0, -10),
        textcoords="offset points",
        color=theme.muted,
        fontsize=7,
    )
    eol = inputs.summary["capacity_ah"]["B0005"]["eol_cycle"]
    if eol:
        b5 = where(cyc, (cyc["battery"] == "B0005") & (cyc["cycle"] == eol))
        y = float(col(b5, "capacity_ah")[0])
        ax.annotate(
            f"B0005 below {EOL_AH} Ah\nfrom cycle {eol}",
            (eol, y),
            xytext=(-40, -30),
            textcoords="offset points",
            color=theme.text,
            fontsize=7,
            arrowprops={"arrowstyle": "-", "color": theme.muted, "lw": 0.6},
        )
    b7 = where(cyc, cyc["battery"] == "B0007")
    gaps = dict(zip(col(b7, "cycle", int), col(b7, "gap_before_h"), strict=True))
    caps = dict(zip(col(b7, "cycle", int), col(b7, "capacity_ah"), strict=True))
    for k in inputs.summary["capacity_jumps"]["B0007"]:
        ax.annotate(
            f"{gaps[k]:.0f} h",
            (k, caps[k]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=theme.muted,
            fontsize=6.5,
            arrowprops={"arrowstyle": "-", "color": theme.muted, "lw": 0.5},
        )
    ax.text(
        0.99,
        0.97,
        "labels above B0007: hours since the previous discharge ended, before a jump",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=theme.muted,
        fontsize=7,
    )
    ax.set_xlim(0, 178)
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel("Capacity to 2.7 V (Ah)")
    return fig


def data_voltage_soc(inputs: Inputs, theme: Theme) -> Figure:
    """The feature-label relation: V and T against SOC for every window row, by cycle."""
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 5.0), sharex=True, sharey="row", layout="constrained"
    )
    w = where(inputs.tables.rows, inputs.tables.rows["in_window"])
    for j, battery in enumerate(cells(inputs)):
        g = where(w, w["battery"] == battery)
        for i, signal in enumerate(("voltage", "temperature")):
            sc = axes[i, j].scatter(
                col(g, "soc"),
                col(g, SIGNAL_COLUMN[signal]),
                c=col(g, "cycle"),
                cmap=ramp(theme, signal),
                s=0.5,
                lw=0,
                rasterized=True,
            )
            if j == 1:
                fig.colorbar(sc, ax=axes[i, :], label="Discharge cycle", shrink=0.85, pad=0.01)
        axes[0, j].set_title(battery, loc="left")
        axes[1, j].set_xlabel("SOC")
    axes[0, 0].set_ylabel(SIGNAL_LABEL["voltage"])
    axes[1, 0].set_ylabel(SIGNAL_LABEL["temperature"])
    return fig


def data_distributions(inputs: Inputs, theme: Theme) -> Figure:
    """Distribution of V, I, T and SOC over the modelling window, per cell."""
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.3), layout="constrained")
    w = where(inputs.tables.rows, inputs.tables.rows["in_window"])
    for ax, signal in zip(axes, SIGNALS, strict=True):
        values = col(w, SIGNAL_COLUMN[signal])
        bins = np.linspace(np.nanmin(values), np.nanmax(values), 50)
        for battery in cells(inputs):
            x = col(where(w, w["battery"] == battery), SIGNAL_COLUMN[signal])
            style = cell_style(theme, battery)
            ax.hist(
                x,
                bins=bins,
                weights=np.full(len(x), 100 / len(x)),
                histtype="step",
                lw=1.1,
                color=theme.signal[signal],
                linestyle=style["linestyle"],
            )
        ax.set_xlabel(SIGNAL_LABEL[signal])
        ax.grid(False, axis="x")
    axes[0].set_ylabel("Rows per bin (%)")
    handles = [
        Line2D([], [], color=theme.text, lw=1.1, linestyle=cell_style(theme, b)["linestyle"])
        for b in cells(inputs)
    ]
    axes[0].legend(handles, cells(inputs), loc="upper left", handlelength=1.8)
    return fig
