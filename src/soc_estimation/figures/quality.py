"""Incomplete-data and label figures: cutoff, acquisition, rests, charge records, rules, labels."""

from __future__ import annotations

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from soc_estimation.data.label import RATED_CAPACITY_AH, V_CUT
from soc_estimation.data.nasa_mat import RawCycle, read_mat
from soc_estimation.data.quality import DEFAULT_QC, RowFlag, clean_cycle
from soc_estimation.data.stats import JUMP_AH, LOW_V, README_CUTOFF_V, cycle_runs
from soc_estimation.figures.common import (
    DASH,
    EXAMPLE_CYCLE,
    LATE_CYCLE,
    MINUS,
    WIDTH,
    Inputs,
    cell_style,
    cells,
    col,
    cycle_rows,
    end_label,
    num,
    panel,
    span,
    where,
)
from soc_estimation.style import SIGNAL_LABEL, Theme

LEADER = {"arrowstyle": "-", "lw": 0.6}
# Defects injected into a real cycle for quality_rule_demo: the row of each, and its size.
DEFECT_ROW = {"bound": 60, "gap": 120, "spike_t": 180, "spike_i": 230}
DEFECT_SIZE = {"bound": 8.4, "gap": 2, "spike_t": 5.0, "spike_i": 0.3}
JUMP_LABEL_SIDE = {120: "right", 167: "left"}  # pairs too close together for two labels above
FORMULA = {
    "soc": r"$1 - Q/C_k$",
    "soc_end": r"$1 - Q/Q_\mathrm{end}$",
    "soc_bol": r"$1 - Q/C_1$",
    "soc_abs": rf"$(C_k - Q)/{RATED_CAPACITY_AH:g}$ Ah",
    "soc_prev": r"$1 - Q/C_{k-1}$",
}
DEFINITION_STYLE = {
    "soc": ("chosen", "-"),
    "soc_end": ("own cutoff", (0, (4, 2))),
    "soc_bol": ("first capacity", (0, (6, 2, 1, 2))),
    "soc_abs": ("rated capacity", (0, (1, 1.5))),
    "soc_prev": ("previous capacity", (0, (2, 2))),
}


def _leader(theme: Theme) -> dict:
    return {**LEADER, "color": theme.muted}


def quality_end_of_discharge(inputs: Inputs, theme: Theme) -> Figure:
    """Where the load stops: the cutoff sample, B0007's rows beyond it, and every cycle's end."""
    fig = plt.figure(figsize=(WIDTH, 5.6), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.1, 0.9, 1.0])
    rows = inputs.tables.rows
    for j, battery in enumerate(cells(inputs)):
        g = cycle_rows(rows, battery, EXAMPLE_CYCLE)
        t = col(g, "time_s") / 60
        window, beyond = col(g, "in_window", bool), col(g, "beyond_cutoff", bool)
        phase = col(g, "phase", str)
        cut = int(np.flatnonzero(window)[-1])
        last_load = int(np.flatnonzero(phase == "load")[-1])
        keep = t >= t[cut] - 4
        ax_v = fig.add_subplot(grid[0, j])
        ax_s = fig.add_subplot(grid[1, j], sharex=ax_v)
        v, soc = col(g, "voltage_v"), col(g, "soc")
        for ax, y, colour in ((ax_v, v, theme.signal["voltage"]), (ax_s, soc, theme.signal["soc"])):
            ax.plot(t[keep], y[keep], "-", color=colour, lw=1.0)
            ax.plot(t[keep & window], y[keep & window], "o", color=colour, ms=2.5)
            ax.plot(t[keep & beyond], y[keep & beyond], "x", color=theme.text, ms=3.5, mew=0.9)
            ax.plot(
                t[keep & (phase == "post_load")],
                y[keep & (phase == "post_load")],
                "o",
                mfc="none",
                color=colour,
                ms=2.5,
                mew=0.6,
            )
            ax.axvline(t[last_load], color=theme.muted, lw=0.6, ls=(0, (1, 2)))
        ax_v.axhline(V_CUT, color=theme.muted, lw=0.7, ls=(0, (4, 3)))
        ax_v.annotate(
            f"{V_CUT} V",
            (t[keep][0], V_CUT),
            xytext=(1, 3),
            textcoords="offset points",
            color=theme.muted,
            fontsize=7,
        )
        readme = README_CUTOFF_V.get(battery, V_CUT)
        if readme != V_CUT:
            ax_v.axhline(readme, color=theme.muted, lw=0.7, ls=(0, (1, 2)))
            ax_v.annotate(
                f"{readme} V: README cutoff",
                (t[keep][0], readme),
                xytext=(1, 3),
                textcoords="offset points",
                color=theme.muted,
                fontsize=7,
            )
        side = (12, -6) if not beyond.any() else (-14, -16)
        ax_v.annotate(
            "cutoff sample (SOC = 0)",
            (t[cut], v[cut]),
            xytext=side,
            textcoords="offset points",
            color=theme.text,
            fontsize=7,
            va="top",
            ha="left" if not beyond.any() else "right",
            arrowprops=_leader(theme),
        )
        ax_v.set_ylim(float(np.nanmin(v[keep])) - 0.2, float(np.nanmax(v[keep])) + 0.08)
        ax_v.annotate(
            "load off",
            (t[last_load], 0.96),
            xycoords=("data", "axes fraction"),
            xytext=(-3, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            color=theme.muted,
            fontsize=7,
        )
        if beyond.any():
            k = int(np.flatnonzero(beyond)[-1])
            ax_s.annotate(
                f"{int(beyond.sum())} loaded rows past {V_CUT} V:\nSOC < 0, outside the window",
                (t[k], soc[k]),
                xytext=(-95, -10),
                textcoords="offset points",
                color=theme.text,
                fontsize=7,
                arrowprops=_leader(theme),
            )
        post = np.flatnonzero(phase == "post_load")
        if post.size:
            p = post[len(post) // 3]
            ax_v.annotate(
                "relaxation\n(rest rows)",
                (t[p], v[p]),
                xytext=(0.98, 0.36 if beyond.any() else 0.3),
                textcoords="axes fraction",
                ha="right",
                va="bottom",
                color=theme.muted,
                fontsize=7,
                arrowprops=_leader(theme),
            )
        panel(ax_v, "ab"[j], f"{battery}, discharge {EXAMPLE_CYCLE}: end of the load")
        ax_s.set_xlabel("Time since the record started (min)")
        ax_v.tick_params(labelbottom=False)
        if j == 0:
            ax_v.set_ylabel(SIGNAL_LABEL["voltage"])
            ax_s.set_ylabel(SIGNAL_LABEL["soc"])
        ax_s.set_ylim(-0.045, 0.06)
    ax = fig.add_subplot(grid[2, :])
    cyc = inputs.tables.cycles
    for battery in cells(inputs):
        c = where(cyc, cyc["battery"] == battery)
        s = cell_style(theme, battery)
        ax.plot(
            col(c, "cycle"),
            col(c, "v_end_load"),
            s["linestyle"],
            marker=theme.cell[battery].marker,
            ms=2.6,
            lw=0.6,
            color=s["color"],
        )
        ax.axhline(
            README_CUTOFF_V.get(battery, V_CUT),
            color=theme.muted,
            lw=0.7,
            ls=(0, (4, 3)) if battery == "B0005" else (0, (1, 2)),
        )
    lv5, lv7 = (inputs.summary["last_loaded_v"][b] for b in ("B0005", "B0007"))
    ax.annotate(
        f"B0005: {span(lv5['min'], lv5['max'])} V against its README cutoff of "
        f"{README_CUTOFF_V['B0005']} V",
        (40, 2.38),
        color=theme.text,
        fontsize=7,
    )
    ax.annotate(
        f"B0007: {span(lv7['min'], lv7['max'])} V against its README cutoff of "
        f"{README_CUTOFF_V['B0007']} V; {lv7['n_below_2v']} cycles below {LOW_V} V",
        (40, 1.80),
        color=theme.text,
        fontsize=7,
    )
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel("Last loaded voltage (V)")
    panel(ax, "c", "Every cycle stops at the first sample below its cell's cutoff")
    return fig


def quality_acquisition(inputs: Inputs, theme: Theme) -> Figure:
    """Acquisition settings that change between cycles: sampling interval and load channels."""
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.6), sharex=True, layout="constrained")
    cyc = inputs.tables.cycles
    rows = inputs.tables.rows
    sampling = inputs.summary["sampling"]
    b5 = where(cyc, cyc["battery"] == cells(inputs)[0])
    k = col(b5, "cycle", int)
    slow = np.isin(k, sampling["slow_cycles"])
    dt = col(b5, "dt_median_s")
    axes[0].plot(k, dt, color=theme.muted, lw=0.6)
    axes[0].plot(k[slow], dt[slow], "o", color=theme.text, ms=2.6)
    axes[0].plot(k[~slow], dt[~slow], "o", color=theme.muted, ms=2.0)
    last_slow = int(k[slow][-1])
    axes[0].annotate(
        f"cycles {cycle_runs(sampling['slow_cycles'], dash=DASH)}: {sampling['dt_slow_s']:.1f} s",
        (last_slow, float(dt[k == last_slow][0])),
        xytext=(10, -2),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        va="center",
    )
    axes[0].annotate(
        f"all other cycles: {sampling['dt_fast_s']:.1f} s",
        (int(k[-1]), float(dt[-1])),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        color=theme.muted,
        fontsize=7,
    )
    axes[0].set_ylabel("Median step (s)")
    panel(axes[0], "a", "Sampling interval (identical in both cells)")
    sign = col(b5, "current_load_sign")
    axes[1].step(k, sign, where="mid", color=theme.signal["current"], lw=1.0)
    axes[1].set_yticks([-1, 1], ["negative", "positive"])
    axes[1].set_ylim(-1.6, 1.6)
    axes[1].set_ylabel("Current_load\nunder load")
    panel(axes[1], "b", "Sign of the load-side current flips with the sampling setting")
    load = where(rows, rows["phase"] == "load")
    for battery in cells(inputs):
        lb = where(load, load["battery"] == battery)
        offset = (lb["voltage_v"] - lb["voltage_load_v"]).groupby(lb["cycle"]).median()
        style = cell_style(theme, battery)
        axes[2].plot(
            np.asarray(offset.index),
            np.asarray(offset, dtype=float),
            lw=1.0,
            color=theme.signal["voltage"],
            linestyle=style["linestyle"],
            label=battery,
        )
    off = inputs.summary["load_channels"]["voltage_offset_v"]
    axes[2].set_ylabel(f"Voltage_measured\n{MINUS} Voltage_load (V)")
    axes[2].legend(loc="upper left", handlelength=1.8)
    panel(
        axes[2],
        "c",
        f"Under load, Voltage_load sits {span(off['min'], off['max'])} V below the cell voltage",
    )
    axes[2].set_xlabel("Discharge cycle")
    return fig


def quality_rest_recovery(inputs: Inputs, theme: Theme) -> Figure:
    """Capacity jumps: change per cycle against the gap since the previous discharge ended."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.9), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]}
    )
    cyc = inputs.tables.cycles
    jumps = inputs.summary["capacity_jumps"]
    pairs: dict[int, list[tuple[float, float]]] = {}
    largest = (0.0, 0)
    for battery in cells(inputs):
        c = where(cyc, cyc["battery"] == battery).sort_values(by="cycle")
        gap = col(c, "gap_before_h")[1:]
        d = np.diff(col(c, "capacity_ah")) * 1000
        k = col(c, "cycle", int)[1:]
        largest = max(largest, (float(d.max()), int(k[np.argmax(d)])))
        s = theme.cell[battery]
        ax.plot(
            gap,
            d,
            s.marker,
            ms=3 if s.marker == "o" else 2.6,
            mfc="none" if battery == "B0005" else s.color,
            color=s.color,
            mew=0.7,
            ls="none",
            label=battery,
        )
        for cycle in jumps[battery]:
            i = int(np.flatnonzero(k == cycle)[0])
            pairs.setdefault(cycle, []).append((float(gap[i]), float(d[i])))
    for cycle, points in pairs.items():
        x, y = points[0][0], max(p[1] for p in points)
        offset, ha, va = {
            "above": ((0, 4), "center", "bottom"),
            "left": ((-5, 1), "right", "bottom"),
            "right": ((5, 0), "left", "center"),
        }[JUMP_LABEL_SIDE.get(cycle, "above")]
        ax.annotate(
            str(cycle),
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            color=theme.text,
            fontsize=7,
        )
    jump = JUMP_AH * 1000
    ax.axhline(0, color=theme.spine, lw=0.6)
    ax.axhline(jump, color=theme.muted, lw=0.6, ls=(0, (4, 3)))
    ax.annotate(
        f"jump: more than +{jump:.0f} mAh",
        (0.99, jump),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        color=theme.muted,
        fontsize=7,
    )
    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 50, 100, 300], ["3", "5", "10", "20", "50", "100", "300"])
    ax.minorticks_off()
    ax.set_xlabel("Hours since the previous discharge ended")
    ax.set_ylabel("Capacity change (mAh)")
    ax.legend(loc="upper left", handletextpad=0.3)
    panel(ax, "a", "Jumps vs the gap before (labels: cycle)")
    k_max = largest[1]
    for battery in cells(inputs):
        c = where(
            cyc,
            (cyc["battery"] == battery) & (cyc["cycle"] >= k_max - 8) & (cyc["cycle"] <= k_max + 8),
        )
        ax2.plot(
            col(c, "cycle"),
            col(c, "capacity_ah"),
            lw=1.0,
            marker=theme.cell[battery].marker,
            ms=2.5,
            **cell_style(theme, battery),
        )
        end_label(
            ax2, float(col(c, "cycle")[-1]), float(col(c, "capacity_ah")[-1]), battery, theme.text
        )
    labelled = cells(inputs)[-1]
    peak = where(cyc, (cyc["battery"] == labelled) & (cyc["cycle"] == k_max))
    missing = {
        x["cycle"]: x
        for x in inputs.summary["record_details"]["no_charge_before"]
        if x["battery"] == labelled
    }
    if k_max in missing:
        note = (
            f"discharge {k_max}: no charge record,\n"
            f"{missing[k_max]['rest_before_h']:.0f} h after the last charge,\n"
            f"starts at {missing[k_max]['v_start']:.2f} V (full)"
        )
    else:
        note = f"discharge {k_max}: {float(col(peak, 'gap_before_h')[0]):.0f} h of rest before it"
    ax2.annotate(
        note,
        (k_max, float(col(peak, "capacity_ah")[0])),
        xytext=(12, -8),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        arrowprops=_leader(theme),
        va="top",
    )
    ax2.set_xlabel("Discharge cycle")
    ax2.set_ylabel(f"Capacity to {V_CUT} V (Ah)")
    ax2.set_xlim(k_max - 9, k_max + 11)
    panel(ax2, "b", f"The largest jump: cycle {k_max}")
    return fig


def quality_charge_records(inputs: Inputs, theme: Theme) -> Figure:
    """Charge-record anomalies (not modelled): start glitch, impossible values, lost discharge."""
    fig = plt.figure(figsize=(WIDTH, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax_i, ax_v, ax_r = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    )
    battery = cells(inputs)[0]
    det = inputs.summary["record_details"]
    lo, hi = DEFAULT_QC.v_bounds
    unrecorded = {x["charge"]: x for x in det["unrecorded_discharge"] if x["battery"] == battery}
    high = {
        x["charge"]: x
        for x in det["out_of_bounds"]
        if x["battery"] == battery and x["v_first"] > hi
    }
    special = sorted({*unrecorded, *high})
    charges = [c for c in read_mat(inputs.raw_dir / f"{battery}.mat") if c.kind == "charge"]
    n_show = 6
    for c in charges:
        i, v = c.arrays["current"][:n_show], c.arrays["voltage"][:n_show]
        v = np.where((v < lo) | (v > hi), np.nan, v)  # removed by the bounds rule
        x = np.arange(len(i))
        if c.ordinal in special:
            line = {"color": theme.text, "lw": 0.9, "zorder": 3}
            ax_i.plot(x, i, **line)
            ax_v.plot(x, v, **line)
            end_label(ax_i, x[-1], float(i[-1]), f"charge {c.ordinal}", theme.text)
            last = int(np.flatnonzero(np.isfinite(v))[-1])
            end_label(ax_v, x[last], float(v[last]), f"charge {c.ordinal}", theme.text)
        else:
            ax_i.plot(x, i, color=theme.signal["current"], lw=0.4, alpha=0.35)
            ax_v.plot(x, v, color=theme.signal["voltage"], lw=0.4, alpha=0.35)
    glitch = det["charge_start_glitch"][battery]
    second = glitch["current_a"]
    ax_i.annotate(
        f"2nd sample: {num(second['max'], '.1f')} to {num(second['min'], '.1f')} A\n"
        f"in {glitch['n']} of {glitch['of']} charges",
        (1, (second["max"] + second["min"]) / 2),
        xytext=(10, -2),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        va="center",
    )
    ax_i.set_xlabel("Sample in the charge record")
    ax_i.set_ylabel(SIGNAL_LABEL["current"])
    panel(ax_i, "a", f"{battery} charge starts")
    top = hi + 0.12
    for number, x in high.items():
        ax_v.plot([0], [top], "^", color=theme.text, ms=4)
        ax_v.annotate(
            f"charge {number} starts at {x['v_first']:.2f} V: above {hi} V, removed",
            (0, top),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=theme.text,
            fontsize=7,
        )
    ax_v.set_ylim(2.8, hi + 0.25)
    ax_v.set_xlabel("Sample in the charge record")
    ax_v.set_ylabel(SIGNAL_LABEL["voltage"])
    panel(ax_v, "b", "Voltage at the start")
    ch = inputs.tables.charges
    for b in cells(inputs):
        g = where(ch, ch["battery"] == b)
        v0 = col(g, "v_first")
        ok = (v0 >= lo) & (v0 <= hi)
        s = theme.cell[b]
        ax_r.plot(
            col(g, "charge")[ok],
            v0[ok],
            s.marker,
            ms=2.4,
            color=s.color,
            mfc="none" if b == "B0005" else s.color,
            mew=0.6,
            ls="none",
            label=b,
        )
    for number, x in unrecorded.items():
        ax_r.annotate(
            f"charge {number} rests at {x['v_first']:.2f} V right after a full charge:\n"
            "a discharge happened that the file does not record",
            (number, x["v_first"]),
            xytext=(45, 3.79),
            textcoords="data",
            color=theme.text,
            fontsize=7,
            arrowprops=_leader(theme),
        )
    first = where(ch, (ch["battery"] == battery) & (ch["charge"] == 1))
    ax_r.annotate(
        "first charge of the test",
        (1, float(col(first, "v_first")[0])),
        xytext=(10, -2),
        textcoords="offset points",
        color=theme.muted,
        fontsize=7,
        va="center",
    )
    ax_r.set_xlabel("Charge record")
    ax_r.set_ylabel("Voltage at rest (V)")
    ax_r.legend(loc="lower right", handletextpad=0.3)
    panel(ax_r, "c", "Rest voltage at the start of every charge (it rises as the cells age)")
    return fig


def _demo_cycle(inputs: Inputs) -> RawCycle:
    """A real pool cycle with the DEFECT_SIZE defects injected at the DEFECT_ROW rows."""
    g = cycle_rows(inputs.tables.rows, cells(inputs)[0], EXAMPLE_CYCLE)
    arrays = {
        "time": col(g, "time_s").copy(),
        "voltage": col(g, "voltage_v").copy(),
        "current": col(g, "current_a").copy(),
        "temperature": col(g, "temperature_c").copy(),
    }
    gap = DEFECT_ROW["gap"]
    arrays["voltage"][DEFECT_ROW["bound"]] = DEFECT_SIZE["bound"]
    arrays["voltage"][gap : gap + int(DEFECT_SIZE["gap"])] = np.nan
    arrays["temperature"][DEFECT_ROW["spike_t"]] += DEFECT_SIZE["spike_t"]
    arrays["current"][DEFECT_ROW["spike_i"]] += DEFECT_SIZE["spike_i"]
    return RawCycle(
        cells(inputs)[0], 0, "discharge", EXAMPLE_CYCLE, datetime(2008, 5, 1), 24.0, arrays
    )


def quality_rule_demo(inputs: Inputs, theme: Theme) -> Figure:
    """The quality rules on a real cycle with injected defects: what is removed and filled."""
    raw = _demo_cycle(inputs)
    clean = clean_cycle(raw)
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 5.0), sharex=True, layout="constrained")
    t = raw.arrays["time"] / 60
    flags = clean.flags
    for ax, key in zip(axes, ("voltage", "current", "temperature"), strict=True):
        colour = theme.signal[key]
        y_raw = raw.arrays[key]
        ax.plot(
            t,
            np.clip(y_raw, None, 4.35) if key == "voltage" else y_raw,
            color=theme.muted,
            lw=0.7,
            ls=(0, (2, 2)),
            label="with injected defects",
        )
        ax.plot(t, clean.arrays[key], color=colour, lw=1.1, label="after the quality rules")
        fixed = np.flatnonzero(
            (flags & (RowFlag.SPIKE | RowFlag.FILLED | RowFlag.OUT_OF_BOUNDS)) != 0
        )
        mine = [r for r in fixed if not np.isclose(clean.arrays[key][r], y_raw[r], equal_nan=False)]
        ax.plot(t[mine], clean.arrays[key][mine], "o", color=colour, ms=3.5, mfc="none", mew=0.9)
        ax.set_ylabel(SIGNAL_LABEL[key])
    leader = _leader(theme)
    lo, hi = DEFAULT_QC.v_bounds
    v = clean.arrays["voltage"]
    at = DEFECT_ROW
    axes[0].annotate(
        f"{DEFECT_SIZE['bound']} V: outside {lo}{DASH}{hi} V,\nremoved and filled",
        (t[at["bound"]], v[at["bound"]]),
        xytext=(18, 16),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        arrowprops=leader,
    )
    axes[0].annotate(
        f"{DEFECT_SIZE['gap']} missing samples: filled",
        (t[at["gap"]], v[at["gap"]]),
        xytext=(14, 14),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        arrowprops=leader,
    )
    axes[0].text(
        t[0] + 20,
        3.05,
        "load-on step and end-of-load knee: not flagged",
        color=theme.muted,
        fontsize=7,
    )
    axes[0].set_ylim(2.6, 4.4)
    axes[0].legend(loc="lower left", handlelength=2.0)
    i = clean.arrays["current"]
    axes[1].annotate(
        f"+{DEFECT_SIZE['spike_i']} A single-sample spike: replaced",
        (t[at["spike_i"]], i[at["spike_i"]]),
        xytext=(-150, 22),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        arrowprops=leader,
    )
    axes[1].set_ylim(-2.1, 0.15)
    temp = clean.arrays["temperature"]
    axes[2].annotate(
        f"+{DEFECT_SIZE['spike_t']:g} °C spike: replaced",
        (t[at["spike_t"]], temp[at["spike_t"]]),
        xytext=(-80, 24),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        arrowprops=leader,
    )
    axes[2].set_xlabel("Time since the record started (min)")
    axes[0].set_title(
        f"{raw.battery}, discharge {EXAMPLE_CYCLE} with injected defects "
        "(the real records have none)",
        loc="left",
    )
    return fig


def label_definitions(inputs: Inputs, theme: Theme) -> Figure:
    """The chosen label against four alternatives: one cycle, and 'full'/'empty' over life."""
    fig = plt.figure(figsize=(WIDTH, 5.7), layout="constrained")
    parts = fig.subfigures(2, 1, height_ratios=[1.2, 1.0])
    assert isinstance(parts, np.ndarray)
    top, bottom = parts[0], parts[1]
    ax = top.subplots()
    battery = cells(inputs)[-1]
    g = cycle_rows(inputs.tables.rows, battery, LATE_CYCLE)
    load = where(g, g["phase"] != "post_load")
    t = col(load, "time_s") / 60
    for name, (note, ls) in DEFINITION_STYLE.items():
        chosen = name == "soc"
        ax.plot(
            t,
            col(load, name),
            color=theme.signal["soc"] if chosen else theme.muted,
            lw=1.5 if chosen else 1.0,
            linestyle=ls,
            label=f"{FORMULA[name]} ({note})",
        )
    ax.axhline(0, color=theme.spine, lw=0.6)
    ax.set_xlabel("Time since the record started (min)")
    ax.set_ylabel("Label value")
    ax.legend(loc="upper right", handlelength=3.2)
    panel(ax, "a", f"{battery}, discharge {LATE_CYCLE}: five ways to define the label")
    rows = inputs.tables.rows
    w = where(rows, rows["in_window"])
    last = w.groupby(["battery", "cycle"])["sample"].transform("max")
    picks = {"full": where(rows, rows["sample"] == 0), "cutoff": where(w, w["sample"] == last)}
    small = [
        ("b", "soc_abs", "full"),
        ("c", "soc_end", "cutoff"),
        ("d", "soc_bol", "cutoff"),
        ("e", "soc_prev", "cutoff"),
    ]
    subs = bottom.subplots(1, 4)
    for sub, (letter, name, point) in zip(subs, small, strict=True):
        df = picks[point]
        for b in cells(inputs):
            gb = where(df, df["battery"] == b).sort_values(by="cycle")
            cs = theme.cell[b]
            sub.plot(
                col(gb, "cycle"),
                col(gb, name),
                cs.marker,
                ms=1.6,
                mew=0.5,
                mfc="none" if b == "B0005" else cs.color,
                color=cs.color,
                ls="none",
                label=b,
            )
        sub.axhline(0 if point == "cutoff" else 1, color=theme.signal["soc"], lw=0.8)
        sub.yaxis.set_major_locator(MaxNLocator(4))
        sub.set_xlabel("Discharge cycle")
        sub.set_title(f"({letter}) {FORMULA[name]}", loc="left", fontsize=8.5)
    subs[0].set_ylabel("Label value")
    subs[0].legend(
        handles=[
            *subs[0].get_legend_handles_labels()[0],
            Line2D([], [], color=theme.signal["soc"], lw=0.8),
        ],
        labels=[*cells(inputs), "chosen label"],
        loc="lower left",
        handlelength=1.2,
        fontsize=6.5,
        markerscale=2,
    )
    bottom.suptitle(
        f"Over life, when full (b) and at {V_CUT} V (c{DASH}e): each alternative against the "
        "chosen label",
        x=0.01,
        ha="left",
        fontsize=9,
        color=theme.text,
    )
    return fig


def label_capacity_check(inputs: Inputs, theme: Theme) -> Figure:
    """The label's capacity equals NASA's Capacity field; how much the label depends on choices."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    cyc = inputs.tables.cycles
    for b in cells(inputs):
        c = where(cyc, cyc["battery"] == b)
        s = theme.cell[b]
        marks = {
            "ms": 2.4,
            "color": s.color,
            "mfc": "none" if b == "B0005" else s.color,
            "mew": 0.6,
            "ls": "none",
            "label": b,
        }
        ax.plot(col(c, "cycle"), col(c, "capacity_diff_ah") * 1e6, s.marker, **marks)
        ax2.plot(col(c, "cycle"), col(c, "riemann_gap") * 100, s.marker, **marks)
    worst = inputs.summary["capacity_check_max_abs_ah"] * 1e6
    within = float(np.mean(np.abs(col(cyc, "capacity_diff_ah")) < 1e-6))
    ax.axhline(0, color=theme.spine, lw=0.6)
    ax.set_ylim(-1.35 * worst, 1.35 * worst)
    ax.set_xlabel("Discharge cycle")
    ax.set_ylabel(f"$C_k$ {MINUS} Capacity field (µAh)")
    ax.legend(loc="lower right", handletextpad=0.3)
    ax.text(
        0.02,
        0.92,
        f"{100 * within:.0f} % of cycles: within 1 µAh",
        transform=ax.transAxes,
        color=theme.muted,
        fontsize=7,
    )
    panel(ax, "a", f"$C_k$ matches Capacity within {worst:.0f} µAh")
    gap = inputs.summary["label"]["riemann_gap_max"] * 100
    ax2.set_ylim(0, 1.18 * gap)
    ax2.set_xlabel("Discharge cycle")
    ax2.set_ylabel(f"Trapezoid {MINUS} Riemann (% SOC)")
    ax2.text(
        0.02,
        0.92,
        f"cycles sampled every {inputs.summary['sampling']['dt_slow_s']:.1f} s",
        transform=ax2.transAxes,
        color=theme.muted,
        fontsize=7,
    )
    panel(ax2, "b", f"Integration rule: at most {gap:.2f} % SOC")
    return fig
