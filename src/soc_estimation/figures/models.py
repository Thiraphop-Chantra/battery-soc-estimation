"""S2 figures: inputs, searches and validation results, in both themes.

Each figure is drawn by one function ``(ModelInputs, Theme) -> Figure`` from the files under
``results/`` that ``soc-pipeline models`` writes, plus the main scheme's training-pool rows for
the input illustration and the per-cycle facts; nothing else is read. ``MODEL_FIGURES`` lists
them in reading order and ``render_models`` writes each in both themes with the caption material
(``figure_notes_models.json``). Colour is the model's identity (LR grey, SVR violet, ANN rose);
the input sets differ by marker (hollow circle, filled circle, filled diamond); coulomb counting
is a dotted reference line in the extreme ink. Timing panels read ``*_timing.csv``, so those
figures differ slightly from one rerun to the next.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from soc_estimation import style
from soc_estimation.data.split import load_split
from soc_estimation.figures.common import DASH, EXAMPLE_CYCLE, MINUS, WIDTH, end_label, num, panel
from soc_estimation.models import freeze, linear
from soc_estimation.models.data import load_pool, load_pool_cycles
from soc_estimation.paths import Layout
from soc_estimation.style import Theme, save_figure

MODELS = ("LR", "SVR", "ANN")
SETS = style.FEATURE_SETS
SLUG = {"inst": "inst", "hist": "hist", "hist+q": "hist_q"}
MINUTES = {
    0.0: "now",
    75.0: "1.25",
    150.0: "2.5",
    300.0: "5",
    600.0: "10",
    900.0: "15",
    1200.0: "20",
}
EXAMPLES = (("B0005", 6), ("B0005", 48), ("B0007", 160))  # early (18.7 s), rest jump, late
LONG_REST_H = 24.0


def fv(value: object) -> float:
    """A float from a pandas or numpy scalar (the pandas stubs type row values as Series), or
    NaN for a JSON null (a value that does not exist, such as a missing interval)."""
    return float("nan") if value is None else float(cast(Any, value))


def feature_label(column: str) -> str:
    """'dV_600' -> 'ΔV 10 min'; 'voltage_v' -> 'V now'."""
    base = {"voltage_v": "V now", "temperature_c": "T now", "current_a": "I now", "q_ah": "Q"}
    if column in base:
        return base[column]
    signal, seconds = column.split("_")
    return f"Δ{signal[1:]} {MINUTES.get(fv(seconds), seconds)} min"


@dataclass
class ModelInputs:
    layout: Layout
    spec: dict
    screen: pd.DataFrame
    summary: dict
    eval_config: dict
    protocol: dict
    frozen: dict
    metrics: pd.DataFrame
    by_group: pd.DataFrame
    paired: pd.DataFrame
    ablation: pd.DataFrame
    resid: pd.DataFrame
    seeds: pd.DataFrame
    oof: pd.DataFrame
    rows: pd.DataFrame
    facts: pd.DataFrame
    stages: dict[str, list[int]]

    @classmethod
    def load(cls, layout: Layout) -> ModelInputs:
        val = layout.results_validation
        split = load_split(layout.root)
        return cls(
            layout=layout,
            spec=json.loads((layout.results_features / "feature_spec.json").read_text()),
            screen=pd.read_csv(layout.results_features / "window_selection.csv"),
            summary=json.loads((val / "summary.json").read_text()),
            eval_config=json.loads((val / "eval_config.json").read_text()),
            protocol=json.loads((layout.results_models / "protocol.json").read_text()),
            frozen=json.loads((layout.results_models / "frozen.json").read_text()),
            metrics=pd.read_csv(val / "metrics.csv"),
            by_group=pd.read_csv(val / "metrics_by_group.csv"),
            paired=pd.read_csv(val / "paired_differences.csv"),
            ablation=pd.read_csv(val / "ablation.csv"),
            resid=pd.read_csv(val / "residual_autocorr.csv"),
            seeds=pd.read_csv(val / "ann_seed_metrics.csv"),
            oof=pd.read_parquet(val / "oof_main.parquet"),
            rows=load_pool(split, "main", layout.root).rows,
            facts=load_pool_cycles(split, "main", layout.root, columns=("gap_before_h",)),
            stages={k: list(v) for k, v in split.spec["stages"].items()},
        )

    def tuning(self, name: str, fs: str = "hist", scheme: str = "main") -> pd.DataFrame:
        folder = self.layout.results_tuning / scheme / SLUG[fs]
        if name == "ann_curves":
            return pd.read_parquet(folder / "ann_curves.parquet")
        return pd.read_csv(folder / f"{name}.csv")

    def top(self, scheme: str = "main") -> pd.DataFrame:
        sel = self.metrics.loc[self.metrics["scheme"].to_numpy() == scheme]
        return sel.set_index("estimator")

    def group(self, grouping: str, scheme: str = "main") -> pd.DataFrame:
        m = self.by_group
        keep = (m["scheme"].to_numpy() == scheme) & (m["grouping"].to_numpy() == grouping)
        return m.loc[keep]

    @property
    def window_s(self) -> float:
        return fv(self.spec["windows_s"]["main"])

    @property
    def ladder(self) -> list[float]:
        """The history steps the main inputs use (the ladder up to the chosen window)."""
        return [fv(w) for w in self.spec["ladder_s"] if fv(w) <= self.window_s]


def _ramp(theme: Theme, colour: str) -> LinearSegmentedColormap:
    """Faint (background side) to strong for counts and magnitudes in one model's hue."""
    faint = style.mix(colour, theme.bg, 0.82)
    strong = style.mix(colour, theme.text, 0.35)
    return LinearSegmentedColormap.from_list(f"ramp_{theme.name}", [faint, colour, strong])


def _err(row: pd.Series, metric: str) -> list[list[float]]:
    """Error-bar lengths; a group without an interval (too few chunks) gets none."""
    v, lo, hi = (fv(row[k]) for k in (metric, f"{metric}_lo", f"{metric}_hi"))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return [[0.0], [0.0]]
    return [[max(v - lo, 0.0)], [max(hi - v, 0.0)]]


def _plain_axis(axis: object) -> None:
    """1-2-5 major ticks with compact plain numbers (0.2, 1, 50), unlabelled minor ticks."""
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))  # type: ignore[attr-defined]
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))  # type: ignore[attr-defined]
    axis.set_minor_formatter(NullFormatter())  # type: ignore[attr-defined]


def _plain_log(ax: Axes, which: str) -> None:
    """Log scale with plain numbers on 1-2-5 major ticks and no labels on the minor ones."""
    for name in ("x", "y") if which == "both" else (which,):
        (ax.set_xscale if name == "x" else ax.set_yscale)("log")
        _plain_axis(ax.xaxis if name == "x" else ax.yaxis)


def _short(v: float) -> str:
    """Grid values for tick labels: 10000, 316, 31.6, 3.16, 0.32, 0.0032."""
    if v >= 100:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.3g}"
    return f"{v:.2g}"


def _ci_text(row: pd.Series, metric: str) -> str:
    return f"{num(fv(row[f'{metric}_lo']))}{DASH}{num(fv(row[f'{metric}_hi']))}"


def _model_legend(theme: Theme, models: tuple[str, ...] = MODELS) -> list[Line2D]:
    return [Line2D([], [], color=theme.model[m], marker="o", ms=4, lw=1.3, label=m) for m in models]


def _set_legend(theme: Theme, window_s: float) -> list[Line2D]:
    out = []
    for fs in SETS:
        marker, filled = style.FEATURE_SET_MARKER[fs]
        out.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                ms=5,
                markeredgecolor=theme.text,
                markerfacecolor=theme.text if filled else theme.bg,
                label=style.feature_set_text(fs, window_s),
            )
        )
    return out


def _direct_labels(
    ax: Axes, items: list[tuple[float, float, str]], theme: Theme, dx: float, gap: float = 0.07
) -> None:
    """Name each line just right of its last point, in text ink, spread apart vertically.

    Call it once the axis limits and scales are final: positions are worked out in axes
    fractions, which do not change when the layout moves the axes.
    """
    to_axes = ax.transAxes.inverted()
    placed: list[tuple[float, float, str]] = []
    for x, y, text in sorted(items, key=lambda item: item[1]):
        frac = float(to_axes.transform(ax.transData.transform((x, y)))[1])
        if placed and frac - placed[-1][1] < gap:
            frac = placed[-1][1] + gap
        placed.append((x, frac, text))
    for x, frac, text in placed:
        ax.annotate(
            text,
            (x + dx, frac),
            xycoords=("data", "axes fraction"),
            va="center",
            ha="left",
            color=theme.text,
            fontsize=7.5,
            annotation_clip=False,
        )


# --- topic 5: inputs ---------------------------------------------------------------------------


def features_window(inp: ModelInputs, theme: Theme) -> Figure:
    """What a model sees at one moment, and the error for each look-back window."""
    fig = plt.figure(figsize=(WIDTH, 4.9), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.2])
    ax0 = fig.add_subplot(grid[0, :])
    rows = inp.rows
    sel = rows.loc[
        (rows["battery"].to_numpy() == "B0005") & (rows["cycle"].to_numpy() == EXAMPLE_CYCLE)
    ]
    t = sel["time_s"].to_numpy(dtype=float)
    minutes = (t - t[0]) / 60.0
    v = sel["voltage_v"].to_numpy(dtype=float)
    w_min = inp.window_s / 60.0
    now = fv(minutes[np.searchsorted(minutes, 0.62 * minutes[-1])])
    ax0.axvspan(now - w_min, now, color=theme.band, lw=0, zorder=0)
    ax0.plot(minutes, v, color=theme.signal["voltage"], lw=1.3)
    for back in (0.0, *inp.ladder):
        at = now - back / 60.0
        ax0.plot(
            at,
            np.interp(at, minutes, v),
            "o",
            ms=4 if back else 5.5,
            color=theme.signal["voltage"],
            markeredgecolor=theme.bg,
            markeredgewidth=0.8,
            zorder=3,
        )
    v_now, v_back = np.interp(now, minutes, v), np.interp(now - w_min, minutes, v)
    ax0.annotate(
        "",
        xy=(now + 0.6, v_now),
        xytext=(now + 0.6, v_back),
        arrowprops={
            "arrowstyle": "<->",
            "color": theme.text,
            "lw": 0.8,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax0.annotate(
        f"ΔV over {w_min:g} min",
        (now + 0.6, max(v_now, v_back)),
        xytext=(4, 9),
        textcoords="offset points",
        color=theme.text,
        fontsize=7.5,
        va="bottom",
    )
    ax0.text(
        now - w_min / 2,
        0.95,
        f"look-back window W = {w_min:g} min",
        transform=ax0.get_xaxis_transform(),
        ha="center",
        va="top",
        color=theme.muted,
        fontsize=7.5,
    )
    ax0.text(
        0.01,
        0.05,
        f"V and T now, and how much each changed over {inp.ladder[0] / 60:g}{DASH}{w_min:g} min;\n"
        "no current, no time or charge counted since load-on",
        transform=ax0.transAxes,
        ha="left",
        va="bottom",
        color=theme.muted,
        fontsize=7.5,
    )
    ax0.set_xlabel("Time since load-on (min)")
    ax0.set_ylabel("Voltage (V)")
    panel(ax0, "a", f"Inputs at one moment (B0005, cycle {EXAMPLE_CYCLE})")
    windows = sorted(inp.screen["window_s"].unique().tolist())
    xs = np.arange(len(windows))
    main = inp.screen.loc[inp.screen["scheme"].to_numpy() == "main"]
    selectable = [
        fv(w) for w in windows if bool(main.loc[main["window_s"] == w, "selectable"].iloc[0])
    ]
    for col, letter, title, ax in (
        (
            "rmse_late",
            "b",
            f"Rows {num(fv(inp.spec['late_s']) / 60, 'g')}+ min after load-on (the rule)",
            fig.add_subplot(grid[1, 0]),
        ),
        (
            "rmse_vlate",
            "c",
            f"Rows {num(max(windows) / 60, 'g')}+ min after load-on",
            fig.add_subplot(grid[1, 1]),
        ),
    ):
        means = main.groupby(["window_s", "model"])[col].mean().unstack("model")
        first_diag = max(selectable) if selectable else windows[-1]
        cut = windows.index(first_diag) + 0.5
        ax.axvspan(cut, len(windows) - 0.5, color=theme.band, lw=0, zorder=0)
        chosen = windows.index(inp.window_s)
        ax.axvline(chosen, color=theme.text, lw=0.8)
        ends = []
        for m in MODELS:
            ys = means[m].reindex(windows).to_numpy(dtype=float)
            ax.plot(xs, ys, color=theme.model[m], marker="o", ms=3.2, lw=1.2)
            ends.append((fv(xs[-1]), fv(ys[-1]), m))
        _plain_log(ax, "y")
        ax.set_xticks(xs, [MINUTES.get(fv(w), f"{w:g}") for w in windows])
        ax.set_xlim(-0.4, len(windows) + 0.3)
        _direct_labels(ax, ends, theme, dx=0.15)
        ax.set_xlabel("Look-back window W (min)\nshaded: diagnostic only")
        ax.set_ylabel("Validation RMSE (% SOC)")
        panel(ax, letter, title)
    fig.legend(handles=_model_legend(theme), loc="outside lower center", ncols=3, frameon=False)
    return fig


def features_sets(inp: ModelInputs, theme: Theme) -> Figure:
    """RMSE of every model per input set, the coulomb-counting reference, and the ablations."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.1), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1]}
    )
    top = inp.top()
    offsets = {"inst": 0.26, "hist": 0.0, "hist+q": -0.26}
    for i, m in enumerate(MODELS):
        for fs in SETS:
            row = top.loc[f"{fs}/{m}"]
            y = -i + offsets[fs]
            ax.errorbar(
                fv(row["rmse"]),
                y,
                xerr=_err(row, "rmse"),
                fmt="none",
                ecolor=theme.model[m],
                elinewidth=0.9,
            )
            ax.plot(fv(row["rmse"]), y, linestyle="none", **style.feature_marker(theme, m, fs))
    cc = top.loc["cc_prev"]
    ax.axvline(fv(cc["rmse"]), **style.reference_style(theme))
    ax.annotate(
        f"{style.REFERENCE_TEXT}\n{num(fv(cc['rmse']))} %",
        (fv(cc["rmse"]), 0.4),
        xytext=(4, 0),
        textcoords="offset points",
        color=theme.text,
        fontsize=7,
        va="center",
    )
    _plain_log(ax, "x")
    ax.set_yticks([-i for i in range(len(MODELS))], list(MODELS))
    ax.set_ylim(-len(MODELS) + 0.5, 0.6)
    ax.set_xlabel("Validation RMSE (% SOC), 95 % CI")
    ax.grid(axis="y", visible=False)
    panel(ax, "a", "Error by input set")
    ab = inp.ablation
    names = {"hist+I": "add current I", "hist-T": "drop temperature", "hist-V": "drop voltage"}
    dodge = {"LR": 0.24, "SVR": 0.0, "ANN": -0.24}
    for j, name in enumerate(names):
        for m in MODELS:
            row = ab.loc[(ab["ablation"].to_numpy() == name) & (ab["model"].to_numpy() == m)].iloc[
                0
            ]
            y = -j + dodge[m]
            ax2.errorbar(
                fv(row["d_rmse"]),
                y,
                xerr=_err(row, "d_rmse"),
                fmt="o",
                ms=3.8,
                color=theme.model[m],
                elinewidth=0.9,
                markeredgewidth=0,
            )
    ax2.axvline(0.0, color=theme.spine, lw=0.8)
    ax2.set_yticks([-j for j in range(len(names))], list(names.values()))
    ax2.set_ylim(-len(names) + 0.5, 0.6)
    ax2.set_xlabel("Δ RMSE vs main (% SOC)")
    ax2.grid(axis="y", visible=False)
    panel(ax2, "b", "Ablations (no re-tuning)")
    fig.legend(
        handles=[*_model_legend(theme), *_set_legend(theme, inp.window_s)],
        loc="outside lower center",
        ncols=6,
        frameon=False,
        fontsize=7,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    return fig


# --- topic 6: hyperparameters ----------------------------------------------------------------


def tuning_lr(inp: ModelInputs, theme: Theme) -> Figure:
    """Ridge strength barely matters; the weights of the chosen linear model."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.8), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]}
    )
    colour = theme.model["LR"]
    for fs in SETS:
        t = inp.tuning("lr_trials", fs)
        alphas = t["alpha"].to_numpy(dtype=float)
        xs = np.arange(len(alphas))
        ys = t["rmse"].to_numpy(dtype=float)
        ax.plot(xs, ys, color=colour, lw=0.9, **style.feature_marker(theme, "LR", fs, 4.0))
        best = int(np.argmin(ys))
        ax.plot(
            xs[best],
            ys[best],
            "o",
            ms=9,
            markerfacecolor="none",
            markeredgecolor=theme.text,
            markeredgewidth=0.9,
        )
        end_label(ax, fv(xs[-1]), fv(ys[-1]), style.feature_set_text(fs, inp.window_s), theme.text)
        powers = [int(round(np.log10(a))) for a in alphas if a > 0]
        labels = ["OLS", *(f"{MINUS}{-p}" if p < 0 else f"{p}" for p in powers)]
        ax.set_xticks(xs, labels if alphas[0] == 0 else labels[1:])
    ax.set_xlim(-0.4, len(inp.tuning("lr_trials", "hist")) + 2.6)
    ax.set_xlabel("Ridge strength, log$_{10}$ α (inputs standardized)")
    ax.set_ylabel("Validation RMSE (% SOC)")
    panel(ax, "a", "Search over α (ring: chosen)")
    entry = inp.frozen["schemes"]["main"]["estimators"]["hist/LR"]
    model = freeze.load(entry, inp.layout.root / entry["folder"])
    coef = linear.standardized_coefficients(model)  # type: ignore[arg-type]
    names = [feature_label(c) for c in entry["features"]["columns"]]
    ys = np.arange(len(coef))[::-1]
    ax2.barh(ys, coef, color=colour, height=0.62)
    ax2.axvline(0.0, color=theme.spine, lw=0.8)
    ax2.set_yticks(ys, names)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Weight (% SOC per standard deviation)")
    panel(ax2, "b", "Weights of the chosen LR")
    return fig


def tuning_svr_grid(inp: ModelInputs, theme: Theme) -> Figure:
    """Stage-1 map of C and gamma, and how stage 2 on all rows reorders the best pairs."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    trials = inp.tuning("svr_trials")
    stage = trials["stage"].to_numpy()
    s1, s2 = trials.loc[stage == 1], trials.loc[stage == 2]
    best = s1.groupby(["gamma", "C"])["rmse"].min().unstack("C")
    cs, gs = best.columns.to_numpy(dtype=float), best.index.to_numpy(dtype=float)
    grid = best.to_numpy(dtype=float)
    image = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        cmap=_ramp(theme, theme.model["SVR"]).reversed(),
        norm=LogNorm(vmin=np.nanmin(grid), vmax=np.nanmax(grid)),
    )
    params = inp.summary["selected"]["main"]["hist"]["SVR"]
    for _, r in s2.iterrows():
        ix = int(np.argmin(np.abs(np.log(cs / fv(r["C"])))))
        iy = int(np.argmin(np.abs(np.log(gs / fv(r["gamma"])))))
        ax.add_patch(
            Rectangle((ix - 0.5, iy - 0.5), 1, 1, fill=False, edgecolor=theme.text, lw=0.8)
        )
    ix = int(np.argmin(np.abs(np.log(cs / params["C"]))))
    iy = int(np.argmin(np.abs(np.log(gs / params["gamma"]))))
    ax.plot(ix, iy, "*", ms=9, color=theme.bg, markeredgecolor=theme.text, markeredgewidth=0.8)
    ax.set_xticks(np.arange(len(cs)), [_short(c) for c in cs], rotation=90)
    ax.set_yticks(np.arange(len(gs)), [_short(g) for g in gs])
    ax.set_xlabel("C")
    ax.set_ylabel("γ")
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02)
    bar.set_label("RMSE, quarter of the rows (% SOC)")
    _plain_axis(bar.ax.yaxis)
    bar.outline.set_visible(False)
    panel(ax, "a", "Stage 1 (best ε per cell; boxes: stage 2)")
    order = s2.sort_values(by="rmse", kind="stable").reset_index(drop=True)
    s1_by = {
        (fv(r["C"]), fv(r["gamma"]), fv(r["epsilon"])): fv(r["rmse"]) for _, r in s1.iterrows()
    }
    colour = theme.model["SVR"]
    for i, r in order.iterrows():
        key = (fv(r["C"]), fv(r["gamma"]), fv(r["epsilon"]))
        y = -int(i)  # type: ignore[arg-type]
        ax2.plot([s1_by[key], fv(r["rmse"])], [y, y], color=colour, lw=0.9)
        ax2.plot(s1_by[key], y, "o", ms=4, markerfacecolor=theme.bg, markeredgecolor=colour)
        ax2.plot(fv(r["rmse"]), y, "o", ms=4.5, color=colour)
    labels = [f"C {_short(fv(r['C']))}, γ {_short(fv(r['gamma']))}" for _, r in order.iterrows()]
    ax2.set_yticks([-i for i in range(len(order))], labels, fontsize=7)
    ax2.set_xlabel("Validation RMSE (% SOC)")
    ax2.grid(axis="y", visible=False)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor=theme.bg,
                markeredgecolor=colour,
                label="RMSE on a quarter of the rows",
            ),
            Line2D([], [], marker="o", linestyle="none", color=colour, label="RMSE on all rows"),
        ],
        loc="outside lower right",
        ncols=2,
        frameon=False,
        fontsize=7,
    )
    panel(ax2, "b", "Stage 2 on all rows")
    return fig


def tuning_svr_cost(inp: ModelInputs, theme: Theme) -> Figure:
    """What the quarter-of-rows shortcut costs, and the kernel-approximation alternative."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), layout="constrained")
    (a, b), (c, d) = axes
    colour = theme.model["SVR"]
    lc = inp.tuning("svr_learning_curve").merge(inp.tuning("svr_learning_curve_timing"), on="every")
    lc = lc.sort_values(by="train_rows")
    n = lc["train_rows"].to_numpy(dtype=float)
    sec = lc["seconds"].to_numpy(dtype=float)
    slope, icept = np.polyfit(np.log(n), np.log(sec), 1)
    a.plot(n, sec, "o-", color=colour, ms=4, lw=1.1)
    a.plot(n, np.exp(icept) * n**slope, color=theme.muted, lw=0.7)
    a.text(
        0.04,
        0.92,
        rf"time $\propto$ n$^{{{slope:.1f}}}$",
        transform=a.transAxes,
        color=theme.text,
        fontsize=7.5,
        va="top",
    )
    _plain_log(a, "both")
    a.set_xlabel("Training rows per fold")
    a.set_ylabel("Time, 4 folds one\nafter another (s)")
    panel(a, "a", "Cost grows faster than the rows")
    rm = lc["rmse"].to_numpy(dtype=float)
    b.plot(n, rm, "o-", color=colour, ms=4, lw=1.1)
    _plain_log(b, "x")
    b.set_xlabel("Training rows per fold")
    b.set_ylabel("Validation RMSE (% SOC)")
    panel(b, "b", "Accuracy vs rows (chosen setting)")
    audit = inp.tuning("svr_audit")
    params = inp.summary["selected"]["main"]["hist"]["SVR"]
    groups = (
        ("stage 2", colour, "stage-2 settings"),
        ("top", style.mix(colour, theme.bg, 0.5), "next best of stage 1"),
        ("random", theme.bg, "random others"),
    )
    for picked, fill, label in groups:
        sel = audit.loc[audit["picked"].to_numpy() == picked]
        if len(sel) == 0:
            continue
        c.plot(
            sel["rmse_stage1"].to_numpy(dtype=float),
            sel["rmse_full"].to_numpy(dtype=float),
            "o",
            ms=4,
            markeredgecolor=colour,
            markerfacecolor=fill,
            label=label,
        )
    chosen = audit.loc[
        (audit["C"] == params["C"])
        & (audit["gamma"] == params["gamma"])
        & (audit["epsilon"] == params["epsilon"])
    ]
    if len(chosen):
        c.plot(
            fv(chosen["rmse_stage1"].iloc[0]),
            fv(chosen["rmse_full"].iloc[0]),
            "o",
            ms=9,
            markerfacecolor="none",
            markeredgecolor=theme.text,
            markeredgewidth=0.9,
        )
    lims = [
        fv(min(audit["rmse_stage1"].min(), audit["rmse_full"].min())),
        fv(max(audit["rmse_stage1"].max(), audit["rmse_full"].max())),
    ]
    c.plot(lims, lims, color=theme.spine, lw=0.7)
    _plain_log(c, "both")
    audit_summary = inp.summary["svr_audit"]
    rho = f"rank agreement ρ = {num(fv(audit_summary['spearman_all']))}"
    if np.isfinite(fv(audit_summary["spearman_top"])):
        rho += f"\n(best {int((audit['picked'] != 'random').sum())}: "
        rho += f"{num(fv(audit_summary['spearman_top']))})"
    c.text(
        0.04,
        0.92,
        rho,
        transform=c.transAxes,
        color=theme.text,
        fontsize=7.5,
        va="top",
    )
    c.set_xlabel("RMSE on a quarter of the rows (% SOC)")
    c.set_ylabel("RMSE on all rows (% SOC)")
    c.legend(loc="lower right", fontsize=7)
    panel(c, "c", "Audit at full size (ring: chosen)")
    ny = inp.tuning("svr_nystroem").merge(
        inp.tuning("svr_nystroem_timing"), on=["n_components", "alpha"]
    )
    best_ny = ny.loc[ny["best"].astype(bool).to_numpy()].sort_values(by="n_components")
    other_ny = ny.loc[~ny["best"].astype(bool).to_numpy()]
    d.plot(sec, rm, "o-", color=colour, ms=4, lw=1.1, label="exact SVR, fewer rows")
    d.plot(
        other_ny["seconds"].to_numpy(dtype=float),
        other_ny["rmse"].to_numpy(dtype=float),
        "s",
        ms=3.2,
        markerfacecolor=theme.bg,
        markeredgecolor=theme.muted,
        label="Nyström, other ridge α",
    )
    d.plot(
        best_ny["seconds"].to_numpy(dtype=float),
        best_ny["rmse"].to_numpy(dtype=float),
        "s-",
        color=theme.muted,
        ms=4,
        lw=1.0,
        label="Nyström + ridge, best α",
    )
    for _, r in best_ny.iterrows():
        d.annotate(
            f"{int(fv(r['n_components']))}",
            (fv(r["seconds"]), fv(r["rmse"])),
            xytext=(3, 3),
            textcoords="offset points",
            color=theme.muted,
            fontsize=6.5,
        )
    _plain_log(d, "x")
    d.set_xlabel("Time, 4 folds one after another (s)")
    d.set_ylabel("Validation RMSE (% SOC)")
    d.legend(loc="upper right", fontsize=7)
    panel(d, "d", "Kernel approximation (components)")
    return fig


ANN_SEARCH_PARAMS = (
    ("lr", "learning rate", True),
    ("weight_decay", "weight decay", True),
    ("dropout", "dropout", False),
    ("width", "width", True),
    ("n_layers", "hidden layers", False),
    ("epochs", "epochs", True),
)
POWERS_OF_TWO = ("width", "hidden", "epochs")  # categorical sizes, on a base-2 axis


def tuning_ann_search(inp: ModelInputs, theme: Theme) -> Figure:
    """The TPE search history and the error against each hyperparameter."""
    n_start = int(inp.protocol["training"]["random_startup"]["main/hist"])
    return search_figure(
        inp.tuning("ann_trials"), n_start, theme.model["ANN"], ANN_SEARCH_PARAMS, theme
    )


def search_figure(
    trials: pd.DataFrame,
    n_start: int,
    colour: str,
    params: tuple[tuple[str, str, bool], ...],
    theme: Theme,
) -> Figure:
    """A TPE search: its history (random start, TPE, best so far) and the error against each of
    six hyperparameters (name, axis label, log axis); S3 draws the LSTM's search with it."""
    fig = plt.figure(figsize=(WIDTH, 5.0), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[1.15, 1, 1])
    rm = trials["rmse"].to_numpy(dtype=float)
    idx = trials["trial"].to_numpy(dtype=int)
    best = int(np.argmin(rm))
    ax = fig.add_subplot(grid[0, :])
    start = idx < n_start
    ax.plot(
        idx[start],
        rm[start],
        "o",
        ms=3.5,
        markerfacecolor=theme.bg,
        markeredgecolor=colour,
        label="random start",
    )
    ax.plot(idx[~start], rm[~start], "o", ms=3.5, color=colour, markeredgewidth=0, label="TPE")
    ax.step(
        idx, np.minimum.accumulate(rm), where="post", color=theme.text, lw=0.9, label="best so far"
    )
    ax.plot(
        idx[best],
        rm[best],
        "*",
        ms=10,
        color=theme.bg,
        markeredgecolor=theme.text,
        markeredgewidth=0.8,
    )
    _plain_log(ax, "y")
    ax.set_xlabel("Trial")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Validation RMSE (% SOC)")
    ax.legend(loc="upper right", fontsize=7, ncols=3)
    panel(ax, "a", f"Search history ({len(trials)} trials; star: chosen)")
    letters = "bcdefg"
    for k, (name, label, log) in enumerate(params):
        sub = fig.add_subplot(grid[1 + k // 3, k % 3])
        x = trials[name].to_numpy(dtype=float)
        sub.plot(x, rm, "o", ms=2.8, color=style.mix(colour, theme.bg, 0.35), markeredgewidth=0)
        sub.plot(
            x[best],
            rm[best],
            "*",
            ms=8,
            color=theme.bg,
            markeredgecolor=theme.text,
            markeredgewidth=0.8,
        )
        if log:
            sub.set_xscale("log", base=2 if name in POWERS_OF_TWO else 10)
            sub.xaxis.set_minor_formatter(NullFormatter())
        if name in POWERS_OF_TWO:
            values = sorted(set(x.tolist()))
            sub.set_xticks(values, [f"{v:g}" for v in values])
            sub.minorticks_off()
        if name == "n_layers":
            sub.set_xticks(sorted(set(x.astype(int).tolist())))
        _plain_log(sub, "y")
        sub.set_xlabel(label)
        sub.tick_params(labelleft=k % 3 == 0)
        panel(sub, letters[k], "")
    return fig


def tuning_ann_curves(inp: ModelInputs, theme: Theme) -> Figure:
    """Learning curves of the chosen network, and how much its error moves with the seed."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.8), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]}
    )
    trials = inp.tuning("ann_trials")
    best = int(trials.loc[trials["rmse"].idxmin(), "trial"])
    curves = inp.tuning("ann_curves")
    sel = curves.loc[curves["trial"].to_numpy() == best]
    colour = theme.model["ANN"]
    faint = style.mix(colour, theme.bg, 0.55)
    for _, fold in sel.groupby("fold"):
        ax.plot(fold["epoch"], fold["val_rmse"], color=faint, lw=0.8)
    mean = sel.groupby("epoch")[["train_rmse", "val_rmse"]].mean()
    ax.plot(mean.index, mean["val_rmse"], color=colour, lw=1.6, label="validation (mean of folds)")
    ax.plot(mean.index, mean["train_rmse"], color=colour, lw=1.0, ls=(0, (3, 2)), label="training")
    _plain_log(ax, "y")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (% SOC)")
    ax.legend(loc="upper right", fontsize=7)
    cfg = inp.summary["selected"]["main"]["hist"]["ANN"]
    panel(
        ax,
        "a",
        f"Chosen net: {cfg['n_layers']}×{cfg['width']} {cfg['activation']}, {cfg['epochs']} epochs",
    )
    seeds = inp.seeds.loc[
        (inp.seeds["scheme"].to_numpy() == "main") & (inp.seeds["feature_set"].to_numpy() == "hist")
    ]
    s = seeds["seed"].to_numpy(dtype=int)
    r = seeds["rmse"].to_numpy(dtype=float)
    role = seeds["role"].fillna("").astype(str).to_numpy()
    fresh = role != "search"  # seeds the search never saw: an unbiased spread
    m, sd = fv(r[fresh].mean()), fv(r[fresh].std(ddof=1)) if fresh.sum() > 1 else 0.0
    ax2.axhspan(m - sd, m + sd, color=theme.band, lw=0)
    ax2.axhline(m, color=theme.muted, lw=0.8)
    ax2.plot(s[fresh], r[fresh], "o", ms=5, color=colour, markeredgewidth=0)
    ax2.plot(s[~fresh], r[~fresh], "o", ms=5, markerfacecolor=theme.bg, markeredgecolor=colour)
    primary = role == "primary"
    ax2.plot(
        s[primary],
        r[primary],
        "o",
        ms=9,
        markerfacecolor="none",
        markeredgecolor=theme.text,
        markeredgewidth=0.9,
    )
    for mask, text in ((~fresh, "search seed"), (primary, "frozen")):
        for x, y in zip(s[mask], r[mask], strict=True):
            ax2.annotate(
                text,
                (x, y),
                xytext=(8, 0),
                textcoords="offset points",
                color=theme.muted,
                fontsize=7,
                va="center",
            )
    names = ", ".join(str(x) for x in s[fresh])
    ax2.set_xticks(s)
    ax2.set_xlabel(f"Seed; seeds {names}: {num(m)} ± {num(sd)} %")
    ax2.set_ylabel("Validation RMSE (% SOC)")
    panel(ax2, "b", "Seed spread (same settings)")
    return fig


# --- topics 7 and 8: accuracy ------------------------------------------------------------------


def _clipped(inp: ModelInputs, name: str) -> np.ndarray:
    return np.clip(inp.oof[name].to_numpy(dtype=float), 0.0, 100.0)


def val_pred_vs_measured(inp: ModelInputs, theme: Theme) -> Figure:
    """Predicted against measured SOC on every validation row, without and with history."""
    fig, axes = plt.subplots(
        2, 3, figsize=(WIDTH, 4.5), layout="constrained", sharex=True, sharey=True
    )
    truth = inp.oof["soc_true"].to_numpy(dtype=float)
    top = inp.top()
    for i, fs in enumerate(("inst", "hist")):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            ax.hexbin(
                truth,
                _clipped(inp, f"{fs}/{m}"),
                gridsize=46,
                bins="log",
                mincnt=1,
                cmap=_ramp(theme, theme.model[m]),
                linewidths=0,
                extent=(0, 100, 0, 100),
            )
            ax.plot([0, 100], [0, 100], color=theme.text, lw=0.6)
            row = top.loc[f"{fs}/{m}"]
            ax.text(
                0.04,
                0.96,
                f"RMSE {num(fv(row['rmse']))} %\n({_ci_text(row, 'rmse')})",
                transform=ax.transAxes,
                va="top",
                color=theme.text,
                fontsize=7,
            )
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_aspect("equal")
            ax.grid(False)
            if i == 0:
                ax.set_title(m, loc="center")
            if j == 0:
                ax.set_ylabel(f"{style.feature_set_text(fs, inp.window_s)}\npredicted SOC (%)")
            if i == 1:
                ax.set_xlabel("Measured SOC (%)")
    return fig


def val_error_by_soc(inp: ModelInputs, theme: Theme) -> Figure:
    """Where on the discharge the error sits: RMSE and bias per 10 % SOC band."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained")
    g = inp.group("soc_band")

    def series(name: str, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sel = g.loc[g["estimator"].to_numpy() == name].copy()
        sel["mid"] = [np.mean([fv(x) for x in str(b).split("-")]) for b in sel["group"]]
        sel = sel.sort_values(by="mid")
        return (
            sel["mid"].to_numpy(dtype=float),
            sel[metric].to_numpy(dtype=float),
            sel[f"{metric}_lo"].to_numpy(dtype=float),
            sel[f"{metric}_hi"].to_numpy(dtype=float),
        )

    fade = 0.8 if theme.name == "light" else 0.62  # bands stay visible on black
    for metric, axis in (("rmse", ax), ("bias", ax2)):
        for m in MODELS:
            x, y, lo, hi = series(f"hist/{m}", metric)
            axis.fill_between(x, lo, hi, color=style.mix(theme.model[m], theme.bg, fade), lw=0)
            axis.plot(x, y, "o-", color=theme.model[m], ms=3, lw=1.2, label=m)
        x, y, _, _ = series("cc_prev", metric)
        axis.plot(x, y, **style.reference_style(theme), label=style.REFERENCE_TEXT)
        axis.set_xlabel("Measured SOC band (%)")
        axis.set_xticks(np.arange(0, 101, 20))
    ax2.axhline(0.0, color=theme.spine, lw=0.8)
    _plain_log(ax, "y")
    ax.set_xlim(0.0, 112.0)
    ends = []
    for m in MODELS:
        x, y, _, _ = series(f"hist/{m}", "rmse")
        ends.append((fv(x[-1]), fv(y[-1]), m))
    _direct_labels(ax, ends, theme, dx=2.0)
    ax.set_ylabel("RMSE (% SOC)")
    ax2.set_ylabel(f"Bias, predicted {MINUS} measured (% SOC)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=7)
    panel(ax, "a", "RMSE per band (95 % CI)")
    panel(ax2, "b", "Bias per band")
    return fig


def val_error_breakdown(inp: ModelInputs, theme: Theme) -> Figure:
    """RMSE by cell, by life stage and by time since load-on, for the main models."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7), layout="constrained", sharex=True)
    dodge = {"LR": 0.22, "SVR": 0.0, "ANN": -0.22}
    w_min = inp.window_s / 60.0
    rename = {"t < W": f"first {w_min:g} min", "t >= W": f"after {w_min:g} min"}
    for ax, (grouping, letter, title) in zip(
        axes,
        (
            ("battery", "a", "Cell"),
            ("stage", "b", "Life stage (no CI: 2 chunks)"),
            ("since_load", "c", "Since load-on"),
        ),
        strict=True,
    ):
        g = inp.group(grouping)
        groups = sorted(set(g["group"].astype(str)))
        for i, name in enumerate(groups):
            for m in MODELS:
                row = g.loc[
                    (g["estimator"].to_numpy() == f"hist/{m}")
                    & (g["group"].astype(str).to_numpy() == name)
                ].iloc[0]
                ax.errorbar(
                    fv(row["rmse"]),
                    -i + dodge[m],
                    xerr=_err(row, "rmse"),
                    fmt="o",
                    ms=3.8,
                    color=theme.model[m],
                    elinewidth=0.9,
                    markeredgewidth=0,
                )
        ax.set_yticks([-i for i in range(len(groups))], [rename.get(n, n) for n in groups])
        ax.set_ylim(-len(groups) + 0.5, 0.6)
        _plain_log(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("RMSE (% SOC)")
        panel(ax, letter, title)
    fig.legend(handles=_model_legend(theme), loc="outside lower center", ncols=3, frameon=False)
    return fig


def _per_cycle_rmse(inp: ModelInputs, name: str) -> pd.DataFrame:
    err = _clipped(inp, name) - inp.oof["soc_true"].to_numpy(dtype=float)
    frame = inp.oof.loc[:, ["battery", "cycle", "stratum"]].assign(se=err * err)
    out = frame.groupby(["battery", "cycle", "stratum"], sort=True)["se"].mean().reset_index()
    out["rmse"] = np.sqrt(out["se"].to_numpy(dtype=float))
    return out


def val_error_by_cycle(inp: ModelInputs, theme: Theme) -> Figure:
    """Per-cycle RMSE across life: errors gather in a few cycles, such as after long rests."""
    fig, axes = plt.subplots(
        3, 1, figsize=(WIDTH, 4.6), layout="constrained", sharex=True, sharey=True
    )
    facts = inp.facts
    gap = facts["gap_before_h"].to_numpy(dtype=float)
    rested = sorted(set(facts.loc[np.nan_to_num(gap) > LONG_REST_H, "cycle"].astype(int).tolist()))
    for k, (ax, m) in enumerate(zip(axes, MODELS, strict=True)):
        for i, (first, last) in enumerate(inp.stages.values()):
            if i % 2 == 0:
                ax.axvspan(first - 0.5, last + 0.5, color=theme.band, lw=0, zorder=0)
        for c in rested:
            ax.axvline(c, color=theme.muted, lw=0.7, ls=(0, (1, 2)), zorder=1)
        per = _per_cycle_rmse(inp, f"hist/{m}")
        for b in ("B0005", "B0007"):
            cell = per.loc[per["battery"].to_numpy() == b]
            cs = theme.cell[b]
            for _, chunk in cell.groupby("stratum"):
                ax.plot(
                    chunk["cycle"],
                    chunk["rmse"],
                    color=theme.model[m],
                    ls=cs.linestyle,
                    lw=1.0,
                    marker=cs.marker,
                    ms=2.4,
                    markeredgewidth=0,
                )
        _plain_log(ax, "y")
        ax.set_ylabel("RMSE (% SOC)")
        panel(ax, "abc"[k], f"{m} (main inputs)")
        if k == 0:
            for c in rested:
                ax.annotate(
                    f"gap > {LONG_REST_H:g} h",
                    (c, 0.04),
                    xycoords=("data", "axes fraction"),
                    xytext=(3, 0),
                    textcoords="offset points",
                    color=theme.muted,
                    fontsize=6.5,
                    va="bottom",
                )
        if k == len(MODELS) - 1:
            for name, (first, last) in inp.stages.items():
                ax.text(
                    (first + last) / 2,
                    0.04,
                    name,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    color=theme.muted,
                    fontsize=7.5,
                )
    axes[-1].set_xlabel("Discharge cycle (validation chunks of the training pool)")
    axes[-1].set_xlim(0.5, 168.5)
    handles = [
        Line2D(
            [],
            [],
            color=theme.text,
            ls=theme.cell[b].linestyle,
            marker=theme.cell[b].marker,
            ms=3,
            label=b,
        )
        for b in ("B0005", "B0007")
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    return fig


def val_example_cycles(inp: ModelInputs, theme: Theme) -> Figure:
    """Measured and predicted SOC through three validation discharges, and their errors."""
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(WIDTH, 3.9),
        layout="constrained",
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [1.5, 1]},
    )
    oof = inp.oof
    for j, (b, c) in enumerate(EXAMPLES):
        sel = (oof["battery"].to_numpy() == b) & (oof["cycle"].to_numpy() == c)
        t = oof.loc[sel, "since_load_s"].to_numpy(dtype=float) / 60.0
        truth = oof.loc[sel, "soc_true"].to_numpy(dtype=float)
        top, bottom = axes[0, j], axes[1, j]
        top.plot(t, truth, color=theme.signal["soc"], lw=2.2, label="measured (label)")
        for m in MODELS:
            pred = np.clip(oof.loc[sel, f"hist/{m}"].to_numpy(dtype=float), 0, 100)
            top.plot(t, pred, color=theme.model[m], lw=1.0, label=m)
            bottom.plot(t, pred - truth, color=theme.model[m], lw=1.0)
        cc = np.clip(oof.loc[sel, "cc_prev"].to_numpy(dtype=float), 0, 100)
        top.plot(t, cc, **style.reference_style(theme), label=style.REFERENCE_TEXT)
        bottom.plot(t, cc - truth, **style.reference_style(theme))
        bottom.axhline(0.0, color=theme.spine, lw=0.7)
        top.set_title(f"{b}, cycle {c}", loc="left")
        bottom.set_xlabel("Time since load-on (min)")
        if j == 0:
            top.set_ylabel("SOC (%)")
            bottom.set_ylabel(f"Predicted {MINUS} measured\n(% SOC)")
    axes[0, 0].legend(loc="upper right", fontsize=6.5)
    return fig


def val_residual_autocorr(inp: ModelInputs, theme: Theme) -> Figure:
    """How errors persist from cycle to cycle (D20), and the calibrated bootstrap built on it."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained")
    r = inp.resid
    d20 = inp.summary["d20"]
    for m in MODELS:
        for b in ("B0005", "B0007"):
            sel = r.loc[
                (r["scheme"].to_numpy() == "main")
                & (r["estimator"].to_numpy() == f"hist/{m}")
                & (r["battery"].to_numpy() == b)
            ].sort_values(by="lag")
            lags = sel["lag"].to_numpy(dtype=float)
            ax.plot(
                lags,
                sel["acf_implied"].to_numpy(dtype=float),
                color=theme.model[m],
                ls=theme.cell[b].linestyle,
                lw=1.0,
            )
            ax.plot(
                lags,
                sel["acf_raw"].to_numpy(dtype=float),
                linestyle="none",
                marker=theme.cell[b].marker,
                ms=3,
                color=theme.model[m],
                markeredgewidth=0,
            )
    ax.axhline(fv(d20["limit"]), color=theme.text, lw=0.9, ls="-.")
    ax.set_ylim(min(-0.4, ax.get_ylim()[0]), 1.0)
    ax.axhline(0.0, color=theme.spine, lw=0.7)
    ax.set_xlabel("Distance between cycles (cycles)")
    ax.set_ylabel("Autocorrelation of mean residual")
    ax.set_xticks(range(1, int(d20["lag"]) + 1))
    handles = [*_model_legend(theme)]
    handles += [
        Line2D(
            [],
            [],
            color=theme.text,
            ls=theme.cell[b].linestyle,
            marker=theme.cell[b].marker,
            ms=3,
            label=b,
        )
        for b in ("B0005", "B0007")
    ]
    handles += [
        Line2D([], [], color=theme.text, lw=1.0, label="AR(1) fit, φ$^{lag}$"),
        Line2D([], [], color=theme.text, ls="none", marker="o", ms=3, label="raw sample value"),
        Line2D([], [], color=theme.text, lw=0.9, ls="-.", label=f"D20 limit at lag {d20['lag']}"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=7)
    panel(ax, "a", "Residual persistence (D20 check)")
    check = inp.eval_config["interval_check"]
    val = f"validation, {check['n_chunks']} chunks"
    test = f"S3 test, {len(check['test_sizes'])} blocks"
    rows = (
        ("coverage_validation", "cycle_bootstrap", f"cycle bootstrap\n{val}"),
        ("coverage_validation", "chunk_jackknife", f"chunk jackknife\n{val}"),
        ("coverage_test", "cycle_bootstrap", f"cycle bootstrap\n{test}"),
        ("coverage_test", "chunk_jackknife", f"chunk jackknife\n{test}"),
    )
    nudge = {"LR": 0.18, "SVR": 0.0, "ANN": -0.18}
    for m in MODELS:
        entry = check["estimators"][f"hist/{m}"]
        for j, (layout, method, _) in enumerate(rows):
            ax2.plot(
                fv(entry[layout][method]),
                -j + nudge[m],
                "o",
                ms=4,
                color=theme.model[m],
                markeredgewidth=0,
            )
    ax2.axvline(fv(check["level"]), color=theme.text, lw=0.8)
    ax2.text(
        fv(check["level"]) - 0.02,
        0.55,
        f"nominal {100 * fv(check['level']):.0f} %",
        ha="right",
        va="top",
        color=theme.text,
        fontsize=7,
    )
    ax2.set_yticks([-j for j in range(len(rows))], [label for *_, label in rows], fontsize=7)
    ax2.set_ylim(-len(rows) + 0.5, 0.6)
    ax2.set_xlim(0.0, 1.02)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Simulated coverage of 95 % intervals")
    panel(ax2, "b", "Simulated coverage")
    return fig


MODEL_FIGURES: dict[str, Callable[[ModelInputs, Theme], Figure]] = {
    "features_window": features_window,
    "features_sets": features_sets,
    "tuning_lr": tuning_lr,
    "tuning_svr_grid": tuning_svr_grid,
    "tuning_svr_cost": tuning_svr_cost,
    "tuning_ann_search": tuning_ann_search,
    "tuning_ann_curves": tuning_ann_curves,
    "val_pred_vs_measured": val_pred_vs_measured,
    "val_error_by_soc": val_error_by_soc,
    "val_error_breakdown": val_error_breakdown,
    "val_error_by_cycle": val_error_by_cycle,
    "val_example_cycles": val_example_cycles,
    "val_residual_autocorr": val_residual_autocorr,
}
NOTES_FILE = "figure_notes_models.json"


def render_models(
    layout: Layout,
    formats: tuple[str, ...] = ("pdf", "png", "svg"),
    inputs: ModelInputs | None = None,
) -> list[Path]:
    """Every S2 figure in both themes, then figure_notes_models.json."""
    from soc_estimation.figures.notes_models import model_figure_notes

    inp = inputs or ModelInputs.load(layout)
    written: list[Path] = []
    for name, make in MODEL_FIGURES.items():
        written += save_figure(partial(make, inp), name, layout, formats)
    notes = layout.figures / NOTES_FILE
    notes.write_text(
        json.dumps(model_figure_notes(inp), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    written.append(notes)
    return written
