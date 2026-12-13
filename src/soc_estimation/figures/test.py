"""S3 test figures: every frozen model scored once on the test set.

Drawn only from what ``soc-pipeline test`` writes (``results/test``), the validation results the
models were chosen on (``results/selection``), the primary model, the test plan, the window W
(``results/features``) and the state of health of the test cycles
(``testset.rows.held_out_facts``); ``HeldOutInputs.load`` reads them all. ``FIGURES`` lists the
figures in the order the test plan registered them, and ``render_test`` writes each in both themes
with its caption material (``figure_notes_test.json``).

Colour is the model's and the marker the input set, as in S2 and the S3 validation figures: a
hollow circle for V, T now, a filled circle for the history features, a filled diamond with the
charge since load-on, a filled triangle for the raw window. The MLP on the raw window shares the
ANN's hue and is dashed wherever lines are drawn. Coulomb counting is the dotted reference line in
the extreme ink. ``test_cost`` plots inference times, which change from run to run; every other
figure is identical on a rerun.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from soc_estimation import style
from soc_estimation.data.split import load_split
from soc_estimation.figures.common import MINUS, WIDTH, num, panel
from soc_estimation.figures.models import _ci_text, _err, _plain_log, fv
from soc_estimation.figures.split import SCHEME_TEXT
from soc_estimation.paths import Layout
from soc_estimation.style import Theme, save_figure
from soc_estimation.testset.rows import held_out_facts

SCHEMES = ("main", "temporal", "cross_B0005", "cross_B0007")
CC = "cc_prev"
# (estimator, model hue, input-set marker, model name)
NOW = (("inst/LR", "LR", "inst", "LR"), ("inst/SVR", "SVR", "inst", "SVR"))
NOW += (("inst/ANN", "ANN", "inst", "ANN"),)
HIST = (("hist/LR", "LR", "hist", "LR"), ("hist/SVR", "SVR", "hist", "SVR"))
HIST += (("hist/ANN", "ANN", "hist", "ANN"),)
CHARGE = (("hist+q/LR", "LR", "hist+q", "LR"), ("hist+q/SVR", "SVR", "hist+q", "SVR"))
CHARGE += (("hist+q/ANN", "ANN", "hist+q", "ANN"),)
WINDOW = (("grid/ANN", "ANN", "grid", "MLP"), ("grid/LSTM", "LSTM", "grid", "LSTM"))
MAIN = (*HIST, *WINDOW)  # the four main estimators and the MLP control
GROUPS = (NOW, HIST, CHARGE, WINDOW)  # every estimator, by input set
SEEDED = (HIST[2], *WINDOW)  # the networks of the validation seed panel (tuning_lstm_curves b)
COMPARED = (NOW[2], HIST[1], HIST[2], *WINDOW)  # as in val_sequence
EFFECTS = (
    ("grid/ANN", "hist/ANN", "ANN", "raw window − features (MLP)"),
    ("grid/LSTM", "grid/ANN", "LSTM", "LSTM − MLP (same window)"),
)
INPUT_TEXT = {"inst": "now", "hist": "history", "hist+q": "+ charge", "grid": "window"}
DASHED = (0, (4.0, 1.6))
WIDE = 3.0  # decades above which a log axis labels only the powers of ten
PER_CYCLE_FLOOR = 0.01  # % SOC; a cycle's RMSE below it is drawn at it (coulomb counting can be
# almost exact on a cycle whose capacity barely changed, which would stretch the log axis)


def _model_of(name: str) -> str:
    """The hue key of an estimator: 'grid/ANN' -> 'ANN'."""
    return name.split("/")[-1]


def label(name: str) -> str:
    """'hist/SVR' -> 'SVR, history'; 'grid/ANN' -> 'MLP, window'; coulomb counting by name."""
    if name == CC:
        return style.REFERENCE_TEXT
    for group in GROUPS:
        for est, _, fs, model in group:
            if est == name:
                return f"{model}, {INPUT_TEXT[fs]}"
    raise KeyError(name)


def _line(theme: Theme, model: str, fs: str) -> dict:
    return {
        "color": theme.model[model],
        "linestyle": DASHED if fs == "grid" and model == "ANN" else "-",
    }


@dataclass
class HeldOutInputs:
    layout: Layout
    summary: dict
    primary: dict
    plan: dict
    window_s: float
    metrics: pd.DataFrame
    by_group: pd.DataFrame
    paired: pd.DataFrame
    seeds: pd.DataFrame
    schemes: pd.DataFrame
    sizes: pd.DataFrame
    timing: pd.DataFrame
    validation: pd.DataFrame
    pred: pd.DataFrame
    facts: pd.DataFrame
    blocks: dict[str, list[int]]

    @classmethod
    def load(cls, layout: Layout) -> HeldOutInputs:
        t = layout.results_test
        split = load_split(layout.root)
        spec = json.loads((layout.results_features / "feature_spec.json").read_text())
        return cls(
            layout=layout,
            summary=json.loads((t / "summary.json").read_text()),
            primary=json.loads((layout.results_models / "primary.json").read_text()),
            plan=json.loads((layout.results_models / "test_plan.json").read_text()),
            window_s=fv(spec["windows_s"]["main"]),
            metrics=pd.read_csv(t / "metrics.csv"),
            by_group=pd.read_csv(t / "metrics_by_group.csv"),
            paired=pd.read_csv(t / "paired_differences.csv"),
            seeds=pd.read_csv(t / "seed_metrics.csv"),
            schemes=pd.read_csv(t / "schemes.csv"),
            sizes=pd.read_csv(t / "model_size.csv"),
            timing=pd.read_csv(t / "inference_timing.csv"),
            validation=pd.read_csv(layout.results_selection / "metrics.csv"),
            pred=pd.read_parquet(t / "pred_main.parquet"),
            facts=held_out_facts(split, "main", layout.root, columns=("soh",)),
            blocks={k: [int(v) for v in b] for k, b in split.spec["test_blocks"].items()},
        )

    def top(self, scheme: str = "main") -> pd.DataFrame:
        """Test metrics of every estimator of a scheme, by estimator."""
        return self.metrics.loc[self.metrics["scheme"].to_numpy() == scheme].set_index("estimator")

    def val_top(self, scheme: str = "main") -> pd.DataFrame:
        v = self.validation
        return v.loc[v["scheme"].to_numpy() == scheme].set_index("estimator")

    def group(self, grouping: str, scheme: str = "main") -> pd.DataFrame:
        m = self.by_group
        keep = (m["scheme"].to_numpy() == scheme) & (m["grouping"].to_numpy() == grouping)
        return m.loc[keep]

    def pair(self, scheme: str, a: str, b: str) -> pd.Series:
        p = self.paired
        keep = (p["scheme"].to_numpy() == scheme) & (p["a"].to_numpy() == a)
        return p.loc[keep & (p["b"].to_numpy() == b)].iloc[0]

    def seed_rows(self, estimator: str, scheme: str = "main") -> pd.DataFrame:
        s = self.seeds
        keep = (s["scheme"].to_numpy() == scheme) & (s["estimator"].to_numpy() == estimator)
        return s.loc[keep]

    def seed_sd(self, estimator: str, scheme: str = "main") -> float:
        """SD of the test RMSE over the fresh seeds (1-4), NaN with fewer than two."""
        rows = self.seed_rows(estimator, scheme)
        fresh = rows.loc[rows["role"].fillna("").astype(str) != "search", "rmse"]
        r = fresh.to_numpy(dtype=float)
        return fv(r.std(ddof=1)) if len(r) > 1 else float("nan")

    def clipped(self, name: str) -> np.ndarray:
        return np.clip(self.pred[name].to_numpy(dtype=float), 0.0, 100.0)

    def soh(self, battery: str, cycle: int) -> float:
        f = self.facts
        sel = (f["battery"].astype(str).to_numpy() == battery) & (f["cycle"].to_numpy() == cycle)
        return fv(f.loc[sel, "soh"].iloc[0])

    def block_of(self, cycle: int) -> str:
        return next(b for b, (lo, hi) in self.blocks.items() if lo <= cycle <= hi)

    def per_cycle(self, name: str) -> pd.DataFrame:
        """RMSE of each test cycle (battery, cycle, block, rmse)."""
        err = self.clipped(name) - self.pred["soc_true"].to_numpy(dtype=float)
        frame = self.pred.loc[:, ["battery", "cycle", "block"]].assign(se=err * err)
        out = frame.groupby(["battery", "cycle", "block"], sort=True)["se"].mean().reset_index()
        out["rmse"] = np.sqrt(out["se"].to_numpy(dtype=float))
        return out


def _density_ramp(theme: Theme, colour: str) -> LinearSegmentedColormap:
    """Hexbin counts in one hue, faint to strong; the faintest step keeps the contrast of a
    data mark (``style.RAMP_FAINT_CONTRAST``), so a bin holding a single row stays visible."""
    faint = style.faint_mark(theme, colour)
    strong = style.mix(colour, theme.text, 0.6)
    return LinearSegmentedColormap.from_list(f"density_{theme.name}", [faint, colour, strong])


def _sparse_marks(theme: Theme, model: str, fs: str, n: int, k: int, count: int = 6) -> dict:
    """About ``count`` markers along a line of ``n`` points, shifted by the line's index ``k``
    so that the markers of different models do not sit on top of one another."""
    step = max(n // count, 1)
    mark = style.feature_marker(theme, model, fs, 3.2)
    return {**mark, "markevery": (k * step // len(MAIN), step)}


def _spread(fracs: list[float], gap: float, lo: float = 0.03, hi: float = 0.97) -> list[float]:
    """Positions (sorted, in axes fractions) moved apart to at least ``gap``, as little as
    possible and in both directions, and kept inside [lo, hi]."""
    out = [min(max(f, lo), hi) for f in fracs]
    for _ in range(200):
        moved = False
        for i in range(len(out) - 1):
            deficit = gap - (out[i + 1] - out[i])
            if deficit > 1e-9:
                out[i] -= deficit / 2
                out[i + 1] += deficit / 2
                moved = True
        out = [min(max(f, lo), hi) for f in out]
        if not moved:
            break
    return out


def _end_labels(
    ax: Axes, items: list[tuple[float, float, str]], theme: Theme, dx: float, gap: float = 0.075
) -> None:
    """Name each line just right of its last point, in text ink, spread apart vertically
    inside the axes. Call it once the axis limits and scales are final."""
    to_axes = ax.transAxes.inverted()
    ordered = sorted(
        ((x, float(to_axes.transform(ax.transData.transform((x, y)))[1]), t) for x, y, t in items),
        key=lambda item: item[1],
    )
    fracs = _spread([f for _, f, _ in ordered], gap)
    for (x, _, text), frac in zip(ordered, fracs, strict=True):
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


def _decades_when_wide(ax: Axes, which: str) -> None:
    """On a log axis spanning more than ``WIDE`` decades, label the powers of ten only."""
    for name in ("x", "y") if which == "both" else (which,):
        lo, hi = ax.get_xlim() if name == "x" else ax.get_ylim()
        if lo > 0 and np.log10(hi / lo) > WIDE:
            axis = ax.xaxis if name == "x" else ax.yaxis
            axis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())


def _marker_handle(theme: Theme, model: str, fs: str, text: str) -> Line2D:
    return Line2D([], [], linestyle="none", label=text, **style.feature_marker(theme, model, fs))


def _line_handle(theme: Theme, model: str, fs: str, text: str) -> Line2D:
    mark = style.feature_marker(theme, model, fs, 3.6)
    return Line2D([], [], lw=1.1, label=text, **_line(theme, model, fs), **mark)


def _reference_handle(theme: Theme, text: str = style.REFERENCE_TEXT) -> Line2D:
    return Line2D([], [], label=text, **style.reference_style(theme))


def _dot(ax: Axes, x: float, y: float, row: pd.Series, metric: str, theme: Theme, est: tuple):
    _, model, fs, _ = est
    ax.errorbar(x, y, xerr=_err(row, metric), fmt="none", ecolor=theme.model[model], elinewidth=0.9)
    ax.plot(x, y, linestyle="none", **style.feature_marker(theme, model, fs, 4.5))


# --- topic 7: accuracy -----------------------------------------------------------------------


def plot_metrics(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Test RMSE (95 % CI) of every main-scheme estimator beside its validation RMSE, and bias."""
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 3.9),
        layout="constrained",
        sharey=True,
        gridspec_kw={"width_ratios": [1.5, 1]},
    )
    top, val = inp.top(), inp.val_top()
    primary = inp.primary["primary"]
    y, ticks, names = 0.0, [], []
    for group in GROUPS:
        for est in group:
            name = est[0]
            row = top.loc[name]
            _dot(ax, fv(row["rmse"]), y, row, "rmse", theme, est)
            _dot(ax2, fv(row["bias"]), y, row, "bias", theme, est)
            if name in val.index:
                vx = fv(val.loc[name, "rmse"])
                ax.plot(vx, y, linestyle="none", marker="|", ms=9, mew=1.3, color=theme.text)
            ticks.append(y)
            names.append(f"{label(name)} (primary)" if name == primary else label(name))
            y -= 1.0
        y -= 0.6
    cc = top.loc[CC]
    ax.axvline(fv(cc["rmse"]), **style.reference_style(theme))
    ax2.axvline(fv(cc["bias"]), **style.reference_style(theme))
    ax2.axvline(0.0, color=theme.spine, lw=0.8)
    ax.set_yticks(ticks, names)
    for tick in ax.get_yticklabels():
        if tick.get_text().endswith("(primary)"):
            tick.set_fontweight("bold")
            tick.set_color(theme.text)
    ax.set_ylim(y + 1.1, 0.7)
    for axis in (ax, ax2):
        axis.grid(axis="y", visible=False)
    _plain_log(ax, "x")
    ax.set_xlabel("RMSE (% SOC)")
    ax2.set_xlabel(f"Predicted {MINUS} measured (% SOC)")
    panel(ax, "a", "Test RMSE (95 % CI) beside validation")
    panel(ax2, "b", "Test bias (95 % CI)")
    handles = [
        Line2D([], [], linestyle="none", marker="o", ms=4.5, color=theme.text, label="test"),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="|",
            ms=9,
            mew=1.3,
            color=theme.text,
            label="validation (the models were chosen on it)",
        ),
        _reference_handle(theme, f"{style.REFERENCE_TEXT} (test)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    return fig


def _hexbin_grid(inp: HeldOutInputs, theme: Theme, panels: list[tuple[str, str, str]]) -> Figure:
    fig, axes = plt.subplots(
        2, 3, figsize=(WIDTH, 4.6), layout="constrained", sharex=True, sharey=True
    )
    truth = inp.pred["soc_true"].to_numpy(dtype=float)
    top = inp.top()
    for k, (ax, (name, colour, title)) in enumerate(zip(axes.flat, panels, strict=True)):
        ax.hexbin(
            truth,
            inp.clipped(name),
            gridsize=46,
            bins="log",
            mincnt=1,
            cmap=_density_ramp(theme, colour),
            linewidths=0,
            extent=(0, 100, 0, 100),
        )
        ax.plot([0, 100], [0, 100], color=theme.text, lw=0.6)
        row = top.loc[name]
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
        ax.set_title(title, loc="left", fontsize=9)
        if k % 3 == 0:
            ax.set_ylabel("Predicted SOC (%)")
        if k >= 3:
            ax.set_xlabel("Measured SOC (%)")
    return fig


def plot_pred_vs_measured(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Predicted against measured SOC on every test row: the main models and coulomb counting."""
    panels = [(n, theme.model[m], label(n)) for n, m, _, _ in MAIN]
    panels.append((CC, theme.muted, "Coulomb counting"))
    return _hexbin_grid(inp, theme, panels)


def plot_pred_vs_measured_all(inp: HeldOutInputs, theme: Theme) -> Figure:
    """The same for the other estimators: V, T now, and the history plus the charge drawn."""
    return _hexbin_grid(inp, theme, [(n, theme.model[m], label(n)) for n, m, _, _ in NOW + CHARGE])


def plot_example_cycles(inp: HeldOutInputs, theme: Theme, cell: str = "B0005") -> Figure:
    """Measured and predicted SOC through the middle cycle of each test block, and the errors."""
    cycles = [int(c) for c in inp.plan["example_cycles"]["cycles"]]
    fig, axes = plt.subplots(
        2,
        len(cycles),
        figsize=(WIDTH, 4.1),
        layout="constrained",
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [1.5, 1]},
    )
    pred = inp.pred
    for j, c in enumerate(cycles):
        sel = (pred["battery"].astype(str).to_numpy() == cell) & (pred["cycle"].to_numpy() == c)
        t = pred.loc[sel, "since_load_s"].to_numpy(dtype=float) / 60.0
        truth = pred.loc[sel, "soc_true"].to_numpy(dtype=float)
        top, bottom = axes[0, j], axes[1, j]
        top.plot(
            t, truth, color=theme.signal["soc"], lw=2.2, label="measured (reference)", zorder=4
        )
        for k, (name, model, fs, _) in enumerate(MAIN):
            p = np.clip(pred.loc[sel, name].to_numpy(dtype=float), 0.0, 100.0)
            marks = _sparse_marks(theme, model, fs, len(t), k)
            top.plot(t, p, lw=1.0, label=label(name), **_line(theme, model, fs), **marks)
            bottom.plot(t, p - truth, lw=1.0, **_line(theme, model, fs), **marks)
        cc = np.clip(pred.loc[sel, CC].to_numpy(dtype=float), 0.0, 100.0)
        top.plot(t, cc, **style.reference_style(theme), label=style.REFERENCE_TEXT)
        bottom.plot(t, cc - truth, **style.reference_style(theme))
        bottom.axhline(0.0, color=theme.spine, lw=0.7)
        top.set_title(
            f"Cycle {c} ({inp.block_of(c)})\nSOH {inp.soh(cell, c):.2f}", loc="left", fontsize=8.5
        )
    axes[0, 0].set_ylabel(f"{cell}: SOC (%)")
    axes[1, 0].set_ylabel(f"Predicted {MINUS} measured\n(% SOC)")
    fig.supxlabel("Time since load-on (min)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False, fontsize=7)
    return fig


def _band_mid(group: str) -> float:
    lo, hi = (fv(v) for v in str(group).split("-"))
    return (lo + hi) / 2


def plot_error_by_soc(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Where on the discharge the test error sits: RMSE and bias per 10 % SOC band."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), layout="constrained")
    g = inp.group("soc_band").copy()
    g["mid"] = [_band_mid(b) for b in g["group"]]
    g = g.sort_values(by="mid")
    primary = inp.primary["primary"]
    fade = 0.8 if theme.name == "light" else 0.62
    for metric, axis in (("rmse", ax), ("bias", ax2)):
        for name, model, fs, _ in MAIN:
            sel = g.loc[g["estimator"].to_numpy() == name]
            x = sel["mid"].to_numpy(dtype=float)
            if metric == "rmse" and name == primary:
                lo = sel["rmse_lo"].to_numpy(dtype=float)
                hi = sel["rmse_hi"].to_numpy(dtype=float)
                axis.fill_between(
                    x, lo, hi, color=style.mix(theme.model[model], theme.bg, fade), lw=0
                )
            axis.plot(
                x,
                sel[metric].to_numpy(dtype=float),
                lw=1.1,
                label=label(name),
                **_line(theme, model, fs),
                **style.feature_marker(theme, model, fs, 3.4),
            )
        sel = g.loc[g["estimator"].to_numpy() == CC]
        axis.plot(
            sel["mid"].to_numpy(dtype=float),
            sel[metric].to_numpy(dtype=float),
            **style.reference_style(theme),
            label=style.REFERENCE_TEXT,
        )
        axis.set_xlabel("Measured SOC band (%)")
        axis.set_xticks(np.arange(0, 101, 20))
    ax.set_xlim(0.0, 114.0)
    ax2.set_xlim(0.0, 100.0)
    ax2.axhline(0.0, color=theme.spine, lw=0.8)
    _plain_log(ax, "y")
    ends = []
    for name, _, _, model in MAIN:
        sel = g.loc[g["estimator"].to_numpy() == name]
        ends.append((fv(sel["mid"].iloc[-1]), fv(sel["rmse"].iloc[-1]), model))
    _end_labels(ax, ends, theme, dx=2.5)
    ax.set_ylabel("RMSE (% SOC)")
    ax2.set_ylabel(f"Bias, predicted {MINUS} measured (% SOC)")
    handles, labels = ax.get_legend_handles_labels()
    fill = style.mix(theme.model[_model_of(primary)], theme.bg, fade)
    handles.append(Patch(color=fill, lw=0))
    labels.append(f"95 % CI of {label(primary)}")
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=7)
    panel(ax, "a", "RMSE per band")
    panel(ax2, "b", "Bias per band")
    return fig


def plot_error_breakdown(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Test RMSE by cell, by test block (life stage) and by time since load-on."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), layout="constrained", sharex=True)
    dodge = dict(zip([n for n, *_ in MAIN], np.linspace(0.3, -0.3, len(MAIN)), strict=True))
    w_min = inp.window_s / 60.0
    rename = {"t < W": f"first {w_min:g} min", "t >= W": f"after {w_min:g} min"}
    for ax, (grouping, letter, title) in zip(
        axes,
        (
            ("battery", "a", "Cell"),
            ("stage", "b", "Test block (no CI)"),
            ("since_load", "c", "Since load-on"),
        ),
        strict=True,
    ):
        g = inp.group(grouping)
        groups = sorted(set(g["group"].astype(str)))
        for i, group in enumerate(groups):
            for est in MAIN:
                name = est[0]
                keep = (g["estimator"].to_numpy() == name) & (
                    g["group"].astype(str).to_numpy() == group
                )
                row = g.loc[keep].iloc[0]
                _dot(ax, fv(row["rmse"]), -i + dodge[name], row, "rmse", theme, est)
        ax.set_yticks([-i for i in range(len(groups))], [rename.get(n, n) for n in groups])
        ax.set_ylim(-len(groups) + 0.5, 0.6)
        _plain_log(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("RMSE (% SOC)")
        panel(ax, letter, title)
    handles = [_marker_handle(theme, m, fs, label(n)) for n, m, fs, _ in MAIN]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, fontsize=7)
    return fig


def _block_x(inp: HeldOutInputs, cycle: np.ndarray, gap: float = 3.0) -> np.ndarray:
    """Cycle numbers on a compressed axis: the test blocks side by side, ``gap`` apart."""
    out = np.full(len(cycle), np.nan)
    start = 0.0
    for lo, hi in inp.blocks.values():
        inside = (cycle >= lo) & (cycle <= hi)
        out[inside] = start + cycle[inside] - lo
        start += hi - lo + 1 + gap
    return out


def _floor_tick(value: float, _pos: int | None = None) -> str:
    """Decade tick labels of the per-cycle axis; the floor reads '≤ 0.01' (mathtext: CMU Serif
    has no ≤ glyph)."""
    return rf"$\leq$ {PER_CYCLE_FLOOR:g}" if np.isclose(value, PER_CYCLE_FLOOR) else f"{value:g}"


def plot_error_by_cycle(inp: HeldOutInputs, theme: Theme) -> Figure:
    """RMSE of every test cycle through life, per cell: does the error grow as the cells age?"""
    fig, axes = plt.subplots(
        2, 1, figsize=(WIDTH, 4.4), layout="constrained", sharex=True, sharey=True
    )
    cells = list(inp.plan["example_cycles"]["cells"])
    series = [*MAIN, (CC, "", "", "")]
    tables = {s[0]: inp.per_cycle(s[0]) for s in series}
    for k, (ax, cell) in enumerate(zip(axes, cells, strict=True)):
        for i, (lo, hi) in enumerate(inp.blocks.values()):
            if i % 2 == 0:
                x0, x1 = _block_x(inp, np.array([lo, hi]))
                ax.axvspan(x0 - 0.5, x1 + 0.5, color=theme.band, lw=0, zorder=0)
        for name, model, fs, _ in series:
            per = tables[name]
            per = per.loc[per["battery"].astype(str).to_numpy() == cell]
            for _, chunk in per.groupby("block", sort=True):
                x = _block_x(inp, chunk["cycle"].to_numpy(dtype=float))
                y = np.maximum(chunk["rmse"].to_numpy(dtype=float), PER_CYCLE_FLOOR)
                if name == CC:
                    ax.plot(x, y, **style.reference_style(theme))
                else:
                    mark = style.feature_marker(theme, model, fs, 2.8)
                    ax.plot(x, y, lw=1.0, **_line(theme, model, fs), **mark)
        _plain_log(ax, "y")
        ax.set_ylim(bottom=PER_CYCLE_FLOOR)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
        ax.yaxis.set_major_formatter(FuncFormatter(_floor_tick))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("RMSE per cycle (% SOC)")
        panel(ax, "ab"[k], cell)
        last = _block_x(inp, np.array([max(hi for _, hi in inp.blocks.values())], float))[0]
        ax.set_xlim(-1.0, last + 7.0)
        ends = []
        for name, _, _, model in MAIN:
            per = tables[name]
            per = per.loc[per["battery"].astype(str).to_numpy() == cell]
            ends.append((last, fv(per["rmse"].iloc[-1]), model))
        _end_labels(ax, ends, theme, dx=1.0)
    centres, names = [], []
    for b, (lo, hi) in inp.blocks.items():
        x0, x1 = _block_x(inp, np.array([lo, hi]))
        centres.append((x0 + x1) / 2)
        names.append(f"{b}: cycles {lo}–{hi}")
    axes[-1].set_xticks(centres, names)
    axes[-1].grid(axis="x", visible=False)
    axes[0].grid(axis="x", visible=False)
    axes[-1].set_xlabel("Test block (the training cycles between blocks are left out)")
    handles = [_line_handle(theme, m, fs, label(n)) for n, m, fs, _ in MAIN]
    handles.append(_reference_handle(theme))
    fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False, fontsize=7)
    return fig


# --- topics 5 and 7: what the window and the architecture add, transfer, cost, seeds -------------


def _scheme_tick(inp: HeldOutInputs, scheme: str) -> str:
    """The scheme's tick text; a scheme scored on too few test blocks for an interval says so."""
    top = inp.top(scheme)
    if np.isfinite(top["rmse_lo"].to_numpy(dtype=float)).any():
        return SCHEME_TEXT[scheme]
    n = int(top["n_chunks"].to_numpy(dtype=float).min())
    return f"{SCHEME_TEXT[scheme]}\n(no CI: {n} block{'' if n == 1 else 's'})"


def plot_sequence(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Test RMSE of the window networks in every scheme, and what window and architecture add."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    gap = len(COMPARED) + 1
    for g, scheme in enumerate(SCHEMES):
        top = inp.top(scheme)
        for k, est in enumerate(COMPARED):
            row = top.loc[est[0]]
            _dot(ax, fv(row["rmse"]), -(g * gap + k), row, "rmse", theme, est)
    centres = [-(g * gap + (len(COMPARED) - 1) / 2) for g in range(len(SCHEMES))]
    ax.set_yticks(centres, [_scheme_tick(inp, s) for s in SCHEMES])
    ax.set_ylim(-(len(SCHEMES) * gap) + 0.5, 1.0)
    ax.grid(axis="y", visible=False)
    _plain_log(ax, "x")
    ax.set_xlabel("Test RMSE (% SOC)")
    panel(ax, "a", "RMSE with 95 % CI")
    gap2 = len(EFFECTS) + 1
    for g, scheme in enumerate(SCHEMES):
        for k, (a, b, model, _) in enumerate(EFFECTS):
            y = -(g * gap2 + k)
            noise = float(np.hypot(inp.seed_sd(a, scheme), inp.seed_sd(b, scheme)))
            if np.isfinite(noise):
                ax2.fill_betweenx(
                    [y - 0.32, y + 0.32], -noise, noise, color=style.seed_band(theme), lw=0
                )
            row = inp.pair(scheme, a, b)
            d, lo, hi = (fv(row[c]) for c in ("d_rmse", "d_rmse_lo", "d_rmse_hi"))
            xerr = [[d - lo], [hi - d]] if np.isfinite(lo) and np.isfinite(hi) else [[0.0], [0.0]]
            ax2.errorbar(d, y, xerr=xerr, fmt="none", ecolor=theme.model[model], elinewidth=0.9)
            ax2.plot(d, y, linestyle="none", **style.feature_marker(theme, model, "grid", 4.5))
    ax2.axvline(0.0, color=theme.spine, lw=0.8)
    centres2 = [-(g * gap2 + (len(EFFECTS) - 1) / 2) for g in range(len(SCHEMES))]
    ax2.set_yticks(centres2, [_scheme_tick(inp, s) for s in SCHEMES])
    ax2.set_ylim(-(len(SCHEMES) * gap2) + 0.5, 1.0)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("RMSE difference (% SOC)")
    panel(ax2, "b", "Difference (95 % CI)")
    handles = [_marker_handle(theme, m, fs, label(n)) for n, m, fs, _ in COMPARED]
    handles += [
        Line2D([], [], color=theme.model[m], lw=1.0, label=f"(b) {text}") for *_, m, text in EFFECTS
    ]
    handles.append(
        Line2D([], [], color=style.seed_band(theme), lw=6, label="(b) ± seed SD of the difference")
    )
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    return fig


def plot_schemes(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Each supplementary scheme against the main scheme's models on the same test rows: the two
    RMSEs, and their paired difference with its 95 % interval."""
    entries = list(inp.plan["cross_scheme"])
    s = inp.schemes
    subsets = {
        e["scheme"]: list(dict.fromkeys(s.loc[s["scheme"] == e["scheme"], "subset"].astype(str)))
        for e in entries
    }
    fig, axes = plt.subplots(
        len(entries),
        2,
        figsize=(WIDTH, 5.8),
        layout="constrained",
        sharex="col",
        sharey="row",
        gridspec_kw={
            "height_ratios": [len(subsets[e["scheme"]]) for e in entries],
            "width_ratios": [1.35, 1],
        },
    )
    dodge = np.linspace(0.3, -0.3, len(MAIN))
    for k, entry in enumerate(entries):
        ax, ax2 = axes[k, 0], axes[k, 1]
        scheme = entry["scheme"]
        sub = s.loc[s["scheme"].to_numpy() == scheme]
        for i, subset in enumerate(subsets[scheme]):
            for (name, model, fs, _), dy in zip(MAIN, dodge, strict=True):
                keep = (sub["subset"].astype(str).to_numpy() == subset) & (
                    sub["estimator"].to_numpy() == name
                )
                if not keep.any():
                    continue
                row = sub.loc[keep].iloc[0]
                y = -i + dy
                a, b = fv(row["rmse_main"]), fv(row["rmse_scheme"])
                mark = style.feature_marker(theme, model, fs, 3.8)
                ax.plot([a, b], [y, y], lw=0.9, **_line(theme, model, fs))
                ax.plot(a, y, linestyle="none", **{**mark, "markerfacecolor": theme.bg})
                ax.plot(b, y, linestyle="none", **mark)
                d, lo, hi = (fv(row[c]) for c in ("d_rmse", "d_rmse_lo", "d_rmse_hi"))
                ok = np.isfinite(lo) and np.isfinite(hi)
                xerr = [[d - lo], [hi - d]] if ok else [[0.0], [0.0]]
                ax2.errorbar(d, y, xerr=xerr, fmt="none", ecolor=theme.model[model], elinewidth=0.9)
                ax2.plot(d, y, linestyle="none", **mark)
        ax.set_yticks([-i for i in range(len(subsets[scheme]))], subsets[scheme])
        ax.set_ylim(-len(subsets[scheme]) + 0.5, 0.6)
        ax2.axvline(0.0, color=theme.spine, lw=0.8)
        for axis in (ax, ax2):
            axis.grid(axis="y", visible=False)
        _plain_log(ax, "x")
        letters = "abcdef"[2 * k : 2 * k + 2]
        panel(ax, letters[0], SCHEME_TEXT[scheme].replace("\n", " "))
        interval = "no CI: two blocks" if scheme == "temporal" else "95 % CI"
        panel(ax2, letters[1], f"Difference ({interval})")
    axes[-1, 0].set_xlabel("Test RMSE (% SOC)")
    axes[-1, 1].set_xlabel(f"This scheme {MINUS} main (% SOC)")
    handles = [_marker_handle(theme, m, fs, label(n)) for n, m, fs, _ in MAIN]
    handles += [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            ms=4,
            color=theme.text,
            markerfacecolor=theme.bg,
            label="main scheme's model (hollow)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            ms=4,
            color=theme.text,
            label="this scheme's model (filled)",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=7)
    return fig


def plot_cost(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Accuracy against cost: inference time per row and number of parameters (main scheme)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained", sharey=True)
    top = inp.top()
    timing = inp.timing.set_index("estimator")
    sizes = inp.sizes.loc[inp.sizes["scheme"].to_numpy() == "main"].set_index("estimator")
    for group in GROUPS:
        for name, model, fs, _ in group:
            r = fv(top.loc[name, "rmse"])
            t = fv(timing.loc[name, "feature_us_per_row"]) + fv(
                timing.loc[name, "batch_us_per_row"]
            )
            mark = style.feature_marker(theme, model, fs, 5.0)
            ax.plot(t, r, linestyle="none", **mark)
            ax2.plot(fv(sizes.loc[name, "parameters"]), r, linestyle="none", **mark)
    cc = fv(top.loc[CC, "rmse"])
    for axis in (ax, ax2):
        axis.axhline(cc, **style.reference_style(theme))
        _plain_log(axis, "both")
        _decades_when_wide(axis, "both")
    ax.set_xlabel("Time per row in batches,\ninputs included (µs)")
    ax2.set_xlabel("Numbers stored to predict\n(SVR: support vectors, weights, scaler)")
    ax.set_ylabel("Test RMSE (% SOC)")
    panel(ax, "a", "Inference time (one thread)")
    panel(ax2, "b", "Model size")
    handles = [
        Line2D([], [], color=theme.model[m], marker="o", ms=4, lw=0, label=m)
        for m in ("LR", "SVR", "ANN", "LSTM")
    ]
    handles += [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=style.FEATURE_SET_MARKER[fs][0],
            ms=4.5,
            markeredgecolor=theme.text,
            markerfacecolor=theme.text if style.FEATURE_SET_MARKER[fs][1] else theme.bg,
            label=style.feature_set_text(fs, inp.window_s)
            + (" (MLP, LSTM)" if fs == "grid" else ""),
        )
        for fs in ("inst", "hist", "hist+q", "grid")
    ]
    handles.append(_reference_handle(theme))
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, fontsize=7)
    return fig


def plot_seeds(inp: HeldOutInputs, theme: Theme) -> Figure:
    """Test RMSE of every seed of every network (main scheme): how much training luck matters."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
    val = inp.val_top()
    for i, (name, model, fs, _) in enumerate(SEEDED):
        rows = inp.seed_rows(name)
        r = rows["rmse"].to_numpy(dtype=float)
        role = rows["role"].fillna("").astype(str).to_numpy()
        fresh = role != "search"
        x = i + np.linspace(-0.2, 0.2, len(r))
        if fresh.sum() > 1:
            m, sd = fv(r[fresh].mean()), fv(r[fresh].std(ddof=1))
            ax.fill_between(
                [i - 0.32, i + 0.32], m - sd, m + sd, color=style.seed_band(theme), lw=0
            )
            ax.plot([i - 0.32, i + 0.32], [m, m], color=theme.muted, lw=0.8)
        mark = style.feature_marker(theme, model, fs, 4.8)
        ax.plot(x[fresh], r[fresh], linestyle="none", **mark)
        ax.plot(x[~fresh], r[~fresh], linestyle="none", **{**mark, "markerfacecolor": theme.bg})
        primary = role == "primary"
        ax.plot(
            x[primary],
            r[primary],
            linestyle="none",
            marker="o",
            ms=9,
            mew=0.9,
            markerfacecolor="none",
            markeredgecolor=theme.text,
        )
        if name in val.index:
            ax.plot(
                i + 0.42, fv(val.loc[name, "rmse"]), marker="_", ms=10, mew=1.4, color=theme.muted
            )
    ax.set_xticks(range(len(SEEDED)), [label(n).replace(", ", ",\n") for n, *_ in SEEDED])
    ax.set_xlim(-0.6, len(SEEDED) - 0.3)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("RMSE (% SOC)")
    handles = [
        Line2D([], [], linestyle="none", marker="o", ms=4.5, color=theme.text, label="seeds 1–4"),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            ms=4.5,
            color=theme.text,
            markerfacecolor=theme.bg,
            label="seed 0 (the search seed)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            ms=9,
            mew=0.9,
            markerfacecolor="none",
            markeredgecolor=theme.text,
            label="seed 1, the frozen model",
        ),
        Line2D([], [], color=style.seed_band(theme), lw=6, label="mean ± SD of seeds 1–4"),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="_",
            ms=10,
            mew=1.4,
            color=theme.muted,
            label="validation RMSE of seed 1",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    return fig


FIGURES: dict[str, Callable[[HeldOutInputs, Theme], Figure]] = {
    "test_metrics": plot_metrics,
    "test_pred_vs_measured": plot_pred_vs_measured,
    "test_pred_vs_measured_all": plot_pred_vs_measured_all,
    "test_example_cycles": partial(plot_example_cycles, cell="B0005"),
    "test_example_cycles_b0007": partial(plot_example_cycles, cell="B0007"),
    "test_error_by_soc": plot_error_by_soc,
    "test_error_breakdown": plot_error_breakdown,
    "test_error_by_cycle": plot_error_by_cycle,
    "test_sequence": plot_sequence,
    "test_schemes": plot_schemes,
    "test_cost": plot_cost,
    "test_seeds": plot_seeds,
}
NOTES_FILE = "figure_notes_test.json"
CYCLE_DATA = "data/test_error_by_cycle.csv"  # under results/figures: the numbers of that figure


def cycle_table(inp: HeldOutInputs) -> pd.DataFrame:
    """RMSE of every test cell-cycle of the main scheme for every estimator and every seed of the
    networks (the numbers test_error_by_cycle plots), with the row count and the hours since the
    cell's previous discharge from S1's cycle statistics (empty when they are not there)."""
    names = [str(n) for n in inp.top().index]
    columns = [str(c) for c in inp.pred.columns]
    seeded = [c for c in columns if any(c.startswith(f"{n}_seed") for n in names)]
    keys = ["battery", "cycle", "block"]
    table = inp.pred.loc[:, keys].groupby(keys, sort=True).size().rename("n").reset_index()
    stats = inp.layout.results_data / "stats_cycles.csv"
    if stats.exists():
        gaps = pd.read_csv(stats, usecols=["battery", "cycle", "gap_before_h"])
        table = table.merge(gaps, on=["battery", "cycle"], how="left")
    else:
        table["gap_before_h"] = np.nan
    for name in [*names, *seeded]:
        per = inp.per_cycle(name).set_index(keys)["rmse"]
        table[name] = per.reindex(pd.MultiIndex.from_frame(table.loc[:, keys])).to_numpy()
    return table


def render_test(
    layout: Layout,
    formats: tuple[str, ...] = ("pdf", "png", "svg"),
    inputs: HeldOutInputs | None = None,
) -> list[Path]:
    """Every test figure in both themes, then figure_notes_test.json."""
    from soc_estimation.figures.notes_test import held_figure_notes

    inp = inputs or HeldOutInputs.load(layout)
    written: list[Path] = []
    for name, make in FIGURES.items():
        written += save_figure(partial(make, inp), name, layout, formats)
    notes = layout.figures / NOTES_FILE
    notes.write_text(
        json.dumps(held_figure_notes(inp), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    written.append(notes)
    data = layout.figures / CYCLE_DATA
    data.parent.mkdir(parents=True, exist_ok=True)
    cycle_table(inp).to_csv(data, index=False, lineterminator="\n")
    written.append(data)
    return written
