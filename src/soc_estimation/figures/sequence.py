"""S3 validation figures: the LSTM's search and the window models compared.

Drawn only from the files ``soc-pipeline sequence`` writes (``SeqInputs.load``): the selection
results, the search tables of the feature set ``grid`` and the primary model. Colour is the
model's (the LSTM magenta, S2's ANN rose, SVR violet) and the marker the input set, as in S2: a
hollow circle for V, T now, a filled circle for S2's history features, a filled triangle for the
raw window on the grid.

- ``tuning_lstm_search``: S2's search-history layout (``models.search_figure``) for the LSTM.
- ``tuning_lstm_curves``: the chosen LSTM's learning curves on the four folds (validation on every
  row, training on every 4th row) and the spread over seeds of the three networks that see the
  last 10 minutes (S2's ANN on history features, the MLP and the LSTM on the raw window).
- ``val_sequence``: every scheme's validation RMSE of those networks beside SVR and the ANN without
  history, and the paired differences that split an LSTM advantage into what the raw window adds
  to the MLP (information and representation) and what the recurrent architecture adds to it.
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
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from soc_estimation import style
from soc_estimation.figures.common import WIDTH, panel
from soc_estimation.figures.models import _err, _plain_log, fv, search_figure
from soc_estimation.figures.split import SCHEME_TEXT
from soc_estimation.paths import Layout
from soc_estimation.style import Theme, save_figure

SCHEMES = ("main", "temporal", "cross_B0005", "cross_B0007")
LSTM_SEARCH_PARAMS = (
    ("lr", "learning rate", True),
    ("weight_decay", "weight decay", True),
    ("dropout", "dropout", False),
    ("hidden", "hidden units", True),
    ("n_layers", "LSTM layers", False),
    ("epochs", "epochs", True),
)
# (estimator, model hue, input-set marker, legend text)
WINDOW_NETS = (
    ("hist/ANN", "ANN", "hist", "ANN, history features"),
    ("grid/ANN", "ANN", "grid", "MLP, raw window"),
    ("grid/LSTM", "LSTM", "grid", "LSTM, raw window"),
)
COMPARED = (
    ("inst/ANN", "ANN", "inst", "ANN, V and T now"),
    ("hist/SVR", "SVR", "hist", "SVR, history features"),
    *WINDOW_NETS,
)
EFFECTS = (
    ("grid/ANN", "hist/ANN", "ANN", "raw window − features (MLP)"),
    ("grid/LSTM", "grid/ANN", "LSTM", "LSTM − MLP (same window)"),
)


@dataclass
class SeqInputs:
    layout: Layout
    summary: dict
    primary: dict
    protocol: dict
    metrics: pd.DataFrame
    paired: pd.DataFrame
    seeds: pd.DataFrame

    @classmethod
    def load(cls, layout: Layout) -> SeqInputs:
        sel = layout.results_selection
        return cls(
            layout=layout,
            summary=json.loads((sel / "summary.json").read_text()),
            primary=json.loads((layout.results_models / "primary.json").read_text()),
            protocol=json.loads((layout.results_models / "protocol.json").read_text()),
            metrics=pd.read_csv(sel / "metrics.csv"),
            paired=pd.read_csv(sel / "paired_differences.csv"),
            seeds=pd.read_csv(sel / "seed_metrics.csv"),
        )

    def tuning(self, name: str, scheme: str = "main") -> pd.DataFrame:
        folder = self.layout.results_tuning / scheme / "grid"
        if name.endswith("_curves"):
            return pd.read_parquet(folder / f"{name}.parquet")
        return pd.read_csv(folder / f"{name}.csv")

    def top(self, scheme: str = "main") -> pd.DataFrame:
        return self.metrics.loc[self.metrics["scheme"].to_numpy() == scheme].set_index("estimator")

    def pair(self, scheme: str, a: str, b: str) -> pd.Series:
        p = self.paired
        keep = (p["scheme"].to_numpy() == scheme) & (p["a"].to_numpy() == a)
        return p.loc[keep & (p["b"].to_numpy() == b)].iloc[0]

    def seed_rows(self, estimator: str, scheme: str = "main") -> pd.DataFrame:
        s = self.seeds
        keep = (s["scheme"].to_numpy() == scheme) & (s["estimator"].to_numpy() == estimator)
        return s.loc[keep]

    def seed_sd(self, estimator: str, scheme: str = "main") -> float:
        """SD of the validation RMSE over the fresh seeds (1-4), NaN with fewer than two."""
        rows = self.seed_rows(estimator, scheme)
        fresh = rows.loc[rows["role"].fillna("").astype(str) != "search", "rmse"]
        r = fresh.to_numpy(dtype=float)
        return fv(r.std(ddof=1)) if len(r) > 1 else float("nan")

    @property
    def startup(self) -> int:
        return int(self.protocol["training"]["random_startup"]["main/hist"])


def _marker_handle(theme: Theme, model: str, fs: str, label: str) -> Line2D:
    return Line2D([], [], linestyle="none", label=label, **style.feature_marker(theme, model, fs))


def _ring(theme: Theme) -> dict:
    """A ring around the frozen seed's marker (seed 1, the number the protocol reports)."""
    return {
        "marker": "o",
        "ms": 9,
        "mew": 0.9,
        "markerfacecolor": "none",
        "markeredgecolor": theme.text,
    }


def _scheme_tick(inp: SeqInputs, scheme: str) -> str:
    """The scheme's tick text; a scheme with no interval (too few chunks for the jackknife)
    says so and how many chunks it has."""
    top = inp.top(scheme)
    if np.isfinite(top["rmse_lo"].to_numpy(dtype=float)).any():
        return SCHEME_TEXT[scheme]
    n = int(top["n_chunks"].to_numpy(dtype=float).min())
    return f"{SCHEME_TEXT[scheme]}\n(no CI: {n} chunk{'' if n == 1 else 's'})"


def tuning_lstm_search(inp: SeqInputs, theme: Theme) -> Figure:
    """The LSTM's TPE search history and its error against each hyperparameter."""
    trials = inp.tuning("lstm_trials")
    return search_figure(trials, inp.startup, theme.model["LSTM"], LSTM_SEARCH_PARAMS, theme)


def tuning_lstm_curves(inp: SeqInputs, theme: Theme) -> Figure:
    """Learning curves of the chosen LSTM, and the seed spread of the three window networks."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.9), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1]}
    )
    trials = inp.tuning("lstm_trials")
    best = int(trials.loc[trials["rmse"].idxmin(), "trial"])
    curves = inp.tuning("lstm_curves")
    sel = curves.loc[curves["trial"].to_numpy() == best]
    colour = theme.model["LSTM"]
    faint = style.faint_mark(theme, colour)
    for k, (_, fold) in enumerate(sel.groupby("fold")):
        label = "validation (each fold)" if k == 0 else "_nolegend_"
        ax.plot(fold["epoch"], fold["val_rmse"], color=faint, lw=0.8, label=label)
    mean = sel.groupby("epoch")[["train_rmse_sub4", "val_rmse"]].mean()
    ax.plot(mean.index, mean["val_rmse"], color=colour, lw=1.6, label="validation (mean of folds)")
    ax.plot(
        mean.index,
        mean["train_rmse_sub4"],
        color=colour,
        lw=1.0,
        ls=(0, (3, 2)),
        label="training (every 4th row)",
    )
    _plain_log(ax, "y")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (% SOC)")
    ax.legend(loc="upper right", fontsize=7)
    cfg = inp.summary["selected"]["main"]["LSTM"]
    panel(ax, "a", f"Chosen LSTM: {cfg['n_layers']}×{cfg['hidden']}, {cfg['epochs']} epochs")
    for i, (name, model, fs, _) in enumerate(WINDOW_NETS):
        rows = inp.seed_rows(name)
        r = rows["rmse"].to_numpy(dtype=float)
        role = rows["role"].fillna("").astype(str).to_numpy()
        fresh = role != "search"
        x = i + np.linspace(-0.18, 0.18, len(r))
        if fresh.sum() > 1:
            m, sd = fv(r[fresh].mean()), fv(r[fresh].std(ddof=1))
            ax2.plot([i - 0.3, i + 0.3], [m, m], color=theme.muted, lw=0.8)
            ax2.fill_between([i - 0.3, i + 0.3], m - sd, m + sd, color=style.seed_band(theme), lw=0)
        mark = style.feature_marker(theme, model, fs, size=4.5)
        ax2.plot(x[fresh], r[fresh], linestyle="none", **mark)
        hollow = {**mark, "markerfacecolor": theme.bg}
        ax2.plot(x[~fresh], r[~fresh], linestyle="none", **hollow)
        frozen = role == "primary"
        ax2.plot(x[frozen], r[frozen], linestyle="none", **_ring(theme))
    ax2.set_xticks(range(len(WINDOW_NETS)), [t.replace(", ", ",\n") for *_, t in WINDOW_NETS])
    ax2.tick_params(axis="x", labelsize=7)
    ax2.set_xlim(-0.6, len(WINDOW_NETS) - 0.4)
    ax2.set_ylabel("Validation RMSE (% SOC)")
    seeds = sorted(set(inp.seed_rows("grid/LSTM")["seed"].astype(int)))
    panel(ax2, "b", f"Seeds {seeds[0]}–{seeds[-1]}")
    neutral = {"linestyle": "none", "marker": "o", "ms": 4.5, "color": theme.text}
    handles = [
        Line2D(
            [],
            [],
            **neutral,
            markerfacecolor=theme.bg,
            label=f"(b) seed {seeds[0]}, the search seed",
        ),
        Line2D([], [], linestyle="none", **_ring(theme), label="(b) seed 1, the frozen model"),
        Line2D([], [], color=style.seed_band(theme), lw=6, label="(b) mean ± SD of seeds 1–4"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    return fig


def val_sequence(inp: SeqInputs, theme: Theme) -> Figure:
    """RMSE of the window networks in every scheme, and what window and architecture add."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    gap = len(COMPARED) + 1
    for g, scheme in enumerate(SCHEMES):
        top = inp.top(scheme)
        for k, (name, model, fs, _) in enumerate(COMPARED):
            row = top.loc[name]
            y = -(g * gap + k)
            ax.errorbar(
                fv(row["rmse"]),
                y,
                xerr=_err(row, "rmse"),
                fmt="none",
                ecolor=theme.model[model],
                elinewidth=0.9,
            )
            ax.plot(
                fv(row["rmse"]), y, linestyle="none", **style.feature_marker(theme, model, fs, 4.5)
            )
    centres = [-(g * gap + (len(COMPARED) - 1) / 2) for g in range(len(SCHEMES))]
    ax.set_yticks(centres, [_scheme_tick(inp, s) for s in SCHEMES])
    ax.set_ylim(-(len(SCHEMES) * gap) + 0.5, 1.0)
    ax.grid(axis="y", visible=False)
    _plain_log(ax, "x")
    ax.set_xlabel("Validation RMSE (% SOC)")
    panel(ax, "a", "RMSE with 95 % CI")
    gap2 = len(EFFECTS) + 1
    for g, scheme in enumerate(SCHEMES):
        for k, (a, b, model, _) in enumerate(EFFECTS):
            noise = float(np.hypot(inp.seed_sd(a, scheme), inp.seed_sd(b, scheme)))
            if np.isfinite(noise):
                y = -(g * gap2 + k)
                ax2.fill_betweenx(
                    [y - 0.32, y + 0.32], -noise, noise, color=style.seed_band(theme), lw=0
                )
            row = inp.pair(scheme, a, b)
            d, lo, hi = (fv(row[c]) for c in ("d_rmse", "d_rmse_lo", "d_rmse_hi"))
            xerr = [[d - lo], [hi - d]] if np.isfinite(lo) and np.isfinite(hi) else [[0.0], [0.0]]
            ax2.errorbar(
                d,
                -(g * gap2 + k),
                xerr=xerr,
                fmt="none",
                ecolor=theme.model[model],
                elinewidth=0.9,
            )
            ax2.plot(
                d,
                -(g * gap2 + k),
                linestyle="none",
                **style.feature_marker(theme, model, "grid", 4.5),
            )
    ax2.axvline(0.0, color=theme.spine, lw=0.8)
    centres2 = [-(g * gap2 + (len(EFFECTS) - 1) / 2) for g in range(len(SCHEMES))]
    ax2.set_yticks(centres2, [_scheme_tick(inp, s) for s in SCHEMES])
    ax2.set_ylim(-(len(SCHEMES) * gap2) + 0.5, 1.0)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("RMSE difference (% SOC)")
    panel(ax2, "b", "Difference (95 % CI)")
    handles = [_marker_handle(theme, m, fs, text) for _, m, fs, text in COMPARED]
    handles += [
        Line2D([], [], color=theme.model[m], lw=1.0, label=f"(b) {text}") for *_, m, text in EFFECTS
    ]
    handles.append(
        Line2D([], [], color=style.seed_band(theme), lw=6, label="(b) ± seed SD of the difference")
    )
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    return fig


SEQUENCE_FIGURES: dict[str, Callable[[SeqInputs, Theme], Figure]] = {
    "tuning_lstm_search": tuning_lstm_search,
    "tuning_lstm_curves": tuning_lstm_curves,
    "val_sequence": val_sequence,
}
NOTES_FILE = "figure_notes_sequence.json"


def render_sequence(
    layout: Layout,
    formats: tuple[str, ...] = ("pdf", "png", "svg"),
    inputs: SeqInputs | None = None,
) -> list[Path]:
    """Every S3 validation figure in both themes, then figure_notes_sequence.json."""
    from soc_estimation.figures.notes_sequence import sequence_figure_notes

    inp = inputs or SeqInputs.load(layout)
    written: list[Path] = []
    for name, make in SEQUENCE_FIGURES.items():
        written += save_figure(partial(make, inp), name, layout, formats)
    notes = layout.figures / NOTES_FILE
    notes.write_text(
        json.dumps(sequence_figure_notes(inp), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written.append(notes)
    return written
