"""Helpers shared by the S1 figures: inputs, panel titles, direct labels, bands, cell styles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from soc_estimation.data.split import Split
from soc_estimation.data.tables import Tables
from soc_estimation.style import Theme

WIDTH = 6.3  # inches: the text width of an A4 page
EXAMPLE_CYCLE = 80  # a training-pool cycle of life stage L2 with every phase in both cells
LATE_CYCLE = 160  # a training-pool cycle of life stage L4
PHASE_TEXT = {"pre_load": "rest", "load": "2 A load", "post_load": "relaxation"}
MINUS, DASH = "−", "–"  # typographic minus sign and en dash for figure text


def num(x: float, fmt: str = ".2f") -> str:
    """A number for figure text, with a true minus sign."""
    return format(x, fmt).replace("-", MINUS)


def signed(x: float) -> str:
    """A difference with its sign: two decimals, three when two would print it as ±0.00."""
    return num(x, "+.3f") if abs(x) < 0.005 else num(x, "+.2f")


def span(lo: float, hi: float, fmt: str = ".2f") -> str:
    """A range for figure text: '2.46–2.70', or '−2.03 to −1.97' when an end is negative."""
    joint = " to " if min(lo, hi) < 0 else DASH
    return f"{num(lo, fmt)}{joint}{num(hi, fmt)}"


@dataclass(frozen=True)
class Inputs:
    tables: Tables
    split: Split
    summary: dict
    raw_dir: Path


def where(df: pd.DataFrame, mask) -> pd.DataFrame:
    if isinstance(mask, pd.Series):
        mask = mask.to_numpy(dtype=bool, na_value=False)
    return df.loc[np.asarray(mask, dtype=bool)]


def col(df: pd.DataFrame, name: str, dtype: type = float) -> np.ndarray:
    return np.asarray(df[name], dtype=dtype)


def cycle_rows(rows: pd.DataFrame, battery: str, cycle: int) -> pd.DataFrame:
    return where(rows, (rows["battery"] == battery) & (rows["cycle"] == cycle))


def cells(inputs: Inputs) -> list[str]:
    return list(inputs.summary["cells"])


def panel(ax: Axes, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left")


def cell_style(theme: Theme, battery: str, markers: bool = False) -> dict:
    s = theme.cell[battery]
    out: dict[str, object] = {"color": s.color, "linestyle": s.linestyle}
    if markers:
        out.update(marker=s.marker, markersize=2.2, markeredgewidth=0)
    return out


def end_label(ax: Axes, x: float, y: float, text: str, color: str, dy: float = 0.0) -> None:
    """Direct label just right of a line's last point."""
    ax.annotate(
        text,
        (x, y),
        xytext=(4, dy),
        textcoords="offset points",
        va="center",
        ha="left",
        color=color,
        fontsize=7.5,
        annotation_clip=False,
    )


def stage_bands(ax: Axes, stages: dict[str, list[int]], theme: Theme, labels: bool = True) -> None:
    """Shade every other life stage and name the stages above the axes."""
    for i, (name, (first, last)) in enumerate(stages.items()):
        if i % 2 == 0:
            ax.axvspan(first - 0.5, last + 0.5, color=theme.band, zorder=0, lw=0)
        if labels:
            ax.text(
                (first + last) / 2,
                1.01,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                color=theme.muted,
                fontsize=7.5,
            )


def phase_spans(ax: Axes, rows: pd.DataFrame, theme: Theme, x: np.ndarray) -> None:
    """Shade the rest phases of one cycle (x in the plot's units)."""
    phase = col(rows, "phase", str)
    for name in ("pre_load", "post_load"):
        sel = np.flatnonzero(phase == name)
        if sel.size:
            lo = x[sel[0] - 1] if name == "post_load" and sel[0] > 0 else x[sel[0]]
            hi = x[sel[-1] + 1] if name == "pre_load" and sel[-1] + 1 < len(x) else x[sel[-1]]
            ax.axvspan(float(lo), float(hi), color=theme.band, zorder=0, lw=0)
