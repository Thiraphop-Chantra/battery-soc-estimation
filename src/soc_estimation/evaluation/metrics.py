"""Metrics in % SOC from per-cycle sufficient statistics.

``unit_stats`` reduces the row errors of each cell-cycle (optionally inside a breakdown group)
to n, Σe, Σe², Σ|e|, max|e|, Σy and Σy². Every metric follows from these sums, so the bootstrap
can recompute them for thousands of resampled cycle sets without touching the rows again:
RMSE, MAE, bias and R² pool all rows; ``rmse_cycle`` gives every cycle the same weight (cycles
sampled every 18.7 s have half the rows of the others).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

STATS = ("n", "sum_e", "sum_e2", "sum_abs", "max_abs", "sum_y", "sum_y2")
UNIT = ("battery", "cycle", "stratum")
EARLY, LATE = "t < W", "t >= W"


def soc_band(soc: np.ndarray, width: float = 10.0) -> np.ndarray:
    """Band label of each true SOC (%): "0-10" … "90-100"; 100 % falls in the top band."""
    n_bands = int(round(100.0 / width))
    idx = np.clip(np.floor(np.asarray(soc, dtype=float) / width).astype(int), 0, n_bands - 1)
    labels = np.array([f"{i * width:g}-{(i + 1) * width:g}" for i in range(n_bands)])
    return labels[idx]


def add_group_columns(
    frame: pd.DataFrame, window_s: float | None, band_width: float = 10.0
) -> pd.DataFrame:
    """A copy with ``soc_band`` and ``since_load`` (rows before / after W seconds of load)."""
    out = frame.copy()
    out["soc_band"] = soc_band(out["soc_true"].to_numpy(dtype=float), band_width)
    if window_s is not None:
        early = out["since_load_s"].to_numpy(dtype=float) < window_s
        out["since_load"] = np.where(early, EARLY, LATE)
    return out


def unit_stats(frame: pd.DataFrame, err: np.ndarray, by: Sequence[str] = ()) -> pd.DataFrame:
    """Sufficient statistics per breakdown group and cell-cycle."""
    keys = list(dict.fromkeys([*by, *UNIT]))  # "battery" may be both a group and a unit key
    e = np.asarray(err, dtype=float)
    y = frame["soc_true"].to_numpy(dtype=float)
    df = frame.loc[:, keys].copy()
    df["n"] = 1
    df["sum_e"] = e
    df["sum_e2"] = e * e
    df["sum_abs"] = np.abs(e)
    df["max_abs"] = np.abs(e)
    df["sum_y"] = y
    df["sum_y2"] = y * y
    agg = {c: ("max" if c == "max_abs" else "sum") for c in STATS}
    return df.groupby(keys, sort=True, observed=True).agg(agg).reset_index()


def summarize(stats: pd.DataFrame) -> dict[str, float]:
    """Pooled metrics of the rows behind ``stats`` (one row per cell-cycle)."""
    col = {k: stats[k].to_numpy(dtype=float) for k in STATS}
    n = float(col["n"].sum())
    sse = float(col["sum_e2"].sum())
    sum_y = float(col["sum_y"].sum())
    sst = float(col["sum_y2"].sum()) - sum_y * sum_y / n
    return {
        "n_rows": int(n),
        "n_cycles": len(stats),
        "rmse": float(np.sqrt(sse / n)),
        "mae": float(col["sum_abs"].sum()) / n,
        "bias": float(col["sum_e"].sum()) / n,
        "r2": 1.0 - sse / sst if sst > 0 else float("nan"),
        "rmse_cycle": float(np.sqrt((col["sum_e2"] / col["n"]).mean())),
        "max_abs": float(col["max_abs"].max()),
    }


def extras(frame: pd.DataFrame, err: np.ndarray) -> dict[str, object]:
    """Point values without a CI: the 95th percentile of |error| and where the largest is."""
    e = np.asarray(err, dtype=float)
    i = int(np.argmax(np.abs(e)))
    row = frame.iloc[i]
    return {
        "p95_abs": float(np.percentile(np.abs(e), 95)),
        "max_abs": float(abs(e[i])),
        "max_error": float(e[i]),
        "max_battery": str(row["battery"]),
        "max_cycle": int(row["cycle"]),
        "max_sample": int(row["sample"]),
        "max_soc_true": float(row["soc_true"]),
    }
