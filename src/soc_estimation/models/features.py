"""Model inputs shared by every model, the S3 LSTM included (decisions D25-D27).

Only voltage and temperature are inputs (D25): the current is a constant 2 A load whose two
channels read 0.023 A apart, so it would only tell a model which cell it is looking at.

A row at time t may use its own cycle's values in [t - W, t] and nothing else (D26). The value
at t - tau is the row's own sample nearest to that time (ties go to the earlier one), held at
the first value of the row's segment before load-on; the nearest sample is never later than t.
A segment is a run of in-window rows with consecutive sample numbers, so a gap left by rows
outside the window (D18) is never bridged. Look-back offsets are multiples of ``GRID_STEP_S`` =
18.75 s, two fast samples (9.375 s) and almost exactly one slow sample (18.66 s), so both
sampling rates of D15 are read at native samples and keep their native noise: neither the
features nor the LSTM grid tell them apart. Linear interpolation would drift off the slow
samples by up to 3 s over 600 s and smooth their noise, a faint cue of the slow (early-life)
cycles; nearest-sample reading costs at most that 3 s of timing at the far end of the window.

Feature sets (``FeatureSpec``): ``inst`` = V and T at t; ``hist`` adds dV_w = V(t) - V(t - w)
and dT_w for every scale w of ``LADDER_S`` up to W; ``hist+q`` adds the charge drawn since
load-on (a sensitivity check only, never the main result); ablations add the current or drop
a signal. ``history_grid`` gives the LSTM the same window as a sequence, oldest step first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

GRID_STEP_S = 18.75
LADDER_S = (75.0, 150.0, 300.0, 600.0, 900.0, 1200.0)  # 4, 8, 16, 32, 48 and 64 grid steps
SIGNALS = ("voltage_v", "temperature_c")
SHORT = {"voltage_v": "dV", "temperature_c": "dT"}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    window_s: float  # W: how far back a row may look (0 = instantaneous)
    signals: tuple[str, ...] = SIGNALS
    charge: bool = False  # add the charge drawn since load-on (Ah)
    current: bool = False  # add the instantaneous current (ablation only)

    @property
    def scales(self) -> tuple[float, ...]:
        return tuple(w for w in LADDER_S if w <= self.window_s + 1e-9)

    @property
    def columns(self) -> list[str]:
        cols = list(self.signals)
        if self.current:
            cols.append("current_a")
        for w in self.scales:
            cols += [f"{SHORT[s]}_{w:g}" for s in self.signals]
        if self.charge:
            cols.append("q_ah")
        return cols

    def as_dict(self) -> dict:
        return {**asdict(self), "scales": list(self.scales), "columns": self.columns}


def _segments(rows: pd.DataFrame) -> np.ndarray:
    """True where a row starts a segment; the rows must be sorted by battery, cycle, sample."""
    b = rows["battery"].to_numpy()
    c = rows["cycle"].to_numpy(dtype=np.int64)
    s = rows["sample"].to_numpy(dtype=np.int64)
    same = np.r_[False, (b[1:] == b[:-1]) & (c[1:] == c[:-1])]
    if (same[1:] & (s[1:] <= s[:-1])).any():
        raise ValueError("rows must be sorted by battery, cycle and sample")
    starts = ~same
    if starts.sum() != len(set(zip(b, c, strict=True))):
        raise ValueError("rows of a cycle must be contiguous")
    starts[1:] |= same[1:] & (s[1:] != s[:-1] + 1)
    return starts


def _bounds(rows: pd.DataFrame) -> list[tuple[int, int]]:
    """Start and end of every segment (a run of consecutive samples inside one cycle)."""
    starts = np.flatnonzero(_segments(rows))
    ends = np.r_[starts[1:], len(rows)]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _cycle_bounds(rows: pd.DataFrame) -> list[tuple[int, int]]:
    """Start and end of every cycle, gaps included."""
    _segments(rows)  # checks the order
    b = rows["battery"].to_numpy()
    c = rows["cycle"].to_numpy(dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (c[1:] != c[:-1])])
    ends = np.r_[starts[1:], len(rows)]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def since_load(rows: pd.DataFrame) -> np.ndarray:
    """Seconds since the cycle's first in-window row (load-on); a gap does not restart it."""
    t = rows["time_s"].to_numpy(dtype=float)
    out = np.empty(len(t))
    for a, z in _cycle_bounds(rows):
        out[a:z] = t[a:z] - t[a]
    return out


def lagged(rows: pd.DataFrame, signal: str, offsets: np.ndarray) -> np.ndarray:
    """(rows × offsets) values of ``signal`` at t - offset: the nearest sample, never after t."""
    t = rows["time_s"].to_numpy(dtype=float)
    x = rows[signal].to_numpy(dtype=float)
    out = np.empty((len(t), len(offsets)))
    for a, z in _bounds(rows):
        ts, xs = t[a:z], x[a:z]
        last = len(ts) - 1
        for j, tau in enumerate(offsets):
            target = ts - tau
            right = np.clip(np.searchsorted(ts, target, side="left"), 0, last)
            left = np.clip(right - 1, 0, last)
            # before load-on both candidates are the first sample: the value is held
            nearer_left = np.abs(ts[left] - target) <= np.abs(ts[right] - target)
            out[a:z, j] = xs[np.where(nearer_left, left, right)]
    return out


def charge_since_load(rows: pd.DataFrame) -> np.ndarray:
    """Charge drawn since load-on (Ah), trapezoid of -I over the row times, across any gap."""
    t = rows["time_s"].to_numpy(dtype=float)
    i = rows["current_a"].to_numpy(dtype=float)
    out = np.empty(len(t))
    for a, z in _cycle_bounds(rows):
        step = -0.5 * (i[a + 1 : z] + i[a : z - 1]) * np.diff(t[a:z])
        out[a:z] = np.r_[0.0, np.cumsum(step)] / 3600.0
    return out


def tabular_features(rows: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """The columns of ``spec`` for every row, in the rows' order."""
    out: dict[str, np.ndarray] = {s: rows[s].to_numpy(dtype=float) for s in spec.signals}
    if spec.current:
        out["current_a"] = rows["current_a"].to_numpy(dtype=float)
    if spec.scales:
        offsets = np.array(spec.scales)
        back = {s: lagged(rows, s, offsets) for s in spec.signals}
        for j, w in enumerate(spec.scales):
            for s in spec.signals:
                out[f"{SHORT[s]}_{w:g}"] = out[s] - back[s][:, j]
    if spec.charge:
        out["q_ah"] = charge_since_load(rows)
    return pd.DataFrame({c: out[c] for c in spec.columns})


def history_grid(
    rows: pd.DataFrame,
    window_s: float,
    step: float = GRID_STEP_S,
    signals: tuple[str, ...] = SIGNALS,
) -> np.ndarray:
    """(rows × steps × signals) values at t - W … t on the grid, oldest step first."""
    k = int(round(window_s / step)) + 1
    offsets = step * np.arange(k - 1, -1, -1)
    return np.stack([lagged(rows, s, offsets) for s in signals], axis=2)
