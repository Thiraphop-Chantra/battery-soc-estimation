"""SOC label by coulomb counting to the 2.7 V cutoff (decision D11) and four alternatives.

For discharge cycle k, Q_k(t) is the trapezoidal integral of the discharge current from the
first sample (Ah), C_k is Q_k at the first loaded sample whose voltage is below 2.7 V, and
SOC_k(t) = 1 - Q_k(t) / C_k: 1 when the cycle starts full, 0 at 2.7 V under the 2 A load in
both cells. C_k reproduces NASA's ``Capacity`` field, which is only used as a check.

Alternatives, kept for comparison and never used as the target:
- ``soc_end`` = 1 - Q / Q_end: zero at the end of each cell's own load (its README cutoff).
- ``soc_bol`` = 1 - Q / C_1: relative to the cell's first (beginning-of-life) capacity.
- ``soc_abs`` = (C_k - Q) / 2.0 Ah: remaining charge relative to the rated capacity.
- ``soc_prev`` = 1 - Q / C_{k-1}: the previous cycle's capacity, the one a BMS would know.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from soc_estimation.data.quality import LOAD, CleanCycle, RowFlag

V_CUT = 2.7
RATED_CAPACITY_AH = 2.0


def discharged_ah(time_s: np.ndarray, current_a: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal discharged charge in Ah (discharge positive), 0 at the first row."""
    x = -np.asarray(current_a, dtype=float)
    steps = 0.5 * (x[1:] + x[:-1]) * np.diff(np.asarray(time_s, dtype=float))
    return np.concatenate([[0.0], np.cumsum(steps)]) / 3600.0


@dataclass(frozen=True)
class Cutoff:
    index: int | None
    capacity_ah: float | None
    reason: str | None


def find_cutoff(clean: CleanCycle, v_cut: float = V_CUT) -> Cutoff:
    """The first loaded sample below ``v_cut`` and the charge delivered up to it."""
    if not clean.valid:
        return Cutoff(None, None, clean.reason)
    v = clean.arrays["voltage"]
    load = clean.phase == LOAD
    below = np.flatnonzero(load & (v < v_cut))
    if below.size == 0:
        return Cutoff(None, None, "no_cutoff_crossing")
    k = int(below[0])
    if k > 0 and load[k - 1] and np.isnan(v[k - 1]):
        return Cutoff(None, None, "voltage_gap_at_cutoff")  # the crossing may hide in the gap
    q = discharged_ah(clean.arrays["time"], clean.arrays["current"])
    return Cutoff(k, float(q[k]), None)


@dataclass(frozen=True)
class LabelResult:
    capacity_ah: float
    cutoff_idx: int
    q_end_ah: float
    q_ah: np.ndarray
    soc: np.ndarray
    soc_end: np.ndarray
    soc_bol: np.ndarray
    soc_abs: np.ndarray
    soc_prev: np.ndarray
    in_window: np.ndarray
    beyond_cutoff: np.ndarray


def label_cycle(
    clean: CleanCycle,
    c_first: float,
    c_prev: float | None,
    v_cut: float = V_CUT,
    c_rated: float = RATED_CAPACITY_AH,
) -> LabelResult:
    """Primary label and alternatives for one valid discharge cycle.

    ``c_first`` is the cell's first valid capacity, ``c_prev`` the previous valid cycle's
    capacity (None for the first cycle, which leaves ``soc_prev`` NaN).
    """
    cut = find_cutoff(clean, v_cut)
    if cut.index is None or cut.capacity_ah is None:
        raise ValueError(f"cycle {clean.source.ordinal} has no label: {cut.reason}")
    q = discharged_ah(clean.arrays["time"], clean.arrays["current"])
    rows = np.arange(len(q))
    load = clean.phase == LOAD
    usable = (clean.flags & RowFlag.UNFILLED) == 0
    q_end = float(q[np.flatnonzero(load)[-1]])
    c = cut.capacity_ah
    return LabelResult(
        capacity_ah=c,
        cutoff_idx=cut.index,
        q_end_ah=q_end,
        q_ah=q,
        soc=1 - q / c,
        soc_end=1 - q / q_end,
        soc_bol=1 - q / c_first,
        soc_abs=(c - q) / c_rated,
        soc_prev=np.full(len(q), np.nan) if c_prev is None else 1 - q / c_prev,
        in_window=load & (rows <= cut.index) & usable,
        beyond_cutoff=load & (rows > cut.index),
    )


def label_uncertainty(
    clean: CleanCycle, label: LabelResult, v_cut: float = V_CUT
) -> dict[str, float]:
    """How much the label depends on choices the data cannot settle.

    ``first_load_soc``: SOC at the first loaded row; below 1 because the trapezoid assumes the
    load ramps up over the whole first step, and the true switch-on moment is unknown.
    ``riemann_gap``: largest change of the in-window label when the trapezoid is replaced by a
    left Riemann sum (each with its own capacity).
    ``cutoff_gap``: SOC where the voltage crosses ``v_cut`` between the last sample above it and
    the cutoff sample (linear interpolation). SOC = 0 sits on the sample, not on the crossing, so
    labels near empty can sit up to this much low; it grows with the sampling interval.
    """
    t, x = clean.arrays["time"], -clean.arrays["current"]
    q_left = np.concatenate([[0.0], np.cumsum(x[:-1] * np.diff(t))]) / 3600.0
    soc_left = 1 - q_left / q_left[label.cutoff_idx]
    w = label.in_window
    first = int(np.flatnonzero(clean.phase == LOAD)[0])
    cut, v = label.cutoff_idx, clean.arrays["voltage"]
    before = cut - 1
    if before >= first and np.isfinite(v[before]) and v[before] > v[cut]:
        crossed = (v[before] - v_cut) / (v[before] - v[cut])  # share of the last step
        cutoff_gap = float(label.soc[before] * (1 - np.clip(crossed, 0.0, 1.0)))
    else:
        cutoff_gap = float("nan")  # the load started below the cutoff: no crossing to place
    return {
        "first_load_soc": float(label.soc[first]),
        "riemann_gap": float(np.max(np.abs(label.soc[w] - soc_left[w]))),
        "cutoff_gap": cutoff_gap,
    }
