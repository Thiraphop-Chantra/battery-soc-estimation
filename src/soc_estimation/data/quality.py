"""Quality rules for NASA discharge records (decision D18) and the record audit (D17).

``clean_cycle`` works on one discharge record, in this order:
1. Exclude it if a required field is missing or the arrays differ in length.
2. Drop rows with no time stamp, sort a few rows that step back in time (exclude when more
   than 1 % do), drop exact duplicate rows and later rows that repeat a time stamp.
3. Remove physically impossible values.
4. Split the record into rest before the load, the load, and rest after it, and exclude it
   when the load is interrupted, contains a charging current or is not constant current.
5. Flag long time steps under load and exclude it for very long ones; exclude it when it does
   not start at rest with a full cell.
6. Replace single- and two-sample spikes inside one phase. The voltage is only tested where
   the current is steady, so a real current pulse keeps its voltage response, and segment
   ends are never tested, so the load-on step and the end-of-load knee cannot be flagged.
7. Fill gaps of at most 3 samples inside one phase by linear interpolation in time; a gap in
   the current that cannot be filled excludes the cycle, since the label needs the current.
Nothing is changed silently: every change sets a ``RowFlag`` on the row and adds a
``QCEvent``. ``sequence_checks`` applies the rules that need the whole series of cycles, and
``audit_records`` lists record-level anomalies (missing or doubled records, glitches).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import IntFlag

import numpy as np
import pandas as pd

from soc_estimation.data.nasa_mat import RawCycle

PRE_LOAD, LOAD, POST_LOAD = "pre_load", "load", "post_load"
SIGNALS = ("voltage", "current", "temperature")


class RowFlag(IntFlag):
    OUT_OF_BOUNDS = 1  # a value was physically impossible and was removed
    SPIKE = 2  # a value was a spike and was replaced by interpolation
    FILLED = 4  # a missing value was filled by interpolation in time
    UNFILLED = 8  # a missing value could not be filled; the row is not usable
    TIME_GAP = 16  # the row follows an unusually long time step under load


@dataclass(frozen=True)
class QCConfig:
    """Thresholds of every rule; the values and their evidence are in decision D18."""

    load_current_a: float = 0.1  # |I| above this is under load (clean data: none in 0.05-1 A)
    v_bounds: tuple[float, float] = (1.0, 4.5)
    i_abs_max_a: float = 10.0
    t_bounds_c: tuple[float, float] = (-20.0, 80.0)
    spike_v: float = 0.020  # largest same-sign reversal in clean data: 0.3 mV
    spike_i: float = 0.1  # 0.019 A
    spike_t: float = 1.0  # 0.20 degC
    spike_max_fraction: float = 0.01
    fill_max_samples: int = 3
    fill_max_s: float = 60.0  # voltage and temperature
    fill_max_s_current: float = 300.0  # the load is constant current, so a longer span is safe
    out_of_order_max_fraction: float = 0.01
    gap_flag_factor: float = 3.0
    gap_flag_min_s: float = 60.0
    gap_exclude_s: float = 300.0
    full_start_v: float = 4.15  # lowest clean start voltage: 4.1845 V
    v_cut: float = 2.7
    capacity_ratio: tuple[float, float] = (0.85, 1.15)  # clean range 0.985-1.058
    capacity_neighbours: int = 10
    min_window_rows: int = 30
    cc_std_max_a: float = 0.05  # clean data: <= 0.0042 A
    capacity_field_tol_ah: float = 1e-3
    long_gap_h: float = 24.0
    glitch_current_a: float = -1.0  # a charge whose second sample discharges harder than this
    truncated_rows: int = 10
    rest_full_v: float = 4.0  # a charge after a charge that starts below this was discharged

    def spike_threshold(self, signal: str) -> float:
        return {"voltage": self.spike_v, "current": self.spike_i, "temperature": self.spike_t}[
            signal
        ]


DEFAULT_QC = QCConfig()


@dataclass(frozen=True)
class QCEvent:
    rule: str
    action: str  # dropped, sorted, removed, replaced, filled, flagged, excluded
    n_rows: int = 0
    signal: str = ""
    detail: str = ""


@dataclass
class CleanCycle:
    source: RawCycle
    arrays: dict[str, np.ndarray]
    phase: np.ndarray
    flags: np.ndarray
    valid: bool
    reason: str | None
    events: list[QCEvent] = field(default_factory=list)


def _segments(phase: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) of each run of equal phase."""
    if len(phase) == 0:
        return []
    cuts = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts - 1, len(phase) - 1]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _reversals(seg: np.ndarray) -> np.ndarray:
    """For each interior sample, min(|x - left|, |x - right|) when both point the same way."""
    d1 = seg[1:-1] - seg[:-2]
    d2 = seg[1:-1] - seg[2:]
    same = np.sign(d1) == np.sign(d2)
    out = np.where(same, np.minimum(np.abs(d1), np.abs(d2)), 0.0)
    return np.nan_to_num(out, nan=0.0)


def max_reversal(x: np.ndarray, phase: np.ndarray) -> float:
    """Largest same-sign reversal inside one phase segment (segment ends excluded)."""
    best = 0.0
    for s, e in _segments(phase):
        if e - s >= 2:
            best = max(best, float(_reversals(x[s : e + 1]).max()))
    return best


def _spikes(x: np.ndarray, phase: np.ndarray, thr: float, skip: np.ndarray) -> np.ndarray:
    """Single- and two-sample excursions above ``thr`` inside phase segments."""
    out = np.zeros(len(x), dtype=bool)
    for s, e in _segments(phase):
        seg = x[s : e + 1]
        if len(seg) < 3:
            continue
        one = np.zeros(len(seg), dtype=bool)
        one[1:-1] = _reversals(seg) > thr
        two = np.zeros(len(seg), dtype=bool)
        if len(seg) >= 4:
            dl = seg[1:-2] - seg[:-3]  # first of the pair against its left neighbour
            dr = seg[2:-1] - seg[3:]  # second of the pair against its right neighbour
            inner = np.abs(seg[1:-2] - seg[2:-1])
            size = np.minimum(np.abs(dl), np.abs(dr))
            pair = (np.sign(dl) == np.sign(dr)) & (size > thr) & (inner < size)
            pair &= ~one[1:-2] & ~one[2:-1]
            idx = np.flatnonzero(np.nan_to_num(pair, nan=0).astype(bool)) + 1
            two[idx] = True
            two[idx + 1] = True
        out[s : e + 1] = (one | two) & ~skip[s : e + 1]
    return out


def _nan_runs(x: np.ndarray) -> list[tuple[int, int]]:
    missing = np.isnan(x).astype(np.int8)
    edges = np.diff(np.r_[0, missing, 0])
    return list(
        zip(
            np.flatnonzero(edges == 1).tolist(),
            (np.flatnonzero(edges == -1) - 1).tolist(),
            strict=True,
        )
    )


def clean_cycle(raw: RawCycle, cfg: QCConfig = DEFAULT_QC) -> CleanCycle:
    """Apply the per-cycle rules to one discharge record."""
    arrays = {k: v.copy() for k, v in raw.arrays.items()}
    events: list[QCEvent] = []
    empty = np.array([], dtype="<U9")

    def excluded(reason: str, phase: np.ndarray = empty, flags: np.ndarray | None = None):
        n = len(phase)
        events.append(QCEvent(reason, "excluded"))
        f = np.zeros(n, dtype=np.int16) if flags is None else flags
        return CleanCycle(raw, arrays, phase, f, False, reason, events)

    if raw.missing:
        return excluded("missing_field:" + ",".join(raw.missing))
    if len({len(v) for v in arrays.values()}) != 1:
        return excluded("unequal_lengths")

    def keep(mask: np.ndarray) -> None:
        for k in arrays:
            arrays[k] = arrays[k][mask]

    if (bad := ~np.isfinite(arrays["time"])).any():
        keep(~bad)
        events.append(QCEvent("missing_time", "dropped", int(bad.sum()), "time"))
    steps_back = int((np.diff(arrays["time"]) < 0).sum())
    if steps_back:
        if steps_back > cfg.out_of_order_max_fraction * len(arrays["time"]):
            return excluded("time_order")
        order = np.argsort(arrays["time"], kind="stable")
        for k in arrays:
            arrays[k] = arrays[k][order]
        events.append(QCEvent("rows_sorted", "sorted", steps_back, "time"))
    repeat = np.r_[False, np.diff(arrays["time"]) == 0]
    if repeat.any():
        stacked = np.column_stack([arrays[k] for k in sorted(arrays)])
        prev, cur = stacked[:-1], stacked[1:]
        equal = ((prev == cur) | (np.isnan(prev) & np.isnan(cur))).all(axis=1)
        duplicate = repeat & np.r_[False, equal]
        conflict = repeat & ~duplicate
        keep(~repeat)
        if duplicate.any():
            events.append(QCEvent("duplicate_rows", "dropped", int(duplicate.sum())))
        if conflict.any():
            events.append(QCEvent("duplicate_time", "dropped", int(conflict.sum()), "time"))

    n = len(arrays["time"])
    flags = np.zeros(n, dtype=np.int16)
    bounds = {
        "voltage": cfg.v_bounds,
        "current": (-cfg.i_abs_max_a, cfg.i_abs_max_a),
        "temperature": cfg.t_bounds_c,
    }
    for key, (lo, hi) in bounds.items():
        x = arrays[key]
        bad = np.isfinite(x) & ((x < lo) | (x > hi))
        if bad.any():
            detail = ", ".join(f"{v:.4g}" for v in x[bad][:5])
            x[bad] = np.nan
            flags[bad] |= RowFlag.OUT_OF_BOUNDS
            events.append(QCEvent("out_of_bounds", "removed", int(bad.sum()), key, detail))

    current = arrays["current"]
    finite_i = np.isfinite(current)
    under = finite_i & (np.abs(current) > cfg.load_current_a)
    if under.any() and np.median(current[under]) > 0:  # discharge recorded as positive current
        for key in ("current", "current_load"):
            if key in arrays:
                arrays[key] = -arrays[key]
        current = arrays["current"]
        events.append(QCEvent("current_sign", "flagged", n, "current", "sign flipped"))
    load = finite_i & (current < -cfg.load_current_a)
    if not load.any():
        return excluded("no_load", np.full(n, PRE_LOAD, dtype="<U9"), flags)
    a, b = int(np.flatnonzero(load)[0]), int(np.flatnonzero(load)[-1])
    rows = np.arange(n)
    phase = np.where(rows < a, PRE_LOAD, np.where(rows > b, POST_LOAD, LOAD)).astype("<U9")
    span = current[a : b + 1]
    span = span[np.isfinite(span)]
    if (span > cfg.load_current_a).any():
        return excluded("charging_current", phase, flags)
    if (np.abs(span) <= cfg.load_current_a).any():
        return excluded("interrupted_load", phase, flags)
    if np.std(span) > cfg.cc_std_max_a:
        return excluded("not_constant_current", phase, flags)

    t = arrays["time"]
    dt = np.diff(t[a : b + 1])
    if dt.size:
        if (dt > cfg.gap_exclude_s).any():
            return excluded("time_gap", phase, flags)
        limit = max(cfg.gap_flag_factor * float(np.median(dt)), cfg.gap_flag_min_s)
        gaps = np.flatnonzero(dt > limit) + a + 1
        if gaps.size:
            flags[gaps] |= RowFlag.TIME_GAP
            events.append(QCEvent("time_gap", "flagged", int(gaps.size), "time"))
    v0, i0 = arrays["voltage"][0], current[0]
    if a == 0 or not (np.isfinite(v0) and v0 >= cfg.full_start_v and abs(i0) < cfg.load_current_a):
        return excluded("not_full_at_start", phase, flags)

    # The voltage is not tested next to a current that leaves its segment's level.
    unsteady = ~np.isfinite(current)
    for s, e in _segments(phase):
        seg = current[s : e + 1]
        if np.isfinite(seg).any():
            unsteady[s : e + 1] |= np.abs(seg - np.nanmedian(seg)) > cfg.spike_i
    near = unsteady.copy()
    near[1:] |= unsteady[:-1]
    near[:-1] |= unsteady[1:]
    spiked = np.zeros(n, dtype=bool)
    for key in SIGNALS:
        skip = near if key == "voltage" else np.zeros(n, dtype=bool)
        hits = _spikes(arrays[key], phase, cfg.spike_threshold(key), skip)
        if hits.any():
            arrays[key][hits] = np.nan
            flags[hits] |= RowFlag.SPIKE
            spiked |= hits
            events.append(QCEvent("spike", "replaced", int(hits.sum()), key))
    if spiked.sum() > cfg.spike_max_fraction * n:
        return excluded("too_many_spikes", phase, flags)

    for key in SIGNALS:
        x = arrays[key]
        limit_s = cfg.fill_max_s_current if key == "current" else cfg.fill_max_s
        filled = unfilled = 0
        for s, e in _nan_runs(x):
            inside = s > 0 and e < n - 1 and phase[s - 1] == phase[e + 1] == phase[s] == phase[e]
            ok = (
                inside
                and e - s + 1 <= cfg.fill_max_samples
                and t[e + 1] - t[s - 1] <= limit_s
                and np.isfinite(x[s - 1])
                and np.isfinite(x[e + 1])
            )
            if ok:
                x[s : e + 1] = np.interp(t[s : e + 1], [t[s - 1], t[e + 1]], [x[s - 1], x[e + 1]])
                flags[s : e + 1] |= RowFlag.FILLED
                filled += e - s + 1
            else:
                flags[s : e + 1] |= RowFlag.UNFILLED
                unfilled += e - s + 1
        if filled:
            events.append(QCEvent("nan_filled", "filled", filled, key))
        if unfilled:
            events.append(QCEvent("nan_unfilled", "flagged", unfilled, key))
            if key == "current":
                return excluded("current_gap", phase, flags)

    return CleanCycle(raw, arrays, phase, flags, True, None, events)


def sequence_checks(cycles: pd.DataFrame, cfg: QCConfig = DEFAULT_QC) -> pd.DataFrame:
    """Rules that need the series: duplicates, window length, capacity vs neighbours, alignment.

    Expects columns battery, cycle, capacity_ah, n_window, data_hash, start, valid, reason;
    returns a copy with valid/reason updated (the first reason is kept), plus ``capacity_ratio``
    (C over the median C of its nearest valid neighbours; NaN when not checked) and ``aligned``.
    """
    out = cycles.reset_index(drop=True).copy()
    out["reason"] = out["reason"].astype(object)

    def exclude(mask: pd.Series, reason: str) -> None:
        hit = mask & out["valid"]
        out.loc[hit, "valid"] = False
        out.loc[hit, "reason"] = reason

    exclude(out.duplicated(["battery", "data_hash"], keep="first"), "duplicate_cycle")
    exclude(out["n_window"] < cfg.min_window_rows, "too_short")
    implausible = pd.Series(False, index=out.index)
    out["capacity_ratio"] = np.nan
    lo, hi = cfg.capacity_ratio
    for _, g in out[out["valid"]].groupby("battery"):
        numbers = np.asarray(g["cycle"], dtype=int)
        caps = np.asarray(g["capacity_ah"], dtype=float)
        for i, idx in enumerate(g.index):
            others = np.delete(np.arange(len(g)), i)
            if others.size == 0:
                continue
            order = others[np.lexsort((numbers[others], np.abs(numbers[others] - numbers[i])))]
            ratio = caps[i] / np.median(caps[order[: cfg.capacity_neighbours]])
            out.loc[idx, "capacity_ratio"] = ratio
            implausible[idx] = not lo <= ratio <= hi
    exclude(implausible, "capacity_implausible")
    starts = pd.to_datetime(out["start"])
    spread = starts.groupby(out["cycle"]).transform(lambda s: (s.max() - s.min()).total_seconds())
    out["aligned"] = np.asarray(spread, dtype=float) <= 1.0
    return out


def _out_of_bounds(c: RawCycle, cfg: QCConfig) -> str:
    bounds = {
        "voltage": cfg.v_bounds,
        "current": (-cfg.i_abs_max_a, cfg.i_abs_max_a),
        "temperature": cfg.t_bounds_c,
    }
    parts = []
    for key, (lo, hi) in bounds.items():
        x = c.arrays.get(key, np.array([]))
        bad = np.isfinite(x) & ((x < lo) | (x > hi))
        if bad.any():
            rows = np.flatnonzero(bad)[:3]
            parts.append(", ".join(f"{key}[{r}] = {x[r]:.3f}" for r in rows))
    return "; ".join(parts)


def record_end(c: RawCycle) -> datetime:
    """Start time plus the last finite time stamp (a missing time never stops the build)."""
    t = c.arrays.get("time", np.array([]))
    finite = t[np.isfinite(t)]
    return c.start + timedelta(seconds=float(finite.max()) if finite.size else 0.0)


def audit_records(cycles: list[RawCycle], cfg: QCConfig = DEFAULT_QC) -> pd.DataFrame:
    """Record-level anomalies of one battery file, in file order (decision D17)."""
    rows: list[dict] = []

    def add(c: RawCycle, rule: str, detail: str) -> None:
        rows.append(
            {
                "battery": c.battery,
                "kind": c.kind,
                "ordinal": c.ordinal,
                "mat_index": c.mat_index,
                "start": c.start,
                "rule": rule,
                "detail": detail,
            }
        )

    prev_start = None
    last = None  # last charge or discharge record
    charged = False  # a charge has been recorded since the last discharge
    last_discharge = None
    last_discharge_end = None
    for c in cycles:
        if prev_start is not None and c.start < prev_start:
            add(c, "start_out_of_order", f"starts before the previous record ({prev_start})")
        prev_start = c.start
        if c.kind not in ("charge", "discharge"):
            continue
        t = c.arrays.get("time", np.array([]))
        v = c.arrays.get("voltage", np.array([]))
        i = c.arrays.get("current", np.array([]))
        n = len(t)
        end = record_end(c)
        if n < cfg.truncated_rows:
            add(c, "truncated_record", f"{n} samples")
        if detail := _out_of_bounds(c, cfg):
            add(c, "out_of_bounds", detail)
        if c.kind == "charge":
            if last is not None and last.kind == "charge":
                v_end = (
                    last.arrays["voltage"][-1] if len(last.arrays.get("voltage", [])) else np.nan
                )
                add(
                    c, "charge_after_charge", f"follows charge {last.ordinal} (ended {v_end:.3f} V)"
                )
                charging = np.flatnonzero(i > cfg.load_current_a)
                lead = slice(0, int(charging[0]) if charging.size else n)
                lv, li = v[lead], i[lead]
                lo, hi = cfg.v_bounds
                rest = np.flatnonzero((np.abs(li) < cfg.load_current_a) & (lv >= lo) & (lv <= hi))
                if rest.size and lv[rest[0]] < cfg.rest_full_v:
                    add(
                        c,
                        "unrecorded_discharge_before",
                        f"rests at {lv[rest[0]]:.3f} V after charge {last.ordinal} ended full",
                    )
            if n >= 2 and i[1] < cfg.glitch_current_a and (i > cfg.load_current_a).any():
                add(c, "charge_start_glitch", f"current[1] = {i[1]:.3f} A")
            charged = True
        else:
            if not charged:
                add(c, "no_charge_before", "no charge record since the previous discharge")
            if last_discharge_end is not None and last_discharge is not None:
                gap_h = (c.start - last_discharge_end).total_seconds() / 3600
                if gap_h > cfg.long_gap_h:
                    add(c, "long_gap_before", f"{gap_h:.1f} h since discharge {last_discharge}")
            charged = False
            last_discharge, last_discharge_end = c.ordinal, end
        last = c
    columns = ["battery", "kind", "ordinal", "mat_index", "start", "rule", "detail"]
    return pd.DataFrame(rows, columns=columns)
