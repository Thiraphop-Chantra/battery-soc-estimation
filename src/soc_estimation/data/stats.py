"""Statistics tables and summary.json (every number the documents cite).

Tables go to ``results/data/`` (signals, cycles, stages, lifetime, correlations, labels,
quality) and ``results/split/`` (split summary, cycle similarity). ``summarize`` returns the
headline numbers with stable keys; ``write_stats`` writes everything and returns that dict.
Correlations are descriptive: they say how strongly two signals move together in these
cells, not that one causes the other.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation.data.label import RATED_CAPACITY_AH, V_CUT
from soc_estimation.data.quality import DEFAULT_QC, QCConfig, max_reversal
from soc_estimation.data.split import Split
from soc_estimation.data.tables import Tables, data_dictionary
from soc_estimation.paths import Layout

SIGNALS = ("voltage_v", "current_a", "temperature_c", "soc")
EOL_AH = 1.4
JUMP_AH = 0.02
SLOW_DT_S = 15.0
LOW_V = 2.0  # B0007's deepest ends are counted below this voltage
README_CUTOFF_V = {"B0005": 2.7, "B0006": 2.5, "B0007": 2.2, "B0018": 2.5}
SOC_GRID = np.linspace(0.02, 0.98, 49)
LAGS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40)
DEFINITIONS = {
    "soc": f"1 - Q/C_k, C_k = Q at the first loaded sample below {V_CUT} V (chosen)",
    "soc_end": "1 - Q/Q_end, Q_end = Q at the end of the load (own cutoff)",
    "soc_bol": "1 - Q/C_1, C_1 = first capacity of the cell (BOL, USABC style)",
    "soc_abs": f"(C_k - Q)/{RATED_CAPACITY_AH} Ah (remaining charge vs rated capacity)",
    "soc_prev": "1 - Q/C_(k-1) (previous cycle's capacity, causal)",
}


def _where(df: pd.DataFrame, mask) -> pd.DataFrame:
    if isinstance(mask, pd.Series):
        mask = mask.to_numpy(dtype=bool, na_value=False)
    return df.loc[np.asarray(mask, dtype=bool)]


def _arr(df: pd.DataFrame, col: str, dtype: type = float) -> np.ndarray:
    return np.asarray(df[col], dtype=dtype)


def _counts(column: object) -> dict[str, int]:
    vc = pd.Series(column).value_counts().sort_index()
    return {str(k): int(v) for k, v in zip(vc.index.tolist(), vc.to_numpy().tolist(), strict=True)}


def _opt_int(value: object) -> int | None:
    number = float(np.asarray(value, dtype=float)) if value is not pd.NA else np.nan
    return None if np.isnan(number) else int(number)


def _first(df: pd.DataFrame, col: str):
    value = df[col].iloc[0]
    return value.item() if hasattr(value, "item") else value


def _cell(df: pd.DataFrame, battery: str) -> pd.DataFrame:
    return _where(df, df["battery"] == battery)


def _cells(df: pd.DataFrame) -> list[str]:
    return sorted(str(b) for b in df["battery"].unique())


def _describe(x) -> dict:
    x = np.asarray(x, dtype=float)
    f = x[np.isfinite(x)]
    if f.size == 0:
        return {"count": len(x), "missing": len(x)}
    q = np.percentile(f, [1, 5, 25, 50, 75, 95, 99])
    return {
        "count": len(x),
        "missing": int(len(x) - f.size),
        "mean": float(f.mean()),
        "std": float(f.std(ddof=1)) if f.size > 1 else np.nan,
        "min": float(f.min()),
        "p01": q[0],
        "p05": q[1],
        "p25": q[2],
        "median": q[3],
        "p75": q[4],
        "p95": q[5],
        "p99": q[6],
        "max": float(f.max()),
        "iqr": q[4] - q[2],
        "skew": float(np.asarray(pd.Series(f).skew())),
    }


def _with_roles(rows: pd.DataFrame, split: Split) -> pd.DataFrame:
    roles = split.cycles[["battery", "cycle", "stage", "main_role", "test_block"]]
    return rows.merge(roles, on=["battery", "cycle"], how="left")


def signal_stats(tables: Tables, split: Split) -> pd.DataFrame:
    """Descriptive statistics of V, I, T and SOC: all rows by phase, window rows by split role."""
    rows = _with_roles(tables.rows, split)
    out = []
    for battery in _cells(rows):
        rb = _cell(rows, battery)
        w = _where(rb, rb["in_window"])
        groups = [("all_rows", "all", rb)]
        groups += [
            ("all_rows", p, _where(rb, rb["phase"] == p)) for p in ("pre_load", "load", "post_load")
        ]
        groups += [("window", "all", w)]
        groups += [
            ("window", r, _where(w, w["main_role"] == r)) for r in ("pool", "test", "buffer")
        ]
        for scope, group, g in groups:
            for signal in SIGNALS:
                stats = _describe(g[signal])
                out.append(
                    {"battery": battery, "scope": scope, "group": group, "signal": signal, **stats}
                )
    return pd.DataFrame(out)


def cycle_summary(tables: Tables, split: Split) -> pd.DataFrame:
    roles = split.cycles[["battery", "cycle", "stage", "main_role", "test_block"]]
    cycles = tables.cycles.drop(columns=["data_hash"])
    return cycles.merge(roles, on=["battery", "cycle"], how="left")


def stage_summary(tables: Tables, split: Split) -> pd.DataFrame:
    c = cycle_summary(tables, split)
    out = []
    for _, g in c.groupby(["battery", "stage"], sort=True):
        cap, soh = _arr(g, "capacity_ah"), _arr(g, "soh")
        out.append(
            {
                "battery": _first(g, "battery"),
                "stage": f"L{_first(g, 'stage')}",
                "first_cycle": int(_arr(g, "cycle", int).min()),
                "last_cycle": int(_arr(g, "cycle", int).max()),
                "cycles": len(g),
                "capacity_min_ah": float(cap.min()),
                "capacity_median_ah": float(np.median(cap)),
                "capacity_max_ah": float(cap.max()),
                "soh_min": float(soh.min()),
                "soh_max": float(soh.max()),
                "t_max_mean_c": float(_arr(g, "t_max_c").mean()),
                "load_mean_s": float(_arr(g, "load_s").mean()),
                "window_rows": int(_arr(g, "n_window", int).sum()),
            }
        )
    return pd.DataFrame(out)


def _valid_sorted(cycles: pd.DataFrame) -> pd.DataFrame:
    return _where(cycles, cycles["valid"]).sort_values(by="cycle")


def _jumps(cycles: pd.DataFrame) -> list[int]:
    g = _valid_sorted(cycles)
    d = np.diff(_arr(g, "capacity_ah"))
    return [int(c) for c in _arr(g, "cycle", int)[1:][d > JUMP_AH]]


def cycle_runs(values: Iterable[int], dash: str = "-") -> str:
    """Cycle numbers as runs for text: [1, 2, 3, 43] -> "1-3 and 43"."""
    runs: list[list[int]] = []
    for v in sorted({int(v) for v in values}):
        if runs and v == runs[-1][-1] + 1:
            runs[-1].append(v)
        else:
            runs.append([v])
    parts = [str(r[0]) if len(r) == 1 else f"{r[0]}{dash}{r[-1]}" for r in runs]
    if len(parts) <= 1:
        return "".join(parts)
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def _span(values: object) -> dict:
    """{"min", "max"} of the finite values; None for both when there are none."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"min": None, "max": None}
    return {"min": float(x.min()), "max": float(x.max())}


def _phase_facts(rows: pd.DataFrame) -> dict:
    """The rest rows before the load and the voltage recovery after it."""
    pre = _where(rows, rows["phase"] == "pre_load")
    per_cycle = _span(pre.groupby(["battery", "cycle"]).size())
    recovery = []
    for _, g in rows.groupby(["battery", "cycle"], sort=False):
        phase, v = _arr(g, "phase", str), _arr(g, "voltage_v")
        post, load = np.flatnonzero(phase == "post_load"), np.flatnonzero(phase == "load")
        if post.size and load.size:
            recovery.append(v[post[-1]] - v[load[-1]])
    rest = _where(rows, rows["phase"] != "load")
    load = _where(rows, rows["phase"] == "load")
    return {
        "pre_load_rows_per_cycle": {k: _opt_int(v) for k, v in per_cycle.items()},
        "pre_load_abs_current_max_a": _span(np.abs(_arr(pre, "current_a")))["max"],
        # the gap between rest and load currents that the 0.1 A load threshold sits in
        "rest_abs_current_max_a": _span(np.abs(_arr(rest, "current_a")))["max"],
        "load_abs_current_min_a": _span(np.abs(_arr(load, "current_a")))["min"],
        "recovery_v": _span(recovery),  # last relaxation sample minus last loaded sample
        "recovery_cycles": len(recovery),
    }


def _load_channels(rows: pd.DataFrame, cycles: pd.DataFrame) -> dict:
    """The load-side channels: offset of Voltage_load, its value at rest, Current_load's sign."""
    load = _where(rows, rows["phase"] == "load")
    drop = load["voltage_v"] - load["voltage_load_v"]
    offset = np.asarray(drop.groupby([load["battery"], load["cycle"]]).median(), dtype=float)
    offset = offset[np.isfinite(offset)]
    pre = _where(rows, rows["phase"] == "pre_load").groupby(["battery", "cycle"], sort=False)
    head, tail = pre.head(1), pre.tail(1)
    post = _where(rows, rows["phase"] == "post_load")
    first = _cell(cycles, _cells(cycles)[0])
    sign = np.asarray(first["current_load_sign"], dtype=float)
    return {
        "voltage_offset_v": {
            "min": float(offset.min()),
            "median": float(np.median(offset)),
            "max": float(offset.max()),
        }
        if offset.size
        else {"min": None, "median": None, "max": None},
        "voltage_load_at_rest_v": {
            "first_sample_abs_max": _span(np.abs(_arr(head, "voltage_load_v")))["max"],
            "last_rest_sample_minus_cell": _span(
                _arr(tail, "voltage_load_v") - _arr(tail, "voltage_v")
            ),
            "relaxation_abs_max": _span(np.abs(_arr(post, "voltage_load_v")))["max"],
        },
        "current_load_negative_cycles": [int(c) for c in _arr(first, "cycle", int)[sign < 0]],
    }


def _beyond_per_cycle(rows: pd.DataFrame) -> dict:
    beyond = _where(rows, rows["beyond_cutoff"])
    out = {}
    for battery, g in beyond.groupby("battery", sort=True):
        n = np.asarray(g.groupby("cycle").size(), dtype=int)
        out[str(battery)] = {"min": int(n.min()), "max": int(n.max()), "cycles": len(n)}
    return out


def _record_details(tables: Tables) -> dict:
    """The values behind the record anomalies (D17), read from the cycle and charge tables."""
    rec, cyc, ch = tables.records, tables.cycles, tables.charges

    def keys(rule: str, kind: str) -> list[tuple[str, int]]:
        sel = _where(rec, (rec["rule"] == rule) & (rec["kind"] == kind))
        pairs = zip(_arr(sel, "battery", str), _arr(sel, "ordinal", int), strict=True)
        return sorted({(str(b), int(o)) for b, o in pairs})

    def charge(battery: str, number: int, col: str) -> float:
        return float(_first(_where(ch, (ch["battery"] == battery) & (ch["charge"] == number)), col))

    def discharge(battery: str, number: int, col: str) -> float:
        sel = _where(cyc, (cyc["battery"] == battery) & (cyc["cycle"] == number))
        return float(_first(sel, col))

    glitch = {}
    for b in _cells(ch):
        hits = {o for bb, o in keys("charge_start_glitch", "charge") if bb == b}
        cb = _cell(ch, b)
        second = _arr(_where(cb, cb["charge"].isin(sorted(hits))), "i_second_a")
        glitch[b] = {"n": len(hits), "of": len(cb), "current_a": _span(second)}
    return {
        "no_charge_before": [
            {
                "battery": b,
                "cycle": k,
                "rest_before_h": discharge(b, k, "rest_before_h"),
                "v_start": discharge(b, k, "v_start"),
            }
            for b, k in keys("no_charge_before", "discharge")
        ],
        "unrecorded_discharge": [
            {"battery": b, "charge": k, "v_first": charge(b, k, "v_first")}
            for b, k in keys("unrecorded_discharge_before", "charge")
        ],
        "out_of_bounds": [
            {"battery": b, "charge": k, "v_first": charge(b, k, "v_first")}
            for b, k in keys("out_of_bounds", "charge")
        ],
        "truncated_record": [
            {"battery": b, "charge": k, "n_rows": int(charge(b, k, "n_rows"))}
            for b, k in keys("truncated_record", "charge")
        ],
        "charge_start_glitch": glitch,
    }


def lifetime_summary(tables: Tables) -> pd.DataFrame:
    out = []
    for battery in _cells(tables.cycles):
        g = _valid_sorted(_cell(tables.cycles, battery))
        cap, cycles = _arr(g, "capacity_ah"), _arr(g, "cycle", int)
        dt, v_end = _arr(g, "dt_median_s"), _arr(g, "v_end_load")
        below, slow = cycles[cap < EOL_AH], dt > SLOW_DT_S
        out.append(
            {
                "battery": battery,
                "cycles": len(g),
                "capacity_first_ah": cap[0],
                "capacity_last_ah": cap[-1],
                "capacity_min_ah": cap.min(),
                "capacity_max_ah": cap.max(),
                "fade_pct": (1 - cap[-1] / cap[0]) * 100,
                "eol_cycle": int(below[0]) if below.size else pd.NA,
                "cycles_below_eol": int(below.size),
                "capacity_jumps": ";".join(str(c) for c in _jumps(g)),
                "largest_jump_ah": float(np.diff(cap).max()),
                "slow_sampling_cycles": int(slow.sum()),
                "dt_slow_s": float(np.median(dt[slow])) if slow.any() else np.nan,
                "dt_fast_s": float(np.median(dt[~slow])),
                "readme_cutoff_v": README_CUTOFF_V.get(battery, np.nan),
                "v_end_load_min": float(v_end.min()),
                "v_end_load_median": float(np.median(v_end)),
                "v_end_load_max": float(v_end.max()),
            }
        )
    return pd.DataFrame(out)


def correlations(tables: Tables) -> pd.DataFrame:
    w = _where(tables.rows, tables.rows["in_window"])
    out = []
    for battery in _cells(w):
        sub = _cell(w, battery).reindex(columns=list(SIGNALS))
        pearson, spearman = sub.corr(method="pearson"), sub.corr(method="spearman")
        for i, a in enumerate(SIGNALS):
            for b in SIGNALS[i + 1 :]:
                out.append(
                    {
                        "battery": battery,
                        "x": a,
                        "y": b,
                        "pearson": float(np.asarray(pearson.loc[a, b])),
                        "spearman": float(np.asarray(spearman.loc[a, b])),
                    }
                )
    return pd.DataFrame(out)


def _last_per_cycle(rows: pd.DataFrame) -> pd.DataFrame:
    last = rows.groupby(["battery", "cycle"])["sample"].transform("max")
    return _where(rows, rows["sample"] == last)


def label_comparison(tables: Tables) -> pd.DataFrame:
    """Each label definition: values when full, at the cutoff and at the end of the load."""
    out = []
    for battery in _cells(tables.rows):
        rb = _cell(tables.rows, battery)
        w = _where(rb, rb["in_window"])
        picks = {
            "full": _where(rb, rb["sample"] == 0),
            "cutoff": _last_per_cycle(w),
            "end_of_load": _last_per_cycle(_where(rb, rb["phase"] == "load")),
        }
        band = _where(w, (w["voltage_v"] > 3.3) & (w["voltage_v"] < 3.9))
        vbin = np.round(_arr(band, "voltage_v") / 0.05) * 0.05
        for d, formula in DEFINITIONS.items():
            rec: dict = {"definition": d, "formula": formula, "battery": battery}
            for where, df in picks.items():
                v = _arr(df, d)
                rec[f"{where}_min"] = float(np.nanmin(v))
                rec[f"{where}_median"] = float(np.nanmedian(v))
                rec[f"{where}_max"] = float(np.nanmax(v))
            x, soc = _arr(w, d), _arr(w, "soc")
            ok = np.isfinite(x)
            rec["max_abs_diff_vs_soc"] = float(np.max(np.abs(x[ok] - soc[ok])))
            rec["share_outside_unit"] = float(np.mean((x[ok] < 0) | (x[ok] > 1)))
            spreads = []
            values = _arr(band, d)
            for b in np.unique(vbin):
                sel = values[(vbin == b) & np.isfinite(values)]
                if sel.size:
                    spreads.append(np.quantile(sel, 0.9) - np.quantile(sel, 0.1))
            rec["spread_at_fixed_v"] = float(np.median(spreads)) if spreads else np.nan
            out.append(rec)
    return pd.DataFrame(out)


def capacity_check(tables: Tables) -> pd.DataFrame:
    cols = [
        "battery",
        "cycle",
        "capacity_ah",
        "capacity_field_ah",
        "capacity_diff_ah",
        "v_cutoff",
        "q_end_ah",
        "first_load_soc",
        "riemann_gap",
    ]
    return pd.DataFrame(tables.cycles[cols])


def _curves(tables: Tables) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Voltage and temperature of every valid cycle on a common SOC grid, by battery."""
    w = _where(tables.rows, tables.rows["in_window"]).sort_values(by=["battery", "cycle", "sample"])
    out = {}
    for battery in _cells(w):
        wb = _cell(w, battery)
        v_curves, t_curves = [], []
        for cycle in np.unique(_arr(wb, "cycle", int)):
            c = _where(wb, wb["cycle"] == cycle)
            soc = _arr(c, "soc")[::-1]
            v_curves.append(np.interp(SOC_GRID, soc, _arr(c, "voltage_v")[::-1]))
            t_curves.append(np.interp(SOC_GRID, soc, _arr(c, "temperature_c")[::-1]))
        out[battery] = (np.array(v_curves), np.array(t_curves))
    return out


def _residuals(tables: Tables) -> dict[str, np.ndarray]:
    out = {}
    for battery in _cells(tables.cycles):
        g = _valid_sorted(_cell(tables.cycles, battery))
        k, cap = _arr(g, "cycle"), _arr(g, "capacity_ah")
        out[battery] = cap - np.polyval(np.polyfit(k, cap, 3), k)
    return out


def similarity(tables: Tables) -> pd.DataFrame:
    """How similar cycles are as a function of their distance (evidence for the split buffers).

    For cycles k and k + lag of one cell: RMS difference of the voltage (and temperature) on a
    common SOC grid, and the autocorrelation of the capacity residual after a cubic trend. The
    row "B0005~B0007" at lag 0 compares the two cells at the same cycle number.
    """
    curves, resid = _curves(tables), _residuals(tables)
    out = []
    for battery, (v, t) in curves.items():
        r = resid[battery]
        for lag in LAGS:
            if lag >= len(v):
                continue
            dv = np.sqrt(((v[lag:] - v[:-lag]) ** 2).mean(axis=1)) * 1000
            dt = np.sqrt(((t[lag:] - t[:-lag]) ** 2).mean(axis=1))
            out.append(
                {
                    "battery": battery,
                    "lag": lag,
                    "v_rms_median_mv": float(np.median(dv)),
                    "v_rms_p90_mv": float(np.percentile(dv, 90)),
                    "t_rms_median_c": float(np.median(dt)),
                    "capacity_residual_autocorr": float(np.corrcoef(r[lag:], r[:-lag])[0, 1]),
                }
            )
    cells = sorted(curves)
    for i, a in enumerate(cells):
        for b in cells[i + 1 :]:
            va, vb = curves[a][0], curves[b][0]
            n = min(len(va), len(vb))
            dv = np.sqrt(((va[:n] - vb[:n]) ** 2).mean(axis=1)) * 1000
            out.append(
                {
                    "battery": f"{a}~{b}",
                    "lag": 0,
                    "v_rms_median_mv": float(np.median(dv)),
                    "v_rms_p90_mv": float(np.percentile(dv, 90)),
                    "t_rms_median_c": np.nan,
                    "capacity_residual_autocorr": float(
                        np.corrcoef(resid[a][:n], resid[b][:n])[0, 1]
                    ),
                }
            )
    return pd.DataFrame(out)


def split_summary(tables: Tables, split: Split) -> pd.DataFrame:
    """Cycles, window rows and signal levels per scheme, role, cell and life stage."""
    w = _where(tables.rows, tables.rows["in_window"])
    per_cycle = (
        w.groupby(["battery", "cycle"])
        .agg(
            window_rows=("soc", "size"),
            v_mean=("voltage_v", "mean"),
            t_mean=("temperature_c", "mean"),
            soc_mean=("soc", "mean"),
        )
        .reset_index()
        .merge(tables.cycles[["battery", "cycle", "capacity_ah"]], on=["battery", "cycle"])
    )
    s = split.schemes.merge(split.cycles[["battery", "cycle", "stage"]], on=["battery", "cycle"])
    s = s.merge(per_cycle, on=["battery", "cycle"], how="left")
    out = (
        s.groupby(["scheme", "role", "battery", "stage"], sort=True)
        .agg(
            cycles=("cycle", "size"),
            window_rows=("window_rows", "sum"),
            capacity_min_ah=("capacity_ah", "min"),
            capacity_max_ah=("capacity_ah", "max"),
            v_mean=("v_mean", "mean"),
            t_mean=("t_mean", "mean"),
            soc_mean=("soc_mean", "mean"),
        )
        .reset_index()
    )
    out["stage"] = "L" + out["stage"].astype(str)
    return pd.DataFrame(out)


def _per_cell(df: pd.DataFrame, fn: Callable[[pd.DataFrame], int]) -> dict[str, int]:
    return {b: fn(_cell(df, b)) for b in _cells(df)}


def summarize(tables: Tables, split: Split) -> dict:
    """Headline numbers with stable keys (the documents read them from summary.json)."""
    rows, cyc, inv = tables.rows, tables.cycles, tables.inventory
    cells = _cells(cyc)
    life = {str(r["battery"]): r for r in lifetime_summary(tables).to_dict("records")}
    main = _with_roles(_where(rows, rows["in_window"]), split)
    roles = _counts(_cell(split.cycles, cells[0])["main_role"])
    worst = {"voltage": 0.0, "current": 0.0, "temperature": 0.0}
    columns = {"voltage": "voltage_v", "current": "current_a", "temperature": "temperature_c"}
    for _, g in rows.groupby(["battery", "cycle"], sort=False):
        phase = _arr(g, "phase", str)
        for key, col in columns.items():
            worst[key] = max(worst[key], max_reversal(_arr(g, col), phase))
    sim = similarity(tables)

    def sim_value(battery: str, lag: int, col: str) -> float:
        sel = _where(sim, (sim["battery"] == battery) & (sim["lag"] == lag))
        return float(_first(sel, col))

    slow: dict[str, list[int]] = {}
    for b in cells:
        g = _cell(cyc, b)
        slow[b] = [int(c) for c in _arr(_where(g, g["dt_median_s"] > SLOW_DT_S), "cycle", int)]
    if len({tuple(v) for v in slow.values()}) != 1:
        raise ValueError("the cells differ in their sampling settings")
    b7 = _cell(cyc, "B0007")
    extra = (_arr(b7, "q_end_ah") / _arr(b7, "capacity_ah") - 1) * 100
    pair = f"{cells[0]}~{cells[-1]}"
    return {
        "cells": cells,
        "records": {b: _counts(_cell(inv, b)["kind"]) for b in cells},
        "test_period": {"first_start": str(inv["start"].min()), "last_end": str(inv["end"].max())},
        "rows": {
            "discharge": _per_cell(rows, len),
            "window": _per_cell(rows, lambda r: int(_arr(r, "in_window", bool).sum())),
            "window_total": int(_arr(rows, "in_window", bool).sum()),
            "pre_load": _per_cell(rows, lambda r: int((_arr(r, "phase", str) == "pre_load").sum())),
            "post_load": _per_cell(
                rows, lambda r: int((_arr(r, "phase", str) == "post_load").sum())
            ),
            "beyond_cutoff": _per_cell(rows, lambda r: int(_arr(r, "beyond_cutoff", bool).sum())),
            "beyond_cutoff_per_cycle": _beyond_per_cycle(rows),
        },
        "phases": _phase_facts(rows),
        "load_channels": _load_channels(rows, cyc),
        "gap_before_h_max": float(np.nanmax(_arr(cyc, "gap_before_h"))),
        "record_details": _record_details(tables),
        "capacity_ah": {
            b: {
                "first": float(life[b]["capacity_first_ah"]),
                "last": float(life[b]["capacity_last_ah"]),
                "min": float(life[b]["capacity_min_ah"]),
                "max": float(life[b]["capacity_max_ah"]),
                "fade_pct": float(life[b]["fade_pct"]),
                "eol_cycle": _opt_int(life[b]["eol_cycle"]),
            }
            for b in cells
        },
        "capacity_check_max_abs_ah": float(np.nanmax(np.abs(_arr(cyc, "capacity_diff_ah")))),
        "capacity_jumps": {b: _jumps(_cell(cyc, b)) for b in cells},
        "label": {
            "first_load_soc_min": float(np.nanmin(_arr(cyc, "first_load_soc"))),
            "first_load_soc_max": float(np.nanmax(_arr(cyc, "first_load_soc"))),
            "riemann_gap_max": float(np.nanmax(_arr(cyc, "riemann_gap"))),
            # SOC = 0 sits on the first sample below the cutoff, not on the crossing
            "cutoff_gap_max": {
                "slow": _span(_arr(_where(cyc, cyc["dt_median_s"] > SLOW_DT_S), "cutoff_gap"))[
                    "max"
                ],
                "fast": _span(_arr(_where(cyc, cyc["dt_median_s"] <= SLOW_DT_S), "cutoff_gap"))[
                    "max"
                ],
            },
        },
        "b0007_extra_charge_pct": (
            {
                "min": float(extra.min()),
                "median": float(np.median(extra)),
                "max": float(extra.max()),
            }
            if extra.size
            else {}
        ),
        "last_loaded_v": {
            b: {
                "min": float(life[b]["v_end_load_min"]),
                "median": float(life[b]["v_end_load_median"]),
                "max": float(life[b]["v_end_load_max"]),
                "n_below_2v": int((_arr(_cell(cyc, b), "v_end_load") < LOW_V).sum()),
                "readme_cutoff_v": README_CUTOFF_V.get(b),
            }
            for b in cells
        },
        "sampling": {
            "slow_cycles": slow[cells[0]],
            "dt_slow_s": float(life[cells[0]]["dt_slow_s"]),
            "dt_fast_s": float(life[cells[0]]["dt_fast_s"]),
        },
        "split": {
            "cycles": {r: roles.get(r, 0) for r in ("pool", "test", "buffer")},
            "window_rows": {
                r: int((_arr(main, "main_role", str) == r).sum())
                for r in ("pool", "test", "buffer")
            },
        },
        "similarity": {
            "v_rms_median_mv": {
                b: {
                    str(lag): sim_value(b, lag, "v_rms_median_mv")
                    for lag in (1, 3, 5, 6, 8, 12, 20)
                }
                for b in cells
            },
            "capacity_residual_autocorr": {
                b: {
                    str(lag): sim_value(b, lag, "capacity_residual_autocorr")
                    for lag in (1, 3, 5, 6, 8)
                }
                for b in cells
            },
            "cross_cell_v_rms_median_mv": sim_value(pair, 0, "v_rms_median_mv"),
            "cross_cell_residual_corr": sim_value(pair, 0, "capacity_residual_autocorr"),
        },
        "quality": {
            "excluded_cycles": int((~_arr(cyc, "valid", bool)).sum()),
            "events": len(tables.events),
            "record_anomalies": _counts(tables.records["rule"]),
            "max_clean_reversal": worst,
            "capacity_ratio": _span(_arr(cyc, "capacity_ratio")),
            "missing_values_in_discharges": int(
                rows[["voltage_v", "current_a", "temperature_c"]].isna().to_numpy().sum()
            ),
        },
    }


def quality_catalog(tables: Tables, s: dict, cfg: QCConfig = DEFAULT_QC) -> pd.DataFrame:
    """Every incomplete or abnormal point found, with evidence, handling and its decision."""
    rec, all_rows = tables.records, tables.rows
    rows, lv, q = s["rows"], s["last_loaded_v"], s["quality"]
    phases, lc, det = s["phases"], s["load_channels"], s["record_details"]

    def n_rule(rule: str) -> int:
        return int((rec["rule"] == rule).sum())

    def ordinals(rule: str, kind: str) -> str:
        sel = _where(rec, (rec["rule"] == rule) & (rec["kind"] == kind))
        return ", ".join(str(o) for o in sorted({int(x) for x in _arr(sel, "ordinal", int)}))

    def n_cycles(mask: object) -> int:
        return int(_where(all_rows, mask).groupby(["battery", "cycle"]).ngroups)

    def per_record(items: list[dict], key: str, value: str, fmt: str, unit: str) -> str:
        """'charge 33: 8.393/8.333 V' (one value per cell, in cell order; once if equal)."""
        out: dict[int, list[str]] = {}
        for x in sorted(items, key=lambda x: (x[key], s["cells"].index(x["battery"]))):
            out.setdefault(int(x[key]), []).append(format(x[value], fmt))
        return "; ".join(
            f"{key} {k}: {v[0] if len(set(v)) == 1 else '/'.join(v)} {unit}"
            for k, v in sorted(out.items())
        )

    slow = s["sampling"]["slow_cycles"]
    jumps_by_cell = s["capacity_jumps"]
    jumps = jumps_by_cell[s["cells"][0]]
    same_jumps = all(v == jumps for v in jumps_by_cell.values())
    extra = s["b0007_extra_charge_pct"]
    rev = q["max_clean_reversal"]
    b5, b7 = lv["B0005"], lv["B0007"]
    beyond = rows["beyond_cutoff_per_cycle"].get("B0007", {})
    pre = phases["pre_load_rows_per_cycle"]
    pre_n = f"{pre['min']}" if pre["min"] == pre["max"] else f"{pre['min']}-{pre['max']}"
    recovery = phases["recovery_v"]
    offset = lc["voltage_offset_v"]
    rest_v = lc["voltage_load_at_rest_v"]
    step = rest_v["last_rest_sample_minus_cell"]
    order = "/".join(s["cells"])
    negative = (
        "exactly in the slow-sampled cycles"
        if lc["current_load_negative_cycles"] == slow
        else f"in cycles {cycle_runs(lc['current_load_negative_cycles'])}"
    )
    no_charge = det["no_charge_before"]
    v_start = _span([x["v_start"] for x in no_charge])
    glitch = det["charge_start_glitch"]
    lo, hi = cfg.v_bounds
    band = max(1 - cfg.capacity_ratio[0], cfg.capacity_ratio[1] - 1) * 100
    items = [
        (
            "Discharge field names differ from README.txt",
            "files use Current_load/Voltage_load; README names Current_charge/Voltage_charge",
            0,
            0,
            "reader maps both spellings to one canonical name",
            "same quantity under two names",
            "D18",
        ),
        (
            "Rest samples before the load",
            f"{_by_cell(rows['pre_load'])} rows, {pre_n} per cycle, "
            f"|I| <= {phases['pre_load_abs_current_max_a']:.3f} A; every rest row has "
            f"|I| <= {phases['rest_abs_current_max_a']:.3f} A and every load row "
            f"|I| >= {phases['load_abs_current_min_a']:.2f} A, so {cfg.load_current_a} A "
            "separates them",
            sum(rows["pre_load"].values()),
            n_cycles(all_rows["phase"] == "pre_load"),
            "phase pre_load; kept, outside the modelling window",
            "a rest is not CC discharge; no model reads it (history holds the first loaded "
            "sample, D38)",
            "D13",
        ),
        (
            "Relaxation after the load",
            f"{_by_cell(rows['post_load'])} rows in {phases['recovery_cycles']} cycles; the "
            f"voltage recovers by {recovery['min']:.2f}-{recovery['max']:.2f} V after the last "
            "loaded sample",
            sum(rows["post_load"].values()),
            phases["recovery_cycles"],
            "phase post_load; kept, outside the modelling window",
            "SOC stays about 0 while the voltage climbs: another regime",
            "D13",
        ),
        (
            "Load stops below the README cutoff",
            f"last loaded V: B0005 {b5['min']:.3f}-{b5['max']:.3f} V "
            f"(cutoff {b5['readme_cutoff_v']} V); B0007 {b7['min']:.3f}-{b7['max']:.3f} V "
            f"(cutoff {b7['readme_cutoff_v']} V, {b7['n_below_2v']} cycles below {LOW_V} V)",
            0,
            n_cycles(all_rows["in_window"]),
            f"the label's zero is the first loaded sample below {V_CUT} V",
            f"the stop moment depends on the sampling; {V_CUT} V is one physical point for both "
            "cells",
            "D11, D14",
        ),
        (
            f"B0007 discharges past {V_CUT} V",
            f"{rows['beyond_cutoff']['B0007']} rows ({beyond.get('min')}-{beyond.get('max')} per "
            f"cycle), {extra['min']:.2f}-{extra['max']:.2f} % more charge than the Capacity field",
            rows["beyond_cutoff"]["B0007"],
            beyond.get("cycles", 0),
            "kept with negative SOC, outside the modelling window",
            f"below {V_CUT} V B0005 has no data, so the two cells share no range there",
            "D12, D14",
        ),
        (
            "Sampling interval changes",
            f"{s['sampling']['dt_slow_s']:.1f} s in cycles {cycle_runs(slow)}, "
            f"{s['sampling']['dt_fast_s']:.1f} s elsewhere ({len(slow)} slow cycles per cell)",
            0,
            len(s["cells"]) * len(slow),
            "trapezoid with the real dt; dt_s kept; no resampling in S1",
            "the label is exact for any dt; resampling for the LSTM is S3's choice",
            "D15",
        ),
        (
            "Current_load sign flips; Voltage_load offset",
            f"Current_load is negative under load {negative}; Voltage_load reads at most "
            f"{rest_v['first_sample_abs_max']:.3f} V in the first rest sample, "
            + (
                f"{step['min']:.3f}-{step['max']:.3f} V above the cell voltage"
                if step["min"] is not None and step["min"] >= 0
                else f"{step['min']:+.3f} to {step['max']:+.3f} V off the cell voltage"
            )
            + f" in the second rest sample, at most {rest_v['relaxation_abs_max']:.3f} V in the "
            f"relaxation and {offset['min']:.2f}-{offset['max']:.2f} V below the cell voltage "
            "under load (per-cycle medians)",
            0,
            len(s["cells"]) * len(lc["current_load_negative_cycles"]),
            "load-side channels kept as aux, never features; the label uses Current_measured",
            "Current_measured reproduces Capacity, Current_load does not",
            "D15",
        ),
        (
            "Capacity jumps, mostly after long gaps between discharges",
            f"jumps > +{JUMP_AH} Ah at cycles {cycle_runs(jumps)}"
            f"{' in both cells' if same_jumps else ' (' + s['cells'][0] + ')'}; rests up to "
            f"{s['gap_before_h_max']:.0f} h",
            0,
            sum(len(v) for v in jumps_by_cell.values()),
            f"kept (real recovery); long_gap_before flags rests over {cfg.long_gap_h:g} h",
            "physical behaviour of the cells, not an error",
            "D16",
        ),
        (
            "Discharge without a charge record",
            f"discharge {ordinals('no_charge_before', 'discharge')} after a "
            f"{no_charge[0]['rest_before_h']:.0f} h rest since the last charge, yet starts at "
            f"{v_start['min']:.2f}-{v_start['max']:.2f} V"
            if no_charge
            else "none",
            0,
            n_rule("no_charge_before"),
            "kept; flagged prev_charge_missing",
            "the start voltage shows a full cell",
            "D16, D17",
        ),
        (
            "Unrecorded discharge between two charges",
            f"{per_record(det['unrecorded_discharge'], 'charge', 'v_first', '.3f', 'V')} "
            f"({order}) at rest right after a full charge",
            0,
            n_rule("unrecorded_discharge_before"),
            "flagged; charge records are not modelled",
            "a discharge happened that the file does not contain",
            "D17",
        ),
        (
            "Impossible values in charge records",
            f"charges {ordinals('out_of_bounds', 'charge')} have values outside {lo}-{hi} V; "
            f"first samples ({order}) "
            f"{per_record(det['out_of_bounds'], 'charge', 'v_first', '.3f', 'V')}",
            0,
            n_rule("out_of_bounds"),
            "flagged; charge records are not modelled",
            "sensor glitch, charge records only",
            "D17",
        ),
        (
            "Current glitch at the start of charges",
            "; ".join(
                f"{b}: {g['n']} of {g['of']} charges, second sample "
                f"{g['current_a']['max']:.2f} to {g['current_a']['min']:.2f} A"
                for b, g in glitch.items()
            ),
            0,
            n_rule("charge_start_glitch"),
            "flagged; charge records are not modelled",
            "systematic charger artifact",
            "D10, D17",
        ),
        (
            "Truncated record",
            per_record(det["truncated_record"], "charge", "n_rows", "d", "samples"),
            0,
            n_rule("truncated_record"),
            "flagged; not used",
            "end of the experiment",
            "D17",
        ),
        (
            "Missing values (NaN)",
            f"{q['missing_values_in_discharges']} missing values in the discharge records",
            0,
            0,
            f"rule ready: gaps of <= {cfg.fill_max_samples} samples filled, longer ones flagged "
            "or excluded",
            "a new file may contain them",
            "D18",
        ),
        (
            "Outliers and spikes",
            f"none; largest clean reversals V {rev['voltage'] * 1000:.2f} mV, "
            f"I {rev['current']:.3f} A, T {rev['temperature']:.2f} degC (thresholds "
            f"{cfg.spike_v * 1000:g} mV, {cfg.spike_i:g} A, {cfg.spike_t:g} degC)",
            0,
            0,
            "rule ready: physical bounds and 1-2 sample spikes inside a phase",
            "a new file may contain them",
            "D18",
        ),
        (
            "Missing or abnormally short cycles",
            f"{q['excluded_cycles']} excluded: every cycle starts full, reaches {V_CUT} V and "
            f"stays within {band:.0f} % of its neighbours' capacity (ratios "
            f"{q['capacity_ratio']['min']:.3f}-{q['capacity_ratio']['max']:.3f})",
            0,
            0,
            "rule ready: excluded with a reason; the cycle keeps its number and split role",
            "a new file may contain them",
            "D18",
        ),
        (
            "Cells tested together",
            "identical cycle sequence, start times and time vectors",
            0,
            0,
            "split by cycle number, the same role for both cells",
            f"same-number cycles share history (residual correlation "
            f"{s['similarity']['cross_cell_residual_corr']:.2f})",
            "D20",
        ),
    ]
    return pd.DataFrame(
        [
            {
                "id": f"Q{i}",
                "issue": a,
                "evidence": b,
                "rows_affected": int(c),
                "records_affected": int(d),
                "handling": e,
                "reason": f,
                "decision": g,
            }
            for i, (a, b, c, d, e, f, g) in enumerate(items, start=1)
        ]
    )


def overview(tables: Tables, s: dict) -> pd.DataFrame:
    out = []
    for b in s["cells"]:
        inv, cyc = _cell(tables.inventory, b), _cell(tables.cycles, b)
        start = pd.Timestamp(np.asarray(inv["start"], dtype="datetime64[us]").min())
        end = pd.Timestamp(np.asarray(inv["end"], dtype="datetime64[us]").max())
        out.append(
            {
                "battery": b,
                **{f"records_{k}": v for k, v in s["records"][b].items()},
                "discharge_rows": s["rows"]["discharge"][b],
                "window_rows": s["rows"]["window"][b],
                "valid_cycles": int(_arr(cyc, "valid", bool).sum()),
                "excluded_cycles": int((~_arr(cyc, "valid", bool)).sum()),
                "ambient_c": float(np.median(_arr(cyc, "ambient_c"))),
                "first_start": str(start),
                "last_end": str(end),
                "days": (end - start).total_seconds() / 86400,
            }
        )
    return pd.DataFrame(out)


def write_stats(
    tables: Tables, split: Split, layout: Layout, provenance: dict | None = None
) -> dict:
    """Write every S1 table and summary.json; returns the summary dict."""
    data_dir, split_dir = layout.results_data, layout.results_split
    data_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)
    s = summarize(tables, split)
    s["provenance"] = provenance or {}
    files: dict[Path, pd.DataFrame] = {
        data_dir / "stats_overview.csv": overview(tables, s),
        data_dir / "stats_signals.csv": signal_stats(tables, split),
        data_dir / "stats_cycles.csv": cycle_summary(tables, split),
        data_dir / "stats_stages.csv": stage_summary(tables, split),
        data_dir / "stats_lifetime.csv": lifetime_summary(tables),
        data_dir / "stats_correlation.csv": correlations(tables),
        data_dir / "label_comparison.csv": label_comparison(tables),
        data_dir / "label_capacity_check.csv": capacity_check(tables),
        data_dir / "quality_catalog.csv": quality_catalog(tables, s),
        data_dir / "quality_records.csv": tables.records,
        data_dir / "data_dictionary.csv": data_dictionary(),
        split_dir / "split_summary.csv": split_summary(tables, split),
        split_dir / "split_similarity.csv": similarity(tables),
    }
    for path, df in files.items():
        df.to_csv(path, index=False, lineterminator="\n")
    (data_dir / "summary.json").write_text(json.dumps(s, indent=2, default=str) + "\n")
    return s


def _by_cell(values: dict) -> str:
    """{"B0005": 336, "B0007": 336} -> "B0005 336, B0007 336"."""
    return ", ".join(f"{b} {v:,}" for b, v in values.items())
