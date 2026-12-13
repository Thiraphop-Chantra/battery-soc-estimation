"""Processed tables built from data/raw: one row per sample, one row per cycle, and audits.

``build_tables`` reads every .mat file in a folder and, per battery, cleans each discharge
(``quality.clean_cycle``), finds its 2.7 V cutoff, applies the series rules
(``quality.sequence_checks``) and labels the cycles that remain valid, in order, so that each
label knows the cell's first capacity and the previous valid capacity. Rows are kept only for
valid cycles; every cycle, valid or not, is listed in ``cycles`` with its reason.

``ROW_SCHEMA`` and ``CYCLE_SCHEMA`` are the contract later sessions rely on: dtype, unit, role
and when a null is allowed. Roles: ``feature_candidate`` (the three measured signals, the only
model inputs), ``label`` (soc), ``label_derived`` (never a feature: computed from the label or
from the whole cycle), ``meta``, ``aux`` (load-side channels, kept for the audit) and ``qc``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from soc_estimation import paths
from soc_estimation.data.label import Cutoff, find_cutoff, label_cycle, label_uncertainty
from soc_estimation.data.nasa_mat import RawCycle, read_mat
from soc_estimation.data.quality import (
    DEFAULT_QC,
    LOAD,
    POST_LOAD,
    PRE_LOAD,
    CleanCycle,
    QCConfig,
    QCEvent,
    RowFlag,
    audit_records,
    clean_cycle,
    record_end,
    sequence_checks,
)

FEATURE_COLUMNS = ("voltage_v", "current_a", "temperature_c")


@dataclass(frozen=True)
class Col:
    dtype: str  # str, int, float, bool, datetime
    unit: str
    role: str
    description: str
    nullable: str | None = None  # when a null is intended; None means never


ROW_SCHEMA: dict[str, Col] = {
    "battery": Col("str", "", "key", "Cell name from the .mat file (B0005, B0007)"),
    "cycle": Col("int", "", "key", "Discharge number within the cell, from 1"),
    "sample": Col("int", "", "key", "Row number within the cleaned discharge record, from 0"),
    "time_s": Col("float", "s", "meta", "Time since the start of the record"),
    "dt_s": Col(
        "float", "s", "meta", "Time since the previous sample", "first sample of each cycle"
    ),
    "voltage_v": Col(
        "float",
        "V",
        "feature_candidate",
        "Battery terminal voltage (Voltage_measured)",
        "row flagged UNFILLED",
    ),
    "current_a": Col(
        "float",
        "A",
        "feature_candidate",
        "Battery current, negative = discharge (Current_measured)",
    ),
    "temperature_c": Col(
        "float",
        "degC",
        "feature_candidate",
        "Battery temperature (Temperature_measured)",
        "row flagged UNFILLED",
    ),
    "current_load_a": Col(
        "float",
        "A",
        "aux",
        "Current at the load as recorded; its sign flips in cycles 1-30 and 43",
        "file without the field",
    ),
    "voltage_load_v": Col(
        "float", "V", "aux", "Voltage at the load as recorded; 0 at rest", "file without the field"
    ),
    "phase": Col("str", "", "meta", "pre_load, load or post_load"),
    "flags": Col("int", "", "qc", "Bitmask of quality.RowFlag (0 = untouched)"),
    "in_window": Col(
        "bool", "", "label_derived", "Row used for training and testing: load-on to the cutoff"
    ),
    "beyond_cutoff": Col("bool", "", "label_derived", "Loaded row after the 2.7 V cutoff sample"),
    "q_ah": Col("float", "Ah", "label_derived", "Charge delivered since the start of the record"),
    "soc": Col("float", "-", "label", "SOC = 1 - q / C_k, C_k = charge at the 2.7 V cutoff"),
    "soc_end": Col("float", "-", "label_derived", "Alternative: 1 - q / Q at the end of load"),
    "soc_bol": Col("float", "-", "label_derived", "Alternative: 1 - q / C_1 (first capacity)"),
    "soc_abs": Col("float", "-", "label_derived", "Alternative: (C_k - q) / 2.0 Ah (rated)"),
    "soc_prev": Col(
        "float",
        "-",
        "label_derived",
        "Alternative: 1 - q / C_(k-1) (previous valid capacity)",
        "first valid cycle of each cell",
    ),
}

CYCLE_SCHEMA: dict[str, Col] = {
    "battery": Col("str", "", "key", "Cell name"),
    "cycle": Col("int", "", "key", "Discharge number within the cell, from 1"),
    "mat_index": Col("int", "", "meta", "Position of the record in the .mat cycle array, from 0"),
    "start": Col("datetime", "", "meta", "Start of the record (MATLAB date vector)"),
    "end": Col("datetime", "", "meta", "Start plus the last time stamp", "excluded cycle"),
    "ambient_c": Col("float", "degC", "meta", "Ambient temperature"),
    "valid": Col("bool", "", "qc", "Cycle passed every quality rule and has a label"),
    "reason": Col("str", "", "qc", "Why the cycle was excluded", "valid cycle"),
    "capacity_ratio": Col(
        "float",
        "-",
        "qc",
        "C_k over the median C_k of the 10 nearest valid cycles (plausibility check)",
        "excluded before the check, or no other valid cycle",
    ),
    "aligned": Col("bool", "", "qc", "Same start time as this cycle number in the other cells"),
    "data_hash": Col("str", "", "qc", "SHA-256 of the raw time, voltage, current, temperature"),
    "n_rows": Col("int", "", "meta", "Rows after cleaning"),
    "n_pre": Col("int", "", "meta", "Rest rows before the load", "excluded cycle"),
    "n_load": Col("int", "", "meta", "Rows under load", "excluded cycle"),
    "n_post": Col("int", "", "meta", "Rest rows after the load", "excluded cycle"),
    "n_window": Col("int", "", "meta", "Rows in the modelling window", "excluded cycle"),
    "n_beyond": Col("int", "", "meta", "Loaded rows after the cutoff sample", "excluded cycle"),
    "dt_median_s": Col("float", "s", "meta", "Median sampling interval", "excluded cycle"),
    "load_s": Col("float", "s", "meta", "Duration of the load", "excluded cycle"),
    "current_mean_a": Col("float", "A", "meta", "Mean load current", "excluded cycle"),
    "current_std_a": Col("float", "A", "meta", "Std of the load current", "excluded cycle"),
    "current_load_sign": Col(
        "int",
        "",
        "meta",
        "Sign of Current_load under load (+1 or -1)",
        "excluded cycle or no field",
    ),
    "v_start": Col("float", "V", "meta", "Voltage of the first sample (at rest)", "excluded cycle"),
    "v_cutoff": Col("float", "V", "meta", "Voltage of the cutoff sample", "excluded cycle"),
    "v_end_load": Col("float", "V", "meta", "Voltage of the last loaded sample", "excluded cycle"),
    "t_start_c": Col("float", "degC", "meta", "Temperature of the first sample", "excluded cycle"),
    "t_max_c": Col("float", "degC", "meta", "Highest temperature in the record", "excluded cycle"),
    "capacity_ah": Col(
        "float", "Ah", "label_derived", "C_k: charge at the 2.7 V cutoff", "excluded cycle"
    ),
    "capacity_field_ah": Col(
        "float", "Ah", "meta", "NASA's Capacity field", "file without the field"
    ),
    "capacity_diff_ah": Col(
        "float", "Ah", "qc", "capacity_ah - capacity_field_ah", "excluded cycle or no field"
    ),
    "q_end_ah": Col(
        "float", "Ah", "label_derived", "Charge at the end of the load", "excluded cycle"
    ),
    "soh": Col("float", "-", "label_derived", "C_k / C_1 (first valid capacity)", "excluded cycle"),
    "first_load_soc": Col(
        "float", "-", "qc", "SOC at the first loaded row (label uncertainty)", "excluded cycle"
    ),
    "riemann_gap": Col(
        "float", "-", "qc", "Largest label change trapezoid -> left Riemann", "excluded cycle"
    ),
    "cutoff_gap": Col(
        "float",
        "-",
        "qc",
        "SOC at the interpolated 2.7 V crossing: how far below it the label's zero sits",
        "excluded cycle, or the load started below the cutoff",
    ),
    "rest_before_h": Col(
        "float", "h", "meta", "Hours since the end of the last charge record", "no charge before"
    ),
    "gap_before_h": Col(
        "float", "h", "meta", "Hours since the end of the previous discharge", "first discharge"
    ),
    "prev_charge_missing": Col("bool", "", "qc", "No charge record since the previous discharge"),
    "long_gap_before": Col("bool", "", "qc", "More than 24 h since the previous discharge"),
}


class Tables(NamedTuple):
    rows: pd.DataFrame
    cycles: pd.DataFrame
    charges: pd.DataFrame
    events: pd.DataFrame
    records: pd.DataFrame
    inventory: pd.DataFrame  # one row per record of any kind, in file order


def _data_hash(raw: RawCycle) -> str:
    h = hashlib.sha256()
    for key in ("time", "voltage", "current", "temperature"):
        if key in raw.arrays:
            h.update(np.ascontiguousarray(raw.arrays[key], dtype=np.float64).tobytes())
    return h.hexdigest()


def _end(raw: RawCycle) -> datetime:
    return record_end(raw)


def _hours(later: datetime, earlier: datetime | None) -> float:
    return (later - earlier).total_seconds() / 3600 if earlier is not None else np.nan


def _history(cycles: list[RawCycle]) -> dict[int, dict]:
    """Per discharge ordinal: time since the last charge and the previous discharge."""
    out: dict[int, dict] = {}
    last_charge_end: datetime | None = None
    last_discharge_end: datetime | None = None
    charged = False
    for c in cycles:
        if c.kind == "charge":
            last_charge_end, charged = _end(c), True
        elif c.kind == "discharge":
            out[c.ordinal] = {
                "rest_before_h": _hours(c.start, last_charge_end),
                "gap_before_h": _hours(c.start, last_discharge_end),
                "prev_charge_missing": not charged,
            }
            last_discharge_end, charged = _end(c), False
    return out


def _cycle_record(c: CleanCycle, cut_index: int | None) -> dict:
    raw = c.source
    rec: dict = {
        "battery": raw.battery,
        "cycle": raw.ordinal,
        "mat_index": raw.mat_index,
        "start": pd.Timestamp(raw.start),
        "end": pd.Timestamp(_end(raw)) if c.valid else pd.NaT,
        "ambient_c": raw.ambient_c,
        "data_hash": _data_hash(raw),
        "n_rows": len(c.phase),
        "capacity_field_ah": raw.capacity_field if raw.capacity_field is not None else np.nan,
    }
    if not c.valid or cut_index is None:
        return rec
    v, i, t = c.arrays["voltage"], c.arrays["current"], c.arrays["time"]
    load = c.phase == LOAD
    rows = np.arange(len(t))
    usable = (c.flags & RowFlag.UNFILLED) == 0
    last_load = int(np.flatnonzero(load)[-1])
    il = c.arrays.get("current_load")
    rec.update(
        n_pre=int((c.phase == PRE_LOAD).sum()),
        n_load=int(load.sum()),
        n_post=int((c.phase == POST_LOAD).sum()),
        n_window=int((load & (rows <= cut_index) & usable).sum()),
        n_beyond=int((load & (rows > cut_index)).sum()),
        dt_median_s=float(np.median(np.diff(t))),
        load_s=float(t[last_load] - t[int(np.flatnonzero(load)[0])]),
        current_mean_a=float(np.mean(i[load])),
        current_std_a=float(np.std(i[load])),
        current_load_sign=int(np.sign(np.median(il[load]))) if il is not None else pd.NA,
        v_start=float(v[0]),
        v_cutoff=float(v[cut_index]),
        v_end_load=float(v[last_load]),
        t_start_c=float(c.arrays["temperature"][0]),
        t_max_c=float(np.nanmax(c.arrays["temperature"])),
    )
    return rec


def _rows(c: CleanCycle, lab) -> pd.DataFrame:
    raw, a = c.source, c.arrays
    n = len(a["time"])
    nan = np.full(n, np.nan)
    return pd.DataFrame(
        {
            "battery": raw.battery,
            "cycle": raw.ordinal,
            "sample": np.arange(n),
            "time_s": a["time"],
            "dt_s": np.r_[np.nan, np.diff(a["time"])],
            "voltage_v": a["voltage"],
            "current_a": a["current"],
            "temperature_c": a["temperature"],
            "current_load_a": a.get("current_load", nan),
            "voltage_load_v": a.get("voltage_load", nan),
            "phase": c.phase.astype(str),
            "flags": c.flags.astype(np.int16),
            "in_window": lab.in_window,
            "beyond_cutoff": lab.beyond_cutoff,
            "q_ah": lab.q_ah,
            "soc": lab.soc,
            "soc_end": lab.soc_end,
            "soc_bol": lab.soc_bol,
            "soc_abs": lab.soc_abs,
            "soc_prev": lab.soc_prev,
        }
    )


def _capacity_field_events(c: CleanCycle, cut: Cutoff, cfg: QCConfig) -> list[QCEvent]:
    """Flag (never exclude) a missing Capacity field, or one that disagrees with C_k."""
    if not c.valid or cut.capacity_ah is None:
        return []
    field = c.source.capacity_field
    if field is None:
        return [QCEvent("capacity_field_missing", "flagged", detail="no Capacity; check skipped")]
    if abs(cut.capacity_ah - field) > cfg.capacity_field_tol_ah:
        detail = f"C_k {cut.capacity_ah:.4f} Ah, Capacity field {field:.4f} Ah"
        return [QCEvent("capacity_field_differs", "flagged", detail=detail)]
    return []


def _battery_tables(path: Path, cfg: QCConfig):
    raws = read_mat(path)
    battery = raws[0].battery if raws else path.stem
    history = _history(raws)
    cleaned = [clean_cycle(r, cfg) for r in raws if r.kind == "discharge"]
    cuts = [find_cutoff(c, cfg.v_cut) for c in cleaned]
    records = []
    for c, cut in zip(cleaned, cuts, strict=True):
        rec = _cycle_record(c, cut.index)
        rec.update(history[c.source.ordinal])
        rec["valid"] = c.valid and cut.index is not None
        rec["reason"] = c.reason if not c.valid else cut.reason
        rec["capacity_ah"] = cut.capacity_ah if cut.capacity_ah is not None else np.nan
        records.append(rec)
    events = [
        {
            "battery": battery,
            "cycle": c.source.ordinal,
            "rule": e.rule,
            "action": e.action,
            "n_rows": e.n_rows,
            "signal": e.signal,
            "detail": e.detail,
        }
        for c, cut in zip(cleaned, cuts, strict=True)
        for e in [*c.events, *_capacity_field_events(c, cut, cfg)]
    ]
    charges = [_charge_record(r) for r in raws if r.kind == "charge"]
    inventory = [_inventory_record(r) for r in raws]
    return battery, cleaned, cuts, records, events, charges, audit_records(raws, cfg), inventory


def _inventory_record(r: RawCycle) -> dict:
    n = len(r.arrays.get("time", []))
    return {
        "battery": r.battery,
        "mat_index": r.mat_index,
        "kind": r.kind,
        "ordinal": r.ordinal,
        "start": pd.Timestamp(r.start),
        "end": pd.Timestamp(_end(r)),
        "n_rows": n,
    }


def _charge_record(r: RawCycle) -> dict:
    v = r.arrays.get("voltage", np.array([]))
    i = r.arrays.get("current", np.array([]))
    t = r.arrays.get("time", np.array([]))
    n = len(t)
    return {
        "battery": r.battery,
        "charge": r.ordinal,
        "mat_index": r.mat_index,
        "start": pd.Timestamp(r.start),
        "end": _end(r),
        "n_rows": n,
        "duration_h": float(t[-1] / 3600) if n else np.nan,
        "v_first": float(v[0]) if n else np.nan,
        "v_max": float(np.nanmax(v)) if n else np.nan,
        "v_end": float(v[-1]) if n else np.nan,
        "i_end_a": float(i[-1]) if n else np.nan,
        "i_second_a": float(i[1]) if n > 1 else np.nan,
    }


def build_tables(raw_dir: Path, cfg: QCConfig = DEFAULT_QC) -> Tables:
    """All processed tables from the .mat files in ``raw_dir``."""
    per_battery = [_battery_tables(p, cfg) for p in sorted(Path(raw_dir).glob("*.mat"))]
    cycles = pd.DataFrame([rec for b in per_battery for rec in b[3]])
    cycles = sequence_checks(cycles, cfg)
    cleaned = {(c.source.battery, c.source.ordinal): c for b in per_battery for c in b[1]}
    row_frames = []
    for battery, g in cycles.groupby("battery", sort=True):
        valid = g.loc[g["valid"].to_numpy(dtype=bool)].sort_values(by="cycle")
        if valid.empty:
            continue
        c_first = float(valid["capacity_ah"].iloc[0])
        c_prev = None
        for _, rec in valid.iterrows():
            c = cleaned[(str(battery), int(rec["cycle"]))]
            lab = label_cycle(c, c_first=c_first, c_prev=c_prev, v_cut=cfg.v_cut)
            row_frames.append(_rows(c, lab))
            u = label_uncertainty(c, lab, v_cut=cfg.v_cut)
            idx = rec.name
            cycles.loc[idx, "q_end_ah"] = lab.q_end_ah
            cycles.loc[idx, "soh"] = lab.capacity_ah / c_first
            cycles.loc[idx, "first_load_soc"] = u["first_load_soc"]
            cycles.loc[idx, "riemann_gap"] = u["riemann_gap"]
            cycles.loc[idx, "cutoff_gap"] = u["cutoff_gap"]
            c_prev = lab.capacity_ah
    cycles["capacity_diff_ah"] = cycles["capacity_ah"] - cycles["capacity_field_ah"]
    cycles["long_gap_before"] = cycles["gap_before_h"] > cfg.long_gap_h
    cycles = _conform(cycles, CYCLE_SCHEMA)
    rows = _conform(pd.concat(row_frames, ignore_index=True), ROW_SCHEMA)
    charges = pd.DataFrame([rec for b in per_battery for rec in b[5]])
    events = pd.DataFrame(
        [e for b in per_battery for e in b[4]],
        columns=["battery", "cycle", "rule", "action", "n_rows", "signal", "detail"],
    )
    records = pd.concat([b[6] for b in per_battery], ignore_index=True)
    inventory = pd.DataFrame([rec for b in per_battery for rec in b[7]])
    return Tables(rows, cycles, charges, events, records, inventory)


_PANDAS = {"str": "str", "int": "Int64", "float": "float64", "bool": "bool"}


def _conform(df: pd.DataFrame, schema: dict[str, Col]) -> pd.DataFrame:
    """Columns in schema order with schema dtypes (nullable ints only where nulls are allowed)."""
    out = df.reindex(columns=list(schema)).copy()
    for name, col in schema.items():
        if col.dtype == "datetime":
            out[name] = pd.to_datetime(out[name])
        elif col.dtype == "int":
            out[name] = out[name].astype("Int64" if col.nullable else "int64")
        elif col.dtype == "str":
            out[name] = out[name].astype(object).where(out[name].notna(), None)
            out[name] = out[name].astype("str") if not col.nullable else out[name]
        else:
            out[name] = out[name].astype(_PANDAS[col.dtype])
    return out.reset_index(drop=True)


def validate(tables: Tables) -> None:
    """Raise ValueError when a table breaks its schema (missing column or unintended null)."""
    problems = []
    for name, df, schema in (
        ("rows", tables.rows, ROW_SCHEMA),
        ("cycles", tables.cycles, CYCLE_SCHEMA),
    ):
        missing = [c for c in schema if c not in df.columns]
        if missing:
            problems.append(f"{name}: missing columns {missing}")
            continue
        for col, spec in schema.items():
            n = int(df[col].isna().to_numpy().sum())
            if n and spec.nullable is None:
                problems.append(f"{name}.{col}: {n} unexpected nulls")
    rows = tables.rows
    unfilled = (rows["flags"].to_numpy(dtype=np.int64) & int(RowFlag.UNFILLED)) != 0
    for col in ("voltage_v", "temperature_c"):
        if (rows[col].isna() & ~unfilled).any():
            problems.append(f"rows.{col}: nulls on rows not flagged UNFILLED")
    if rows["dt_s"].isna().sum() != (rows["sample"] == 0).sum():
        problems.append("rows.dt_s: nulls other than the first sample of each cycle")
    first = rows.groupby("battery")["cycle"].transform("min").eq(rows["cycle"])
    if (rows["soc_prev"].isna() != first).any():
        problems.append("rows.soc_prev: nulls other than the first valid cycle of each cell")
    if rows.loc[rows["in_window"], ["soc", *FEATURE_COLUMNS]].isna().any().any():
        problems.append("rows: nulls inside the modelling window")
    if problems:
        raise ValueError("; ".join(problems))


FILES = {
    "rows": "discharge_rows.parquet",
    "cycles": "discharge_cycles.parquet",
    "charges": "charge_cycles.parquet",
    "events": "qc_events.parquet",
    "records": "record_anomalies.parquet",
    "inventory": "record_inventory.parquet",
}


def write(tables: Tables, layout: paths.Layout) -> list[Path]:
    """Write every table to ``layout.processed`` as Parquet; returns the paths."""
    layout.processed.mkdir(parents=True, exist_ok=True)
    out = []
    for field, name in FILES.items():
        path = layout.processed / name
        getattr(tables, field).to_parquet(path, index=False)
        out.append(path)
    return out


def load_rows(root: Path = paths.ROOT, in_window_only: bool = True) -> pd.DataFrame:
    """The row table written by ``write``; by default only the modelling window."""
    rows = pd.read_parquet(paths.Layout(Path(root)).processed / FILES["rows"])
    if not in_window_only:
        return rows
    return rows.loc[rows["in_window"].to_numpy(dtype=bool)].reset_index(drop=True)


def load_cycles(root: Path = paths.ROOT) -> pd.DataFrame:
    return pd.read_parquet(paths.Layout(Path(root)).processed / FILES["cycles"])


def data_dictionary() -> pd.DataFrame:
    """Every column of the row and cycle tables with dtype, unit, role and null rule."""
    return pd.DataFrame(
        [
            {
                "table": table,
                "column": name,
                "dtype": col.dtype,
                "unit": col.unit,
                "role": col.role,
                "null_when": col.nullable or "",
                "description": col.description,
            }
            for table, schema in (
                ("discharge_rows", ROW_SCHEMA),
                ("discharge_cycles", CYCLE_SCHEMA),
            )
            for name, col in schema.items()
        ]
    )
