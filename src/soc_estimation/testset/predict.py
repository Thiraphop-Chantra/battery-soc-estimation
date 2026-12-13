"""``soc-pipeline predict``: every model's SOC for a new .mat file in the deliverable's layout (S3).

``predict_mat`` reads one battery file the way S1 read data/raw: ``build_tables`` on a temporary
folder that holds only a link to the file, in memory (nothing is written to data/processed). It
keeps the in-window rows of the cycles that passed every quality rule and predicts them with
every frozen estimator of the main scheme (its primary seed), one cycle at a time as the test
stage does, plus coulomb counting. Cycles of B0005 and B0007 keep their role in the split by
cell and cycle number (pool, buffer, test; every other cell is ``new``), and test cycles are
withheld until the test set has been opened (``results/test/opening.json``), so this command
cannot read the test set early.

The workbook has the deliverable's sheets: README, Predictions with the same columns, Metrics
with the same columns after a leading ``split_role`` (point values only: the intervals leave out
one test block at a time, which one file does not provide), and Quality, one row per discharge
cycle: why a cycle was not predicted, its rows past the 2.7 V cutoff, the voltage at the end of
its load and the predicted rows whose inputs leave the range of the training rows. The workbook
is read back and compared with what was written.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation import paths, toolenv
from soc_estimation.data.label import V_CUT
from soc_estimation.data.quality import DEFAULT_QC, sequence_checks
from soc_estimation.data.split import Split, load_split
from soc_estimation.data.tables import Tables, _battery_tables, build_tables, validate
from soc_estimation.evaluation.metrics import summarize, unit_stats
from soc_estimation.models import infer
from soc_estimation.models.data import load_pool
from soc_estimation.models.features import SIGNALS, since_load
from soc_estimation.models.reference import cc_prev
from soc_estimation.testset import rows as test_rows
from soc_estimation.testset import seal
from soc_estimation.testset.workbook import (
    DECIMALS,
    INPUTS_TEXT,
    REFERENCE,
    Book,
    Facts,
    Row,
    column_rows,
    compare_book,
    describe,
    metrics_table,
    prediction_columns,
    predictions_table,
    recompute_text,
    tie_text,
    write_book,
)

log = logging.getLogger("soc_estimation.testset")

ROLES = ("pool", "buffer", "test", "new")
WITHHELD_UNOPENED = "withheld: a test cycle, and the test set has not been opened"
WITHHELD_UNSCORED = "withheld: a test cycle, but not the data this root's opening scored"
WITHHELD_DATA = "withheld: the data of test cycle {battery} {cycle}"
EXCLUDED = "excluded by the quality rules"
QUALITY_COLUMNS = (
    ("battery", "battery"),
    ("cycle", "cycle"),
    ("split_role", "split_role"),
    ("predicted", "predicted"),
    ("reason", "reason"),
    ("note", "note"),
    ("rows", "n_rows"),
    ("rows_in_window", "n_window"),
    (f"rows_past_{V_CUT:g}V", "n_beyond"),
    ("rows_outside_training_range", "n_outside"),
    ("v_end_of_load_V", "v_end_load"),
    ("current_mean_A", "current_mean_a"),
    ("ambient_C", "ambient_c"),
    ("temperature_max_C", "t_max_c"),
    ("capacity_Ah", "capacity_ah"),
)
UNITS = {"voltage_v": "V", "temperature_c": "°C"}
# what the quality pass measured in a cycle; blank for a withheld test cycle
MEASURED = tuple(c for _, c in QUALITY_COLUMNS[6:])
BATTERY = "cell name, from the battery variable of the .mat file"
# one file has no test blocks to leave out, so the interval columns stay empty
NO_INTERVAL = {
    f"{k}_{side}": np.nan
    for k in ("rmse", "mae", "bias", "r2", "rmse_cycle")
    for side in ("lo", "hi")
}


class PredictError(ValueError):
    """The file holds nothing the models can be scored on."""


@dataclass(frozen=True)
class HeldOutData:
    """What identifies the test set's data: every test cycle's data hash in the project's
    processed tables, and the hashes this root's opening scored (none before it)."""

    real: dict[str, tuple[str, int]]  # data hash -> (cell, cycle) of a test cycle
    scored: frozenset[str]
    opened: bool


def held_out_data(split: Split, layout: paths.Layout, reference: Path) -> HeldOutData:
    """The test cycles' data hashes from ``reference`` (the project; the root when the
    project has no processed tables) and those the root's own opening scored."""
    source = reference if test_rows.has_cycle_facts(reference) else layout.root
    real = test_rows.held_out_facts(split, "main", source, ("data_hash",))
    opened = (layout.results_test / seal.OPENING).exists()
    scored: frozenset[str] = frozenset()
    if opened:
        mine = test_rows.held_out_facts(split, "main", layout.root, ("data_hash",))
        scored = frozenset(mine["data_hash"].astype(str))
    triples = zip(real["battery"], real["cycle"], real["data_hash"], strict=True)
    return HeldOutData({str(h): (str(b), int(c)) for b, c, h in triples}, scored, opened)


def output_name(battery: str, mat: Path) -> str:
    """``Prediction_result_<cell>.xlsx``, with the file's name too when it is not the cell's."""
    stem = Path(mat).stem
    tail = battery if stem == battery else f"{battery}_{stem}"
    return f"Prediction_result_{tail}.xlsx"


@dataclass(frozen=True)
class Predicted:
    battery: str
    frame: pd.DataFrame  # predicted rows: identifiers, inputs, reference SOC, raw predictions
    quality: pd.DataFrame  # one row per discharge cycle of the file
    estimators: list[str]  # the test plan's main-scheme estimators, coulomb counting included
    ranges: dict[str, tuple[float, float]]  # training range of each input signal


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _reasons(cycles: pd.DataFrame) -> str:
    pairs = zip(cycles["cycle"], cycles["reason"], strict=True)
    return "; ".join(f"cycle {int(c)}: {r}" for c, r in pairs)


def read_file(mat: Path, scratch: Path) -> Tables:
    """S1's tables of one file, built in a temporary folder that holds only a link to it."""
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="read-") as tmp:
        folder = Path(tmp)
        link = folder / f"{mat.stem}.mat"
        link.symlink_to(mat.resolve())
        try:
            _, _, _, records, *_ = _battery_tables(link, DEFAULT_QC)
        except Exception as error:
            raise PredictError(f"{mat}: not a NASA battery file ({error})") from error
        if not records:
            raise PredictError(f"{mat}: the file holds no discharge record")
        # build_tables needs a valid cycle (the series rules and the rows fail without one)
        facts = pd.DataFrame(records)
        if facts["valid"].to_numpy(dtype=bool).any():
            facts = sequence_checks(facts, DEFAULT_QC)
        if not facts["valid"].to_numpy(dtype=bool).any():
            raise PredictError(
                f"{mat}: no discharge cycle passed the quality rules ({_reasons(facts)})"
            )
        try:
            tables = build_tables(folder)
            validate(tables)
        except Exception as error:
            raise PredictError(f"{mat}: S1's tables could not be built ({error})") from error
    return tables


def _roles(cycles: pd.DataFrame, split: Split) -> tuple[np.ndarray, np.ndarray]:
    """Main-scheme role and test block of each cycle, by cell and cycle number."""
    info = split.cycles.set_index(["battery", "cycle"])
    keys = pd.MultiIndex.from_arrays(
        [cycles["battery"].astype(str), cycles["cycle"].astype(int)], names=["battery", "cycle"]
    )
    role = info["main_role"].reindex(keys).astype(object).to_numpy()
    block = info["test_block"].reindex(keys).astype(object).to_numpy()
    role = np.where(pd.isna(role), "new", role)
    block = np.array([None if pd.isna(b) else str(b) for b in block], dtype=object)
    return role.astype(str), block


def training_range(split: Split, root: Path) -> dict[str, tuple[float, float]]:
    """Lowest and highest value of each input signal over the main scheme's training rows."""
    pool = load_pool(split, "main", root).rows
    values = {s: pool[s].to_numpy(dtype=float) for s in SIGNALS}
    return {s: (float(x.min()), float(x.max())) for s, x in values.items()}


def _note(valid: bool, predicted: bool, named_test: bool, data: tuple | None, opened: bool):
    if not valid:
        return EXCLUDED
    if predicted:
        return None
    if not named_test and data is not None:
        return WITHHELD_DATA.format(battery=data[0], cycle=data[1])
    return WITHHELD_UNSCORED if opened else WITHHELD_UNOPENED


def predict_tables(tables: Tables, layout: paths.Layout, held: HeldOutData) -> Predicted:
    """Every main-scheme estimator's raw SOC on the predictable rows, and one row per cycle.

    A cycle is test data when its cell and number are a test cycle's, or its data are; it is
    predicted only when the root's opening scored exactly these data."""
    split = load_split(layout.root)
    plan = _json(layout.results_models / "test_plan.json")
    cycles = tables.cycles.copy()
    battery = str(cycles["battery"].iloc[0])
    role, block = _roles(cycles, split)
    valid = cycles["valid"].to_numpy(dtype=bool)
    hashes = cycles["data_hash"].astype(str).tolist()
    data = [held.real.get(h) for h in hashes]
    named = role == "test"
    is_test = named | np.array([d is not None for d in data], dtype=bool)
    released = np.array([h in held.scored for h in hashes], dtype=bool)
    predicted = valid & (~is_test | released)
    cycles["split_role"] = np.where(is_test, "test", role)
    cycles["predicted"] = predicted
    cycles["note"] = [
        _note(bool(v), bool(p), bool(n), d, held.opened)
        for v, p, n, d in zip(valid, predicted, named, data, strict=True)
    ]
    if not predicted.any():
        raise PredictError(
            f"{battery}: every usable cycle is test data that the test set's opening in this "
            "root has not scored"
        )
    keep = set(zip(cycles.loc[predicted, "battery"], cycles.loc[predicted, "cycle"], strict=True))
    rows = tables.rows
    pairs = pd.MultiIndex.from_arrays([rows["battery"].astype(str), rows["cycle"].astype(int)])
    mask = rows["in_window"].to_numpy(dtype=bool) & np.asarray(pairs.isin(sorted(keep)))
    rows = rows.loc[mask].sort_values(by=["battery", "cycle", "sample"], ignore_index=True)

    estimators = infer.load_estimators(layout, "main")
    names = list(plan["estimators"]["main"])
    if sorted([*estimators, "cc_prev"]) != sorted(names):
        raise ValueError("main: the frozen estimators differ from the test plan")
    index = cycles.set_index(["battery", "cycle"])
    row_keys = pd.MultiIndex.from_arrays([rows["battery"].astype(str), rows["cycle"].astype(int)])
    frame = pd.DataFrame(
        {
            "battery": rows["battery"].astype(str).to_numpy(),
            "cycle": rows["cycle"].to_numpy(dtype=np.int64),
            "sample": rows["sample"].to_numpy(dtype=np.int64),
            "block": pd.Series(block, index=index.index).reindex(row_keys).to_numpy(),
            "split_role": index["split_role"].reindex(row_keys).to_numpy(),
            "time_s": rows["time_s"].to_numpy(dtype=float),
            "since_load_s": since_load(rows),
            "voltage_v": rows["voltage_v"].to_numpy(dtype=float),
            "current_a": rows["current_a"].to_numpy(dtype=float),
            "temperature_c": rows["temperature_c"].to_numpy(dtype=float),
            "soc_true": 100.0 * rows["soc"].to_numpy(dtype=float),
        }
    )
    for name, models in estimators.items():
        _, model, entry = models[0]
        frame[name] = infer.predict_by_cycle(model, entry, rows)
    frame["cc_prev"] = cc_prev(rows)

    ranges = training_range(split, layout.root)
    outside = np.zeros(len(rows), dtype=bool)
    for signal, (lo, hi) in ranges.items():
        x = rows[signal].to_numpy(dtype=float)
        outside |= (x < lo) | (x > hi)
    counts = {
        (str(rows["battery"].iat[a]), int(rows["cycle"].iat[a])): int(outside[a:z].sum())
        for a, z in infer.cycle_bounds(rows)
    }
    keys = zip(cycles["battery"].astype(str), cycles["cycle"].astype(int), strict=True)
    cycles["n_outside"] = [counts.get(key) for key in keys]
    cycles.loc[valid & ~predicted, list(MEASURED)] = np.nan  # nothing of a test cycle shows
    return Predicted(battery, frame, cycles, names, ranges)


def metrics_frame(result: Predicted) -> pd.DataFrame:
    """Point metrics of every estimator on all predicted rows and on each split role."""
    frame = result.frame
    present = [r for r in ROLES if (frame["split_role"] == r).any()]
    groups = ["all", *present] if len(present) > 1 else present
    out = []
    for group in groups:
        mask = (frame["split_role"] == group).to_numpy() | (group == "all")
        sub = frame.loc[mask].reset_index(drop=True)
        stats_frame = sub.assign(stratum=sub["split_role"])
        blocks = sub["block"].dropna().unique()
        for name in result.estimators:
            err = np.clip(sub[name].to_numpy(dtype=float), 0.0, 100.0) - sub["soc_true"].to_numpy()
            m = summarize(unit_stats(stats_frame, err))
            out.append(
                {
                    "split_role": group,
                    "scheme": "main",
                    "estimator": name,
                    **m,
                    "p95_abs": float(np.percentile(np.abs(err), 95)),
                    "n_chunks": len(blocks),
                    **NO_INTERVAL,
                }
            )
    return pd.DataFrame(out)


def _cell(value: object) -> object:
    """A sheet value: missing (None, NA, NaN) becomes an empty cell."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return None
    return value


def quality_table(result: Predicted) -> tuple[list[str], list[Row]]:
    header = [h for h, _ in QUALITY_COLUMNS]
    body: list[Row] = [
        [_cell(row[c]) for _, c in QUALITY_COLUMNS]
        for row in result.quality.sort_values(by="cycle").to_dict("records")
    ]
    return header, body


WHAT = (
    "State of charge (SOC) of cell {battery} for every row of {file} from load-on to the first "
    "sample below {v_cut:g} V, estimated by every frozen model of the main scheme (most from "
    "measured voltage and temperature alone, see Predictions), with the reference SOC from the "
    "file's own measured current, the metrics and what every column means."
)
ROWS_TEXT = (
    "{n_rows} rows of {n_cycles} discharge cycles. Cycles excluded by the quality rules, cycles "
    "that never fall below {v_cut:g} V and the rows past the first sample below {v_cut:g} V are "
    "not predicted; sheet Quality lists every discharge cycle of the file and why."
)
ROLES_TEXT = (
    "Cycles of {cells} keep their role in the split by cell and cycle number: pool (the models "
    "were trained on it, so its errors are optimistic), buffer (never used, next to a test block) "
    "and test. Test data, recognised by cell and number or by the data themselves, are predicted "
    "only when the test set's opening in this project scored exactly these data. Every other cell "
    "is new. Sheet Metrics scores each role apart."
)
PREDICTIONS_TEXT = (
    "Every model's SOC is clipped to [0, 100] % SOC, as the metrics score it. Numbers are stored "
    "to {decimals} decimal places. " + INPUTS_TEXT
)
CAVEAT_TEXT = (
    "The models learned from {cells}, discharged from full charge at a constant {load:g} A in a "
    "{ambient:g} °C room; for another cell, load or temperature the predictions are extrapolations "
    "(sheet Quality counts the predicted rows whose voltage or temperature leaves the training "
    "range)."
)
METRICS_TEXT = (
    "One row per group of rows (all predicted rows when there are several roles, then each split "
    "role) and estimator, with the deliverable's columns: RMSE, MAE, bias, R², the RMSE averaged "
    "per cycle, the largest and the 95th-percentile absolute error, and the main scheme's "
    "validation RMSE. The 95 % interval columns are empty: the intervals leave out one test block "
    "at a time, which a single file does not provide."
)
QUALITY_TEXT = (
    "One row per discharge cycle of the file: its split role, whether it was predicted and why "
    "not, its rows, the rows in the modelling window and past the {v_cut:g} V cutoff, the voltage "
    "at the end of the load (the file's own cutoff), the mean load current, the ambient and "
    "highest temperature, the charge to {v_cut:g} V, and the predicted rows whose voltage or "
    "temperature lies outside the main scheme's training rows ({ranges})."
)
PROVENANCE_TEXT = (
    "Written by `uv run soc-pipeline predict` from {file} (SHA-256 {file_sha}) with the frozen "
    "registry SHA-256 {sha}; the test set was {state} when it was written."
)


def _readme(
    result: Predicted,
    columns: list[tuple[str, str]],
    header: list[str],
    layout: paths.Layout,
    mat: Path,
    facts: Facts,
    opened: bool,
) -> list[Row]:
    primary = _json(layout.results_models / "primary.json")
    best = primary["primary"]
    name, model, _, _ = describe(best, facts.inputs)
    tie = tie_text(primary)
    chosen = (
        f"Column {name}_PRIMARY. Chosen before the test set was opened, on validation only: "
        f"{primary['rule']}.{tie}"
    )
    n_rows = len(result.frame)
    n_cycles = int(result.frame.groupby(["battery", "cycle"]).ngroups)
    ranges = ", ".join(
        f"{s.split('_')[0]} {lo:.4g}–{hi:.4g} {UNITS[s]}" for s, (lo, hi) in result.ranges.items()
    )
    file_sha = hashlib.sha256(mat.read_bytes()).hexdigest()
    dictionary = [
        [row[0], row[1], BATTERY] if row and row[0] == "battery" else row
        for row in column_rows(columns, facts.inputs, facts)
    ]
    cells = " and ".join(facts.cells)
    v_cut = facts.v_cut
    return [
        [f"Predicted state of charge: {mat.name} (cell {result.battery})"],
        ["What this file is", "", WHAT.format(battery=result.battery, file=mat.name, v_cut=v_cut)],
        ["Primary model", f"{model} ({best})", chosen],
        ["Rows", "", ROWS_TEXT.format(n_rows=n_rows, n_cycles=n_cycles, v_cut=v_cut)],
        ["Split roles", "", ROLES_TEXT.format(cells=cells)],
        ["Reference SOC", "% SOC", REFERENCE.format(v_cut=v_cut, load=facts.load_a)],
        ["Predictions", "% SOC", PREDICTIONS_TEXT.format(decimals=DECIMALS)],
        [
            "Caveat",
            "",
            CAVEAT_TEXT.format(cells=cells, load=facts.load_a, ambient=facts.ambient_c),
        ],
        [],
        *dictionary,
        [],
        ["Sheet Metrics", "", METRICS_TEXT],
        ["Sheet Quality", "", QUALITY_TEXT.format(ranges=ranges, v_cut=v_cut)],
        ["Recompute an RMSE", "", recompute_text(header, n_rows)],
        [
            "Provenance",
            "",
            PROVENANCE_TEXT.format(
                file=mat.name,
                file_sha=file_sha,
                sha=seal.registry_sha(layout),
                state="open" if opened else "not yet opened",
            ),
        ],
    ]


def build_book(result: Predicted, layout: paths.Layout, mat: Path, opened: bool) -> Book:
    primary = _json(layout.results_models / "primary.json")["primary"]
    facts = Facts.load(layout)
    columns = prediction_columns(result.estimators, primary)
    validation = pd.read_csv(layout.results_selection / "metrics.csv", float_precision="round_trip")
    metrics = metrics_frame(result)
    header, body = metrics_table(metrics, validation, facts.inputs)
    predictions = predictions_table(result.frame, columns)
    book = Book(readme=_readme(result, columns, predictions[0], layout, mat, facts, opened))
    book.tables["Predictions"] = predictions
    book.tables["Metrics"] = (
        ["split_role", *header],
        [[g, *row] for g, row in zip(metrics["split_role"], body, strict=True)],
    )
    book.tables["Quality"] = quality_table(result)
    book.widths["Predictions"] = [9, 7, 10, 8, 10, 12, 10, 10, 12, 14] + [18] * len(columns)
    book.widths["Metrics"] = [10, 8, 12, 16, 40, 40] + [12] * (len(header) - 5)
    book.widths["Quality"] = [9, 7, 10, 10, 22, 40] + [14] * (len(QUALITY_COLUMNS) - 6)
    return book


def predict_mat(
    mat: Path, out: Path | None = None, root: Path = paths.ROOT, reference: Path = paths.ROOT
) -> Path:
    """Predict one NASA-format file and write ``Prediction_result_<cell>.xlsx`` into ``out``
    (default: scratch/predict under ``root``, the project whose frozen models are used).
    ``reference`` is the project whose processed tables identify the real test cycles."""
    toolenv.bootstrap()
    layout = paths.Layout(Path(root))
    mat = Path(mat)
    if not mat.is_file():
        raise PredictError(f"{mat}: no such file")
    scratch = layout.root / "scratch" / "predict"
    tables = read_file(mat, scratch)
    held = held_out_data(load_split(layout.root), layout, Path(reference))
    result = predict_tables(tables, layout, held)
    book = build_book(result, layout, mat, held.opened)
    folder = Path(out) if out is not None else scratch
    path = write_book(book, folder / output_name(result.battery, mat))
    problems = compare_book(path, book)
    if problems:
        raise RuntimeError(f"{path} does not read back as written: {problems[:5]}")
    log.info(
        "%s: %d rows of %d cycles predicted -> %s",
        mat.name,
        len(result.frame),
        int(result.quality["predicted"].to_numpy(dtype=bool).sum()),
        path,
    )
    return path
