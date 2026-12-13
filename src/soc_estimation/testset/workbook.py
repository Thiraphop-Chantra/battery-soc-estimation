"""The test-set workbook (S3): every test row with every model's SOC, the metrics, the meaning.

``write_test_workbook`` builds ``deliverables/Prediction_result.xlsx``
from the files the test stage wrote and nothing else:

- ``README``: what the file is, the primary model and the rule that chose it before the test set
  was opened, the test set, the reference SOC, every column with its unit, every model, caveats,
  and where each number comes from (with the registry hash of the opening).
- ``Predictions``: the 21,190 rows of the main scheme's test set: identifiers, the inputs, the
  reference SOC, then the primary model's SOC (marked ``_PRIMARY``) and every other model's,
  clipped to [0, 100] % as the metrics score them, at full precision.
- ``Metrics``: test metrics with 95 % intervals for every scheme and estimator, with the
  validation RMSE beside them; ``Supplementary``: the temporal and cross-cell schemes against
  the main scheme's models on the same rows.

The workbook holds values only: the intervals cannot be Excel formulas, and no spreadsheet engine
is installed here to recalculate formulas before shipping; the README says how to recompute an
RMSE in Excel. Fonts are Arial. The document times are fixed and the zip is rewritten with fixed
entry times, so the same results give the same bytes. ``verify_workbook`` reads the file back
and lists every difference from the result files. ``write_book`` is shared with the new-file
command (``predict``), which writes the same layout.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from soc_estimation import paths
from soc_estimation.data.label import V_CUT
from soc_estimation.data.split import load_split
from soc_estimation.models.data import load_pool_cycles

NAME = "Prediction_result.xlsx"
AUTHOR = "Thiraphop Chantra"
SHEETS = ("README", "Predictions", "Metrics", "Supplementary")
FIXED_TIME = datetime(2026, 1, 1)
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
# openpyxl writes numbers with 16 significant digits ("%.16g"), one short of what every float64
# needs to come back unchanged; values rounded to 10 decimal places are written and read exactly
DECIMALS = 10
MODIFIED = re.compile(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)")
FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=13, bold=True)

MODEL = {"LR": "LR", "SVR": "SVR", "ANN": "ANN", "LSTM": "LSTM"}
SHORT = {
    "inst": "now",
    "hist": "features",
    "hist+q": "features_plus_charge",
    "grid": "window",
}
ROLE = {
    "inst": "baseline without history",
    "hist": "main result",
    "hist+q": "sensitivity check, not a main result (it counts charge from load-on)",
    "grid": "main result",
}
ID_COLUMNS = (
    ("battery", "", "cell ({cells})"),
    ("cycle", "", "discharge cycle number of the cell, from 1"),
    ("test_block", "", "test block: {blocks}"),
    ("sample", "", "row number in the cleaned discharge record, from 0"),
    ("time_s", "s", "time since the start of the discharge record"),
    (
        "time_since_load_s",
        "s",
        "time since load-on (not a model input; the charge-counting columns integrate the "
        "current over it)",
    ),
    ("voltage_V", "V", "measured cell voltage (model input)"),
    (
        "current_A",
        "A",
        "measured current, negative while discharging (used only by the charge-counting columns: "
        "SOC_pred_*_features_plus_charge and SOC_coulomb_counting)",
    ),
    ("temperature_C", "°C", "measured cell temperature (model input)"),
    ("SOC_reference_pct", "% SOC", "reference SOC from the measured current (definition below)"),
)
SOURCE = {
    "time_s": "time_s",
    "time_since_load_s": "since_load_s",
    "voltage_V": "voltage_v",
    "current_A": "current_a",
    "temperature_C": "temperature_c",
    "SOC_reference_pct": "soc_true",
    "test_block": "block",
}
METRIC_COLUMNS = (
    ("RMSE", "rmse"),
    ("RMSE_lo95", "rmse_lo"),
    ("RMSE_hi95", "rmse_hi"),
    ("MAE", "mae"),
    ("MAE_lo95", "mae_lo"),
    ("MAE_hi95", "mae_hi"),
    ("bias", "bias"),
    ("bias_lo95", "bias_lo"),
    ("bias_hi95", "bias_hi"),
    ("R2", "r2"),
    ("R2_lo95", "r2_lo"),
    ("R2_hi95", "r2_hi"),
    ("cycle_RMSE", "rmse_cycle"),
    ("cycle_RMSE_lo95", "rmse_cycle_lo"),
    ("cycle_RMSE_hi95", "rmse_cycle_hi"),
    ("max_abs_error", "max_abs"),
    ("p95_abs_error", "p95_abs"),
    ("rows", "n_rows"),
    ("cycles", "n_cycles"),
    ("test_blocks", "n_chunks"),
)
SUPPLEMENTARY_COLUMNS = (
    ("scheme", "scheme"),
    ("rows_compared", "subset"),
    ("estimator", "estimator"),
    ("rows", "rows"),
    ("test_blocks", "blocks"),
    ("RMSE_scheme", "rmse_scheme"),
    ("RMSE_scheme_lo95", "rmse_lo_scheme"),
    ("RMSE_scheme_hi95", "rmse_hi_scheme"),
    ("RMSE_main", "rmse_main"),
    ("RMSE_main_lo95", "rmse_lo_main"),
    ("RMSE_main_hi95", "rmse_hi_main"),
    ("difference", "d_rmse"),
    ("difference_lo95", "d_rmse_lo"),
    ("difference_hi95", "d_rmse_hi"),
    ("hyperparameters_from", "hyperparameters"),
)


def _minutes(seconds: Sequence[float]) -> str:
    """[75, 150, 300, 600] -> '1.25, 2.5, 5 and 10'."""
    parts = [f"{s / 60:g}" for s in seconds]
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _article(number: str) -> str:
    """'an' before a number read with a vowel sound (8, 11, 18, 80-89, …), else 'a'."""
    whole = number.split(".")[0]
    return "an" if whole.startswith("8") or whole in ("11", "18") else "a"


def input_texts(feature_spec: dict) -> dict[str, tuple[str, str]]:
    """(column suffix, inputs) of each feature set, with the numbers of the feature spec."""
    window = float(feature_spec["windows_s"]["main"])
    step = float(feature_spec["grid_step_s"])
    ladder = [float(s) for s in feature_spec["ladder_s"] if float(s) <= window]
    steps = int(round(window / step)) + 1
    grid = f"{step:g}"
    return {
        "inst": (SHORT["inst"], "V, T at the moment (no history)"),
        "hist": (
            SHORT["hist"],
            f"V, T now and their changes over the last {_minutes(ladder)} min",
        ),
        "hist+q": (
            SHORT["hist+q"],
            "the history features plus the charge drawn since load-on (from the current)",
        ),
        "grid": (
            SHORT["grid"],
            f"V, T on {_article(grid)} {grid} s grid over the last {window / 60:g} min "
            f"({steps} steps)",
        ),
    }


def column_header(name: str) -> str:
    """Header of an estimator's prediction column, such as ``SOC_pred_LSTM_window``."""
    if name == "cc_prev":
        return "SOC_coulomb_counting"
    fs, model = name.split("/")
    model = "MLP" if fs == "grid" and model == "ANN" else MODEL.get(model, model)
    return f"SOC_pred_{model}_{SHORT[fs]}"


def describe(name: str, inputs: Mapping[str, tuple[str, str]]) -> tuple[str, str, str, str]:
    """(column header, model, inputs, role) of an estimator key such as ``grid/LSTM``."""
    if name == "cc_prev":
        return (
            column_header(name),
            "coulomb counting",
            "measured current and the previous cycle's capacity",
            "reference, not machine learning",
        )
    fs, model = name.split("/")
    role = ROLE[fs]
    if fs == "grid" and model == "ANN":
        model, role = "MLP", "control for the LSTM (same window, no recurrence)"
    return column_header(name), MODEL.get(model, model), inputs[fs][1], role


Row = Sequence[object]
Cell = str | float | int | bool | None


@dataclass
class Book:
    readme: list[Row]
    tables: dict[str, tuple[list[str], list[Row]]] = field(default_factory=dict)
    widths: dict[str, Sequence[float]] = field(default_factory=dict)


def _plain(value: object) -> Cell:
    """Cell value: Python scalars, and no NaN (a missing interval is an empty cell)."""
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating | float):
        number = float(value)
        return None if math.isnan(number) else round(number, DECIMALS)
    if isinstance(value, np.bool_ | bool):
        return bool(value)
    if isinstance(value, int):
        return value
    return str(value)


def normalize_zip(path: Path) -> None:
    """Rewrite the xlsx zip with fixed entry times, the same order and a fixed modification time
    in the document properties (openpyxl stamps the time of saving), so bytes follow content."""
    data = path.read_bytes()
    stamp = FIXED_TIME.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            content = src.read(info.filename)
            if info.filename == "docProps/core.xml":
                content = MODIFIED.sub(rb"\g<1>" + stamp + rb"\g<2>", content)
            fixed = zipfile.ZipInfo(info.filename, date_time=ZIP_TIME)
            fixed.compress_type = zipfile.ZIP_DEFLATED
            fixed.external_attr = 0o600 << 16
            dst.writestr(fixed, content)
    path.write_bytes(out.getvalue())


def write_book(book: Book, path: Path) -> Path:
    """Write the README and the tables with openpyxl in write-only mode, then fix the zip."""
    wb = openpyxl.Workbook(write_only=True)
    wb.properties.creator = f"soc-estimation ({AUTHOR})"
    wb.properties.created = FIXED_TIME
    wb.properties.modified = FIXED_TIME
    ws = wb.create_sheet("README")
    for i, width in enumerate(book.widths.get("README", [34, 22, 90])):
        ws.column_dimensions[get_column_letter(i + 1)].width = width
    for k, row in enumerate(book.readme):
        cells = []
        for j, value in enumerate(row):
            cell = WriteOnlyCell(ws, value=_plain(value))
            cell.font = TITLE if k == 0 else (BOLD if j == 0 and len(row) > 1 else FONT)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cells.append(cell)
        ws.append(cells)
    for name, (header, body) in book.tables.items():
        ws = wb.create_sheet(name)
        ws.freeze_panes = "A2"
        for i, width in enumerate(book.widths.get(name, [16] * len(header))):
            ws.column_dimensions[get_column_letter(i + 1)].width = width
        head = []
        for value in header:
            cell = WriteOnlyCell(ws, value=value)
            cell.font = BOLD
            head.append(cell)
        ws.append(head)
        for row in body:
            cells = []
            for value in row:
                cell = WriteOnlyCell(ws, value=_plain(value))
                cell.font = FONT
                cells.append(cell)
            ws.append(cells)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    normalize_zip(path)
    return path


# --- the test workbook ---------------------------------------------------------------------


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Facts:
    """The numbers the README quotes, read from the result files and the label definition, never
    typed: inputs (feature spec), test blocks, buffer and cycle counts (split), the training
    data's load and room temperature (pool cycle facts), the cutoff (D11), interval rules."""

    inputs: dict[str, tuple[str, str]]
    blocks: dict[str, list[int]]
    cells: list[str]
    buffer: int
    test_per_cell: int
    pool_per_cell: int
    temporal_end: int
    v_cut: float
    load_a: float
    ambient_c: float
    min_blocks: int

    @classmethod
    def load(cls, layout: paths.Layout) -> Facts:
        split = load_split(layout.root)
        spec = split.spec
        cells = [str(c) for c in spec["batteries"]]
        first = split.cycles.loc[split.cycles["battery"].astype(str) == cells[0], "main_role"]
        facts = load_pool_cycles(split, "main", layout.root, ("current_mean_a", "ambient_c"))
        eval_cfg = _json(layout.results_validation / "eval_config.json")
        temporal = spec["schemes"]["temporal"]["final_train_cycles"]
        return cls(
            inputs=input_texts(_json(layout.results_features / "feature_spec.json")),
            blocks={str(k): [int(a), int(b)] for k, (a, b) in spec["test_blocks"].items()},
            cells=cells,
            buffer=int(spec["rule"]["buffer"]),
            test_per_cell=int((first == "test").sum()),
            pool_per_cell=int((first == "pool").sum()),
            temporal_end=max(int(b) for _, b in temporal),
            v_cut=float(V_CUT),
            load_a=round(float(np.median(np.abs(facts["current_mean_a"].to_numpy(float)))), 1),
            ambient_c=round(float(np.median(facts["ambient_c"].to_numpy(float))), 1),
            min_blocks=int(eval_cfg["config"]["min_clusters"]),
        )

    def block_text(self, cycles: bool = True) -> str:
        """'T1 cycles 17–26, T2 cycles 59–68, …' (or 'T1 17–26, …')."""
        word = "cycles " if cycles else ""
        return ", ".join(f"{b} {word}{a}–{z}" for b, (a, z) in self.blocks.items())

    def cell_text(self) -> str:
        both = "both cells" if len(self.cells) == 2 else f"all {len(self.cells)} cells"
        return both


def prediction_columns(estimators: list[str], primary: str) -> list[tuple[str, str]]:
    """(header, estimator) of the prediction columns: the primary first, then the plan's order."""
    order = [primary, *[n for n in estimators if n != primary]]
    out = []
    for name in order:
        header = column_header(name)
        out.append((f"{header}_PRIMARY" if name == primary else header, name))
    return out


def predictions_table(
    pred: pd.DataFrame, columns: list[tuple[str, str]]
) -> tuple[list[str], list[Row]]:
    header = [c for c, _, _ in ID_COLUMNS] + [h for h, _ in columns]
    data = {c: pred[SOURCE.get(c, c)].to_numpy() for c, _, _ in ID_COLUMNS}
    for h, name in columns:
        data[h] = np.clip(pred[name].to_numpy(dtype=float), 0.0, 100.0)
    arrays = [data[h] for h in header]
    body: list[Row] = [list(row) for row in zip(*arrays, strict=True)]
    return header, body


def metrics_table(
    metrics: pd.DataFrame, validation: pd.DataFrame, inputs: Mapping[str, tuple[str, str]]
) -> tuple[list[str], list[Row]]:
    val = validation.set_index(["scheme", "estimator"])["rmse"]
    header = [
        "scheme",
        "estimator",
        "model",
        "inputs",
        "role",
        *[h for h, _ in METRIC_COLUMNS],
        "validation_RMSE",
    ]
    body: list[Row] = []
    for row in metrics.to_dict("records"):
        _, model, used, role = describe(str(row["estimator"]), inputs)
        scheme = str(row["scheme"])
        if scheme != "main":
            role = f"supplementary: the same estimator in the {scheme} scheme"
        key = (row["scheme"], row["estimator"])
        body.append(
            [
                row["scheme"],
                row["estimator"],
                model,
                used,
                role,
                *[row[c] for _, c in METRIC_COLUMNS],
                float(val.loc[key]) if key in val.index else None,
            ]
        )
    return header, body


def supplementary_table(schemes: pd.DataFrame) -> tuple[list[str], list[Row]]:
    header = [h for h, _ in SUPPLEMENTARY_COLUMNS]
    body: list[Row] = [
        [row[c] for _, c in SUPPLEMENTARY_COLUMNS] for row in schemes.to_dict("records")
    ]
    return header, body


WHAT = (
    "State of charge (SOC) of the cells {cells} for every row of the test set, "
    "estimated by every model (most from measured voltage and temperature alone, see "
    "Predictions), with the reference SOC, the metrics and what every column means."
)
TEST_SET = (
    "{blocks}, in {both}: {n_test} discharge cycles per cell, every row from load-on to the first "
    "sample below {v_cut:g} V ({n_estimators} estimators scored on each row). The {buffer} buffer "
    "cycles on each side of every block never trained, tuned or scored a model (coulomb counting "
    "reads the capacity of the cycle before, a buffer cycle for the first cycle of a block); the "
    "models were trained and tuned only on the other {n_pool} cycles of each cell."
)
REFERENCE = (
    "SOC_reference_pct = 100 × (1 − Q / C_k), where Q is the charge drawn since the start of the "
    "discharge, integrated (trapezoid rule) from the measured current, and C_k is the charge "
    "drawn up to the first loaded sample below {v_cut:g} V in that cycle: 100 % at full charge, "
    "0 % at {v_cut:g} V under the {load:g} A load."
)
INPUTS_TEXT = (
    "LR, SVR, ANN, MLP and LSTM see measured voltage and temperature only (now, as history "
    "features or as the raw window); the sensitivity models (_features_plus_charge) also see the "
    "charge drawn since load-on, integrated from the measured current, and coulomb counting uses "
    "the measured current and the previous cycle's capacity. No model is given time as an input, "
    "but in the first 10 minutes after load-on the history held at the first loaded sample still "
    "shows that the load has just begun (decision D38)."
)
PREDICTIONS = (
    "Every model's SOC is clipped to [0, 100] % SOC, as the metrics score it; the raw values are "
    "in results/test/pred_main.parquet. Numbers are stored to {decimals} decimal places. "
    + INPUTS_TEXT
)
CAVEAT = (
    "Model errors persist over many cycles (decision D31), so this test measures accuracy within "
    "the range of ageing the training cycles cover; ageing beyond it and new cells are tested by "
    "the supplementary schemes (sheet Supplementary)."
)
TIE = (
    " The gap to the runner-up ({runner}) is {gap:.2f} % SOC ({interval}); {reasons}, so the "
    "choice is reported as a tie."
)


# primary.json belongs to the sealed registry, so its wording stays; D41 means the gap's paired
# interval covering 0, which is what the workbook says
RULE_FROM, RULE_TO = (
    "sits inside its paired 95 % interval",
    "has a paired 95 % interval that covers 0",
)


def rule_text(primary: Mapping) -> str:
    """primary.json's rule as the README prints it, with the tie test worded as D41 means it."""
    rule = str(primary["rule"])
    if RULE_FROM not in rule:
        raise ValueError("primary.json's rule no longer names the paired interval as expected")
    return rule.replace(RULE_FROM, RULE_TO)


def _number(value: object) -> float:
    """A value of primary.json, where NaN is stored as null."""
    return float("nan") if value is None else float(value)  # type: ignore[arg-type]


def tie_text(primary: Mapping) -> str:
    """The README's tie sentence, naming only the reasons in ``PRIMARY_RULE`` that hold."""
    if not primary["tie"]:
        return ""
    gap = _number(primary["gap_rmse"])
    lo, hi = (_number(v) for v in primary["gap_ci"])
    seed_sd = _number(primary["seed_sd"])
    resolution = _number(primary["label_resolution_pct_soc"])
    has_interval = bool(np.isfinite(lo) and np.isfinite(hi))
    interval = (
        f"paired 95 % interval {lo:.2f} to {hi:.2f}" if has_interval else "no paired interval"
    )
    reasons = []
    if not has_interval:
        reasons.append("there is no paired interval to tell them apart")
    elif not lo > 0.0:
        reasons.append("the interval includes zero")
    if np.isfinite(seed_sd) and gap < seed_sd:
        reasons.append(f"the gap is below the seed SD ({seed_sd:.2f} % SOC)")
    if gap < resolution:
        reasons.append(f"the gap is below the {resolution:g} % SOC label resolution")
    return TIE.format(
        runner=primary["runner_up"], gap=gap, interval=interval, reasons=" and ".join(reasons)
    )


METRICS_TEXT = (
    "One row per scheme and estimator on that scheme's test rows: RMSE, MAE, bias, R² and the "
    "per-cycle RMSE (the root of the mean of each cycle's mean square error, so every cycle "
    "weighs the same) with 95 % intervals (leaving out one test block at a time, t with "
    "{df} degrees of freedom; empty when fewer than {min_blocks} blocks hold the group, as in the "
    "temporal scheme), the largest and the 95th-percentile absolute error, and the validation "
    "RMSE the models were chosen on. Source: results/test/metrics.csv and "
    "results/selection/metrics.csv."
)
SUPPLEMENTARY_TEXT = (
    "The temporal scheme (trained on cycles up to {temporal_end}, tested on {temporal_rows}) and "
    "the cross-cell schemes (trained on one cell) against the main scheme's models on the same "
    "rows; each scheme chose its hyperparameters on its own folds. Source: "
    "results/test/schemes.csv."
)
RECOMPUTE = (
    "In Excel, on sheet Predictions: =SQRT(SUMXMY2({col}2:{col}{last},{ref}2:{ref}{last})/"
    "COUNT({ref}2:{ref}{last})) for the primary column {col} against the reference in column {ref}."
)
PROVENANCE = (
    "Written by `uv run soc-pipeline test` from the frozen registry with SHA-256 {sha} "
    "(results/test/opening.json); every number in this file is read from results/test and "
    "results/selection."
)


def column_rows(
    columns: list[tuple[str, str]], inputs: Mapping[str, tuple[str, str]], facts: Facts
) -> list[Row]:
    """The README's column dictionary: identifiers and inputs, then one row per model column."""
    rows: list[Row] = [["Column", "Unit", "Meaning"]]
    blocks = facts.block_text(cycles=False)
    cells = " or ".join(facts.cells)
    rows += [[c, unit, text.format(blocks=blocks, cells=cells)] for c, unit, text in ID_COLUMNS]
    for header, name in columns:
        _, model, used, role = describe(name, inputs)
        rows.append([header, "% SOC", f"{model} ({name}); inputs: {used}; {role}"])
    return rows


def recompute_text(header: Sequence[str], n_rows: int) -> str:
    """How to recompute the primary column's RMSE in Excel, with its real column letters."""
    col = get_column_letter(next(i for i, h in enumerate(header) if h.endswith("_PRIMARY")) + 1)
    ref = get_column_letter(list(header).index("SOC_reference_pct") + 1)
    return RECOMPUTE.format(col=col, ref=ref, last=n_rows + 1)


def _test_readme(
    layout: paths.Layout,
    columns: list[tuple[str, str]],
    primary: dict,
    plan: dict,
    header: Sequence[str],
    n_rows: int,
    facts: Facts,
) -> list[Row]:
    opening = _json(layout.results_test / "opening.json")
    best = primary["primary"]
    name, model, _, _ = describe(best, facts.inputs)
    tie = tie_text(primary)
    chosen = (
        f"Column {name}_PRIMARY. Chosen before the test set was opened, on validation only: "
        f"{rule_text(primary)}.{tie}"
    )
    test_set = TEST_SET.format(
        blocks=facts.block_text(),
        both=facts.cell_text(),
        n_test=facts.test_per_cell,
        v_cut=facts.v_cut,
        n_estimators=len(plan["estimators"]["main"]),
        buffer=facts.buffer,
        n_pool=facts.pool_per_cell,
    )
    temporal = next(e for e in plan["cross_scheme"] if e["scheme"] == "temporal")
    rows: list[Row] = [
        [f"Prediction results ({AUTHOR}): state of charge of lithium-ion cells"],
        ["What this file is", "", WHAT.format(cells=" and ".join(facts.cells))],
        ["Primary model", f"{model} ({best})", chosen],
        ["Test set", "", test_set],
        ["Reference SOC", "% SOC", REFERENCE.format(v_cut=facts.v_cut, load=facts.load_a)],
        ["Predictions", "% SOC", PREDICTIONS.format(decimals=DECIMALS)],
        ["Caveat", "", CAVEAT],
        [],
        *column_rows(columns, facts.inputs, facts),
        [],
        [
            "Sheet Metrics",
            "",
            METRICS_TEXT.format(df=len(facts.blocks) - 1, min_blocks=facts.min_blocks),
        ],
        [
            "Sheet Supplementary",
            "",
            SUPPLEMENTARY_TEXT.format(
                temporal_end=facts.temporal_end, temporal_rows=" and ".join(temporal["rows"])
            ),
        ],
        ["Recompute an RMSE", "", recompute_text(header, n_rows)],
        ["Provenance", "", PROVENANCE.format(sha=opening["registry_sha256"])],
    ]
    return rows


def build_test_book(layout: paths.Layout) -> Book:
    primary = _json(layout.results_models / "primary.json")
    plan = _json(layout.results_models / "test_plan.json")
    facts = Facts.load(layout)
    pred = pd.read_parquet(layout.results_test / "pred_main.parquet")
    columns = prediction_columns(list(plan["estimators"]["main"]), primary["primary"])
    metrics = pd.read_csv(layout.results_test / "metrics.csv", float_precision="round_trip")
    validation = pd.read_csv(layout.results_selection / "metrics.csv", float_precision="round_trip")
    schemes = pd.read_csv(layout.results_test / "schemes.csv", float_precision="round_trip")
    predictions = predictions_table(pred, columns)
    readme = _test_readme(layout, columns, primary, plan, predictions[0], len(pred), facts)
    book = Book(readme=readme)
    book.tables["Predictions"] = predictions
    book.tables["Metrics"] = metrics_table(metrics, validation, facts.inputs)
    book.tables["Supplementary"] = supplementary_table(schemes)
    book.widths["Predictions"] = [9, 7, 10, 8, 10, 12, 10, 10, 12, 14] + [18] * len(columns)
    book.widths["Metrics"] = [12, 12, 16, 40, 40] + [12] * (len(METRIC_COLUMNS) + 1)
    book.widths["Supplementary"] = [13, 18, 12, 9, 9] + [13] * 9 + [50]
    return book


def write_test_workbook(layout: paths.Layout) -> Path:
    return write_book(build_test_book(layout), layout.deliverables / NAME)


# --- reading it back -----------------------------------------------------------------------


def _same(a: object, b: object) -> bool:
    """Equal values of the same kind: a number never equals a text that spells it."""
    if a is None or b is None:
        return (a is None or (isinstance(a, float) and math.isnan(a))) and (
            b is None or (isinstance(b, float) and math.isnan(b))
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return float(a) == float(b)
    return isinstance(a, str) and isinstance(b, str) and a == b


def compare_book(path: Path, book: Book) -> list[str]:
    """Every difference between the workbook file and the book it should hold."""
    problems: list[str] = []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if tuple(wb.sheetnames) != ("README", *book.tables):
            return [f"sheets {wb.sheetnames} against {['README', *book.tables]}"]
        readme = [list(r) for r in wb["README"].iter_rows(values_only=True)]
        for k, row in enumerate(book.readme):
            got = [v for v in (readme[k] if k < len(readme) else []) if v is not None]
            want = [v for v in row if v not in (None, "")]
            if [str(v) for v in got] != [str(v) for v in want]:
                problems.append(f"README row {k + 1} differs")
        extra = [r for r in readme[len(book.readme) :] if any(v is not None for v in r)]
        if extra:
            problems.append(f"README has {len(extra)} rows the book does not")
        for name, (header, body) in book.tables.items():
            rows = list(wb[name].iter_rows(values_only=True))
            if list(rows[0]) != header:
                problems.append(f"{name}: header {list(rows[0])} against {header}")
                continue
            if len(rows) - 1 != len(body):
                problems.append(f"{name}: {len(rows) - 1} rows against {len(body)}")
                continue
            for i, (got, want) in enumerate(zip(rows[1:], body, strict=True)):
                bad = [
                    header[j]
                    for j, (a, b) in enumerate(zip(got, want, strict=True))
                    if not _same(a, _plain(b))
                ]
                if bad:
                    problems.append(f"{name} row {i + 2}: {bad[:3]}")
                    if len(problems) > 20:
                        return problems
    finally:
        wb.close()
    return problems


def verify_workbook(path: Path, layout: paths.Layout) -> list[str]:
    """Read the workbook back and list every difference from the files of results/."""
    return compare_book(path, build_test_book(layout))
