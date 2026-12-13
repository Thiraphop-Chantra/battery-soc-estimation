"""The test-set workbook (S3): every test row, every model, metrics, and what they mean."""

import json
import shutil

import numpy as np
import openpyxl
import pandas as pd
import pytest
from openpyxl.utils import get_column_letter

from soc_estimation import paths
from soc_estimation.paths import Layout
from soc_estimation.testset import workbook

needs_processed = pytest.mark.skipif(
    not (paths.DATA_PROCESSED / "discharge_rows.parquet").exists(),
    reason="data/processed not built",
)


@pytest.fixture(scope="module")
def book(decoy_tested, tmp_path_factory):
    root = tmp_path_factory.mktemp("book") / "root"
    shutil.copytree(decoy_tested, root)
    layout = Layout(root)
    return layout, workbook.write_test_workbook(layout)


def _sheet(path, name):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[name].iter_rows(values_only=True))
    wb.close()
    return rows


@needs_processed
def test_the_workbook_has_the_deliverable_name_and_sheets(book):
    layout, path = book
    assert path == layout.deliverables / "Prediction_result.xlsx"
    wb = openpyxl.load_workbook(path, read_only=True)
    assert wb.sheetnames == ["README", "Predictions", "Metrics", "Supplementary"]
    wb.close()


@needs_processed
def test_every_cell_reads_back_exactly(book):
    layout, path = book
    assert workbook.verify_workbook(path, layout) == []
    rows = _sheet(path, "Predictions")
    header, body = rows[0], rows[1:]
    pred = pd.read_parquet(layout.results_test / "pred_main.parquet")
    assert len(body) == len(pred)
    reference = [r[header.index("SOC_reference_pct")] for r in body]
    # stored to 10 decimal places (openpyxl writes 16 significant digits)
    want = [round(float(v), 10) for v in pred["soc_true"].to_numpy()]
    assert reference == want
    battery = [r[header.index("battery")] for r in body]
    assert battery == pred["battery"].astype(str).tolist()


@needs_processed
def test_the_primary_column_is_the_registered_model(book):
    layout, path = book
    primary = json.loads((layout.results_models / "primary.json").read_text())["primary"]
    header, *body = _sheet(path, "Predictions")
    marked = [h for h in header if str(h).endswith("_PRIMARY")]
    assert len(marked) == 1
    first_prediction = header.index("SOC_reference_pct") + 1
    assert header.index(marked[0]) == first_prediction
    pred = pd.read_parquet(layout.results_test / "pred_main.parquet")
    values = np.asarray([r[first_prediction] for r in body], dtype=float)
    clipped = np.clip(pred[primary].to_numpy(dtype=float), 0, 100)
    np.testing.assert_array_equal(values, [round(float(v), 10) for v in clipped])


@needs_processed
def test_readme_names_the_primary_its_rule_the_soc_definition_and_the_split(book):
    layout, path = book
    text = "\n".join(" ".join(str(c) for c in r if c is not None) for r in _sheet(path, "README"))
    primary = json.loads((layout.results_models / "primary.json").read_text())["primary"]
    sha = json.loads((layout.results_test / "opening.json").read_text())["registry_sha256"]
    for needle in (primary, "Thiraphop Chantra", "2.7 V", "17–26", "143–152", "clipped", sha):
        assert needle in text, needle
    assert "not a model input" in text


@needs_processed
def test_two_writes_are_byte_identical(book, tmp_path):
    layout, path = book
    first = path.read_bytes()
    again = workbook.write_test_workbook(layout)
    assert again.read_bytes() == first


@needs_processed
def test_a_changed_cell_is_reported(book, tmp_path):
    layout, path = book
    tampered = tmp_path / "tampered.xlsx"
    wb = openpyxl.load_workbook(path)
    ws = wb["Predictions"]
    ws.cell(row=100, column=ws.max_column, value=12.5)
    wb.save(tampered)
    problems = workbook.verify_workbook(tampered, layout)
    assert problems and any("Predictions" in p for p in problems)


def _readme(path) -> str:
    return "\n".join(" ".join(str(c) for c in r if c is not None) for r in _sheet(path, "README"))


def test_input_texts_quote_the_feature_spec():
    spec = {"ladder_s": [60.0, 120.0, 180.0], "windows_s": {"main": 120.0}, "grid_step_s": 10.0}
    texts = workbook.input_texts(spec)
    assert texts["hist"][1] == "V, T now and their changes over the last 1 and 2 min"
    assert texts["grid"][1] == "V, T on a 10 s grid over the last 2 min (13 steps)"


@needs_processed
def test_the_readme_numbers_come_from_the_result_files(book):
    layout, path = book
    facts = workbook.Facts.load(layout)
    spec = json.loads((layout.results_split / "split_spec.json").read_text())
    assert facts.blocks == spec["test_blocks"] and facts.buffer == spec["rule"]["buffer"]
    assert (facts.test_per_cell, facts.pool_per_cell, facts.min_blocks) == (40, 88, 3)
    assert facts.v_cut == 2.7 and round(facts.load_a) == 2 and round(facts.ambient_c) == 24
    text = _readme(path)
    for needle in (
        f"the other {facts.pool_per_cell} cycles",
        f"{facts.buffer} buffer cycles",
        f"t with {len(facts.blocks) - 1} degrees",
        f"cycles up to {facts.temporal_end}",
    ):
        assert needle in text, needle
    header = _sheet(path, "Predictions")[0]
    ref = get_column_letter(header.index("SOC_reference_pct") + 1)
    primary = next(i for i, h in enumerate(header) if str(h).endswith("_PRIMARY"))
    col = get_column_letter(primary + 1)
    assert f"SUMXMY2({col}2:{col}" in text and f"{ref}2:{ref}" in text


@needs_processed
def test_the_readme_says_which_models_use_the_current(book):
    layout, path = book
    text = _readme(path)
    assert "integrated from the measured current" in text
    assert "The models see voltage and temperature only" not in text
    current = next(r for r in _sheet(path, "README") if r and r[0] == "current_A")
    assert "plus_charge" in str(current[2]) and "coulomb" in str(current[2])


@needs_processed
def test_the_metrics_carry_every_interval_and_the_supplementary_sheet_its_rows(book):
    layout, path = book
    head, *body = _sheet(path, "Metrics")
    for column in ("R2_lo95", "R2_hi95", "cycle_RMSE_lo95", "cycle_RMSE_hi95"):
        assert column in head
    role, scheme = head.index("role"), head.index("scheme")
    assert all("supplementary" in str(r[role]) for r in body if r[scheme] != "main")
    assert all("supplementary" not in str(r[role]) for r in body if r[scheme] == "main")
    supplementary = _sheet(path, "Supplementary")[0]
    assert "rows" in supplementary and "test_blocks" in supplementary


def test_the_comparison_tells_text_from_numbers_and_sees_extra_readme_rows(tmp_path):
    def build(readme, cell):
        book = workbook.Book(readme=readme)
        book.tables["T"] = (["x"], [[cell]])
        return book

    path = workbook.write_book(build([["Title"], ["a", "", "b"]], 1), tmp_path / "w.xlsx")
    assert workbook.compare_book(path, build([["Title"], ["a", "", "b"]], 1)) == []
    assert workbook.compare_book(path, build([["Title"], ["a", "", "b"]], "1"))  # text, not 1
    short = workbook.compare_book(path, build([["Title"]], 1))
    assert any("README" in p for p in short)


def _primary(gap: float, lo: float, hi: float, seed_sd: float, tie: bool) -> dict:
    return {
        "runner_up": "hist/SVR",
        "gap_rmse": gap,
        "gap_ci": [lo, hi],
        "seed_sd": seed_sd,
        "label_resolution_pct_soc": 0.3,
        "tie": tie,
    }


def test_the_tie_sentence_names_only_the_reasons_that_hold():
    below_label = workbook.tie_text(_primary(0.186, 0.029, 0.343, 0.011, True))
    assert "0.19 % SOC (paired 95 % interval 0.03 to 0.34)" in below_label
    assert "below the 0.3 % SOC label resolution" in below_label
    assert "includes zero" not in below_label and "seed SD" not in below_label
    inside = workbook.tie_text(_primary(0.35, -0.05, 0.75, 0.01, True))
    assert "interval includes zero" in inside
    assert "label resolution" not in inside and "seed SD" not in inside
    noisy = workbook.tie_text(_primary(0.35, 0.10, 0.60, 0.40, True))
    assert "below the seed SD (0.40 % SOC)" in noisy
    assert workbook.tie_text(_primary(0.50, 0.20, 0.80, 0.01, False)) == ""


def test_the_tie_sentence_survives_missing_seeds_and_intervals():
    """primary.json stores NaN as null: no seeds (SVR against LR) or no paired interval."""
    no_seeds = workbook.tie_text({**_primary(0.20, 0.05, 0.35, 0.0, True), "seed_sd": None})
    assert "label resolution" in no_seeds and "seed SD" not in no_seeds
    no_interval = workbook.tie_text(
        {**_primary(0.20, 0.0, 0.0, 0.0, True), "gap_ci": [None, None], "seed_sd": None}
    )
    assert "no paired interval" in no_interval
    assert "includes zero" not in no_interval and "None" not in no_interval
