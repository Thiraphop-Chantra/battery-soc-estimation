"""soc-pipeline predict: a new NASA-format .mat file gets the deliverable's workbook layout (S3)."""

import shutil
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
import scipy.io as sio
import synth

from soc_estimation import paths, pipeline
from soc_estimation.data.split import load_split
from soc_estimation.models import infer
from soc_estimation.models.data import load_pool
from soc_estimation.paths import Layout
from soc_estimation.testset import predict, workbook

needs_processed = pytest.mark.skipif(
    not (paths.DATA_PROCESSED / "discharge_rows.parquet").exists(),
    reason="data/processed not built",
)
needs_raw = pytest.mark.skipif(
    not (paths.DATA_RAW / "B0005.mat").exists(), reason="data/raw not present"
)


def battery_file(path, battery: str, n: int, special: dict[int, str] | None = None, n_load=80):
    """A NASA-layout file of n charge + discharge pairs that stop at the first sample below 2.7 V;
    ``special`` changes some discharges: "deep" runs 4 samples past the cutoff, "no_cutoff" never
    reaches 2.7 V, "ramp" draws a current that is not constant."""
    special = special or {}
    records = []
    for k in range(1, n + 1):
        records.append(synth.cycle("charge", synth.charge(v_start=3.4 + 0.001 * k)))
        kind = special.get(k)
        overshoot = 4 if kind == "deep" else 0
        data = synth.discharge(n_load=n_load, v_rest=4.19 + 0.0005 * k, overshoot=overshoot)
        if kind == "no_cutoff":
            data["Voltage_measured"] = np.maximum(data["Voltage_measured"], 2.75)
        elif kind == "ramp":
            current = data["Current_measured"]
            ramp = np.linspace(0.6, 1.4, len(current))
            data["Current_measured"] = np.where(current != 0, current * ramp, 0.0)
        records.append(synth.cycle("discharge", data))
    return synth.write_mat(path, battery, records)


def sheet(path, name) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    header, *body = list(wb[name].iter_rows(values_only=True))
    wb.close()
    return pd.DataFrame(body, columns=list(header))


def readme_rows(path) -> list[list]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = [list(r) for r in wb["README"].iter_rows(values_only=True)]
    wb.close()
    return rows


def file_hashes(mat, tmp_path) -> dict[int, str]:
    """S1's data hash of every discharge cycle of a file."""
    cycles = predict.read_file(mat, tmp_path / "hash-scratch").cycles
    return dict(zip(cycles["cycle"].astype(int), cycles["data_hash"].astype(str), strict=True))


def set_hashes(path, hashes: dict[tuple[str, int], str]) -> None:
    """Pretend, in a processed cycles table, that some cycles hold other data."""
    facts = pd.read_parquet(path)
    for (battery, cycle), digest in hashes.items():
        facts.loc[(facts["battery"] == battery) & (facts["cycle"] == cycle), "data_hash"] = digest
    facts.to_parquet(path, index=False)


def readme_text(path) -> str:
    return "\n".join(" ".join(str(c) for c in r if c is not None) for r in readme_rows(path))


def sheet_names(path) -> list[str]:
    wb = openpyxl.load_workbook(path, read_only=True)
    names = list(wb.sheetnames)
    wb.close()
    return names


@needs_processed
def test_a_synthetic_battery_gets_the_deliverables_layout(decoy_tested, tmp_path):
    mat = battery_file(tmp_path / "B9999.mat", "B9999", 6, {3: "no_cutoff", 5: "deep"})
    deliverable = workbook.write_book(
        workbook.build_test_book(Layout(decoy_tested)), tmp_path / "deliverable.xlsx"
    )
    out = predict.predict_mat(mat, out=tmp_path / "out", root=decoy_tested)
    assert out == tmp_path / "out" / "Prediction_result_B9999.xlsx"
    assert sheet_names(out) == ["README", "Predictions", "Metrics", "Quality"]
    assert list(sheet(out, "Predictions")) == list(sheet(deliverable, "Predictions"))
    metrics = list(sheet(out, "Metrics"))
    assert metrics[0] == "split_role" and metrics[1:] == list(sheet(deliverable, "Metrics"))


@needs_processed
def test_excluded_cycles_and_rows_past_the_cutoff_are_listed_not_predicted(decoy_tested, tmp_path):
    mat = battery_file(tmp_path / "B9999.mat", "B9999", 6, {3: "no_cutoff", 4: "ramp", 5: "deep"})
    out = predict.predict_mat(mat, out=tmp_path / "out", root=decoy_tested)
    quality = sheet(out, "Quality").set_index("cycle")
    assert quality.loc[3, "reason"] == "no_cutoff_crossing"
    assert quality.loc[4, "reason"] == "not_constant_current"
    assert quality.loc[5, "rows_past_2.7V"] == 4 and quality.loc[1, "rows_past_2.7V"] == 0
    assert quality.loc[5, "v_end_of_load_V"] < quality.loc[1, "v_end_of_load_V"] < 2.7
    assert list(quality["predicted"]) == [True, True, False, False, True, True]
    assert set(quality["split_role"]) == {"new"}
    assert set(sheet(out, "Predictions")["cycle"]) == {1, 2, 5, 6}
    battery = next(row[2] for row in readme_rows(out) if row and row[0] == "battery")
    assert "B0005 or B0007" not in str(battery) and "file" in str(battery)
    assert "integrated from the measured current" in readme_text(out)


@needs_processed
def test_metrics_are_given_per_split_role_and_match_the_predictions(quick_root_s3, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(quick_root_s3, root)
    out = predict.predict_mat(
        battery_file(tmp_path / "B0005.mat", "B0005", 16), out=tmp_path / "out", root=root
    )
    pred, metrics = sheet(out, "Predictions"), sheet(out, "Metrics")
    assert list(dict.fromkeys(metrics["split_role"])) == ["all", "pool", "buffer"]
    lstm = next(c for c in pred if str(c).startswith("SOC_pred_LSTM_window"))
    err = pred[lstm].to_numpy(dtype=float) - pred["SOC_reference_pct"].to_numpy(dtype=float)
    row = metrics.loc[(metrics["split_role"] == "all") & (metrics["estimator"] == "grid/LSTM")]
    assert float(row["RMSE"].iloc[0]) == pytest.approx(np.sqrt(np.mean(err**2)), rel=1e-9)
    assert row["RMSE_lo95"].isna().all() and int(row["rows"].iloc[0]) == len(pred)


@needs_processed
def test_a_file_without_usable_cycles_fails_clearly(decoy_tested, tmp_path):
    mat = battery_file(tmp_path / "B9998.mat", "B9998", 2, {1: "no_cutoff", 2: "no_cutoff"})
    with pytest.raises(predict.PredictError, match="no_cutoff_crossing"):
        predict.predict_mat(mat, out=tmp_path / "out", root=decoy_tested)
    assert not (tmp_path / "out").exists()


@needs_processed
def test_test_cycles_are_withheld_before_the_opening(quick_root_s3, tmp_path):
    root = tmp_path / "root"
    shutil.copytree(quick_root_s3, root)
    assert not (root / "results/test/opening.json").exists()
    mat = battery_file(tmp_path / "B0005.mat", "B0005", 18)
    out = predict.predict_mat(mat, out=tmp_path / "out", root=root)
    assert set(sheet(out, "Predictions")["cycle"]) == set(range(1, 17))
    quality = sheet(out, "Quality").set_index("cycle")
    assert quality.loc[17, "split_role"] == "test" and "withheld" in quality.loc[17, "note"]
    assert not quality.loc[17, "predicted"] and not quality.loc[18, "predicted"]
    measured = ["rows_in_window", "rows_past_2.7V", "v_end_of_load_V", "capacity_Ah"]
    assert quality.loc[[17, 18], measured].isna().all().all()  # nothing of a test cycle shows
    assert quality.loc[[1, 16], measured].notna().all().all()
    assert quality.loc[12, "split_role"] == "buffer" and quality.loc[1, "split_role"] == "pool"
    early = {k: "no_cutoff" for k in range(1, 17)}  # only the two test cycles are usable
    only_test = battery_file(tmp_path / "B0007.mat", "B0007", 18, early)
    with pytest.raises(predict.PredictError, match="test set"):
        predict.predict_mat(only_test, out=tmp_path / "out", root=root)


@needs_processed
def test_a_test_cycle_is_released_only_with_the_data_the_opening_scored(decoy_tested, tmp_path):
    mat = battery_file(tmp_path / "B0005.mat", "B0005", 18)
    first = predict.predict_mat(mat, out=tmp_path / "a", root=decoy_tested)
    assert set(sheet(first, "Predictions")["cycle"]) == set(range(1, 17))  # decoys were scored
    assert "not the data" in sheet(first, "Quality").set_index("cycle").loc[17, "note"]
    root = tmp_path / "root"
    shutil.copytree(decoy_tested, root)
    hashes = file_hashes(mat, tmp_path)
    cycles = root / "data/processed/discharge_cycles.parquet"
    set_hashes(cycles, {("B0005", c): hashes[c] for c in (17, 18)})  # its opening scored them
    out = predict.predict_mat(mat, out=tmp_path / "b", root=root, reference=root)
    pred = sheet(out, "Predictions")
    assert set(pred["cycle"]) == set(range(1, 19))
    assert set(pred.loc[pred["cycle"] >= 17, "test_block"]) == {"T1"}
    assert pred.loc[pred["cycle"] < 17, "test_block"].isna().all()


@needs_processed
def test_the_data_of_a_test_cycle_are_withheld_under_any_number(decoy_tested, tmp_path):
    mat = battery_file(tmp_path / "B9999.mat", "B9999", 4)
    hashes = file_hashes(mat, tmp_path)
    reference = tmp_path / "reference" / "data" / "processed"
    reference.mkdir(parents=True)
    shutil.copy(decoy_tested / "data/processed/discharge_cycles.parquet", reference)
    set_hashes(reference / "discharge_cycles.parquet", {("B0007", 150): hashes[2]})
    out = predict.predict_mat(
        mat, out=tmp_path / "out", root=decoy_tested, reference=tmp_path / "reference"
    )
    quality = sheet(out, "Quality").set_index("cycle")
    assert not quality.loc[2, "predicted"] and "B0007 150" in quality.loc[2, "note"]
    assert quality.loc[2, "split_role"] == "test"
    assert set(sheet(out, "Predictions")["cycle"]) == {1, 3, 4}


@needs_processed
def test_a_file_that_breaks_the_table_build_fails_clearly_and_the_rest_still_run(
    decoy_tested, tmp_path, monkeypatch
):
    build = predict.build_tables

    def broken(folder):
        if any(p.stem == "B9997" for p in Path(folder).glob("*.mat")):
            raise ValueError("boom")
        return build(folder)

    monkeypatch.setattr(predict, "build_tables", broken)
    bad = battery_file(tmp_path / "B9997.mat", "B9997", 2)
    good = battery_file(tmp_path / "B9999.mat", "B9999", 2)
    with pytest.raises(predict.PredictError, match="boom"):
        predict.predict_mat(bad, out=tmp_path / "x", root=decoy_tested)
    args = ["predict", "--mat", str(bad), "--mat", str(good), "--out", str(tmp_path / "out")]
    assert pipeline.main([*args, "--root", str(decoy_tested)]) == 1
    assert (tmp_path / "out" / "Prediction_result_B9999.xlsx").exists()


@needs_processed
def test_two_files_of_one_cell_get_their_own_workbooks(decoy_tested, tmp_path):
    first = battery_file(tmp_path / "B9999.mat", "B9999", 2)
    later = battery_file(tmp_path / "B9999_late.mat", "B9999", 3)
    a = predict.predict_mat(first, out=tmp_path / "out", root=decoy_tested)
    b = predict.predict_mat(later, out=tmp_path / "out", root=decoy_tested)
    assert (a.name, b.name) == (
        "Prediction_result_B9999.xlsx",
        "Prediction_result_B9999_B9999_late.xlsx",
    )


@needs_processed
def test_predict_never_writes_data_processed(decoy_tested, tmp_path):
    processed = decoy_tested / "data" / "processed"
    before = {p.name: p.read_bytes() for p in processed.iterdir()}
    mat = battery_file(tmp_path / "B9999.mat", "B9999", 4)
    predict.predict_mat(mat, out=tmp_path / "out", root=decoy_tested)
    assert {p.name: p.read_bytes() for p in processed.iterdir()} == before
    assert list((decoy_tested / "scratch" / "predict").glob("*")) == []


@needs_processed
def test_the_command_writes_one_workbook_per_file_and_fails_on_an_unusable_one(
    decoy_tested, tmp_path
):
    good = battery_file(tmp_path / "B9999.mat", "B9999", 3)
    bad = battery_file(tmp_path / "B9998.mat", "B9998", 1, {1: "no_cutoff"})
    args = ["predict", "--mat", str(good), "--out", str(tmp_path / "out")]
    assert pipeline.main([*args, "--root", str(decoy_tested)]) == 0
    assert (tmp_path / "out" / "Prediction_result_B9999.xlsx").exists()
    assert pipeline.main([*args, "--mat", str(bad), "--root", str(decoy_tested)]) == 1


@needs_raw
@needs_processed
def test_a_file_of_b0005_pool_cycles_matches_direct_predictions(decoy_tested, tmp_path):
    raw = sio.loadmat(paths.DATA_RAW / "B0005.mat", simplify_cells=True)["B0005"]["cycle"]
    records, discharges = [], 0
    for record in raw:
        records.append(record)
        discharges += record["type"] == "discharge"
        if discharges == 11:  # cycles 1-11: the first training chunk of the main scheme
            break
    mat = synth.write_mat(tmp_path / "B0005.mat", "B0005", records)
    pred = sheet(predict.predict_mat(mat, out=tmp_path / "out", root=decoy_tested), "Predictions")
    pool = load_pool(load_split(decoy_tested), "main", decoy_tested).rows
    rows = pool.loc[(pool["battery"] == "B0005") & (pool["cycle"] <= 11)].reset_index(drop=True)
    assert len(pred) == len(rows)
    np.testing.assert_array_equal(pred["sample"].to_numpy(), rows["sample"].to_numpy())
    for name, models in infer.load_estimators(Layout(decoy_tested), "main").items():
        _, model, entry = models[0]
        want = np.clip(infer.predict_by_cycle(model, entry, rows), 0, 100)
        header = workbook.column_header(name)
        column = next(c for c in pred if c in (header, f"{header}_PRIMARY"))
        got = pred[column].to_numpy(dtype=float)
        np.testing.assert_array_equal(got, [round(float(v), 10) for v in want], err_msg=name)
