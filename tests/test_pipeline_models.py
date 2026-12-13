"""soc-pipeline models: the whole S2 run in quick mode, its files, and its independence from test.

Two quick runs go to different roots. Root A holds copies of the processed tables. Root B's
rows file has every test row deleted (they are never even read here: the Parquet filter skips
them) and every buffer row poisoned with NaN; its cycles file has the test and buffer cycles
blanked; it has no results/data; and it runs with one worker instead of three. Byte-identical
outputs (timing files aside) show that S2 depends on none of those rows, that a rerun gives the
same files, and that the thread count does not change any result.
"""

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soc_estimation import paths, pipeline
from soc_estimation.models import freeze
from soc_estimation.models.budget import QUICK
from soc_estimation.models.features import FeatureSpec, tabular_features

PROCESSED = paths.DATA_PROCESSED
needs_processed = pytest.mark.skipif(
    not (PROCESSED / "discharge_rows.parquet").exists(), reason="data/processed not built"
)
SPLIT_FILES = ("split_cycles.csv", "split_schemes.csv", "split_spec.json")
OUTPUT_DIRS = (
    "results/features",
    "results/tuning",
    "results/validation",
    "results/models",
    "models",
)


def _copy_split(root: Path) -> None:
    out = root / "results" / "split"
    out.mkdir(parents=True)
    for name in SPLIT_FILES:
        shutil.copy(paths.RESULTS / "split" / name, out / name)


def _roles() -> tuple[list[int], list[int]]:
    cycles = pd.read_csv(paths.RESULTS / "split" / "split_cycles.csv")
    first = cycles[cycles["battery"] == cycles["battery"].iloc[0]]
    test = sorted(first.loc[first["main_role"] == "test", "cycle"].astype(int))
    buffer = sorted(first.loc[first["main_role"] == "buffer", "cycle"].astype(int))
    return test, buffer


def _root_b(root: Path) -> Path:
    _copy_split(root)
    out = root / "data" / "processed"
    out.mkdir(parents=True)
    test, buffer = _roles()
    rows = pd.read_parquet(
        PROCESSED / "discharge_rows.parquet", filters=[("cycle", "not in", test)]
    )
    poison = rows["cycle"].isin(buffer).to_numpy()
    for col in ("voltage_v", "current_a", "temperature_c", "soc", "soc_prev", "time_s"):
        rows.loc[poison, col] = np.nan
    rows.to_parquet(out / "discharge_rows.parquet", index=False)
    cycles = pd.read_parquet(PROCESSED / "discharge_cycles.parquet")
    hidden = cycles["cycle"].isin(test + buffer).to_numpy()
    for col in cycles.columns:
        if col not in ("battery", "cycle") and cycles[col].dtype.kind == "f":
            cycles.loc[hidden, col] = np.nan
    cycles.to_parquet(out / "discharge_cycles.parquet", index=False)
    return root


@pytest.fixture(scope="module")
def quick_runs(quick_root_a, tmp_path_factory):
    b = _root_b(tmp_path_factory.mktemp("quick_b"))
    common = ["models", "--quick", "--no-figures"]
    assert pipeline.main([*common, "--out", str(b), "--workers", "1"]) == 0
    return quick_root_a, b


def _outputs(root: Path) -> dict[str, bytes]:
    files = {}
    for d in OUTPUT_DIRS:
        for p in sorted((root / d).rglob("*")):
            if p.is_file() and not p.name.endswith("_timing.csv"):
                files[str(p.relative_to(root))] = p.read_bytes()
    return files


@needs_processed
def test_outputs_do_not_depend_on_test_rows_reruns_or_worker_count(quick_runs):
    a, b = quick_runs
    fa, fb = _outputs(a), _outputs(b)
    assert len(fa) > 40
    assert sorted(fa) == sorted(fb)
    differ = [name for name in fa if fa[name] != fb[name]]
    assert differ == []


@needs_processed
def test_quick_run_writes_every_output(quick_runs):
    a, _ = quick_runs
    expected = [
        "results/features/feature_spec.json",
        "results/features/window_selection.csv",
        "results/tuning/main/hist/lr_trials.csv",
        "results/tuning/main/hist/lr_alternatives.csv",
        "results/tuning/main/hist/svr_trials.csv",
        "results/tuning/main/hist/svr_audit.csv",
        "results/tuning/main/hist/svr_learning_curve.csv",
        "results/tuning/main/hist/svr_nystroem.csv",
        "results/tuning/main/hist/ann_trials.csv",
        "results/tuning/main/hist/ann_curves.parquet",
        "results/tuning/main/hist/ann_seeds.csv",
        "results/tuning/main/hist/selected.json",
        "results/tuning/main/hist_q/selected.json",
        "results/tuning/temporal/inst/selected.json",
        "results/tuning/cross_B0007/hist/selected.json",
        "results/validation/metrics.csv",
        "results/validation/metrics.json",
        "results/validation/metrics_by_group.csv",
        "results/validation/paired_differences.csv",
        "results/validation/ablation.csv",
        "results/validation/residual_autocorr.csv",
        "results/validation/ann_seed_metrics.csv",
        "results/validation/eval_config.json",
        "results/validation/summary.json",
        "results/validation/oof_main.parquet",
        "results/validation/oof_temporal.parquet",
        "results/validation/oof_cross_B0005.parquet",
        "results/models/frozen.json",
        "results/models/protocol.json",
        "models/s2/main/hist/LR.joblib",
        "models/s2/main/hist/SVR.joblib",
        "models/s2/main/hist/ANN_seed0.pt",
        "models/s2/main/hist/ANN_seed1.pt",
    ]
    missing = [f for f in expected if not (a / f).exists()]
    assert missing == []
    screen = pd.read_csv(a / "results/features/window_selection.csv")
    assert {"rmse_all", "rmse_late", "rmse_vlate", "n_vlate"} <= set(screen.columns)


@needs_processed
def test_every_scheme_is_scored_on_its_own_validation_rows(quick_runs):
    a, _ = quick_runs
    metrics = json.loads((a / "results/validation/metrics.json").read_text())
    assert set(metrics) == {"main", "temporal", "cross_B0005", "cross_B0007"}
    assert {"inst/LR", "hist/SVR", "hist+q/ANN", "cc_prev", "hist+I/LR"} <= set(
        metrics["main"]["estimators"]
    )
    assert metrics["main"]["estimators"]["hist/LR"]["n_rows"] == 50_156
    oof = pd.read_parquet(a / "results/validation/oof_temporal.parquet")
    assert set(oof["cycle"]) == set(range(85, 96))
    assert "hist+q/LR" not in metrics["temporal"]["estimators"]


@needs_processed
def test_frozen_models_load_and_predict(quick_runs):
    a, _ = quick_runs
    frozen = json.loads((a / "results/models/frozen.json").read_text())
    entry = frozen["schemes"]["main"]["estimators"]["hist/SVR"]
    model = freeze.load(entry, a / "models/s2/main/hist")
    spec = FeatureSpec(
        **{k: entry["features"][k] for k in ("name", "window_s", "charge", "current")}
    )
    rows = pd.DataFrame(
        {
            "battery": "B0005",
            "cycle": 1,
            "sample": np.arange(5),
            "time_s": 9.375 * np.arange(5),
            "voltage_v": [4.0, 3.99, 3.98, 3.97, 3.96],
            "temperature_c": [24.0, 24.1, 24.2, 24.3, 24.4],
        }
    )
    pred = model.predict(tabular_features(rows, spec).to_numpy(dtype=float))
    assert np.isfinite(pred).all()
    ann_entry = frozen["schemes"]["main"]["estimators"]["hist/ANN"]
    assert [s["params"]["seed"] for s in ann_entry["seeds"]] == list(QUICK.ann_seeds)
    assert ann_entry["params"]["seed"] == QUICK.ann_primary_seed != QUICK.ann_seeds[0]


FORBIDDEN = {"load_rows", "load_cycles", "Tables", "build_tables"}


def _s2_modules() -> list[Path]:
    pkg = paths.ROOT / "src" / "soc_estimation"
    files = [p for folder in ("models", "evaluation") for p in sorted((pkg / folder).glob("*.py"))]
    figures = ("models.py", "notes_models.py", "sequence.py", "notes_sequence.py")
    return files + [pkg / "figures" / name for name in figures]


def test_s2_code_reads_processed_tables_only_through_the_pool_loader():
    """No S2 module touches S1's full tables; only models/data.py names the processed files."""
    found = []
    for path in _s2_modules():
        tree = ast.parse(path.read_text())
        names = {
            n.id if isinstance(n, ast.Name) else n.attr
            for n in ast.walk(tree)
            if isinstance(n, (ast.Name, ast.Attribute))
        }
        strings = {
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        bad = sorted(names & FORBIDDEN)
        if path.name == "data.py" and path.parent.name == "models":
            pass
        elif "FILES" in names or any("discharge_" in text for text in strings):
            bad.append("processed table file")
        if bad:
            found.append(f"{path.parent.name}/{path.name}: {bad}")
    assert found == []


ROW_LOADERS = {"models/data.py", "testset/rows.py", "testset/decoy.py"}
S3_FIGURES = ("test.py", "notes_test.py")


def test_only_the_row_loaders_name_the_processed_files():
    """Outside the row loaders no module names S1's processed tables (the test set included)."""
    pkg = paths.ROOT / "src" / "soc_estimation"
    modules = [*_s2_modules(), *sorted((pkg / "testset").glob("*.py"))]
    modules += [pkg / "figures" / name for name in S3_FIGURES]
    found = []
    for path in modules:
        rel = f"{path.parent.name}/{path.name}"
        if rel in ROW_LOADERS:
            continue
        tree = ast.parse(path.read_text())
        names = {
            n.id if isinstance(n, ast.Name) else n.attr
            for n in ast.walk(tree)
            if isinstance(n, (ast.Name, ast.Attribute))
        }
        strings = {
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        if "FILES" in names or any("discharge_" in text for text in strings):
            found.append(rel)
    assert found == []


def test_the_protocol_spells_out_the_window_and_the_schemes_without_intervals(quick_runs):
    a, _ = quick_runs
    protocol = json.loads((a / "results/models/protocol.json").read_text())
    evaluation = protocol["evaluation"]
    # since_load needs W; EvalConfig.window_s is null in the frozen config
    assert evaluation["window_s"] == protocol["inputs"]["window_s"]
    # temporal is tested on T3 and T4 only: two blocks, fewer than the three an interval needs
    assert "temporal" in evaluation["chunks_in_s3"] and "T3" in evaluation["chunks_in_s3"]


@needs_processed
def test_a_resumed_run_writes_the_files_of_the_run_that_computed_them(quick_root_a, tmp_path):
    # --resume loads every model job from the cache; the frozen model files (whose hashes
    # frozen.json records) and every result must come out byte for byte as they were first
    # written, whatever else the process has loaded before
    import shutil

    c = tmp_path / "quick_c"
    shutil.copytree(quick_root_a, c)
    args = ["models", "--quick", "--resume", "--no-figures", "--workers", "3"]
    assert pipeline.main([*args, "--out", str(c)]) == 0
    fa, fc = _outputs(quick_root_a), _outputs(c)
    assert sorted(fa) == sorted(fc)
    assert [name for name in fa if fa[name] != fc[name]] == []


S3_VALIDATION = ("models/sequence.py", "models/run_seq.py", "models/lstm.py", "models/infer.py")


def test_no_model_module_imports_the_test_set_package():
    pkg = paths.ROOT / "src" / "soc_estimation"
    found = []
    for path in sorted((pkg / "models").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            found += [f"{path.name}: {n}" for n in names if "testset" in n]
    assert found == []


def test_the_validation_stage_never_names_the_test_results():
    """S3's validation stage writes the plan for the test; it never reads or names test results."""
    pkg = paths.ROOT / "src" / "soc_estimation"
    modules = [pkg / rel for rel in S3_VALIDATION]
    modules += [p for p in (pkg / "figures" / "sequence.py", pkg / "figures" / "notes_sequence.py")]
    found = []
    for path in modules:
        if not path.exists():
            continue
        tree = ast.parse(path.read_text())
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
        if "results_test" in names or any("results/test" in str(s) for s in strings):
            found.append(path.name)
    assert found == []
