"""soc-pipeline sequence in quick mode: its files, and their independence from the test rows.

The fixture ``quick_root_s3`` runs the stage on a copy of the quick S2 root. Root B is another
copy whose rows file has every test row deleted and every buffer row poisoned with NaN, and it
runs with one thread per fit. Byte-identical outputs (timing files aside) show that the stage
reads no test or buffer row and that the thread layout changes no result.
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import s3_outputs

from soc_estimation import paths, pipeline
from soc_estimation.models import freeze, infer, run_seq, sequence
from soc_estimation.models.budget import SCHEMES

needs_processed = pytest.mark.skipif(
    not (paths.DATA_PROCESSED / "discharge_rows.parquet").exists(),
    reason="data/processed not built",
)


def _roles() -> tuple[list[int], list[int]]:
    cycles = pd.read_csv(paths.RESULTS / "split" / "split_cycles.csv")
    first = cycles[cycles["battery"] == cycles["battery"].iloc[0]]
    test = sorted(first.loc[first["main_role"] == "test", "cycle"].astype(int))
    buffer = sorted(first.loc[first["main_role"] == "buffer", "cycle"].astype(int))
    return test, buffer


def _poison(root) -> None:
    """Delete every test row and blank every buffer row of the processed tables under ``root``."""
    processed = root / "data" / "processed"
    test, buffer = _roles()
    rows = pd.read_parquet(processed / "discharge_rows.parquet")
    rows = rows.loc[~rows["cycle"].isin(test)].reset_index(drop=True)
    poison = rows["cycle"].isin(buffer).to_numpy()
    for col in ("voltage_v", "current_a", "temperature_c", "soc", "soc_prev", "time_s"):
        rows.loc[poison, col] = np.nan
    rows.to_parquet(processed / "discharge_rows.parquet", index=False)


@pytest.fixture(scope="module")
def root_b(quick_root_a, tmp_path_factory):
    root = tmp_path_factory.mktemp("quick_s3_b") / "root"
    shutil.copytree(quick_root_a, root)
    _poison(root)
    args = ["sequence", "--quick", "--no-figures", "--workers", "1", "--out", str(root)]
    assert pipeline.main(args) == 0
    return root


@needs_processed
def test_quick_sequence_run_writes_every_output(quick_root_s3):
    expected = [
        "results/models/frozen_s3.json",
        "results/models/primary.json",
        "results/models/test_plan.json",
        "results/tuning/main/grid/lstm_trials.csv",
        "results/tuning/main/grid/lstm_timing.csv",
        "results/tuning/main/grid/lstm_curves.parquet",
        "results/tuning/main/grid/lstm_seeds.csv",
        "results/tuning/main/grid/ann_trials.csv",
        "results/tuning/main/grid/ann_curves.parquet",
        "results/tuning/main/grid/ann_seeds.csv",
        "results/tuning/main/grid/selected.json",
        "results/tuning/cross_B0007/grid/selected.json",
        "results/selection/metrics.csv",
        "results/selection/metrics_by_group.csv",
        "results/selection/paired_differences.csv",
        "results/selection/metrics.json",
        "results/selection/seed_metrics.csv",
        "results/selection/seed_cycles.csv",
        "results/selection/cycle_metrics.csv",
        "results/selection/residual_autocorr.csv",
        "results/selection/oof_main.parquet",
        "results/selection/oof_temporal.parquet",
        "results/selection/summary.json",
        "models/s3/main/grid/LSTM_seed1.pt",
        "models/s3/main/grid/ANN_seed1.pt",
        "models/s3/temporal/grid/LSTM_seed0.pt",
    ]
    assert [f for f in expected if not (quick_root_s3 / f).exists()] == []


def _exact(path):
    return pd.read_csv(path, float_precision="round_trip")


@needs_processed
def test_s2_metrics_are_reproduced_exactly_from_their_oof_files(quick_root_s3):
    for name, keys in (
        ("metrics.csv", ["scheme", "estimator"]),
        ("metrics_by_group.csv", ["scheme", "estimator", "grouping", "group"]),
        ("paired_differences.csv", ["scheme", "a", "b"]),
    ):
        s2 = _exact(quick_root_s3 / "results/validation" / name)
        s3 = _exact(quick_root_s3 / "results/selection" / name)
        names = s2["estimator" if "estimator" in s2 else "a"]
        s2 = s2.loc[~names.str.startswith(("hist+I", "hist-T", "hist-V"))]
        if "b" in s2:
            s2 = s2.loc[~s2["b"].str.startswith(("hist+I", "hist-T", "hist-V"))]
        merged = s2.merge(s3, on=keys, how="left", suffixes=("", "_s3"), indicator=True)
        assert (merged["_merge"] == "both").all(), name
        for col in [c for c in s2.columns if c not in keys]:
            pd.testing.assert_series_equal(
                merged[col], merged[f"{col}_s3"], check_names=False, check_exact=True
            )


@needs_processed
def test_s2_seed_rows_keep_every_digit(quick_root_s3):
    s2 = _exact(quick_root_s3 / "results/validation/ann_seed_metrics.csv")
    s3 = _exact(quick_root_s3 / "results/selection/seed_metrics.csv")
    s3 = s3.loc[~s3["estimator"].str.startswith("grid/")]
    keys = ["scheme", "feature_set", "seed"]
    merged = s2.merge(s3, on=keys, suffixes=("", "_s3"))
    assert len(merged) == len(s2) > 0
    for col in ("rmse", "mae", "bias", "r2", "rmse_cycle", "max_abs"):
        pd.testing.assert_series_equal(
            merged[col], merged[f"{col}_s3"], check_names=False, check_exact=True
        )


@needs_processed
def test_every_seed_of_the_window_networks_is_scored_cycle_by_cycle(quick_root_s3):
    """seed_cycles.csv: one row per seed and validated cell-cycle; pooling the rows of a seed
    gives back its RMSE in seed_metrics.csv."""
    cycles = _exact(quick_root_s3 / "results/selection/seed_cycles.csv")
    seeds = _exact(quick_root_s3 / "results/selection/seed_metrics.csv")
    seeds = seeds.loc[seeds["estimator"].str.startswith("grid/")]
    assert list(cycles.columns) == [
        "scheme",
        "estimator",
        "seed",
        "role",
        "battery",
        "cycle",
        "stratum",
        "n",
        "rmse",
        "mean_resid",
    ]
    keys = ["scheme", "estimator", "seed"]
    sq = cycles.assign(sq=cycles["n"] * cycles["rmse"] ** 2)
    pooled = sq.groupby(keys).agg(sq=("sq", "sum"), n=("n", "sum")).reset_index()
    pooled["rmse_cycles"] = np.sqrt(pooled["sq"] / pooled["n"])
    merged = seeds.merge(pooled, on=keys, how="left")
    assert len(merged) == len(seeds) > 0
    np.testing.assert_allclose(merged["rmse_cycles"], merged["rmse"], rtol=1e-12)
    counts = cycles.groupby(keys).size().unstack("seed").to_numpy()
    assert (counts == counts[:, :1]).all()  # every seed sees every cycle


@needs_processed
def test_every_frozen_model_is_scored_cycle_by_cycle(quick_root_s3):
    """cycle_metrics.csv pooled over the cycles of a scheme gives back metrics.csv's RMSE."""
    cycles = _exact(quick_root_s3 / "results/selection/cycle_metrics.csv")
    top = _exact(quick_root_s3 / "results/selection/metrics.csv")
    top = top.loc[top["grouping"] == "all"]
    keys = ["scheme", "estimator"]
    sq = cycles.assign(sq=cycles["n"] * cycles["rmse"] ** 2)
    pooled = sq.groupby(keys).agg(sq=("sq", "sum"), n=("n", "sum")).reset_index()
    pooled["rmse_cycles"] = np.sqrt(pooled["sq"] / pooled["n"])
    merged = top.merge(pooled, on=keys, how="left")
    assert len(merged) == len(top) > 0
    np.testing.assert_allclose(merged["rmse_cycles"], merged["rmse"], rtol=1e-12)
    assert (merged["n"] == merged["n_rows"]).all()


@needs_processed
def test_a_stopped_search_resumes_through_the_cache(quick_root_s3, tmp_path):
    e = tmp_path / "stopped"
    shutil.copytree(quick_root_s3, e)
    cache = e / "scratch" / "s3-cache"
    for stem in ("tune_main_grid_LSTM", "main_grid_LSTM_trial_001"):
        for path in cache.glob(f"{stem}.*"):
            path.unlink()
    kept = (cache / "main_grid_LSTM_trial_000.joblib").stat().st_mtime_ns
    args = ["sequence", "--quick", "--resume", "--no-figures", "--out", str(e)]
    assert pipeline.main(args) == 0
    assert (cache / "main_grid_LSTM_trial_000.joblib").stat().st_mtime_ns == kept  # replayed
    assert (cache / "main_grid_LSTM_trial_001.joblib").exists()  # recomputed
    a, b = s3_outputs(quick_root_s3), s3_outputs(e)
    assert sorted(a) == sorted(b)
    assert [name for name in a if a[name] != b[name]] == []


def test_a_quick_run_is_refused_in_the_project_root():
    with pytest.raises(ValueError, match="quick"):
        run_seq.run_sequence(paths.ROOT, sequence.QUICK_SEQ)


def test_a_trial_with_a_diverged_fold_is_flagged_and_cannot_be_chosen():
    trials = pd.DataFrame(
        {
            "trial": [0, 1, 2],
            "rmse": [0.9, 0.5, 0.7],
            "fold0_rmse": [0.9, 0.5, np.nan],
            "fold1_rmse": [0.8, 0.6, 0.7],
        }
    )
    assert run_seq.diverged_trials(trials) == [2]
    chosen_bad = trials.assign(fold0_rmse=[0.9, np.nan, 0.6])
    with pytest.raises(ValueError, match="diverged"):
        run_seq.check_trials(chosen_bad, "main grid/LSTM")
    assert run_seq.check_trials(trials, "main grid/LSTM") == [2]


@needs_processed
def test_every_scheme_scores_the_grid_models_on_its_own_validation_rows(quick_root_s3):
    metrics = json.loads((quick_root_s3 / "results/selection/metrics.json").read_text())
    assert set(metrics) == set(SCHEMES)
    main = metrics["main"]["estimators"]
    assert {"grid/LSTM", "grid/ANN", "hist/ANN", "cc_prev"} <= set(main)
    assert not any(name.startswith(("hist+I", "hist-T", "hist-V")) for name in main)
    assert main["grid/LSTM"]["n_rows"] == main["hist/ANN"]["n_rows"] == 50_156
    oof = pd.read_parquet(quick_root_s3 / "results/selection/oof_temporal.parquet")
    assert set(oof["cycle"]) == set(range(85, 96))
    # quick runs retrain seeds 0-2
    assert {"grid/LSTM", "grid/LSTM_seed0", "grid/ANN_seed2"} <= set(oof.columns)


@needs_processed
def test_outputs_do_not_depend_on_test_rows_reruns_or_workers(quick_root_s3, root_b):
    a, b = s3_outputs(quick_root_s3), s3_outputs(root_b)
    assert len(a) > 40
    assert sorted(a) == sorted(b)
    assert [name for name in a if a[name] != b[name]] == []


@needs_processed
def test_a_resumed_run_is_byte_identical_model_files_included(quick_root_s3, tmp_path):
    c = tmp_path / "resumed"
    shutil.copytree(quick_root_s3, c)
    args = ["sequence", "--quick", "--resume", "--no-figures", "--workers", "3", "--out", str(c)]
    assert pipeline.main(args) == 0
    a, b = s3_outputs(quick_root_s3), s3_outputs(c)
    assert sorted(a) == sorted(b)
    assert [name for name in a if a[name] != b[name]] == []


@needs_processed
def test_partial_runs_then_assembly_equal_one_full_run(quick_root_a, quick_root_s3, tmp_path):
    d = tmp_path / "partial"
    shutil.copytree(quick_root_a, d)
    common = ["sequence", "--quick", "--no-figures", "--out", str(d)]
    assert pipeline.main([*common, "--models", "LSTM", "--schemes", "main,temporal"]) == 0
    assert pipeline.main([*common, "--models", "LSTM", "--schemes", "cross_B0005,cross_B0007"]) == 0
    assert pipeline.main([*common, "--models", "ANN"]) == 0
    assert not (d / "results/models/frozen_s3.json").exists()  # partial runs only fill the cache
    assert pipeline.main([*common, "--resume"]) == 0
    a, b = s3_outputs(quick_root_s3), s3_outputs(d)
    assert sorted(a) == sorted(b)
    assert [name for name in a if a[name] != b[name]] == []


def _ranking_case(
    rmse: dict[str, float], d_lo: float, d_hi: float, seed_step: float = 0.01
) -> dict:
    metrics = pd.DataFrame(
        [
            {"estimator": k, "rmse": v, "rmse_lo": v * 0.8, "rmse_hi": v * 1.2}
            for k, v in rmse.items()
        ]
    )
    seeds = pd.DataFrame(
        [{"estimator": "grid/LSTM", "seed": s, "rmse": 0.50 + seed_step * s} for s in range(5)]
    )
    return run_seq.primary_choice(
        metrics, seeds, gap_ci=lambda a, b: (d_lo, d_hi), fresh=(1, 2, 3, 4)
    )


def test_primary_follows_its_rule_and_flags_ties():
    rmse = {
        "inst/ANN": 4.7,
        "hist/LR": 3.8,
        "hist/SVR": 0.74,
        "hist/ANN": 0.56,
        "grid/ANN": 0.60,
        "grid/LSTM": 0.51,
        "hist+q/SVR": 0.38,  # counts charge from load-on: never a candidate
        "cc_prev": 0.40,  # coulomb counting, not a model: never a candidate
    }
    far = {**rmse, "hist/SVR": 0.90, "hist/ANN": 0.95, "grid/ANN": 1.10}
    clear = _ranking_case(far, -0.6, -0.2)
    assert clear["primary"] == "grid/LSTM" and clear["runner_up"] == "hist/SVR"
    assert [c["estimator"] for c in clear["ranking"]][:3] == ["grid/LSTM", "hist/SVR", "hist/ANN"]
    assert not clear["tie"]
    # the paired interval includes zero
    assert _ranking_case(far, -0.6, 0.02)["tie"]
    # a gap of 0.05 % SOC is below the label resolution (0.3 % SOC, D11), interval or not
    below_label = _ranking_case(rmse, -0.09, -0.01)
    assert below_label["runner_up"] == "hist/ANN" and below_label["tie"]
    # a gap of 0.40 above the label resolution but below the seed SD of seeds 1-4 (0.52)
    assert _ranking_case(far, -0.6, -0.2, seed_step=0.4)["tie"]


def test_cycles_that_move_with_the_seed_are_named_and_set_aside():
    """A cell-cycle whose RMSE differs by more than the limit between seeds is listed, and each
    seed's pooled RMSE is given without the listed cycles."""
    rows = []
    for seed, bad in ((0, 2.0), (1, 7.0), (2, 2.5)):
        rows += [
            {"scheme": "main", "estimator": "grid/LSTM", "seed": seed, "battery": "B0005",
             "cycle": 48, "n": 100, "rmse": bad},
            {"scheme": "main", "estimator": "grid/LSTM", "seed": seed, "battery": "B0005",
             "cycle": 60, "n": 300, "rmse": 0.5 + 0.1 * seed},
        ]  # fmt: skip
    frozen = pd.DataFrame(
        [
            {"scheme": "main", "estimator": "hist/ANN", "battery": "B0005", "cycle": 48,
             "n": 100, "rmse": 3.0},
            {"scheme": "main", "estimator": "hist/ANN", "battery": "B0005", "cycle": 60,
             "n": 300, "rmse": 0.4},
        ]
    )  # fmt: skip
    out = run_seq.unstable_cycles(pd.DataFrame(rows), frozen, limit=1.0)["main/grid/LSTM"]
    assert out["limit_pct_soc"] == 1.0
    assert out["cycles"] == [{"battery": "B0005", "cycle": 48, "spread": pytest.approx(5.0)}]
    assert out["rmse_without"] == {
        "0": pytest.approx(0.5),
        "1": pytest.approx(0.6),
        "2": pytest.approx(0.7),
    }
    assert out["n_rows_without"] == 300
    assert out["frozen_rmse_without"] == {"hist/ANN": pytest.approx(0.4)}  # same cycles left


def test_the_primary_gap_and_its_interval_point_the_same_way():
    """gap_ci(a, b) is the interval of RMSE(a) - RMSE(b); primary.json states the gap as
    runner-up minus primary, so its interval must be turned round with it."""
    case = _ranking_case({"hist/SVR": 0.90, "grid/LSTM": 0.51, "hist/ANN": 0.95}, -0.6, -0.2)
    assert case["gap_rmse"] == pytest.approx(0.39)
    assert case["gap_ci"] == pytest.approx([0.2, 0.6])
    assert case["gap_ci"][0] <= case["gap_rmse"] <= case["gap_ci"][1]


@needs_processed
def test_frozen_s3_entries_load_and_predict(quick_root_s3):
    from test_features import cycle

    frozen = json.loads((quick_root_s3 / "results/models/frozen_s3.json").read_text())
    s2 = json.loads((quick_root_s3 / "results/models/frozen.json").read_text())
    rows = cycle(n=90, noise=0.001)
    for scheme in SCHEMES:
        block = frozen["schemes"][scheme]
        assert block["train_keys_sha256"] == s2["schemes"][scheme]["train_keys_sha256"]
        for name in ("grid/LSTM", "grid/ANN"):
            entry = block["estimators"][name]
            assert [s["params"]["seed"] for s in entry["seeds"]] == [0, 1, 2]
            model = freeze.load(entry, quick_root_s3 / entry["folder"])
            pred = infer.predict_by_cycle(model, entry, rows)
            assert pred.shape == (90,) and np.isfinite(pred).all()


@needs_processed
def test_the_test_plan_registers_rows_pairs_cycles_and_figures(quick_root_s3):
    plan = json.loads((quick_root_s3 / "results/models/test_plan.json").read_text())
    primary = json.loads((quick_root_s3 / "results/models/primary.json").read_text())
    assert plan["primary"] == primary["primary"]
    assert plan["example_cycles"]["cycles"] == [21, 63, 105, 147]
    assert plan["example_cycles"]["cells"] == ["B0005", "B0007"]
    assert ["grid/LSTM", "grid/ANN"] in plan["pairs"]["main"]
    assert ["grid/ANN", "hist/ANN"] in plan["pairs"]["main"]
    best = primary["primary"]
    for scheme, names in plan["estimators"].items():
        others = [n for n in names if n != best and n.split("/")[0] in ("inst", "hist", "grid")]
        pairs = [tuple(p) for p in plan["pairs"][scheme]]
        for other in [*others, "cc_prev"]:
            assert (best, other) in pairs or (other, best) in pairs, (scheme, other)
    assert len(plan["estimators"]["main"]) == 12 and len(plan["estimators"]["temporal"]) == 9
    assert plan["figures"] and plan["verdict_criteria"]


def test_the_full_budget_must_match_the_protocol():
    protocol = json.loads((paths.RESULTS / "models" / "protocol.json").read_text())
    windows = protocol["inputs"]["window_s"]
    run_seq.check_protocol(sequence.FULL_SEQ, protocol, windows)
    edited = json.loads(json.dumps(protocol))
    edited["training"]["trials"]["main/hist"] = 59
    with pytest.raises(ValueError, match="trials"):
        run_seq.check_protocol(sequence.FULL_SEQ, edited, windows)
    with pytest.raises(ValueError, match="window"):
        run_seq.check_protocol(sequence.FULL_SEQ, protocol, {**windows, "main": 300.0})
    signals = json.loads(json.dumps(protocol))
    signals["inputs"]["signals"] = ["voltage_v", "temperature_c", "current_a"]
    with pytest.raises(ValueError, match="signals"):
        run_seq.check_protocol(sequence.FULL_SEQ, signals, windows)


def test_predictions_by_cycle_do_not_depend_on_the_other_cycles():
    from test_features import cycle
    from test_lstm import DEEP

    from soc_estimation.models.lstm import LstmModel

    rows = pd.concat([cycle(number=c, n=100 + 7 * c, noise=0.002) for c in (1, 2, 3)])
    rows = rows.reset_index(drop=True)
    spec = sequence.GridSpec(window_s=300.0)
    entry = {"features": spec.as_dict()}
    x = sequence.grid_inputs(rows, spec)
    model = LstmModel(DEEP, seed=0).fit(x, 100.0 * np.linspace(1, 0, len(rows)))
    every = pd.Series(infer.predict_by_cycle(model, entry, rows))
    alone = pd.DataFrame(rows.loc[rows["cycle"] == 2]).reset_index(drop=True)
    np.testing.assert_array_equal(
        infer.predict_by_cycle(model, entry, alone), every[(rows["cycle"] == 2).to_numpy()]
    )
