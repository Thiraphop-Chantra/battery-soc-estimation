"""Evaluation system shared by S2 and S3: prediction sets, metrics, breakdowns, intervals."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t
from sklearn.metrics import max_error, mean_absolute_error, r2_score, root_mean_squared_error

from soc_estimation.evaluation import bootstrap, metrics, residuals
from soc_estimation.evaluation.predictions import PredictionSet
from soc_estimation.evaluation.report import (
    EvalConfig,
    evaluate,
    interval_check,
    write_evaluations,
)


def base_frame(
    cycles: dict[tuple[str, int], list[float]], stratum=None, stage=None
) -> pd.DataFrame:
    """Rows of the given (battery, cycle) -> true SOC values (%), one row per value."""
    parts = []
    for (battery, cycle), soc in cycles.items():
        n = len(soc)
        parts.append(
            pd.DataFrame(
                {
                    "battery": battery,
                    "cycle": cycle,
                    "sample": np.arange(n),
                    "scheme": "main",
                    "fold": 0,
                    "stage": stage(cycle) if stage else "L1",
                    "stratum": stratum(cycle) if stratum else "c0",
                    "since_load_s": np.arange(n) * 100.0,
                    "soc_true": np.asarray(soc, dtype=float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def random_set(seed: int = 0, n_cycles: int = 12, rows: int = 30) -> PredictionSet:
    rng = np.random.default_rng(seed)
    cycles = {
        (b, k): np.linspace(99.0, 0.0, rows).tolist()
        for b in ("B0005", "B0007")
        for k in range(1, 1 + n_cycles)
    }
    base = base_frame(
        cycles, stratum=lambda k: f"c{(k - 1) // 4}", stage=lambda k: f"L{1 + (k - 1) // 6}"
    )
    truth = base["soc_true"].to_numpy()
    preds = {
        "A": truth + rng.normal(0.0, 2.0, len(truth)),
        "B": truth + rng.normal(0.5, 1.0, len(truth)),
    }
    return PredictionSet.build(base, preds)


# --- prediction sets -----------------------------------------------------------------------


def test_point_metrics_match_hand_computed_values():
    base = base_frame({("B0005", 1): [10.0, 20.0, 30.0, 40.0]})
    ps = PredictionSet.build(base, {"m": np.array([12.0, 18.0, 30.0, 50.0])})
    out = metrics.summarize(metrics.unit_stats(ps.frame, ps.errors("m")))
    # errors 2, -2, 0, 10: SSE 108 over 4 rows; SST around the mean 25 is 500
    assert out["rmse"] == pytest.approx(np.sqrt(27.0))
    assert out["mae"] == pytest.approx(3.5)
    assert out["bias"] == pytest.approx(2.5)
    assert out["max_abs"] == pytest.approx(10.0)
    assert out["r2"] == pytest.approx(1 - 108 / 500)
    assert out["n_rows"] == 4 and out["n_cycles"] == 1


def test_pooled_metrics_agree_with_sklearn():
    ps = random_set()
    y, p = ps.frame["soc_true"].to_numpy(), ps.scored("A")
    out = metrics.summarize(metrics.unit_stats(ps.frame, ps.errors("A")))
    assert out["rmse"] == pytest.approx(root_mean_squared_error(y, p))
    assert out["mae"] == pytest.approx(mean_absolute_error(y, p))
    assert out["max_abs"] == pytest.approx(max_error(y, p))
    assert out["r2"] == pytest.approx(r2_score(y, p))


def test_cycle_weighted_rmse_gives_every_cycle_the_same_weight():
    base = base_frame({("B0005", 1): [50.0] * 4, ("B0005", 2): [50.0]})
    ps = PredictionSet.build(base, {"m": np.array([51.0, 51.0, 51.0, 51.0, 53.0])})
    out = metrics.summarize(metrics.unit_stats(ps.frame, ps.errors("m")))
    assert out["rmse"] == pytest.approx(np.sqrt((4 * 1 + 9) / 5))
    assert out["rmse_cycle"] == pytest.approx(np.sqrt((1 + 9) / 2))


def test_predictions_are_clipped_to_the_soc_range_and_raw_values_kept():
    base = base_frame({("B0005", 1): [99.0, 50.0, 1.0]})
    ps = PredictionSet.build(base, {"m": np.array([104.0, 50.0, -3.0])})
    assert list(ps.scored("m")) == [100.0, 50.0, 0.0]
    assert list(ps.raw("m")) == [104.0, 50.0, -3.0]
    assert ps.clip_rate("m") == pytest.approx(2 / 3)


def test_duplicate_keys_are_rejected():
    base = base_frame({("B0005", 1): [10.0, 20.0]})
    base.loc[1, "sample"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        PredictionSet.build(base, {"m": np.array([10.0, 20.0])})


def test_missing_predictions_are_rejected():
    base = base_frame({("B0005", 1): [10.0, 20.0]})
    with pytest.raises(ValueError, match="not finite"):
        PredictionSet.build(base, {"m": np.array([10.0, np.nan])})


def test_predictions_of_the_wrong_length_are_rejected():
    base = base_frame({("B0005", 1): [10.0, 20.0]})
    with pytest.raises(ValueError, match="rows"):
        PredictionSet.build(base, {"m": np.array([10.0, 20.0, 30.0])})


def test_keyed_predictions_must_cover_exactly_the_same_rows():
    base = base_frame({("B0005", 1): [10.0, 20.0, 30.0]})
    index = pd.MultiIndex.from_tuples(
        [("B0005", 1, 0), ("B0005", 1, 1), ("B0005", 1, 5)], names=["battery", "cycle", "sample"]
    )
    with pytest.raises(ValueError, match="same rows"):
        PredictionSet.build(base, {"m": pd.Series([10.0, 20.0, 30.0], index=index)})


def test_keyed_predictions_are_aligned_by_key_not_by_position():
    base = base_frame({("B0005", 1): [10.0, 20.0, 30.0]})
    index = pd.MultiIndex.from_tuples(
        [("B0005", 1, 2), ("B0005", 1, 0), ("B0005", 1, 1)], names=["battery", "cycle", "sample"]
    )
    ps = PredictionSet.build(base, {"m": pd.Series([33.0, 11.0, 22.0], index=index)})
    assert list(ps.scored("m")) == [11.0, 22.0, 33.0]


def test_rows_outside_the_allowed_cycles_are_rejected():
    base = base_frame({("B0005", 1): [10.0], ("B0005", 20): [20.0]})
    with pytest.raises(ValueError, match="outside"):
        PredictionSet.build(base, {"m": np.array([10.0, 20.0])}, allowed={("B0005", 1)})


# --- breakdowns ----------------------------------------------------------------------------


def test_soc_bands_include_both_ends_of_the_range():
    bands = metrics.soc_band(np.array([0.0, 9.99, 10.0, 99.9, 100.0]), width=10.0)
    assert list(bands) == ["0-10", "0-10", "10-20", "90-100", "90-100"]


def test_groups_split_rows_by_time_since_load_on():
    base = base_frame({("B0005", 1): [90.0, 80.0, 70.0, 60.0]})  # since_load_s 0, 100, 200, 300
    framed = metrics.add_group_columns(base, window_s=200.0, band_width=10.0)
    assert list(framed["since_load"]) == ["t < W", "t < W", "t >= W", "t >= W"]


def test_every_breakdown_accounts_for_every_row():
    ps = random_set()
    ev = evaluate(ps, EvalConfig(window_s=1000.0))
    table = ev.metrics
    rows_of = table["n_rows"].to_numpy(dtype=int)
    mine = table["estimator"].to_numpy() == "A"
    total = int(rows_of[mine & (table["grouping"].to_numpy() == "all")][0])
    for grouping in ("battery", "stage", "soc_band", "battery_stage", "since_load", "chunk"):
        sel = mine & (table["grouping"].to_numpy() == grouping)
        assert int(rows_of[sel].sum()) == total, grouping


def test_each_chunk_gets_its_own_row_without_an_interval():
    ev = evaluate(random_set(), EvalConfig())
    chunk = ev.metrics[(ev.metrics.grouping == "chunk") & (ev.metrics.estimator == "A")]
    assert list(chunk["group"]) == ["c0", "c1", "c2"]
    assert bool((chunk["n_chunks"] == 1).all()) and bool(chunk["rmse_lo"].isna().all())


def test_r2_is_left_out_inside_soc_bands():
    ev = evaluate(random_set(), EvalConfig())
    grouping = ev.metrics["grouping"].to_numpy()
    r2 = ev.metrics["r2"].to_numpy(dtype=float)
    assert np.isnan(r2[grouping == "soc_band"]).all()
    assert np.isfinite(r2[grouping == "all"]).all()


def test_max_error_is_reported_with_where_it_happened():
    base = base_frame({("B0005", 1): [10.0, 20.0], ("B0007", 3): [30.0, 40.0]})
    ps = PredictionSet.build(base, {"m": np.array([10.0, 20.0, 30.0, 47.0])})
    extras = evaluate(ps, EvalConfig()).extras.set_index("estimator").loc["m"]
    assert extras["max_abs"] == pytest.approx(7.0)
    assert (extras["max_battery"], extras["max_cycle"], extras["max_sample"]) == ("B0007", 3, 1)
    assert extras["max_soc_true"] == pytest.approx(40.0)


# --- intervals -----------------------------------------------------------------------------


def units(strata: dict[str, list[int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(c, s) for s, cycles in strata.items() for c in cycles], columns=["cycle", "stratum"]
    )


def test_resampled_cycles_stay_inside_their_stratum():
    strata = {"a": [1, 2, 3, 4, 5], "b": [10, 11, 12]}
    cycles, w = bootstrap.block_weights(units(strata), block=2, n_boot=300, seed=1)
    a = np.isin(cycles, strata["a"])
    assert (w[:, a].sum(axis=1) == 5).all()
    assert (w[:, ~a].sum(axis=1) == 3).all()


def test_blocks_are_runs_of_consecutive_cycles_with_wraparound():
    strata = {"a": [1, 2, 3, 4, 5, 6]}
    cycles, w = bootstrap.block_weights(units(strata), block=3, n_boot=400, seed=2)
    # two blocks of three per replicate: every drawn cycle comes with its neighbours, so a
    # replicate can never hold a lone cycle whose circular neighbours are both absent
    for row in w:
        drawn = {int(c) for c, k in zip(cycles, row, strict=True) if k}
        for c in drawn:
            left, right = (c - 2) % 6 + 1, c % 6 + 1
            assert left in drawn or right in drawn


def test_bootstrap_is_reproducible_for_a_seed():
    u = units({"a": list(range(1, 12))})
    assert np.array_equal(
        bootstrap.block_weights(u, block=3, n_boot=50, seed=7)[1],
        bootstrap.block_weights(u, block=3, n_boot=50, seed=7)[1],
    )


def test_both_cells_of_a_cycle_number_are_drawn_together():
    # cell B0005 errs by +k on cycle k and B0007 by -k: the two cancel within every cycle
    cycles = {(b, k): [50.0] * 10 for b in ("B0005", "B0007") for k in range(1, 13)}
    base = base_frame(cycles, stratum=lambda k: f"c{(k - 1) // 4}")
    sign = np.where(base["battery"].to_numpy() == "B0005", 1.0, -1.0)
    pred = base["soc_true"].to_numpy() + sign * base["cycle"].to_numpy()
    ev = evaluate(PredictionSet.build(base, {"m": pred}), EvalConfig())
    row = ev.metrics[(ev.metrics.grouping == "all") & (ev.metrics.estimator == "m")].iloc[0]
    # drawn as pairs, every replicate's pooled bias is exactly zero
    assert row["bias_lo"] == pytest.approx(0.0, abs=1e-12)
    assert row["bias_hi"] == pytest.approx(0.0, abs=1e-12)


def test_ci_brackets_the_point_estimate():
    ev = evaluate(random_set(), EvalConfig())
    row = ev.metrics[(ev.metrics.grouping == "all") & (ev.metrics.estimator == "A")].iloc[0]
    assert row["rmse_lo"] < row["rmse"] < row["rmse_hi"]
    assert row["bias_lo"] < row["bias"] < row["bias_hi"]


def test_paired_difference_of_an_estimator_with_itself_is_zero():
    ps = random_set()
    ps2 = PredictionSet.build(ps.frame, {"A": ps.raw("A"), "A2": ps.raw("A").copy()})
    ev = evaluate(ps2, EvalConfig(), pairs=[("A", "A2")])
    row = ev.paired.iloc[0]
    assert row["d_rmse"] == 0.0 and row["d_rmse_lo"] == 0.0 and row["d_rmse_hi"] == 0.0


def test_paired_difference_finds_the_better_estimator():
    ev = evaluate(random_set(), EvalConfig(), pairs=[("A", "B")])
    row = ev.paired.iloc[0]
    # A has noise SD 2, B noise SD 1 plus bias 0.5: A is clearly worse
    assert row["d_rmse_lo"] > 0


def test_debiasing_recovers_autocorrelation_measured_in_short_strata():
    rng = np.random.default_rng(21)
    sizes = [11] * 16
    estimates = [bootstrap.pooled_lag1([ar1(s, 0.5, rng) for s in sizes]) for _ in range(200)]
    mean_estimate = float(np.mean(estimates))
    assert mean_estimate < 0.45  # short strata bias the plain estimate toward zero
    debiased = bootstrap.debias_rho(mean_estimate, sizes, n_sim=300, seed=22)
    assert debiased == pytest.approx(0.5, abs=0.05)


# --- residual autocorrelation (D20 check) --------------------------------------------------


def ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi**2) * rng.normal()
    return x


def test_autocorrelation_recovers_an_ar1_coefficient():
    rng = np.random.default_rng(0)
    x = ar1(4000, 0.6, rng)
    per_cycle = pd.DataFrame(
        {"battery": "B0005", "cycle": np.arange(1, 4001), "stratum": "c0", "value": x}
    )
    acf = residuals.autocorrelation(per_cycle, "value", lags=(1, 2), demean=True).set_index("lag")
    assert acf.loc[1, "acf"] == pytest.approx(0.6, abs=0.05)
    assert acf.loc[2, "acf"] == pytest.approx(0.36, abs=0.05)


def test_autocorrelation_pairs_never_cross_strata():
    per_cycle = pd.DataFrame(
        {
            "battery": "B0005",
            "cycle": np.arange(1, 11),
            "stratum": ["a"] * 5 + ["b"] * 5,
            "value": np.arange(10.0),
        }
    )
    acf = residuals.autocorrelation(per_cycle, "value", lags=(1,), demean=True).set_index("lag")
    assert acf.loc[1, "n_pairs"] == 8


def test_demeaning_removes_offsets_between_strata():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=40)
    per_cycle = pd.DataFrame(
        {
            "battery": "B0005",
            "cycle": np.arange(1, 41),
            "stratum": np.repeat(["a", "b", "c", "d"], 10),
            # big fold offsets, independent noise inside each stratum
            "value": np.repeat([5.0, -5.0, 5.0, -5.0], 10) + noise,
        }
    )
    raw = residuals.autocorrelation(per_cycle, "value", lags=(1,), demean=False)
    dem = residuals.autocorrelation(per_cycle, "value", lags=(1,), demean=True)
    assert raw["acf"].iloc[0] > 0.8
    assert abs(dem["acf"].iloc[0]) < 0.4


def persistent_set(phi: float, scale: float = 2.0, seed: int = 0) -> PredictionSet:
    """Errors with a per-cycle offset that follows an AR(1) over the cycles of each stratum."""
    rng = np.random.default_rng(seed)
    cycles = {
        (b, k): np.linspace(99.0, 0.0, 20).tolist()
        for b in ("B0005", "B0007")
        for k in range(1, 89)
    }
    base = base_frame(
        cycles, stratum=lambda k: f"c{(k - 1) // 11}", stage=lambda k: f"L{1 + (k - 1) // 22}"
    )
    offset = {}
    for s in range(8):
        z = ar1(11, phi, rng)
        for i, k in enumerate(range(1 + 11 * s, 12 + 11 * s)):
            offset[k] = scale * z[i]
    per_row = np.array([offset[int(k)] for k in base["cycle"]])
    shift = per_row + rng.normal(0.0, 0.5, len(base))
    return PredictionSet.build(base, {"m": base["soc_true"].to_numpy() + shift})


def test_written_tables_hold_every_scheme_and_estimator(tmp_path):
    ev = evaluate(random_set(), EvalConfig(window_s=1000.0))
    paths = write_evaluations({"main": ev, "temporal": ev}, tmp_path)
    overall = pd.read_csv(tmp_path / "metrics.csv")
    assert set(zip(overall.scheme, overall.estimator, strict=True)) == {
        ("main", "A"),
        ("main", "B"),
        ("temporal", "A"),
        ("temporal", "B"),
    }
    assert {"rmse", "rmse_lo", "rmse_hi", "p95_abs", "max_cycle", "clip_rate"} <= set(
        overall.columns
    )
    by_group = pd.read_csv(tmp_path / "metrics_by_group.csv")
    assert "all" not in set(by_group.grouping)
    assert all(p.exists() for p in paths)


def test_predictions_that_came_with_a_different_label_are_rejected():
    base = base_frame({("B0005", 1): [10.0, 20.0, 30.0]})
    index = pd.MultiIndex.from_tuples(
        [("B0005", 1, 0), ("B0005", 1, 1), ("B0005", 1, 2)], names=["battery", "cycle", "sample"]
    )
    preds = {"lstm": pd.Series([11.0, 19.0, 31.0], index=index)}
    same = {"lstm": pd.Series([10.0, 20.0, 30.0], index=index)}
    assert PredictionSet.build(base, preds, labels=same).estimators == ("lstm",)
    shifted = {"lstm": pd.Series([10.0, 20.0, 30.5], index=index)}
    with pytest.raises(ValueError, match="label"):
        PredictionSet.build(base, preds, labels=shifted)


def chunked_ar1(phi: float, seed: int) -> pd.DataFrame:
    """Per-cycle values of two cells: one AR(1) over 88 cycles each, cut into 8 chunks of 11."""
    rng = np.random.default_rng(seed)
    parts = []
    for b in ("B0005", "B0007"):
        x = ar1(88, phi, rng)
        parts.append(
            pd.DataFrame(
                {
                    "battery": b,
                    "cycle": np.arange(1, 89),
                    "stratum": [f"c{(k - 1) // 11}" for k in range(1, 89)],
                    "value": x,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_persistent_residuals_trip_the_lag_six_gate():
    table = residuals.persistence(chunked_ar1(0.95, seed=3), "value", n_sim=200, seed=4)
    lag6 = table[table["lag"] == 6]
    assert (lag6["acf_implied"] > 0.5).all()
    # removing each 11-cycle chunk's mean drives the plain lag-6 estimate negative
    assert (lag6["acf_demeaned"] < 0.2).all()


def test_weakly_persistent_residuals_stay_under_the_gate():
    table = residuals.persistence(chunked_ar1(0.3, seed=5), "value", n_sim=200, seed=6)
    assert (table.loc[table["lag"] == 6, "acf_implied"] < 0.2).all()
    assert set(table.columns) >= {"battery", "lag", "n_pairs", "acf_demeaned", "acf_raw", "phi"}


def test_a_scheme_note_reaches_the_metrics_file(tmp_path):
    import json

    ev = evaluate(random_set(), EvalConfig())
    note = "single forward fold: optimistic"
    write_evaluations({"main": ev, "temporal": ev}, tmp_path, notes={"temporal": note})
    written = json.loads((tmp_path / "metrics.json").read_text())
    assert written["temporal"]["note"] == note
    assert written["main"]["note"] == ""


# --- chunk-level intervals (decision D30) ----------------------------------------------------


def test_each_jackknife_row_leaves_out_one_chunk():
    strata = {"a": [1, 2, 3], "b": [4, 5], "c": [6, 7, 8, 9]}
    cycles, clusters, w = bootstrap.cluster_weights(units(strata))
    assert clusters == ["a", "b", "c"]
    assert list(cycles) == list(range(1, 10))
    for g, name in enumerate(clusters):
        dropped = {int(c) for c, k in zip(cycles, w[g], strict=True) if k == 0}
        assert dropped == set(strata[name])


def test_jackknife_interval_of_a_mean_is_the_t_interval_of_the_chunk_means():
    # equal chunks: the delete-one-chunk jackknife SE of a mean is s / sqrt(G)
    chunk_means = np.array([1.0, 2.0, 4.0, 3.0, 5.0])
    g = len(chunk_means)
    loo = (chunk_means.sum() - chunk_means) / (g - 1)
    point = float(chunk_means.mean())
    lo, hi = bootstrap.jackknife_ci(loo, point, level=0.95)
    half = student_t.ppf(0.975, g - 1) * chunk_means.std(ddof=1) / np.sqrt(g)
    assert (lo, hi) == pytest.approx((point - half, point + half))


def test_log_scale_intervals_stay_positive_and_need_three_chunks():
    lo, hi = bootstrap.jackknife_ci(np.array([0.2, 1.0, 3.0]), 1.0, level=0.95, log=True)
    assert 0 < lo < 1.0 < hi
    assert np.isnan(bootstrap.jackknife_ci(np.array([0.9, 1.1]), 1.0, level=0.95)).all()


def test_rmse_intervals_stay_positive_when_cycle_errors_persist():
    ev = evaluate(persistent_set(0.95), EvalConfig())
    top = ev.metrics[ev.metrics.grouping == "all"].iloc[0]
    assert 0 < top["rmse_lo"] < top["rmse"] < top["rmse_hi"]
    assert top["mae_lo"] > 0 and top["r2_hi"] <= 1.0


def test_groups_held_by_fewer_than_three_chunks_get_no_interval():
    # random_set: three chunks of four cycles; each life stage spans two of them
    ev = evaluate(random_set(), EvalConfig())
    stage = ev.metrics[(ev.metrics.grouping == "stage") & (ev.metrics.estimator == "A")]
    assert bool(stage["rmse_lo"].isna().all()) and bool((stage["n_chunks"] == 2).all())
    whole = ev.metrics[(ev.metrics.grouping == "all") & (ev.metrics.estimator == "A")].iloc[0]
    assert whole["n_chunks"] == 3 and np.isfinite(whole["rmse_lo"])


def test_chunk_intervals_cover_far_better_than_the_cycle_bootstrap_when_chunks_differ():
    cov = bootstrap.coverage_study(
        [11] * 8, sigma_b=0.8, sigma_w=0.3, rho_w=0.5, n_sim=200, n_boot=200, seed=3
    )
    assert cov["chunk_jackknife"] >= 0.85
    assert cov["cycle_bootstrap"] <= 0.6


def test_interval_check_reports_both_layouts_for_every_estimator():
    details = interval_check(persistent_set(0.7), ["m"], EvalConfig(), n_sim=40, n_boot=40, seed=1)
    entry = details["estimators"]["m"]
    assert details["n_chunks"] == 8 and details["test_sizes"] == [10, 10, 10, 10]
    for layout in ("coverage_validation", "coverage_test"):
        assert set(entry[layout]) == {"chunk_jackknife", "cycle_bootstrap"}
    # persistent_set has no chunk effect, only an AR(1) inside each chunk: once the persistence
    # is allowed for, the between-chunk SD is small and the within-chunk SD carries the spread
    assert 0.0 <= entry["sigma_between"] < entry["sigma_within"]
    assert 0.0 <= entry["rho_within"] <= 0.95


# --- review fixes before S3 (2026-10-25) ------------------------------------------------------


def test_r2_interval_is_symmetric_on_log_one_minus_r2_and_stays_below_one():
    # 1 - R² is proportional to the MSE, so it gets the same log scale as RMSE: no cap at 1
    ev = evaluate(persistent_set(0.95), EvalConfig())
    top = ev.metrics[ev.metrics.grouping == "all"].iloc[0]
    assert top["r2_lo"] < top["r2"] < top["r2_hi"] < 1.0
    assert np.log(1 - top["r2_lo"]) + np.log(1 - top["r2_hi"]) == pytest.approx(
        2 * np.log(1 - top["r2"])
    )


def strict_json(text: str) -> Any:
    import json

    def reject(token: str) -> object:
        raise ValueError(f"bare {token} is not JSON")

    return json.loads(text, parse_constant=reject)


def test_missing_intervals_are_written_as_null_json(tmp_path):
    # one chunk only (like the temporal scheme): no interval anywhere, and strict parsers
    # (JavaScript's JSON.parse, jq) must still read the file
    ev = evaluate(random_set(n_cycles=4), EvalConfig())
    write_evaluations({"temporal": ev}, tmp_path)
    data = strict_json((tmp_path / "metrics.json").read_text())
    assert data["temporal"]["estimators"]["A"]["rmse"]["ci"] == [None, None]


def test_json_text_turns_non_finite_numbers_into_null():
    from soc_estimation.evaluation import report

    obj = {"a": float("nan"), "b": [np.float64(np.inf), 1.5, np.int64(2)], "c": (np.nan, "x")}
    assert strict_json(report.json_text(obj)) == {"a": None, "b": [None, 1.5, 2], "c": [None, "x"]}


def test_chunk_spreads_allow_for_persistence_inside_chunks():
    # log MSE per cycle = chunk effect + AR(1) inside the chunk; the plain moment estimates
    # shrink the within-chunk SD and inflate the between-chunk SD when the AR(1) persists
    rng = np.random.default_rng(31)
    sizes, sigma_b, sigma_w, rho = [11] * 8, 0.5, 0.4, 0.87
    var_b, var_w = [], []
    for _ in range(400):
        x = bootstrap._two_level(rng, sizes, sigma_b, sigma_w, rho)
        series = np.split(x, np.cumsum(sizes)[:-1])
        b, w = bootstrap.chunk_spreads(series, rho)
        var_b.append(b**2)
        var_w.append(w**2)
    assert np.mean(var_w) == pytest.approx(sigma_w**2, rel=0.08)
    assert np.mean(var_b) == pytest.approx(sigma_b**2, rel=0.2)


def test_inverting_a_simulated_curve_never_goes_backwards():
    # Monte Carlo noise can make the expected-estimate curve dip; the dip is lifted to the
    # running maximum, so a larger observed value never maps to a smaller coefficient
    grid = [0.0, 0.3, 0.6, 0.9]
    expected = [0.0, 0.5, 0.2, 0.6]  # read as [0.0, 0.5, 0.5, 0.6]
    out = [bootstrap.invert_curve(o, expected, grid) for o in np.linspace(-0.1, 0.7, 81)]
    assert np.all(np.diff(out) >= 0)
    assert out[0] == 0.0 and out[-1] == 0.9
    assert bootstrap.invert_curve(0.55, expected, grid) == pytest.approx(0.75, abs=1e-6)
