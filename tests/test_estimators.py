"""LR, SVR and ANN wrappers, cross-validation, searches, the coulomb-counting reference
and freezing."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from soc_estimation.models import ann, freeze, linear, reference, search, svr
from soc_estimation.models.features import FeatureSpec


def data(n: int = 1200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two inputs shaped like V and T and a smooth nonlinear target in % SOC."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(3.0, 4.1, n)
    t = rng.uniform(24.0, 40.0, n)
    y = 100.0 / (1.0 + np.exp(-6.0 * (v - 3.6))) - 0.5 * (t - 32.0) + rng.normal(0.0, 0.3, n)
    return np.column_stack([v, t]), y


def halves(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    first = np.arange(n) < n // 2
    return [(~first, first), (first, ~first)]


# --- linear regression ---------------------------------------------------------------------


def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = 3.0 + 2.0 * x[:, 0] - 5.0 * x[:, 1]
    model = linear.make_linear(alpha=0.0).fit(x, y)
    np.testing.assert_allclose(model.predict(x), y, atol=1e-9)
    raw = linear.raw_coefficients(model)
    np.testing.assert_allclose(raw, [2.0, -5.0], atol=1e-9)


def test_strong_ridge_shrinks_predictions_toward_the_mean():
    x, y = data()
    weak = linear.make_linear(alpha=1e-3).fit(x, y).predict(x)
    strong = linear.make_linear(alpha=1e7).fit(x, y).predict(x)
    assert np.std(strong) < 0.05 * np.std(weak)
    assert np.mean(strong) == pytest.approx(np.mean(y), abs=1e-6)


# --- cross-validation ------------------------------------------------------------------------


class TrainMean:
    """Predicts the mean target of the rows it was fitted on."""

    def fit(self, x, y):
        self.value = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.value)


def test_cross_validation_fits_on_training_rows_and_predicts_validation_rows():
    y = np.array([10.0, 20.0, 30.0, 70.0, 80.0, 90.0])
    x = np.zeros((6, 1))
    result = search.cross_validate(TrainMean, x, y, halves(6))
    # first half validated by a model fitted on the second half (mean 80) and vice versa
    np.testing.assert_array_equal(result.oof, [80.0, 80.0, 80.0, 20.0, 20.0, 20.0])
    assert result.fold_rmse == pytest.approx((np.sqrt((70**2 + 60**2 + 50**2) / 3),) * 2)
    assert result.rmse == pytest.approx(np.sqrt((70**2 + 60**2 + 50**2) / 3))


def test_cross_validation_scores_clipped_predictions():
    class Big:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.full(len(x), 130.0)

    y = np.full(4, 100.0)
    result = search.cross_validate(Big, np.zeros((4, 1)), y, halves(4))
    assert result.rmse == 0.0
    assert (result.oof == 130.0).all()  # raw values are kept


def test_cross_validation_can_subsample_the_training_rows():
    y = np.arange(8, dtype=float)
    first = np.arange(8) < 4
    masks = [(~first, first)]
    result = search.cross_validate(
        TrainMean, np.zeros((8, 1)), y, masks, subsample=lambda m: m & (np.arange(8) % 2 == 0)
    )
    assert result.oof[0] == pytest.approx(np.mean([4.0, 6.0]))


def test_rows_not_validated_by_any_fold_stay_empty():
    y = np.arange(6, dtype=float)
    val = np.array([True, True, False, False, False, False])
    train = np.array([False, False, False, True, True, True])
    result = search.cross_validate(TrainMean, np.zeros((6, 1)), y, [(train, val)])
    assert np.isnan(result.oof[2:]).all() and np.isfinite(result.oof[:2]).all()


# --- grid search -----------------------------------------------------------------------------


def test_grid_records_every_config_in_order_whatever_the_worker_count():
    configs = [{"a": a, "b": b} for a in (1, 2, 3) for b in (10, 20)]

    def score(cfg):
        return {"rmse": cfg["a"] * 100 + cfg["b"]}

    one = search.run_grid(configs, score, workers=1)
    many = search.run_grid(configs, score, workers=4)
    pd.testing.assert_frame_equal(one, many)
    assert list(one["rmse"]) == [110, 120, 210, 220, 310, 320]
    assert list(one["trial"]) == list(range(6))


def test_slots_cap_how_many_fits_run_at_once_and_the_cap_can_be_raised():
    slots = search.Slots(2)
    lock = threading.Lock()
    running, peak = [0], [0]

    def work(_):
        with slots.take():
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.05)
            with lock:
                running[0] -= 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(8)))
    assert peak[0] == 2
    slots.resize(4)
    peak[0] = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(8)))
    assert peak[0] == 4


def test_raising_the_cap_wakes_fits_that_are_waiting():
    slots = search.Slots(1)
    entered = threading.Event()

    def waiter():
        with slots.take():
            entered.set()

    with slots.take():
        thread = threading.Thread(target=waiter)
        thread.start()
        assert not entered.wait(0.1)
        slots.resize(2)
        assert entered.wait(2.0)
    thread.join()


def test_cross_validation_with_slots_and_parallel_folds_gives_the_same_result():
    x, y = data()
    masks = halves(len(y))

    def make():
        return svr.make_svr(C=100.0, gamma=0.5, epsilon=0.3)

    plain = search.cross_validate(make, x, y, masks)
    slotted = search.cross_validate(make, x, y, masks, fold_workers=2, slots=search.Slots(1))
    np.testing.assert_array_equal(plain.oof, slotted.oof)
    assert plain.fold_rmse == slotted.fold_rmse


# --- SVR -------------------------------------------------------------------------------------


def test_svr_fits_a_curve_a_line_cannot():
    x, y = data()
    masks = halves(len(y))
    rbf = search.cross_validate(lambda: svr.make_svr(C=100.0, gamma=0.5, epsilon=0.3), x, y, masks)
    lin = search.cross_validate(lambda: linear.make_linear(0.0), x, y, masks)
    assert rbf.rmse < 0.5 * lin.rmse


def test_every_nth_row_of_each_cycle_is_kept():
    keys = pd.DataFrame({"battery": ["B0005"] * 6 + ["B0007"] * 6, "cycle": [1] * 6 + [1] * 6})
    mask = np.ones(12, dtype=bool)
    mask[0] = False
    kept = svr.every_nth(keys, mask, 2)
    # B0005: rows 1..5 are eligible -> positions 0, 2, 4 of them = rows 1, 3, 5; B0007: 6, 8, 10
    assert list(np.flatnonzero(kept)) == [1, 3, 5, 6, 8, 10]


def test_stage_two_takes_the_best_distinct_c_gamma_pairs_with_their_best_epsilon():
    trials = pd.DataFrame(
        {
            "C": [1, 1, 10, 10, 100, 100],
            "gamma": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            "epsilon": [0.1, 1.0, 0.1, 1.0, 0.1, 1.0],
            "rmse": [5.0, 4.0, 3.0, 3.5, 6.0, 7.0],
        }
    )
    top = svr.top_pairs(trials, k=2)
    assert list(zip(top["C"], top["epsilon"], strict=True)) == [(10, 0.1), (1, 1.0)]


def test_grid_grows_past_an_edge_that_holds_the_best_value():
    grid = {"C": [1.0, 10.0, 100.0], "gamma": [0.1, 1.0], "epsilon": [0.3]}
    best = {"C": 100.0, "gamma": 0.1, "epsilon": 0.3}
    grown = svr.extend_grid(grid, best)
    assert grown["C"] == pytest.approx([1.0, 10.0, 100.0, 1000.0])
    assert grown["gamma"] == pytest.approx([0.01, 0.1, 1.0])
    inner = svr.extend_grid(grid, {"C": 10.0, "gamma": 1.0, "epsilon": 0.3})
    assert inner["C"] == grid["C"] and inner["gamma"] == pytest.approx([0.1, 1.0, 10.0])


def test_c_never_grows_past_the_top_of_the_full_grid():
    assert svr.C_MAX == max(svr.GRID["C"]) == 1e4
    grid = {"C": [1000.0, 3162.0, 10000.0], "gamma": [0.1, 1.0], "epsilon": [0.3]}
    top = svr.extend_grid(grid, {"C": 10000.0, "gamma": 1.0, "epsilon": 0.3})
    assert top["C"] == grid["C"]
    assert top["gamma"] == pytest.approx([0.1, 1.0, 10.0])
    low = svr.extend_grid(grid, {"C": 1000.0, "gamma": 0.1, "epsilon": 0.3})
    assert len(low["C"]) == 4 and low["C"][0] == pytest.approx(316.2, rel=1e-3)


# --- ANN -------------------------------------------------------------------------------------

SMALL = ann.AnnConfig(
    n_layers=2,
    width=16,
    activation="silu",
    dropout=0.1,
    weight_decay=1e-4,
    lr=3e-3,
    batch_size=256,
    epochs=20,
)


def test_ann_training_is_identical_for_the_same_seed():
    x, y = data(600)
    a = ann.AnnModel(SMALL, seed=3).fit(x, y).predict(x)
    b = ann.AnnModel(SMALL, seed=3).fit(x, y).predict(x)
    c = ann.AnnModel(SMALL, seed=4).fit(x, y).predict(x)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_ann_learns_the_curve_and_logs_one_point_per_epoch():
    x, y = data(1200)
    config = ann.AnnConfig(**{**SMALL.as_dict(), "batch_size": 64, "epochs": 60})
    model = ann.AnnModel(config, seed=0).fit(x[:800], y[:800], x_val=x[800:], y_val=y[800:])
    rmse = float(np.sqrt(np.mean((model.predict(x[800:]) - y[800:]) ** 2)))
    assert rmse < 0.3 * float(np.std(y[800:]))
    assert len(model.curve) == config.epochs
    assert model.curve[-1]["val_rmse"] < model.curve[0]["val_rmse"]


def test_ann_layers_share_one_width():
    net = ann.AnnModel(SMALL, seed=0).build(n_inputs=5)
    widths = [m.out_features for m in net.modules() if hasattr(m, "out_features")]
    assert widths == [16, 16, 1]


# --- optuna ----------------------------------------------------------------------------------


def toy_objective(trial):
    x = trial.suggest_float("x", -5.0, 5.0)
    k = trial.suggest_categorical("k", [1, 2, 3])
    return (x - 1.0) ** 2 + k


def test_optuna_search_is_reproducible_and_keeps_every_trial():
    a = search.run_optuna(toy_objective, n_trials=25, seed=0, n_startup=5)
    b = search.run_optuna(toy_objective, n_trials=25, seed=0, n_startup=5)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 25
    assert set(a.columns) >= {"trial", "value", "x", "k", "state"}
    assert not any(c.startswith("datetime") or c == "duration" for c in a.columns)
    assert a["value"].min() < 1.5


# --- coulomb-counting reference ----------------------------------------------------------------


def test_reference_counts_charge_against_the_previous_capacity():
    rows = pd.DataFrame(
        {
            "battery": ["B0005"] * 3 + ["B0005"] * 3,
            "cycle": [1, 1, 1, 2, 2, 2],
            "sample": [2, 3, 4, 2, 3, 4],
            "time_s": [0.0, 1800.0, 3600.0, 0.0, 1800.0, 3600.0],
            "current_a": [-1.0] * 6,
            "soc_prev": [np.nan, np.nan, np.nan, 0.9, 0.6, 0.3],
        }
    )
    got = reference.cc_prev(rows)
    # cycle 1 has no previous capacity: the rated 2.0 Ah is used, 1 A for 0.5 h and 1 h
    np.testing.assert_allclose(got, [100.0, 75.0, 50.0, 90.0, 60.0, 30.0])


# --- freezing --------------------------------------------------------------------------------


def test_a_frozen_model_predicts_the_same_after_loading(tmp_path):
    x, y = data(400)
    model = svr.make_svr(C=10.0, gamma=0.5, epsilon=0.3).fit(x, y)
    spec = FeatureSpec("inst", 0.0)
    entry = freeze.save(model, tmp_path / "svr.joblib", spec, {"C": 10.0})
    loaded = freeze.load(entry, tmp_path)
    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))


def test_a_changed_model_file_is_refused(tmp_path):
    x, y = data(300)
    model = linear.make_linear(0.0).fit(x, y)
    entry = freeze.save(model, tmp_path / "lr.joblib", FeatureSpec("inst", 0.0), {})
    other = linear.make_linear(0.0).fit(x, y + 1.0)
    freeze.save(other, tmp_path / "lr.joblib", FeatureSpec("inst", 0.0), {})
    with pytest.raises(ValueError, match="hash"):
        freeze.load(entry, tmp_path)


def test_a_frozen_ann_round_trips(tmp_path):
    x, y = data(300)
    model = ann.AnnModel(SMALL, seed=0).fit(x, y)
    entry = freeze.save(model, tmp_path / "ann.pt", FeatureSpec("inst", 0.0), {"seed": 0})
    np.testing.assert_array_equal(freeze.load(entry, tmp_path).predict(x), model.predict(x))


def test_parameter_hash_ignores_how_the_file_was_written(tmp_path):
    x, y = data(300)
    a = freeze.save(
        linear.make_linear(0.0).fit(x, y), tmp_path / "a.joblib", FeatureSpec("inst", 0.0), {}
    )
    b = freeze.save(
        linear.make_linear(0.0).fit(x, y), tmp_path / "b.joblib", FeatureSpec("inst", 0.0), {}
    )
    assert a["param_sha256"] == b["param_sha256"]


def test_a_model_file_does_not_depend_on_which_str_objects_name_its_attributes(tmp_path):
    # pickle writes a name once and then refers back to it only when it is the same object;
    # whether two equal names are one object depends on what the process loaded before, so
    # the same model could be written as different bytes by two runs
    x, y = data(300)
    a = linear.make_linear(0.0).fit(x, y)
    b = linear.make_linear(0.0).fit(x, y)
    ridge = b.steps[-1][1]
    ridge.__dict__ = {"".join([k[:1], k[1:]]): v for k, v in ridge.__dict__.items()}
    assert any(k1 == k2 and k1 is not k2 for k1 in vars(ridge) for k2 in vars(a.steps[-1][1]))
    spec = FeatureSpec("inst", 0.0)
    first = freeze.save(a, tmp_path / "a.joblib", spec, {})
    second = freeze.save(b, tmp_path / "b.joblib", spec, {})
    assert first["file_sha256"] == second["file_sha256"]


def test_long_runs_log_about_a_hundred_curve_points_and_always_the_last_epoch():
    x, y = data(300)
    config = ann.AnnConfig(**{**SMALL.as_dict(), "epochs": 250, "batch_size": 512})
    model = ann.AnnModel(config, seed=0).fit(x, y, x_val=x, y_val=y)
    epochs = [p["epoch"] for p in model.curve]
    assert len(epochs) <= 101
    assert epochs[-1] == 250
    assert epochs[1] - epochs[0] == 3


def test_frozen_entries_spell_out_the_input_scaling(tmp_path):
    x, y = data(300)
    entry = freeze.save(
        svr.make_svr(10.0, 0.5, 0.3).fit(x, y), tmp_path / "s.joblib", FeatureSpec("inst", 0.0), {}
    )
    np.testing.assert_allclose(entry["scaler"]["mean"], x.mean(axis=0))
    np.testing.assert_allclose(entry["scaler"]["scale"], x.std(axis=0))
    net = ann.AnnModel(SMALL, seed=0).fit(x, y)
    entry = freeze.save(net, tmp_path / "a.pt", FeatureSpec("inst", 0.0), {})
    np.testing.assert_allclose(entry["scaler"]["mean"], x.mean(axis=0))
    assert entry["scaler"]["target_mean"] == pytest.approx(float(np.mean(y)))
