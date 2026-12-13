"""Search jobs of LR, SVR and ANN (decisions D32-D34) on small synthetic folds."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from soc_estimation.models import svr, tune
from soc_estimation.models.ann import AnnModel
from soc_estimation.models.budget import QUICK
from soc_estimation.models.search import Slots, clipped_rmse


def problem(n_cycles: int = 8, rows: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    keys = pd.DataFrame({"battery": "B0005", "cycle": np.repeat(np.arange(1, n_cycles + 1), rows)})
    v = rng.uniform(3.0, 4.1, len(keys))
    t = rng.uniform(24.0, 40.0, len(keys))
    y = np.clip(100.0 / (1.0 + np.exp(-6.0 * (v - 3.6))) - 0.5 * (t - 32.0), 0, 100)
    x = np.column_stack([v, t])
    half = keys["cycle"].to_numpy() <= n_cycles // 2
    masks = [(~half, half), (half, ~half)]
    return x, y, masks, keys


def test_lr_search_keeps_every_alpha_and_returns_the_best_ones_predictions():
    x, y, masks, _ = problem()
    budget = replace(QUICK, lr_alphas=(0.0, 10.0, 1e6))
    t = tune.tune_lr(x, y, masks, budget)
    assert list(t.trials["alpha"]) == [0.0, 10.0, 1e6]
    best = t.trials.sort_values("rmse").iloc[0]
    assert t.params == {"alpha": float(best["alpha"])}
    assert clipped_rmse(t.oof, y) == pytest.approx(best["rmse"])


def test_lr_alternatives_are_reported_but_not_chosen():
    x, y, masks, _ = problem()
    t = tune.tune_lr(x, y, masks, replace(QUICK, lr_degrees=(2, 3)), alternatives=True)
    alt = t.tables["lr_alternatives"]
    assert list(alt["degree"]) == [2, 3]
    assert set(t.params) == {"alpha"}


def test_svr_search_runs_both_stages_and_picks_the_best_full_size_config():
    x, y, masks, keys = problem()
    budget = replace(QUICK, svr_grid={"C": [10.0, 100.0], "gamma": [0.3, 1.0], "epsilon": [0.5]})
    t = tune.tune_svr(x, y, masks, keys, budget)
    stages = t.trials.groupby("stage").size().to_dict()
    assert stages[1] >= 4 and stages[2] == budget.svr_top
    stage2 = t.trials.loc[t.trials["stage"].to_numpy() == 2]
    second = stage2.sort_values(by="rmse").iloc[0]
    assert t.params == {
        "C": float(second["C"]),
        "gamma": float(second["gamma"]),
        "epsilon": float(second["epsilon"]),
    }
    assert "seconds" not in t.trials.columns and len(t.timing) == len(t.trials)


def test_svr_grid_grows_when_the_best_value_is_on_an_edge():
    x, y, masks, keys = problem()
    # gamma far too small on this problem: the best gamma sits on the upper edge
    budget = replace(
        QUICK, svr_grid={"C": [100.0], "gamma": [0.001, 0.01], "epsilon": [0.5]}, svr_extend=1
    )
    t = tune.tune_svr(x, y, masks, keys, budget)
    assert t.trials["gamma"].max() == pytest.approx(0.1)


def test_svr_search_never_grows_c_past_the_cap():
    x, y, masks, keys = problem()
    # C = 0.01 underfits badly, so the best C sits on the upper edge and would grow the grid
    budget = replace(
        QUICK, svr_grid={"C": [0.01, 10000.0], "gamma": [0.3], "epsilon": [0.5]}, svr_extend=1
    )
    t = tune.tune_svr(x, y, masks, keys, budget)
    stage1 = t.trials.loc[t.trials["stage"].to_numpy() == 1]
    assert stage1.sort_values(by="rmse").iloc[0]["C"] == pytest.approx(10000.0)
    assert t.trials["C"].max() == pytest.approx(10000.0)


def test_svr_search_gives_the_same_result_with_slots_and_parallel_folds():
    x, y, masks, keys = problem()
    budget = replace(QUICK, svr_grid={"C": [10.0, 100.0], "gamma": [0.3, 1.0], "epsilon": [0.5]})
    plain = tune.tune_svr(x, y, masks, keys, budget, audit=True)
    slotted = tune.tune_svr(x, y, masks, keys, budget, audit=True, slots=Slots(2))
    pd.testing.assert_frame_equal(plain.trials, slotted.trials)
    pd.testing.assert_frame_equal(plain.tables["svr_audit"], slotted.tables["svr_audit"])
    np.testing.assert_array_equal(plain.oof, slotted.oof)
    assert plain.params == slotted.params


def test_svr_audit_scores_settings_at_full_size():
    x, y, masks, keys = problem()
    t = tune.tune_svr(x, y, masks, keys, QUICK, audit=True)
    assert set(t.tables) == {"svr_audit"}
    assert {"picked", "rmse_stage1", "rmse_full"} <= set(t.tables["svr_audit"].columns)


def test_the_cost_study_times_folds_one_after_another_and_keeps_every_alpha():
    x, y, masks, keys = problem()
    budget = replace(QUICK, nystroem=(10, 20))
    params = {"C": 100.0, "gamma": 0.3, "epsilon": 0.5}
    tables = tune.svr_cost(x, y, masks, keys, params, budget)
    curve, nys = tables["svr_learning_curve"], tables["svr_nystroem"]
    assert list(curve["every"]) == list(QUICK.svr_curve_every)
    assert (curve["n_support"] > 0).all() and (curve["seconds"] > 0).all()
    assert len(nys) == 2 * len(svr.NYSTROEM_ALPHAS)
    for n in sorted(set(nys["n_components"].astype(int))):
        rows = nys[nys["n_components"] == n]
        flagged = rows["best"].astype(bool).to_numpy()
        assert int(flagged.sum()) == 1
        rmse = rows["rmse"].to_numpy(dtype=float)
        assert rmse[flagged][0] <= rmse.min() + 1e-12


def test_ann_search_reproduces_its_best_trial_with_the_search_seed():
    x, y, masks, _ = problem()
    t = tune.tune_ann(x, y, masks, QUICK, n_trials=2, n_startup=1)
    seeds = t.tables["ann_seeds"].set_index("seed")
    assert seeds.loc[0, "rmse"] == pytest.approx(t.trials["rmse"].min(), abs=0)
    assert seeds.loc[0, "role"] == "search"
    assert {"trial", "fold", "epoch", "val_rmse"} <= set(t.tables["ann_curves"].columns)


def test_ann_primary_predictions_come_from_a_seed_the_search_never_used():
    x, y, masks, _ = problem()
    t = tune.tune_ann(x, y, masks, QUICK, n_trials=2, n_startup=1)
    primary = QUICK.ann_primary_seed
    assert primary != QUICK.ann_seeds[0]
    seeds = t.tables["ann_seeds"].set_index("seed")
    assert clipped_rmse(t.oof, y) == pytest.approx(seeds.loc[primary, "rmse"], abs=0)
    assert seeds.loc[primary, "role"] == "primary"
    assert set(t.extra_oof) == {f"seed{s}" for s in QUICK.ann_seeds if s != primary}


def test_final_fits_follow_the_selected_parameters():
    x, y, _, _ = problem()
    lr = tune.fit_final("LR", {"alpha": 0.0}, x, y)
    assert lr.predict(x).shape == y.shape
    params = tune.tune_ann(x, y, problem()[2], QUICK, 1, 1).params
    ann = tune.fit_final("ANN", params, x, y, seed=1)
    assert isinstance(ann, AnnModel) and ann.seed == 1


def test_the_audit_always_covers_every_stage_two_config_and_so_the_chosen_one():
    x, y, masks, keys = problem()
    budget = replace(
        QUICK,
        svr_grid={"C": [10.0, 100.0], "gamma": [0.3, 1.0], "epsilon": [0.5, 1.0]},
        svr_extend=0,
        svr_top=3,
        svr_audit_top=1,
        svr_audit_random=1,
        nystroem=(10,),
    )
    t = tune.tune_svr(x, y, masks, keys, budget, audit=True)
    audit = t.tables["svr_audit"]
    audited = set(zip(audit["C"], audit["gamma"], audit["epsilon"], strict=True))
    stage2 = t.trials[t.trials["stage"] == 2]
    assert set(zip(stage2["C"], stage2["gamma"], stage2["epsilon"], strict=True)) <= audited
    assert (t.params["C"], t.params["gamma"], t.params["epsilon"]) in audited
    assert len(audit) == len(audited)  # no configuration twice
