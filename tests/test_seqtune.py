"""Grid inputs, the S3 budget and the LSTM search (decisions D38, D39) on small synthetic folds."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_features import cycle

from soc_estimation import paths
from soc_estimation.models import sequence
from soc_estimation.models.budget import FULL, SCHEMES
from soc_estimation.models.features import history_grid
from soc_estimation.models.lstm import LstmModel
from soc_estimation.models.search import clipped_rmse

QUICK = sequence.QUICK_SEQ


def problem(n_cycles: int = 8, rows: int = 40, steps: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    keys = pd.DataFrame({"battery": "B0005", "cycle": np.repeat(np.arange(1, n_cycles + 1), rows)})
    n = len(keys)
    v = 3.6 + np.cumsum(rng.normal(0.0, 0.02, size=(n, steps)), axis=1)
    t = 30.0 + np.cumsum(rng.normal(0.0, 0.1, size=(n, steps)), axis=1)
    x = np.stack([v, t], axis=2)
    y = np.clip(50.0 + 400.0 * (v[:, -1] - v[:, 0]) + 2.0 * (t[:, -1] - 30.0), 0.0, 100.0)
    half = keys["cycle"].to_numpy() <= n_cycles // 2
    return x, y, [(~half, half), (half, ~half)]


def test_lstm_search_keeps_every_trial_and_seed_zero_reproduces_the_best():
    x, y, masks = problem()
    t = sequence.tune_lstm(x, y, masks, QUICK, n_trials=3, n_startup=2)
    assert len(t.trials) == 3 and t.model == "LSTM"
    assert {"n_layers", "hidden", "dropout", "lr", "epochs", "fold0_rmse", "rmse"} <= set(t.trials)
    seeds = t.tables["lstm_seeds"].set_index("seed")
    assert seeds.loc[0, "rmse"] == pytest.approx(t.trials["rmse"].min(), abs=0)
    assert seeds.loc[0, "role"] == "search"
    curves = t.tables["lstm_curves"]
    assert {"trial", "fold", "epoch", "train_rmse_sub4", "val_rmse"} <= set(curves.columns)
    assert sorted(set(curves["trial"])) == [0, 1, 2]
    assert len(t.timing) == 3 and "seconds" not in t.trials.columns


def test_the_seed_check_raises_when_training_is_not_reproducible(monkeypatch):
    x, y, masks = problem()
    calls = {"n": 0}

    class Drifting(LstmModel):
        def predict(self, x):
            calls["n"] += 1
            return super().predict(x) + 1e-3 * calls["n"]

    monkeypatch.setattr(sequence, "LstmModel", Drifting)
    with pytest.raises(RuntimeError, match="not deterministic"):
        sequence.tune_lstm(x, y, masks, QUICK, n_trials=2, n_startup=1)


def test_primary_predictions_come_from_seed_one():
    x, y, masks = problem()
    t = sequence.tune_lstm(x, y, masks, QUICK, n_trials=2, n_startup=1)
    primary = QUICK.primary_seed
    assert primary == 1 != QUICK.seeds[0]
    seeds = t.tables["lstm_seeds"].set_index("seed")
    assert clipped_rmse(t.oof, y) == pytest.approx(seeds.loc[primary, "rmse"], abs=0)
    assert seeds.loc[primary, "role"] == "primary"
    assert set(t.extra_oof) == {f"seed{s}" for s in QUICK.seeds if s != primary}


def test_k_trials_then_resuming_to_n_equals_a_fresh_n_trial_search():
    x, y, masks = problem()
    saved: dict[str, dict] = {}
    computed: list[str] = []

    def store(key: str, params: dict, compute) -> dict:
        if key not in saved:
            computed.append(key)
            saved[key] = compute()
        return saved[key]

    sequence.tune_lstm(x, y, masks, QUICK, n_trials=2, n_startup=1, store=store)
    first = list(computed)
    resumed = sequence.tune_lstm(x, y, masks, QUICK, n_trials=4, n_startup=1, store=store)
    fresh = sequence.tune_lstm(x, y, masks, QUICK, n_trials=4, n_startup=1)
    assert "trial_000" in first and "trial_001" in first
    assert [k for k in computed[len(first) :] if k.startswith("trial")] == [
        "trial_002",
        "trial_003",
    ]
    pd.testing.assert_frame_equal(resumed.trials, fresh.trials)
    assert resumed.params == fresh.params
    np.testing.assert_array_equal(resumed.oof, fresh.oof)


def test_a_replayed_trial_with_other_parameters_is_refused():
    x, y, masks = problem()
    saved: dict[str, dict] = {}

    def store(key: str, params: dict, compute) -> dict:
        if key not in saved:
            saved[key] = dict(compute())
        return saved[key]

    sequence.tune_lstm(x, y, masks, QUICK, n_trials=2, n_startup=1, store=store)
    saved["trial_001"]["params"] = {**saved["trial_001"]["params"], "lr": 0.5}
    with pytest.raises(RuntimeError, match="replayed"):
        sequence.tune_lstm(x, y, masks, QUICK, n_trials=2, n_startup=1, store=store)


def test_grid_budgets_equal_the_hist_budgets_and_the_protocol():
    protocol = json.loads((paths.RESULTS / "models" / "protocol.json").read_text())["training"]
    full = sequence.FULL_SEQ
    for scheme in SCHEMES:
        key = "main/hist" if scheme == "main" else "other/hist"
        expected = (protocol["trials"][key], protocol["random_startup"][key])
        assert full.trials(scheme) == FULL.ann_budget(scheme, "hist") == expected
    assert full.trials("main") == (60, 15) and full.trials("temporal") == (30, 10)
    assert list(full.seeds) == protocol["seeds"] and full.primary_seed == protocol["primary_seed"]


def test_worker_counts_do_not_key_the_cache():
    base = sequence.seq_settings(QUICK)
    assert sequence.seq_settings(replace(QUICK, fold_workers=1, seed_workers=1)) == base
    assert sequence.seq_settings(replace(QUICK, final_every=4)) != base


def test_flat_layout_keeps_every_value_of_the_sequence():
    rows = pd.concat([cycle(number=1, n=80), cycle(number=2, n=80)]).reset_index(drop=True)
    seq_spec = sequence.GridSpec(window_s=300.0)
    flat_spec = replace(seq_spec, layout="flat")
    seq = sequence.grid_inputs(rows, seq_spec)
    flat = sequence.grid_inputs(rows, flat_spec)
    k = 17  # 300 s / 18.75 s + 1
    assert seq.shape == (160, k, 2) and flat.shape == (160, 2 * k)
    np.testing.assert_array_equal(seq, history_grid(rows, 300.0))
    np.testing.assert_array_equal(flat[:, :k], seq[:, :, 0])
    np.testing.assert_array_equal(flat[:, k:], seq[:, :, 1])
    spec = flat_spec.as_dict()
    assert spec["name"] == "grid" and spec["steps"] == k and spec["layout"] == "flat"
    assert spec["columns"][0] == "V_t-300" and spec["columns"][k - 1] == "V_t-0"
