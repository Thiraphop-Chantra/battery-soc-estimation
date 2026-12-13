"""The S3 LSTM regressor (decision D38): it learns from a window and is deterministic by design."""

import threading
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch
from test_features import cycle

from soc_estimation.models import freeze, lstm
from soc_estimation.models.features import history_grid

SMALL = lstm.LstmConfig(
    n_layers=1,
    hidden=16,
    dropout=0.0,
    weight_decay=1e-4,
    lr=1e-2,
    batch_size=64,
    epochs=40,
)
DEEP = lstm.LstmConfig(
    n_layers=2,
    hidden=8,
    dropout=0.2,
    weight_decay=1e-4,
    lr=3e-3,
    batch_size=64,
    epochs=4,
)


def sequences(n: int = 1000, steps: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random V and T walks; the target depends on the change over the window and the last T."""
    rng = np.random.default_rng(seed)
    v = 3.6 + np.cumsum(rng.normal(0.0, 0.02, size=(n, steps)), axis=1)
    t = 30.0 + np.cumsum(rng.normal(0.0, 0.1, size=(n, steps)), axis=1)
    x = np.stack([v, t], axis=2)
    y = 50.0 + 400.0 * (v[:, -1] - v[:, 0]) + 2.0 * (t[:, -1] - 30.0)
    return x, y


def weights_sha(model: lstm.LstmModel) -> str:
    return freeze.param_sha(model)


def test_lstm_learns_a_sequence_target():
    x, y = sequences()
    model = lstm.LstmModel(SMALL, seed=0).fit(x[:800], y[:800])
    rmse = float(np.sqrt(np.mean((model.predict(x[800:]) - y[800:]) ** 2)))
    assert rmse < 0.3 * float(np.std(y[800:]))


def test_same_seed_gives_identical_weights():
    x, y = sequences(300)
    a = lstm.LstmModel(DEEP, seed=3).fit(x, y)
    b = lstm.LstmModel(DEEP, seed=3).fit(x, y)
    c = lstm.LstmModel(DEEP, seed=4).fit(x, y)
    assert weights_sha(a) == weights_sha(b) != weights_sha(c)
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


def test_lstm_never_touches_the_global_rng():
    x, y = sequences(200)
    torch.manual_seed(123)
    np.random.seed(7)
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()[1].copy()
    model = lstm.LstmModel(DEEP, seed=0)
    model.fit(x, y, x_val=x[:50], y_val=y[:50])
    model.predict(x)
    assert torch.equal(torch_state, torch.get_rng_state())
    np.testing.assert_array_equal(numpy_state, np.random.get_state()[1])


def test_lstm_results_do_not_depend_on_the_global_rng_state():
    # another model drawing from torch's global generator (the S2 ANN does) cannot change an LSTM
    x, y = sequences(200)
    torch.manual_seed(0)
    a = lstm.LstmModel(DEEP, seed=1).fit(x, y)
    torch.manual_seed(999)
    torch.rand(1000)
    b = lstm.LstmModel(DEEP, seed=1).fit(x, y)
    assert weights_sha(a) == weights_sha(b)


def test_threaded_fits_equal_sequential_fits():
    x, y = sequences(300)
    sequential = [weights_sha(lstm.LstmModel(DEEP, seed=s).fit(x, y)) for s in range(3)]
    threaded: dict[int, str] = {}

    def fit(s: int) -> None:
        threaded[s] = weights_sha(lstm.LstmModel(DEEP, seed=s).fit(x, y))

    workers = [threading.Thread(target=fit, args=(s,)) for s in range(3)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert [threaded[s] for s in range(3)] == sequential


def test_dropout_acts_in_training_only():
    x, y = sequences(300)
    with_dropout = lstm.LstmModel(DEEP, seed=0).fit(x, y)
    np.testing.assert_array_equal(with_dropout.predict(x), with_dropout.predict(x))
    plain = lstm.LstmConfig(**{**DEEP.as_dict(), "dropout": 0.0})
    without = lstm.LstmModel(plain, seed=0).fit(x, y)
    assert not np.array_equal(with_dropout.predict(x), without.predict(x))


def test_a_batch_predicts_identically_and_other_chunk_sizes_differ_only_by_rounding(monkeypatch):
    # float32 matrix products round differently with the number of rows in a batch, so exact
    # equality across runs needs the same batches: infer.predict_by_cycle predicts per cycle
    x, y = sequences(500)
    model = lstm.LstmModel(DEEP, seed=0).fit(x, y)
    whole = model.predict(x)
    np.testing.assert_array_equal(model.predict(x), whole)
    monkeypatch.setattr(lstm, "PREDICT_CHUNK", 7)
    np.testing.assert_allclose(model.predict(x), whole, rtol=0, atol=1e-4)


def bias(layer: torch.nn.Module, name: str) -> np.ndarray:
    return cast(torch.Tensor, getattr(layer, name)).detach().numpy()


def test_forget_gate_bias_starts_at_one():
    net = lstm.LstmModel(DEEP, seed=0).build(n_signals=2)
    h = DEEP.hidden
    for layer in net.layers:
        np.testing.assert_array_equal(bias(layer, "bias_ih_l0")[h : 2 * h], 1.0)
        np.testing.assert_array_equal(bias(layer, "bias_hh_l0")[h : 2 * h], 0.0)
    other = bias(net.layers[0], "bias_ih_l0")[:h]
    assert np.all(np.abs(other) <= 1.0 / np.sqrt(h)) and np.any(other != 0.0)


def test_curve_logs_at_most_twenty_five_points_and_the_last_epoch():
    # the pilot measured each logged point at 28 % of an epoch: ~25 points keep it under 7 %
    # from 100 epochs on
    x, y = sequences(100)
    config = lstm.LstmConfig(**{**DEEP.as_dict(), "epochs": 250, "batch_size": 512})
    model = lstm.LstmModel(config, seed=0).fit(x, y, x_val=x[:20], y_val=y[:20])
    epochs = [p["epoch"] for p in model.curve]
    assert len(epochs) <= 26 and epochs[-1] == 250 and epochs[1] - epochs[0] == 10
    assert {"epoch", "train_rmse_sub4", "val_rmse"} <= set(model.curve[0])


def test_state_round_trips():
    x, y = sequences(300)
    model = lstm.LstmModel(DEEP, seed=2).fit(x, y)
    again = lstm.LstmModel.from_state(model.state())
    np.testing.assert_array_equal(again.predict(x), model.predict(x))
    # two stacked layers of 8: 4 gates × (2 + 8 + 2) and 4 × (8 + 8 + 2), plus the head 8 + 1
    assert model.n_params == 4 * 8 * 12 + 4 * 8 * 18 + 9


def test_prediction_ignores_later_rows_and_other_cycles():
    rows = pd.concat([cycle(number=1, n=120, noise=0.002), cycle(number=2, n=120, noise=0.002)])
    rows = rows.reset_index(drop=True)
    x = history_grid(rows, window_s=300.0)
    y = 100.0 * np.linspace(1.0, 0.0, len(rows))
    model = lstm.LstmModel(DEEP, seed=0).fit(x, y)
    before = model.predict(x)
    changed = rows.copy()
    later = (changed["cycle"] == 1) & (changed["sample"] > changed["sample"].iloc[60])
    changed.loc[later, "voltage_v"] -= 0.3
    changed.loc[changed["cycle"] == 2, "temperature_c"] += 5.0
    after = model.predict(history_grid(changed, window_s=300.0))
    np.testing.assert_array_equal(after[:61], before[:61])
    assert not np.array_equal(after[61:120], before[61:120])


def test_a_frozen_lstm_round_trips_and_a_changed_file_is_refused(tmp_path):
    from soc_estimation.models.features import FeatureSpec

    x, y = sequences(200)
    model = lstm.LstmModel(DEEP, seed=0).fit(x, y)
    entry = freeze.save(model, tmp_path / "lstm.pt", FeatureSpec("hist", 300.0), {"seed": 0})
    assert entry["kind"] == "lstm"
    np.testing.assert_array_equal(freeze.load(entry, tmp_path).predict(x), model.predict(x))
    assert entry["scaler"]["mean"] == pytest.approx(x.mean(axis=(0, 1)).tolist())
    other = lstm.LstmModel(DEEP, seed=1).fit(x, y)
    freeze.save(other, tmp_path / "lstm.pt", FeatureSpec("hist", 300.0), {"seed": 1})
    with pytest.raises(ValueError, match="hash"):
        freeze.load(entry, tmp_path)


def test_a_fit_without_validation_rows_logs_no_curve():
    # seed reruns and final fits pass no validation rows: their curve would draw nothing
    x, y = sequences(200)
    model = lstm.LstmModel(DEEP, seed=0).fit(x, y)
    assert model.curve == []
