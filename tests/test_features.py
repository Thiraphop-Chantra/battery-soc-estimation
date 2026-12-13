"""Model inputs: causal, bounded look-back of V and T on an 18.75 s grid (decisions D25-D27)."""

import numpy as np
import pandas as pd
import pytest

from soc_estimation.models.features import (
    GRID_STEP_S,
    FeatureSpec,
    history_grid,
    since_load,
    tabular_features,
)

HIST = FeatureSpec("hist", window_s=300.0)


def cycle(
    battery: str = "B0005",
    number: int = 1,
    n: int = 200,
    dt: float = 9.375,
    t0: float = 0.0,
    first_sample: int = 2,
    noise: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """One loaded discharge: V falls and T rises linearly in time (plus optional noise)."""
    rng = np.random.default_rng(seed)
    t = t0 + dt * np.arange(n)
    rel = t - t0
    return pd.DataFrame(
        {
            "battery": battery,
            "cycle": number,
            "sample": first_sample + np.arange(n),
            "time_s": t,
            "voltage_v": 4.0 - 0.0004 * rel + noise * rng.normal(size=n),
            "temperature_c": 24.0 + 0.005 * rel + noise * rng.normal(size=n),
            "current_a": np.full(n, -2.0),
        }
    )


def test_features_are_the_instant_values_and_their_changes_over_each_scale():
    rows = cycle(n=100)
    x = tabular_features(rows, HIST)
    assert list(x.columns) == [
        "voltage_v",
        "temperature_c",
        "dV_75",
        "dT_75",
        "dV_150",
        "dT_150",
        "dV_300",
        "dT_300",
    ]
    i = 60  # 562.5 s after load-on: every scale fits inside the history
    assert x["voltage_v"].iloc[i] == pytest.approx(4.0 - 0.0004 * 562.5)
    assert x["dV_300"].iloc[i] == pytest.approx(-0.0004 * 300.0)
    assert x["dT_150"].iloc[i] == pytest.approx(0.005 * 150.0)


def test_history_before_load_on_holds_the_first_value():
    x = tabular_features(cycle(n=100), HIST)
    assert (x.iloc[0][["dV_75", "dV_150", "dV_300"]] == 0.0).all()
    # 112.5 s after load-on the 150 s and 300 s look-backs reach before load-on
    assert x["dV_300"].iloc[12] == pytest.approx(-0.0004 * 112.5)
    assert x["dV_150"].iloc[12] == pytest.approx(-0.0004 * 112.5)
    assert x["dV_75"].iloc[12] == pytest.approx(-0.0004 * 75.0)


def test_features_never_use_later_rows():
    rows = cycle(n=120, noise=0.002)
    before = tabular_features(rows, HIST)
    changed = rows.copy()
    changed.loc[80:, ["voltage_v", "temperature_c"]] += 1.0
    after = tabular_features(changed, HIST)
    pd.testing.assert_frame_equal(before.iloc[:80], after.iloc[:80])


def test_features_forget_rows_older_than_the_window():
    rows = cycle(n=120, noise=0.002)
    before = tabular_features(rows, HIST)
    changed = rows.copy()
    changed.loc[:9, ["voltage_v", "temperature_c"]] += 1.0  # rows up to t = 84.4 s
    after = tabular_features(changed, HIST)
    # from t = 393.75 s (row 42) on, t - 300 s is past row 10, so nothing before row 10 is used
    pd.testing.assert_frame_equal(before.iloc[42:], after.iloc[42:])
    assert not before.iloc[30:32].equals(after.iloc[30:32])


def test_cycles_never_borrow_history_from_each_other():
    a, b = cycle("B0005", 1, n=80), cycle("B0005", 2, n=80, t0=0.0)
    alone = tabular_features(b, HIST)
    together = tabular_features(pd.concat([a, b], ignore_index=True), HIST).iloc[80:]
    np.testing.assert_array_equal(alone.to_numpy(), together.to_numpy())
    shifted = a.copy()
    shifted["voltage_v"] += 0.3
    again = tabular_features(pd.concat([shifted, b], ignore_index=True), HIST).iloc[80:]
    np.testing.assert_array_equal(alone.to_numpy(), again.to_numpy())


def test_a_gap_in_the_window_starts_a_new_segment():
    rows = cycle(n=100)
    gapped = rows.drop(index=range(40, 45)).reset_index(drop=True)  # 5 samples missing
    x = tabular_features(gapped, HIST)
    first_after_gap = 40  # sample 47 follows sample 41
    assert (x.iloc[first_after_gap][["dV_75", "dV_150", "dV_300"]] == 0.0).all()


def test_time_and_charge_since_load_on_run_on_through_a_gap():
    rows = cycle(n=100)
    gapped = rows.drop(index=range(40, 45)).reset_index(drop=True)
    first_after_gap = 40  # the row of sample 47, 45 steps of 9.375 s after load-on
    assert since_load(gapped)[first_after_gap] == pytest.approx(45 * 9.375)
    q = tabular_features(gapped, FeatureSpec("hist+q", 300.0, charge=True))["q_ah"]
    # the 2 A load keeps running through the gap: 45 steps after load-on
    assert q.iloc[first_after_gap] == pytest.approx(2.0 * 45 * 9.375 / 3600)


def test_features_do_not_depend_on_the_time_origin():
    rows = cycle(n=100, noise=0.002)
    later = rows.assign(time_s=rows["time_s"] + 12345.6)
    pd.testing.assert_frame_equal(tabular_features(rows, HIST), tabular_features(later, HIST))


def test_slow_and_fast_sampling_give_the_same_features_at_shared_times():
    fast = cycle(n=200, dt=9.375)
    slow = cycle(n=100, dt=18.75)
    xf = tabular_features(fast, HIST).iloc[::2].reset_index(drop=True)
    xs = tabular_features(slow, HIST)
    np.testing.assert_allclose(xf.to_numpy(), xs.to_numpy(), atol=1e-12)


def test_features_need_only_keys_time_voltage_and_temperature():
    keep = ["battery", "cycle", "sample", "time_s", "voltage_v", "temperature_c"]
    rows = cycle(n=50).loc[:, keep]
    assert tabular_features(rows, HIST).shape == (50, 8)


def test_charge_since_load_on_is_the_integral_of_current():
    spec = FeatureSpec("hist+q", window_s=300.0, charge=True)
    x = tabular_features(cycle(n=100), spec)
    # 2 A for 99 steps of 9.375 s
    assert x["q_ah"].iloc[-1] == pytest.approx(2.0 * 99 * 9.375 / 3600)
    assert x["q_ah"].iloc[0] == 0.0


def test_ablation_specs_add_current_or_drop_a_signal():
    with_i = tabular_features(cycle(n=30), FeatureSpec("hist+I", 150.0, current=True))
    assert "current_a" in with_i.columns
    no_t = tabular_features(cycle(n=30), FeatureSpec("hist-T", 150.0, signals=("voltage_v",)))
    assert list(no_t.columns) == ["voltage_v", "dV_75", "dV_150"]


def test_instantaneous_spec_has_no_history():
    x = tabular_features(cycle(n=30), FeatureSpec("inst", window_s=0.0))
    assert list(x.columns) == ["voltage_v", "temperature_c"]


def test_history_grid_holds_the_window_oldest_first():
    rows = cycle(n=100)
    g = history_grid(rows, window_s=300.0)
    k = int(round(300.0 / GRID_STEP_S)) + 1
    assert g.shape == (100, k, 2)
    i = 60
    t = 60 * 9.375
    assert g[i, -1, 0] == pytest.approx(4.0 - 0.0004 * t)
    assert g[i, 0, 0] == pytest.approx(4.0 - 0.0004 * (t - 300.0))
    assert g[i, 0, 1] == pytest.approx(24.0 + 0.005 * (t - 300.0))


def test_grid_and_tabular_features_agree():
    rows = cycle(n=100, noise=0.001)
    g = history_grid(rows, window_s=300.0)
    x = tabular_features(rows, HIST)
    k = g.shape[1]
    for w in (75.0, 150.0, 300.0):
        back = k - 1 - int(round(w / GRID_STEP_S))
        np.testing.assert_allclose(x[f"dV_{w:g}"], g[:, -1, 0] - g[:, back, 0], atol=1e-12)


def second_difference_var(rows: pd.DataFrame, step: float) -> float:
    g = history_grid(rows, window_s=600.0, step=step)[:, :, 0]
    d2 = g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]
    return float(d2[64:].var())  # rows whose window lies inside the load


def test_the_grid_does_not_reveal_the_sampling_rate():
    fast = cycle(n=360, dt=9.375, noise=0.01, seed=1)
    slow = cycle(n=180, dt=18.657, noise=0.01, seed=2)
    ratio = second_difference_var(slow, GRID_STEP_S) / second_difference_var(fast, GRID_STEP_S)
    assert 0.8 < ratio < 1.25
    # the finer 9.375 s grid would interpolate a midpoint every other step in slow cycles
    fine = second_difference_var(slow, 9.375) / second_difference_var(fast, 9.375)
    assert fine < 0.75
