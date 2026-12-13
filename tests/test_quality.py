"""Quality rules (D18) on synthetic cycles with known defects, and the real files' audit (D17)."""

import numpy as np
import pandas as pd
import pytest
import synth

from soc_estimation import paths
from soc_estimation.data.nasa_mat import read_mat
from soc_estimation.data.quality import (
    LOAD,
    POST_LOAD,
    PRE_LOAD,
    QCConfig,
    RowFlag,
    audit_records,
    clean_cycle,
    max_reversal,
    sequence_checks,
)

BATTERIES = ("B0005", "B0007")
needs_raw = pytest.mark.skipif(
    not all((paths.DATA_RAW / f"{b}.mat").exists() for b in BATTERIES),
    reason="raw .mat files not present",
)
KEY = {
    "Voltage_measured": "voltage",
    "Current_measured": "current",
    "Temperature_measured": "temperature",
}


def clean(data):
    return clean_cycle(synth.raw(data), QCConfig())


def rules(c):
    return {e.rule for e in c.events}


def test_clean_discharge_passes_untouched():
    data = synth.discharge()
    c = clean(data)
    assert c.valid and c.reason is None
    assert c.events == [] and not c.flags.any()
    assert list(c.phase[:3]) == [PRE_LOAD, PRE_LOAD, LOAD]
    assert (c.phase == LOAD).sum() == 300 and (c.phase == POST_LOAD).sum() == 10
    np.testing.assert_array_equal(c.arrays["voltage"], data["Voltage_measured"])


def test_load_step_and_knee_are_not_spikes():
    # load-on step 4.19 -> 3.95 V, then a knee falling 0.15 V per sample over 4 samples
    c = clean(synth.discharge(overshoot=4))
    assert c.valid and not (c.flags & RowFlag.SPIKE).any()


def test_out_of_range_value_is_removed_and_filled():
    data = synth.discharge()
    data["Voltage_measured"][50] = 8.4
    c = clean(data)
    assert c.valid
    assert c.arrays["voltage"][50] == pytest.approx(synth.discharge()["Voltage_measured"][50])
    assert c.flags[50] & RowFlag.OUT_OF_BOUNDS and c.flags[50] & RowFlag.FILLED


@pytest.mark.parametrize(
    ("signal", "row", "delta"),
    [
        ("Temperature_measured", 100, 5.0),
        ("Current_measured", 150, 0.3),
        ("Voltage_measured", 200, -0.05),
    ],
)
def test_single_sample_spike_is_replaced(signal, row, delta):
    data = synth.discharge()
    data[signal][row] += delta
    c = clean(data)
    assert c.valid
    assert c.flags[row] & RowFlag.SPIKE and int((c.flags & RowFlag.SPIKE).astype(bool).sum()) == 1
    assert c.arrays[KEY[signal]][row] == pytest.approx(synth.discharge()[signal][row])


def test_two_sample_spike_is_replaced():
    data = synth.discharge()
    data["Temperature_measured"][120:122] += 3.0
    c = clean(data)
    assert (c.flags[120:122] & RowFlag.SPIKE).all()
    np.testing.assert_allclose(
        c.arrays["temperature"][120:122], synth.discharge()["Temperature_measured"][120:122]
    )


def test_voltage_moving_with_a_current_pulse_is_kept():
    data = synth.discharge()
    data["Current_measured"][180] -= 0.5
    data["Voltage_measured"][180] -= 0.05
    c = clean(data)
    assert c.flags[180] & RowFlag.SPIKE  # the current sample is replaced
    assert c.arrays["voltage"][180] == pytest.approx(data["Voltage_measured"][180])


@pytest.mark.parametrize(("n_spikes", "valid"), [(3, True), (4, False)])
def test_too_many_spikes_exclude_the_cycle(n_spikes, valid):
    data = synth.discharge()  # 312 rows: 3 spikes = 0.96 %, 4 spikes = 1.3 %
    for row in (40, 80, 120, 160)[:n_spikes]:
        data["Temperature_measured"][row] += 5.0
    c = clean(data)
    assert c.valid is valid
    if not valid:
        assert c.reason == "too_many_spikes"


@pytest.mark.parametrize(("length", "filled"), [(1, True), (3, True), (4, False)])
def test_voltage_nan_runs(length, filled):
    data = synth.discharge()
    run = slice(100, 100 + length)
    data["Voltage_measured"][run] = np.nan
    c = clean(data)
    assert c.valid
    if filled:
        np.testing.assert_allclose(
            c.arrays["voltage"][run], synth.discharge()["Voltage_measured"][run]
        )
        assert (c.flags[run] & RowFlag.FILLED).all()
    else:
        assert np.isnan(c.arrays["voltage"][run]).all()
        assert (c.flags[run] & RowFlag.UNFILLED).all()


@pytest.mark.parametrize(("length", "valid"), [(1, True), (3, True), (4, False)])
def test_current_nan_runs_under_load(length, valid):
    data = synth.discharge()
    data["Current_measured"][150 : 150 + length] = np.nan
    c = clean(data)
    assert c.valid is valid
    if valid:
        np.testing.assert_allclose(c.arrays["current"][150 : 150 + length], -2.0)
    else:
        assert c.reason == "current_gap"


def test_voltage_gap_longer_than_60_s_is_not_filled():
    data = synth.discharge(dt=25.0)  # 3 missing samples span 4 x 25 s = 100 s
    data["Temperature_measured"][100:103] = np.nan
    c = clean(data)
    assert c.valid and np.isnan(c.arrays["temperature"][100:103]).all()


def test_current_gap_at_slow_sampling_is_filled():
    # constant current: 3 samples at 18.7 s span 75 s, inside the 300 s current limit
    data = synth.discharge(dt=18.7)
    data["Current_measured"][100:103] = np.nan
    c = clean(data)
    assert c.valid and not np.isnan(c.arrays["current"]).any()


def test_rows_without_time_are_dropped():
    data = synth.discharge()
    data["Time"][10] = np.nan
    c = clean(data)
    assert c.valid and len(c.arrays["time"]) == 311
    assert "missing_time" in rules(c)


def _apply(data, fn):
    return {k: (fn(v) if isinstance(v, np.ndarray) else v) for k, v in data.items()}


def test_exact_duplicate_rows_are_dropped():
    data = _apply(synth.discharge(), lambda v: np.insert(v, 21, v[20]))
    c = clean(data)
    assert c.valid and len(c.arrays["time"]) == 312
    assert "duplicate_rows" in rules(c)


def test_few_rows_out_of_order_are_sorted():
    order = np.arange(312)
    order[[60, 61]] = order[[61, 60]]
    c = clean(_apply(synth.discharge(), lambda v: v[order]))
    assert c.valid and "rows_sorted" in rules(c)
    np.testing.assert_array_equal(c.arrays["time"], synth.discharge()["Time"])


def test_many_rows_out_of_order_exclude_the_cycle():
    order = np.arange(312)
    order[100:140] = order[100:140][::-1]  # 39 of 312 rows step back in time
    c = clean(_apply(synth.discharge(), lambda v: v[order]))
    assert not c.valid and c.reason == "time_order"


def test_time_gap_under_load_is_flagged():
    data = synth.discharge()
    data["Time"][200:] += 100.0  # one step of 109.4 s > max(3 x 9.4 s, 60 s)
    c = clean(data)
    assert c.valid and c.flags[200] & RowFlag.TIME_GAP


def test_time_gap_over_300_s_excludes_the_cycle():
    data = synth.discharge()
    data["Time"][200:] += 400.0
    c = clean(data)
    assert not c.valid and c.reason == "time_gap"


@pytest.mark.parametrize("kwargs", [{"v_rest": 4.10}, {"n_pre": 0}])
def test_cycle_not_starting_full_is_excluded(kwargs):
    c = clean(synth.discharge(**kwargs))
    assert not c.valid and c.reason == "not_full_at_start"


def test_unsteady_load_current_is_excluded():
    data = synth.discharge()
    data["Current_measured"][152:302] = -2.3  # std of the load current 0.15 A
    c = clean(data)
    assert not c.valid and c.reason == "not_constant_current"


def test_interrupted_load_is_excluded():
    data = synth.discharge()
    data["Current_measured"][150:153] = 0.0
    c = clean(data)
    assert not c.valid and c.reason == "interrupted_load"


def test_charging_current_inside_the_load_is_excluded():
    data = synth.discharge()
    data["Current_measured"][150] = 0.5
    c = clean(data)
    assert not c.valid and c.reason == "charging_current"


def test_missing_required_field_excludes_the_cycle():
    data = synth.discharge()
    del data["Temperature_measured"]
    c = clean(data)
    assert not c.valid and c.reason == "missing_field:temperature"


def test_unequal_lengths_exclude_the_cycle():
    data = synth.discharge()
    data["Temperature_measured"] = data["Temperature_measured"][:-1]
    c = clean(data)
    assert not c.valid and c.reason == "unequal_lengths"


def _cycles(capacities, n_window: int | list[int] = 300, hashes=None, battery="B9999", start=None):
    n = len(capacities)
    return pd.DataFrame(
        {
            "battery": battery,
            "cycle": np.arange(1, n + 1),
            "capacity_ah": capacities,
            "n_window": n_window,
            "data_hash": hashes or [f"h{i}" for i in range(n)],
            "start": start
            if start is not None
            else pd.date_range("2008-04-02", periods=n, freq="5h"),
            "valid": True,
            "reason": None,
        }
    )


def test_capacity_far_from_its_neighbours_is_excluded():
    out = sequence_checks(_cycles([1.5] * 10 + [1.1] + [1.5] * 10), QCConfig())
    assert out.loc[out.cycle == 11, "reason"].item() == "capacity_implausible"
    assert int(out.valid.sum()) == 20


def test_recovery_jump_is_plausible():
    out = sequence_checks(_cycles([1.5] * 10 + [1.59] + [1.5] * 10), QCConfig())
    assert out.valid.all()


def test_capacity_ratio_is_recorded_for_every_checked_cycle():
    out = sequence_checks(_cycles([1.5] * 10 + [1.59] + [1.5] * 10, n_window=300), QCConfig())
    assert out.loc[out.cycle == 11, "capacity_ratio"].item() == pytest.approx(1.59 / 1.5)
    assert out.loc[out.cycle == 1, "capacity_ratio"].item() == pytest.approx(1.0)
    short = sequence_checks(_cycles([1.5] * 5, n_window=[300, 300, 25, 300, 300]), QCConfig())
    assert np.isnan(short.loc[short.cycle == 3, "capacity_ratio"].item())  # excluded before


def test_short_window_is_excluded():
    out = sequence_checks(_cycles([1.5] * 5, n_window=[300, 300, 25, 300, 300]), QCConfig())
    assert out.reason.tolist() == [None, None, "too_short", None, None]


def test_duplicate_cycle_is_excluded():
    out = sequence_checks(_cycles([1.5] * 4, hashes=["a", "b", "a", "c"]), QCConfig())
    assert out.reason.tolist() == [None, None, "duplicate_cycle", None]


def test_cells_with_different_start_times_are_flagged():
    starts = pd.date_range("2008-04-02", periods=3, freq="5h")
    shifted = starts.copy().to_series().reset_index(drop=True)
    shifted[1] += pd.Timedelta(minutes=30)
    both = pd.concat(
        [_cycles([1.5] * 3, start=starts), _cycles([1.6] * 3, battery="B9998", start=shifted)]
    )
    out = sequence_checks(both, QCConfig())
    assert out.groupby("cycle").aligned.all().tolist() == [True, False, True]


def test_max_reversal_ignores_steps_and_segment_ends():
    phase = np.array([PRE_LOAD, PRE_LOAD] + [LOAD] * 5 + [POST_LOAD, POST_LOAD])
    x = np.array([4.19, 4.19, 3.95, 3.93, 3.94, 3.92, 2.6, 3.0, 3.1])
    # rows 3 and 4 reverse by 0.01 inside the load; the load-on step (4.19 -> 3.95), the knee
    # into the last loaded sample (3.92 -> 2.6) and the jump to the rest phase do not count
    assert max_reversal(x, phase) == pytest.approx(0.01)


@needs_raw
def test_real_discharges_need_no_fixes():
    for b in BATTERIES:
        for raw in read_mat(paths.DATA_RAW / f"{b}.mat"):
            if raw.kind == "discharge":
                c = clean_cycle(raw, QCConfig())
                assert c.valid and c.events == [] and not c.flags.any(), (b, raw.ordinal)


@needs_raw
def test_real_reversals_are_far_below_the_spike_thresholds():
    worst = {"voltage": 0.0, "current": 0.0, "temperature": 0.0}
    for b in BATTERIES:
        for raw in read_mat(paths.DATA_RAW / f"{b}.mat"):
            if raw.kind == "discharge":
                c = clean_cycle(raw, QCConfig())
                for key in worst:
                    worst[key] = max(worst[key], max_reversal(c.arrays[key], c.phase))
    cfg = QCConfig()
    assert cfg.spike_v >= 5 * worst["voltage"]
    assert cfg.spike_i >= 5 * worst["current"]
    assert cfg.spike_t >= 4 * worst["temperature"]


@needs_raw
@pytest.mark.parametrize("battery", BATTERIES)
def test_record_audit_finds_the_known_anomalies(battery):
    a = audit_records(read_mat(paths.DATA_RAW / f"{battery}.mat"), QCConfig())

    def ordinals(rule, kind):
        return set(a.loc[(a.rule == rule) & (a.kind == kind), "ordinal"])

    assert ordinals("no_charge_before", "discharge") == {90}
    assert ordinals("charge_after_charge", "charge") == {13, 33}
    assert ordinals("unrecorded_discharge_before", "charge") == {13}
    assert ordinals("out_of_bounds", "charge") == {33, 170}
    assert ordinals("truncated_record", "charge") == {170}
    assert len(ordinals("charge_start_glitch", "charge")) == 169
    assert ordinals("long_gap_before", "discharge") == {20, 31, 48, 90}
    assert not (a.rule == "start_out_of_order").any()
