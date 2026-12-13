"""SOC label (D11): coulomb counting to the 2.7 V cutoff, its properties and the alternatives."""

import numpy as np
import pytest
import synth

from soc_estimation.data.label import discharged_ah, find_cutoff, label_cycle, label_uncertainty
from soc_estimation.data.quality import clean_cycle

DT = 9.4
C_SYNTH = 595 * DT / 3600  # 297 full 2 A steps + half a step at load-on, see tests/synth.py
CUT = synth.cutoff_index()  # 299


def synthetic(data=None, c_prev=None):
    c = clean_cycle(synth.raw(data or synth.discharge(dt=DT)))
    cut = find_cutoff(c)
    assert cut.capacity_ah is not None
    return c, label_cycle(c, c_first=cut.capacity_ah, c_prev=c_prev)


def test_discharged_charge_is_a_trapezoid_in_ah():
    q = discharged_ah(np.array([0.0, 10.0, 30.0]), np.array([0.0, -2.0, -4.0]))
    # 0.5 * 2 A * 10 s = 10 As, then 0.5 * 6 A * 20 s = 60 As
    np.testing.assert_allclose(q, [0.0, 10 / 3600, 70 / 3600])


def test_capacity_and_cutoff_of_a_synthetic_cycle():
    _, lab = synthetic()
    assert lab.cutoff_idx == CUT
    assert lab.capacity_ah == pytest.approx(C_SYNTH)


def test_soc_starts_at_one():
    _, lab = synthetic()
    assert lab.soc[0] == 1.0


def test_soc_is_zero_at_the_cutoff_sample():
    _, lab = synthetic()
    assert abs(lab.soc[CUT]) < 1e-12


def test_window_is_load_on_to_cutoff():
    _, lab = synthetic()
    assert np.flatnonzero(lab.in_window).tolist() == list(range(2, CUT + 1))
    assert np.flatnonzero(lab.beyond_cutoff).tolist() == [CUT + 1, CUT + 2]


def test_constant_current_gives_a_straight_line():
    c, lab = synthetic()
    t = c.arrays["time"]
    rows = np.arange(2, CUT + 1)
    # after the half step at load-on, SOC falls by 2 A * dt / (C * 3600) per sample
    expected = 1 - (DT + 2 * (t[rows] - t[2])) / (C_SYNTH * 3600)
    np.testing.assert_allclose(lab.soc[rows], expected, atol=1e-12)


def test_inserting_samples_at_constant_current_changes_nothing():
    data = synth.discharge(dt=DT)
    mid = {k: (v[100] + v[101]) / 2 if isinstance(v, np.ndarray) else v for k, v in data.items()}
    dense = {
        k: np.insert(v, 101, mid[k]) if isinstance(v, np.ndarray) else v for k, v in data.items()
    }
    _, lab = synthetic()
    _, lab_dense = synthetic(dense)
    np.testing.assert_allclose(np.delete(lab_dense.soc, 101), lab.soc, atol=1e-12)


def test_alternatives_on_a_synthetic_cycle():
    _, lab = synthetic(c_prev=1.6)
    q_end = lab.q_ah[CUT + 2]  # the last loaded sample
    np.testing.assert_allclose(lab.soc_end, 1 - lab.q_ah / q_end)
    assert lab.soc_bol[0] == 1.0  # c_first is this cycle's own capacity here
    assert abs(lab.soc_abs[CUT]) < 1e-12
    assert lab.soc_abs[0] == pytest.approx(C_SYNTH / 2.0)
    np.testing.assert_allclose(lab.soc_prev, 1 - lab.q_ah / 1.6)
    _, first = synthetic()
    assert np.isnan(first.soc_prev).all()


def test_label_uncertainty_of_a_synthetic_cycle():
    c, lab = synthetic()
    u = label_uncertainty(c, lab)
    assert u["first_load_soc"] == pytest.approx(1 - 1 / 595)
    assert u["riemann_gap"] == pytest.approx(1 / 595)


def test_cutoff_gap_is_the_soc_at_the_interpolated_crossing():
    c, lab = synthetic()
    u = label_uncertainty(c, lab)
    # the cutoff sample reads 2.65 V and the one before 2.80 V, so the voltage crosses 2.7 V two
    # thirds of the way through the last step, where one 2 A step of SOC is still a third left
    step = 2.0 * DT / 3600 / C_SYNTH
    assert u["cutoff_gap"] == pytest.approx(step / 3)


def test_cycle_that_never_reaches_the_cutoff_has_no_label():
    data = synth.discharge()
    data["Voltage_measured"] = np.maximum(data["Voltage_measured"], 2.75)
    cut = find_cutoff(clean_cycle(synth.raw(data)))
    assert cut.index is None and cut.reason == "no_cutoff_crossing"


def test_unfilled_voltage_gap_before_the_cutoff_has_no_label():
    data = synth.discharge()
    data["Voltage_measured"][CUT - 4 : CUT] = np.nan
    cut = find_cutoff(clean_cycle(synth.raw(data)))
    assert cut.index is None and cut.reason == "voltage_gap_at_cutoff"


def labelled(real_discharges):
    out = {}
    for b, cycles in real_discharges.items():
        c_first = find_cutoff(cycles[0]).capacity_ah
        assert c_first is not None
        out[b] = [(c, label_cycle(c, c_first=c_first, c_prev=None)) for c in cycles]
    return out


def test_real_capacity_matches_the_nasa_field(real_discharges):
    for b, pairs in labelled(real_discharges).items():
        for c, lab in pairs:
            assert abs(lab.capacity_ah - c.source.capacity_field) < 1e-4, (b, c.source.ordinal)


def test_real_labels_have_the_required_properties(real_discharges):
    for b, pairs in labelled(real_discharges).items():
        for c, lab in pairs:
            w = lab.in_window
            key = (b, c.source.ordinal)
            assert lab.soc[0] == 1.0, key
            assert abs(lab.soc[lab.cutoff_idx]) < 1e-12, key
            assert not np.isnan(lab.soc[w]).any(), key
            assert ((lab.soc[w] >= 0) & (lab.soc[w] <= 1)).all(), key
            assert (np.diff(lab.soc[w]) < 0).all(), key
            assert np.abs(np.diff(lab.soc[w])).max() <= 0.01, key


def test_real_labels_satisfy_the_trapezoid_identity(real_discharges):
    # -dSOC * C * 3600 / dt equals the mean of the two currents, in A: catches unit and sign slips
    for pairs in labelled(real_discharges).values():
        for c, lab in pairs:
            rows = np.flatnonzero(lab.in_window)
            t, i = c.arrays["time"][rows], c.arrays["current"][rows]
            rate = -np.diff(lab.soc[rows]) * lab.capacity_ah * 3600 / np.diff(t)
            np.testing.assert_allclose(rate, -(i[1:] + i[:-1]) / 2, rtol=1e-9)


def test_real_rows_beyond_the_cutoff(real_discharges):
    lab = labelled(real_discharges)
    beyond = {b: sum(int(x.beyond_cutoff.sum()) for _, x in pairs) for b, pairs in lab.items()}
    assert beyond == {"B0005": 0, "B0007": 540}
    for _, x in lab["B0007"]:
        assert (x.soc[x.beyond_cutoff] < 0).all() and not (x.in_window & x.beyond_cutoff).any()


def test_real_alternatives(real_discharges):
    lab = labelled(real_discharges)
    for _, x in lab["B0005"]:
        np.testing.assert_array_equal(x.soc_end[x.in_window], x.soc[x.in_window])
    for _, x in lab["B0007"]:
        gap = x.soc_end[x.in_window] - x.soc[x.in_window]
        assert gap.min() >= 0 and gap.max() <= 0.016


def test_rows_with_unfilled_values_leave_the_window():
    data = synth.discharge(dt=DT)
    data["Temperature_measured"][100:104] = np.nan  # 4 samples: too long to fill
    _, lab = synthetic(data)
    assert not lab.in_window[100:104].any() and lab.in_window[99] and lab.in_window[104]
