"""Processed tables: completeness, row accounting, keys, flags and the schema contract."""

import numpy as np
import pandas as pd
import pytest
import synth

from soc_estimation.data.label import discharged_ah
from soc_estimation.data.tables import (
    CYCLE_SCHEMA,
    FEATURE_COLUMNS,
    ROW_SCHEMA,
    build_tables,
    load_rows,
    validate,
    write,
)
from soc_estimation.paths import Layout

EXPECTED_ROWS = {  # window, pre-load, post-load, beyond the 2.7 V cutoff (verified in planning)
    "B0005": (45_122, 336, 4_827, 0),
    "B0007": (47_759, 336, 1_650, 540),
}


def test_real_tables_pass_validation(real_tables):
    validate(real_tables)


def test_only_intended_nulls(real_tables):
    rows = real_tables.rows
    nulls = {c: int(n) for c, n in rows.isna().sum().items() if n}
    first_rows = int((rows["sample"] == 0).sum())
    first_cycle_rows = int(
        rows.groupby("battery")["cycle"].transform("min").eq(rows["cycle"]).sum()
    )
    assert nulls == {"dt_s": first_rows, "soc_prev": first_cycle_rows}


def test_row_count_reconciles(real_tables):
    rows = real_tables.rows
    for battery, (window, pre, post, beyond) in EXPECTED_ROWS.items():
        r = rows[rows.battery == battery]
        assert len(r) == 50_285
        assert int(r.in_window.sum()) == window
        assert int((r.phase == "pre_load").sum()) == pre
        assert int((r.phase == "post_load").sum()) == post
        assert int(r.beyond_cutoff.sum()) == beyond


def test_keys_are_unique(real_tables):
    assert not real_tables.rows.duplicated(["battery", "cycle", "sample"]).any()
    assert not real_tables.cycles.duplicated(["battery", "cycle"]).any()
    assert len(real_tables.cycles) == 336 and real_tables.cycles.valid.all()
    assert len(real_tables.charges) == 340


def test_cells_are_aligned_by_start_time(real_tables):
    assert real_tables.cycles.aligned.all()


def test_record_flags(real_tables):
    cyc = real_tables.cycles
    for battery in EXPECTED_ROWS:
        c = cyc[cyc.battery == battery]
        assert c.loc[c.prev_charge_missing, "cycle"].tolist() == [90]
        assert c.loc[c.long_gap_before, "cycle"].tolist() == [20, 31, 48, 90]
        assert c.loc[c.cycle == 90, "rest_before_h"].item() == pytest.approx(34.07, abs=0.01)


def test_capacity_and_soh_columns(real_tables):
    c = real_tables.cycles
    assert (c.capacity_diff_ah.abs() < 1e-4).all()
    first = c[c.cycle == 1].set_index("battery")
    assert first.loc["B0005", "capacity_ah"] == pytest.approx(1.85649, abs=1e-4)
    assert first.loc["B0007", "capacity_ah"] == pytest.approx(1.89105, abs=1e-4)
    assert (first.soh == 1.0).all()


def test_feature_columns_are_the_three_measured_signals():
    assert FEATURE_COLUMNS == ("voltage_v", "current_a", "temperature_c")
    assert {c for c, col in ROW_SCHEMA.items() if col.role == "feature_candidate"} == set(
        FEATURE_COLUMNS
    )


def test_label_derived_columns_are_marked():
    derived = {c for c, col in ROW_SCHEMA.items() if col.role == "label_derived"}
    assert {"q_ah", "soc_end", "soc_bol", "soc_abs", "soc_prev", "in_window"} <= derived
    assert ROW_SCHEMA["soc"].role == "label"


def test_validate_rejects_an_unexpected_null(real_tables):
    broken = real_tables.rows.copy()
    broken.loc[broken.index[500], "soc"] = np.nan
    with pytest.raises(ValueError, match="soc"):
        validate(real_tables._replace(rows=broken))


def test_cycle_schema_covers_the_cycle_table(real_tables):
    assert set(CYCLE_SCHEMA) == set(real_tables.cycles.columns)


def _synthetic_file(tmp_path, v_rest_second=4.19):
    second = synth.discharge(v_rest=v_rest_second)
    cycles = [
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 12, 0, 0)),
        synth.cycle("discharge", synth.discharge(), start=(2008, 4, 2, 15, 0, 0)),
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 17, 0, 0)),
        synth.cycle("discharge", second, start=(2008, 4, 2, 20, 0, 0)),
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 22, 0, 0)),
        # differs from the first only at rest, so the content hash differs but C_k does not
        synth.cycle("discharge", synth.discharge(v_rest=4.191), start=(2008, 4, 3, 1, 0, 0)),
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    synth.write_mat(raw_dir / "B9999.mat", "B9999", cycles)
    return raw_dir


def test_excluded_cycle_is_listed_but_has_no_rows(tmp_path):
    t = build_tables(_synthetic_file(tmp_path, v_rest_second=4.0))
    assert t.cycles[["cycle", "valid", "reason"]].values.tolist() == [
        [1, True, None],
        [2, False, "not_full_at_start"],
        [3, True, None],
    ]
    assert sorted(t.rows.cycle.unique().tolist()) == [1, 3]
    # the previous valid capacity of cycle 3 is cycle 1's
    r3 = t.rows[t.rows.cycle == 3]
    np.testing.assert_allclose(r3.soc_prev, r3.soc)  # identical synthetic cycles
    validate(t)


def test_capacity_field_missing_or_different_is_flagged(tmp_path):
    def exact(data: dict, n_load: int) -> float:
        q = discharged_ah(data["Time"], data["Current_measured"])
        return float(q[synth.cutoff_index(n_load=n_load)])

    longer = synth.discharge(n_load=320, v_rest=4.191)  # its own C_k, about 0.1 Ah larger
    base = synth.discharge(v_rest=4.192)
    cycles = [
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 12, 0, 0)),
        synth.cycle("discharge", synth.discharge(capacity=None), start=(2008, 4, 2, 15, 0, 0)),
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 17, 0, 0)),
        synth.cycle(
            "discharge",
            {**longer, "Capacity": exact(longer, 320)},
            start=(2008, 4, 2, 20, 0, 0),
        ),
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 22, 0, 0)),
        synth.cycle(
            "discharge",
            {**base, "Capacity": exact(base, 300) + 0.01},
            start=(2008, 4, 3, 1, 0, 0),
        ),
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    synth.write_mat(raw_dir / "B9999.mat", "B9999", cycles)
    t = build_tables(raw_dir)
    assert t.cycles.valid.all()  # a flag, not an exclusion: the label keeps C_k
    assert sorted(zip(t.events.cycle.tolist(), t.events.rule.tolist(), strict=True)) == [
        (1, "capacity_field_missing"),
        (3, "capacity_field_differs"),
    ]
    validate(t)


def test_a_nan_time_stamp_does_not_stop_the_build(tmp_path):
    data = synth.discharge()
    data["Time"] = data["Time"].astype(float)
    data["Time"][-1] = np.nan
    cycles = [
        synth.cycle("charge", synth.charge(), start=(2008, 4, 2, 12, 0, 0)),
        synth.cycle("discharge", data, start=(2008, 4, 2, 15, 0, 0)),
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    synth.write_mat(raw_dir / "B9999.mat", "B9999", cycles)
    t = build_tables(raw_dir)
    assert t.cycles.valid.all()
    validate(t)


def test_written_rows_read_back_identically(tmp_path):
    t = build_tables(_synthetic_file(tmp_path))
    layout = Layout(tmp_path / "out")
    write(t, layout)
    back = load_rows(layout.root, in_window_only=False)
    pd.testing.assert_frame_equal(back, t.rows)
    window = load_rows(layout.root)
    assert window.in_window.all() and len(window) == int(t.rows.in_window.sum())
