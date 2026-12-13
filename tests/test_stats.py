"""Statistics tables and summary.json: values equal independent recomputations from the tables."""

import json

import numpy as np
import pytest

from soc_estimation.data import stats
from soc_estimation.paths import Layout


@pytest.fixture(scope="module")
def summary(real_tables, real_split):
    return stats.summarize(real_tables, real_split)


def test_summary_row_counts(summary):
    assert summary["rows"]["discharge"] == {"B0005": 50_285, "B0007": 50_285}
    assert summary["rows"]["window"] == {"B0005": 45_122, "B0007": 47_759}
    assert summary["rows"]["window_total"] == 92_881
    assert summary["rows"]["beyond_cutoff"] == {"B0005": 0, "B0007": 540}
    assert summary["records"]["B0005"] == {"charge": 170, "discharge": 168, "impedance": 278}


def test_summary_capacity(summary):
    cap = summary["capacity_ah"]
    assert cap["B0005"]["first"] == pytest.approx(1.856487, abs=1e-6)
    assert cap["B0005"]["last"] == pytest.approx(1.325079, abs=1e-6)
    assert cap["B0007"]["first"] == pytest.approx(1.891052, abs=1e-6)
    assert cap["B0005"]["eol_cycle"] == 125 and cap["B0007"]["eol_cycle"] is None
    assert summary["capacity_check_max_abs_ah"] < 3e-5
    assert summary["capacity_jumps"] == {
        "B0005": [20, 31, 48, 90, 120, 151, 167],
        "B0007": [20, 31, 48, 90, 120, 151, 167],
    }


def test_summary_label_and_cutoff_facts(summary):
    lab = summary["label"]
    assert 0.9969 <= lab["first_load_soc_min"] <= lab["first_load_soc_max"] <= 0.9986
    assert 0.0025 <= lab["riemann_gap_max"] <= 0.0031
    extra = summary["b0007_extra_charge_pct"]
    assert extra["min"] == pytest.approx(0.589, abs=0.001) and extra["max"] == pytest.approx(
        1.519, abs=0.001
    )
    last_v = summary["last_loaded_v"]
    assert last_v["B0005"]["min"] == pytest.approx(2.456, abs=0.001)
    assert last_v["B0007"]["min"] == pytest.approx(1.737, abs=0.001)
    assert last_v["B0007"]["n_below_2v"] == 24
    assert summary["sampling"]["slow_cycles"] == list(range(1, 31)) + [43]


def test_summary_split(summary):
    sp = summary["split"]
    assert sp["cycles"] == {"pool": 88, "test": 40, "buffer": 40}
    assert sp["window_rows"] == {"pool": 50_156, "test": 21_190, "buffer": 21_535}


def test_summary_quality(summary):
    q = summary["quality"]
    assert q["excluded_cycles"] == 0 and q["events"] == 0
    rev = q["max_clean_reversal"]
    assert rev["voltage"] < 0.001 and rev["current"] < 0.02 and rev["temperature"] < 0.25


def test_summary_phase_facts(real_tables, summary):
    rows = real_tables.rows
    pre = rows[rows.phase == "pre_load"]
    facts = summary["phases"]
    assert facts["pre_load_rows_per_cycle"] == {"min": 2, "max": 2}
    assert facts["pre_load_abs_current_max_a"] == pytest.approx(float(pre.current_a.abs().max()))
    assert facts["pre_load_abs_current_max_a"] < 0.01
    recovery = []
    for _, g in rows.groupby(["battery", "cycle"]):
        post = g[g.phase == "post_load"]
        if len(post):
            recovery.append(post.voltage_v.iloc[-1] - g[g.phase == "load"].voltage_v.iloc[-1])
    assert facts["recovery_v"] == pytest.approx({"min": min(recovery), "max": max(recovery)})
    assert facts["recovery_cycles"] == len(recovery) == 307
    rest_i = rows[rows.phase != "load"].current_a.abs().max()
    load_i = rows[rows.phase == "load"].current_a.abs().min()
    assert facts["rest_abs_current_max_a"] == pytest.approx(float(rest_i))
    assert facts["load_abs_current_min_a"] == pytest.approx(float(load_i))
    assert facts["rest_abs_current_max_a"] < 0.05 and facts["load_abs_current_min_a"] > 1.0


def test_summary_cutoff_gap_by_sampling(real_tables, summary):
    cyc = real_tables.cycles
    slow = cyc.cycle.isin(summary["sampling"]["slow_cycles"])
    gap = summary["label"]["cutoff_gap_max"]
    assert gap == pytest.approx(
        {"slow": float(cyc[slow].cutoff_gap.max()), "fast": float(cyc[~slow].cutoff_gap.max())}
    )
    assert 0.004 < gap["slow"] < 0.008 and 0.002 < gap["fast"] < 0.006


def test_summary_capacity_ratio_range(real_tables, summary):
    ratio = real_tables.cycles.capacity_ratio
    assert summary["quality"]["capacity_ratio"] == pytest.approx(
        {"min": float(ratio.min()), "max": float(ratio.max())}
    )
    assert 0.98 < summary["quality"]["capacity_ratio"]["min"] < 1.0


def test_summary_load_channel_and_gap_facts(real_tables, summary):
    rows, cyc = real_tables.rows, real_tables.cycles
    load = rows[rows.phase == "load"]
    offset = (load.voltage_v - load.voltage_load_v).groupby([load.battery, load.cycle]).median()
    lc = summary["load_channels"]
    assert lc["voltage_offset_v"] == pytest.approx(
        {"min": offset.min(), "median": offset.median(), "max": offset.max()}
    )
    pre, post = rows[rows.phase == "pre_load"], rows[rows.phase == "post_load"]
    first, second = pre[pre["sample"] == 0], pre[pre["sample"] == 1]
    rest = lc["voltage_load_at_rest_v"]
    assert rest["first_sample_abs_max"] == pytest.approx(float(first.voltage_load_v.abs().max()))
    assert rest["first_sample_abs_max"] < 0.01
    step = second.voltage_load_v - second.voltage_v
    assert rest["last_rest_sample_minus_cell"] == pytest.approx(
        {"min": float(step.min()), "max": float(step.max())}
    )
    assert rest["relaxation_abs_max"] == pytest.approx(float(post.voltage_load_v.abs().max()))
    assert rest["relaxation_abs_max"] < 0.01
    assert lc["current_load_negative_cycles"] == summary["sampling"]["slow_cycles"]
    assert summary["rows"]["beyond_cutoff_per_cycle"] == {
        "B0007": {"min": 1, "max": 4, "cycles": 168}
    }
    assert summary["gap_before_h_max"] == pytest.approx(float(cyc.gap_before_h.max()))


def test_summary_record_details(summary):
    d = summary["record_details"]
    no_charge = d["no_charge_before"]
    assert [(x["battery"], x["cycle"]) for x in no_charge] == [("B0005", 90), ("B0007", 90)]
    assert no_charge[0]["rest_before_h"] == pytest.approx(34.07, abs=0.01)
    assert [round(x["v_start"], 3) for x in no_charge] == [4.223, 4.233]
    unrecorded = {(x["battery"], x["charge"]): x["v_first"] for x in d["unrecorded_discharge"]}
    assert unrecorded == pytest.approx({("B0005", 13): 3.648, ("B0007", 13): 3.674}, abs=5e-4)
    bounds = {(x["battery"], x["charge"]): x["v_first"] for x in d["out_of_bounds"]}
    assert set(bounds) == {("B0005", 33), ("B0005", 170), ("B0007", 33), ("B0007", 170)}
    assert bounds[("B0005", 33)] == pytest.approx(8.393, abs=5e-4)
    assert bounds[("B0007", 33)] == pytest.approx(8.333, abs=5e-4)
    assert [(x["battery"], x["charge"], x["n_rows"]) for x in d["truncated_record"]] == [
        ("B0005", 170, 5),
        ("B0007", 170, 5),
    ]
    glitch = d["charge_start_glitch"]
    assert glitch["B0005"]["n"] == glitch["B0007"]["n"] == 169
    assert glitch["B0005"]["of"] == 170
    assert glitch["B0005"]["current_a"] == pytest.approx({"min": -4.480, "max": -3.362}, abs=1e-3)
    assert glitch["B0007"]["current_a"] == pytest.approx({"min": -2.262, "max": -2.252}, abs=1e-3)


def test_cycle_runs():
    assert stats.cycle_runs([1, 2, 3, 43]) == "1-3 and 43"
    assert stats.cycle_runs([20, 31, 48], dash="–") == "20, 31 and 48"
    assert stats.cycle_runs([5, 6, 8, 9, 10], dash="–") == "5–6 and 8–10"
    assert stats.cycle_runs([7]) == "7"


def test_quality_catalog_cites_computed_values(real_tables, summary):
    cat = stats.quality_catalog(real_tables, summary).set_index("issue")
    ev = cat["evidence"]
    imax = summary["phases"]["pre_load_abs_current_max_a"]
    assert f"|I| <= {imax:.3f} A" in ev["Rest samples before the load"]
    rec = summary["phases"]["recovery_v"]
    assert f"{rec['min']:.2f}-{rec['max']:.2f} V" in ev["Relaxation after the load"]
    g5 = summary["record_details"]["charge_start_glitch"]["B0005"]["current_a"]
    assert f"{g5['max']:.2f} to {g5['min']:.2f} A" in ev["Current glitch at the start of charges"]
    assert "cycles 1-30 and 43" in ev["Sampling interval changes"]
    off = summary["load_channels"]["voltage_offset_v"]
    sign = ev["Current_load sign flips; Voltage_load offset"]
    assert f"{off['min']:.2f}-{off['max']:.2f} V below" in sign
    assert "0 at rest" not in sign and "second rest sample" in sign
    rest_i = summary["phases"]["rest_abs_current_max_a"]
    assert f"every rest row has |I| <= {rest_i:.3f} A" in ev["Rest samples before the load"]
    assert cat.loc["Rest samples before the load", "records_affected"] == 336
    assert cat.loc["Load stops below the README cutoff", "records_affected"] == 336
    assert cat.loc["B0007 discharges past 2.7 V", "records_affected"] == 168


def test_signal_stats_match_the_rows(real_tables, real_split):
    s = stats.signal_stats(real_tables, real_split)
    row = s[
        (s.battery == "B0005") & (s.scope == "window") & (s.group == "all") & (s.signal == "soc")
    ]
    assert row["count"].item() == 45_122 and row["missing"].item() == 0
    assert row["min"].item() == 0.0 and row["max"].item() < 1.0
    w = real_tables.rows[(real_tables.rows.battery == "B0007") & real_tables.rows.in_window]
    t = s[
        (s.battery == "B0007")
        & (s.scope == "window")
        & (s.group == "all")
        & (s.signal == "temperature_c")
    ]
    assert t["mean"].item() == pytest.approx(float(w.temperature_c.mean()))
    assert t["median"].item() == pytest.approx(float(np.median(w.temperature_c)))
    test = s[(s.scope == "window") & (s.group == "test") & (s.signal == "soc")]
    assert test["count"].sum() == 21_190


def test_label_comparison(real_tables):
    lc = stats.label_comparison(real_tables).set_index(["definition", "battery"])
    assert lc.loc[("soc", "B0005"), "cutoff_max"] == 0.0
    assert lc.loc[("soc_end", "B0005"), "max_abs_diff_vs_soc"] == 0.0
    assert lc.loc[("soc_end", "B0007"), "cutoff_max"] == pytest.approx(0.0150, abs=0.0002)
    assert lc.loc[("soc_bol", "B0005"), "cutoff_max"] == pytest.approx(0.3065, abs=0.0005)
    assert lc.loc[("soc_abs", "B0005"), "full_max"] == pytest.approx(0.9282, abs=0.0005)
    assert lc.loc[("soc_prev", "B0005"), "cutoff_min"] == pytest.approx(-0.058, abs=0.001)
    assert lc.loc[("soc_prev", "B0007"), "cutoff_max"] == pytest.approx(0.037, abs=0.001)
    assert lc.loc[("soc", "B0005"), "spread_at_fixed_v"] == pytest.approx(0.139, abs=0.005)


def test_similarity_reproduces_the_planning_numbers(real_tables):
    sim = stats.similarity(real_tables).set_index(["battery", "lag"])
    assert sim.loc[("B0005", 1), "v_rms_median_mv"] == pytest.approx(3.1, abs=0.15)
    assert sim.loc[("B0007", 6), "v_rms_median_mv"] == pytest.approx(6.6, abs=0.15)
    assert sim.loc[("B0005", 1), "capacity_residual_autocorr"] == pytest.approx(0.73, abs=0.02)
    cross = sim.loc[("B0005~B0007", 0)]
    assert cross["capacity_residual_autocorr"] == pytest.approx(0.94, abs=0.01)
    assert cross["v_rms_median_mv"] == pytest.approx(17.1, abs=0.3)


def test_quality_catalog_is_complete(real_tables, summary):
    cat = stats.quality_catalog(real_tables, summary)
    assert cat["id"].tolist() == [f"Q{i}" for i in range(1, len(cat) + 1)] and len(cat) >= 15
    for col in ("issue", "evidence", "handling", "reason", "decision"):
        assert (cat[col].str.len() > 0).all(), col


def test_write_stats_writes_every_file(real_tables, real_split, tmp_path):
    layout = Layout(tmp_path)
    out = stats.write_stats(real_tables, real_split, layout, provenance={"raw": {"x": "y"}})
    names = {p.name for p in layout.results_data.iterdir()} | {
        p.name for p in layout.results_split.iterdir()
    }
    assert {
        "stats_overview.csv",
        "stats_signals.csv",
        "stats_cycles.csv",
        "stats_stages.csv",
        "stats_lifetime.csv",
        "stats_correlation.csv",
        "label_comparison.csv",
        "label_capacity_check.csv",
        "quality_catalog.csv",
        "quality_records.csv",
        "data_dictionary.csv",
        "summary.json",
        "split_summary.csv",
        "split_similarity.csv",
    } <= names
    assert json.loads((layout.results_data / "summary.json").read_text())["provenance"] == {
        "raw": {"x": "y"}
    }
    assert out["rows"]["window_total"] == 92_881
