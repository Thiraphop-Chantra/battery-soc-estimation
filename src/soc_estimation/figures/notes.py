"""Caption material for every S1 figure: an action title with its numbers, alt text, topic.

The titles and alt texts quote summary.json, the split spec or values computed here from the
tables, so captions never carry a number typed by hand. The alt
text gives the chart type, the pattern and the point of each figure for readers who cannot see
it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from soc_estimation.data.label import RATED_CAPACITY_AH, V_CUT
from soc_estimation.data.quality import DEFAULT_QC
from soc_estimation.data.split import BLOCK, BUFFER, N_FOLDS
from soc_estimation.data.stats import EOL_AH, JUMP_AH, cycle_runs
from soc_estimation.figures.common import (
    DASH,
    EXAMPLE_CYCLE,
    LATE_CYCLE,
    MINUS,
    Inputs,
    col,
    cycle_rows,
    num,
    span,
    where,
)
from soc_estimation.figures.explore import LIFE_CYCLES
from soc_estimation.figures.quality import DEFECT_SIZE

TOPIC = {
    "data": "2 sample data",
    "stats": "1 basic statistics",
    "quality": "3 incomplete data",
    "label": "3 incomplete data (SOC label)",
    "split": "4 training and testing split",
}
EDGE_CYCLES = 10  # "early" and "late" = the first and the last ten cycles


def _window(inputs: Inputs) -> pd.DataFrame:
    return where(inputs.tables.rows, inputs.tables.rows["in_window"])


def _median_v_mid_soc(w: pd.DataFrame, battery: str, first: int, last: int) -> float:
    sel = where(
        w,
        (w["battery"] == battery)
        & (w["cycle"] >= first)
        & (w["cycle"] <= last)
        & (w["soc"] > 0.45)
        & (w["soc"] < 0.55),
    )
    return float(np.median(col(sel, "voltage_v")))


def _at_anchor(inputs: Inputs, name: str, point: str) -> dict[str, float]:
    """Min and max of a label alternative over all cycles, when full or at the cutoff."""
    rows = inputs.tables.rows
    if point == "full":
        sel = where(rows, rows["sample"] == 0)
    else:
        w = _window(inputs)
        sel = where(w, w["sample"] == w.groupby(["battery", "cycle"])["sample"].transform("max"))
    x = col(sel, name)
    x = x[np.isfinite(x)]
    return {"min": float(x.min()), "max": float(x.max())}


def figure_notes(inputs: Inputs) -> dict[str, dict[str, str]]:
    """{figure name: {"title", "alt", "topic"}} in reading order."""
    s = inputs.summary
    cells = s["cells"]
    cap, lv = s["capacity_ah"], s["last_loaded_v"]
    b5, b7 = cap["B0005"], cap["B0007"]
    eol = b5["eol_cycle"]
    sampling, lc, det = s["sampling"], s["load_channels"], s["record_details"]
    glitch = det["charge_start_glitch"]["B0005"]
    sim = s["similarity"]
    v_rms, autocorr = sim["v_rms_median_mv"], sim["capacity_residual_autocorr"]
    gap = BUFFER + 1
    rows, cyc, w = inputs.tables.rows, inputs.tables.cycles, _window(inputs)
    n_cycles = int(col(cyc, "cycle", int).max())

    # one example discharge (B0005 and B0007, EXAMPLE_CYCLE)
    ex5 = cycle_rows(rows, "B0005", EXAMPLE_CYCLE)
    ex7 = cycle_rows(rows, "B0007", EXAMPLE_CYCLE)
    t5 = col(ex5, "temperature_c")
    beyond7 = col(ex7, "beyond_cutoff", bool)
    v7_last = float(col(ex7, "voltage_v")[np.flatnonzero(col(ex7, "phase", str) == "load")[-1]])

    # voltage at mid SOC, early against late cycles
    v_mid = {
        b: (
            _median_v_mid_soc(w, b, 1, EDGE_CYCLES),
            _median_v_mid_soc(w, b, n_cycles - EDGE_CYCLES + 1, n_cycles),
        )
        for b in cells
    }

    # distributions in the modelling window
    def window_span(column: str, fmt: str) -> str:
        x = col(w, column)
        return span(float(np.nanmin(x)), float(np.nanmax(x)), fmt)

    i_median = {b: float(np.median(col(where(w, w["battery"] == b), "current_a"))) for b in cells}
    v_median = float(np.median(col(w, "voltage_v")))
    slow_text = cycle_runs(sampling["slow_cycles"], dash=DASH)

    # load-side voltage offset per cell
    load = where(rows, rows["phase"] == "load")
    drop = (
        (load["voltage_v"] - load["voltage_load_v"])
        .groupby([load["battery"], load["cycle"]])
        .median()
    )
    per_cell = {b: np.asarray(drop.loc[b], dtype=float) for b in cells}  # by cycle, in order
    off = lc["voltage_offset_v"]
    b5_early = float(np.median(per_cell["B0005"][:EDGE_CYCLES]))
    b5_late = float(np.median(per_cell["B0005"][-EDGE_CYCLES:]))
    b7_span = span(float(per_cell["B0007"].min()), float(per_cell["B0007"].max()))

    # capacity jumps and rests
    jumps = s["capacity_jumps"]["B0005"]
    rise = []
    for b in cells:
        g = where(cyc, cyc["battery"] == b).sort_values(by="cycle")
        d = np.diff(col(g, "capacity_ah"))
        rise.append((float(d.max()), int(col(g, "cycle", int)[1:][np.argmax(d)]), b))
    largest_mah, largest, largest_cell = max(rise)
    missing = {x["cycle"]: x for x in det["no_charge_before"]}
    after = (
        f", after {missing[largest]['rest_before_h']:.0f} h with no charge record"
        if largest in missing
        else ""
    )
    gaps = col(cyc, "gap_before_h")
    jump_gaps = col(where(cyc, cyc["cycle"].isin(jumps)), "gap_before_h")
    typical_rest = float(np.nanmedian(gaps))

    # charge records
    ch = inputs.tables.charges
    high = sorted(
        {x["charge"] for x in det["out_of_bounds"] if x["v_first"] > DEFAULT_QC.v_bounds[1]}
    )
    out_of_bounds = sorted({x["charge"] for x in det["out_of_bounds"]})
    unrecorded = {x["charge"]: x for x in det["unrecorded_discharge"] if x["battery"] == "B0005"}
    v33 = {x["charge"]: x["v_first"] for x in det["out_of_bounds"] if x["battery"] == "B0005"}
    v_rest_late = float(np.median(col(where(ch, ch["charge"] >= 150), "v_first")))

    # label alternatives
    late7 = cycle_rows(rows, "B0007", LATE_CYCLE)
    late7_load = where(late7, late7["phase"] != "post_load")
    cut7 = int(np.flatnonzero(col(late7_load, "in_window", bool))[-1])
    bol_end = float(col(late7_load, "soc_bol")[cut7])
    abs_start = float(col(late7_load, "soc_abs")[0])
    abs_full = _at_anchor(inputs, "soc_abs", "full")
    end_cut = _at_anchor(inputs, "soc_end", "cutoff")
    bol_cut = _at_anchor(inputs, "soc_bol", "cutoff")
    prev_cut = _at_anchor(inputs, "soc_prev", "cutoff")
    diffs = np.abs(col(cyc, "capacity_diff_ah"))
    within = float(np.mean(diffs < 1e-6))
    slow = np.isin(col(cyc, "cycle", int), sampling["slow_cycles"])
    riemann = col(cyc, "riemann_gap") * 100
    worst = s["capacity_check_max_abs_ah"] * 1e6

    # split
    spec = inputs.split.spec
    split_cycles = s["split"]["cycles"]
    temporal = spec["schemes"]["temporal"]
    temporal_last = max(last for _, last in temporal["final_train_cycles"])
    temporal_blocks = [
        name
        for name, block in spec["test_blocks"].items()
        if list(block) in [list(r) for r in temporal["test_cycles"]]
    ]

    notes = {
        "data_cycle_anatomy": (
            "data",
            f"One discharge record: {s['phases']['pre_load_rows_per_cycle']['max']} rest samples, "
            "a constant-current load of about 2 A (B0005 stops at the first sample below "
            f"{V_CUT} V, "
            f"B0007 a few samples later), then a rest; SOC falls in a straight line from 1 to 0 at "
            f"the first sample below {V_CUT} V",
            "Line plots of voltage, current, temperature and SOC against time for discharge "
            f"{EXAMPLE_CYCLE} of B0005 (left) and B0007 (right), with the rests before and after "
            "the load shaded. Under a constant current of about 2 A the voltage falls slowly, "
            f"then sharply to the {V_CUT} V line, the temperature climbs from "
            f"{t5[0]:.0f} to {t5.max():.0f} °C (B0005), and SOC falls in a straight line from 1 "
            f"to 0 at the first sample below {V_CUT} V; crosses mark B0007's loaded rows past "
            "that point.",
        ),
        "data_cycles_across_life": (
            "data",
            f"With age the cells deliver less charge before {V_CUT} V: B0005 "
            f"{b5['first']:.2f} to {b5['last']:.2f} Ah, B0007 {b7['first']:.2f} to "
            f"{b7['last']:.2f} Ah from the first to the last cycle",
            "Two rows of line plots for discharge cycles "
            f"{cycle_runs(LIFE_CYCLES)} of each cell, coloured from faint (early) to "
            "strong (late). Top: voltage against charge delivered; every cycle starts near "
            "full charge, and later cycles reach the cutoff after less charge; B0005's lines end "
            "at 2.7 V, B0007's run on under load for a few samples past 2.7 V to where the test "
            "stopped, so they end slightly to the right of its capacity at 2.7 V. "
            "Bottom: temperature against time under the load; later loads are shorter.",
        ),
        "data_lifetime": (
            "stats",
            f"Capacity fades {b5['fade_pct']:.0f} % in B0005 and {b7['fade_pct']:.0f} % in "
            "B0007; "
            + (
                f"B0005 falls below the {EOL_AH} Ah end of life at cycle {eol}"
                if eol
                else f"neither cell reaches the {EOL_AH} Ah end of life"
            )
            + "; capacity jumps up, mostly after long gaps between discharges",
            f"Line chart of capacity to {V_CUT} V against discharge cycle for B0005 (solid) and "
            f"B0007 (dashed) over {n_cycles} cycles, life stages shaded alternately. Both fall "
            f"steadily, B0005 from {b5['first']:.2f} to {b5['last']:.2f} Ah and B0007 from "
            f"{b7['first']:.2f} to {b7['last']:.2f} Ah, with upward jumps, mostly after long gaps "
            "between discharges (labelled with the hours since the previous discharge ended, "
            "charge included)"
            + (f"; B0005 crosses the {EOL_AH} Ah end-of-life line at cycle {eol}." if eol else "."),
        ),
        "data_voltage_soc": (
            "data",
            f"Under the load voltage falls with SOC along a curve that moves down as the cells "
            f"age: at SOC 0.5, B0005 reads {v_mid['B0005'][0]:.2f} V in cycles 1{DASH}"
            f"{EDGE_CYCLES} and {v_mid['B0005'][1]:.2f} V in the last {EDGE_CYCLES}",
            "Scatter plots of voltage (top) and temperature (bottom) against SOC for every row "
            "of the modelling window, B0005 left and B0007 right, coloured by discharge cycle "
            "from faint (early) to strong (late). Each cycle traces one falling voltage curve; "
            f"later cycles lie lower (at SOC 0.5, {v_mid['B0005'][0]:.2f} to "
            f"{v_mid['B0005'][1]:.2f} V in B0005 and {v_mid['B0007'][0]:.2f} to "
            f"{v_mid['B0007'][1]:.2f} V in B0007), so voltage alone does not fix SOC. "
            "Temperature rises as SOC falls.",
        ),
        "data_distributions": (
            "stats",
            f"Modelling-window rows: voltage {window_span('voltage_v', '.2f')} V, current "
            f"{window_span('current_a', '.2f')} A, temperature "
            f"{window_span('temperature_c', '.1f')} °C, SOC spread evenly over 0{DASH}1",
            "Four histograms (percent of rows per bin) of the modelling-window rows, one step "
            f"line per cell (B0005 solid, B0007 dashed). Voltage is centred near "
            f"{v_median:.2f} V with a long tail down to the cutoff; current sits in a narrow "
            f"band at {num(i_median['B0005'], '.3f')} A in B0005 and "
            f"{num(i_median['B0007'], '.3f')} A in B0007; temperature spans "
            f"{window_span('temperature_c', '.0f')} °C; SOC is spread evenly between 0 and 1.",
        ),
        "quality_end_of_discharge": (
            "quality",
            f"Every cycle stops at the first sample below its cell's cutoff: B0005 at "
            f"{span(lv['B0005']['min'], lv['B0005']['max'])} V, B0007 at "
            f"{span(lv['B0007']['min'], lv['B0007']['max'])} V; SOC is 0 at the first sample "
            f"below {V_CUT} V, so B0007's {s['rows']['beyond_cutoff']['B0007']} rows past it "
            "stay outside the modelling window",
            f"Top: voltage and SOC near the end of discharge {EXAMPLE_CYCLE} in each cell. "
            f"B0005's load stops at the first sample below {V_CUT} V; B0007's continues for "
            f"{int(beyond7.sum())} more samples down to {v7_last:.2f} V, where SOC drops below 0 "
            "(crosses), and these rows stay outside the modelling window. Bottom: the last "
            "loaded voltage of every cycle, B0005 at "
            f"{span(lv['B0005']['min'], lv['B0005']['max'])} V and B0007 at "
            f"{span(lv['B0007']['min'], lv['B0007']['max'])} V, below their README cutoffs.",
        ),
        "quality_acquisition": (
            "quality",
            f"Sampling is every {sampling['dt_slow_s']:.1f} s in cycles "
            f"{cycle_runs(sampling['slow_cycles'], dash=DASH)} and every "
            f"{sampling['dt_fast_s']:.1f} s elsewhere; Current_load changes sign with it, and "
            f"under the load Voltage_load sits {span(off['min'], off['max'])} V below the cell "
            "voltage",
            "Three panels against discharge cycle. The median sampling step is "
            f"{sampling['dt_slow_s']:.1f} s in cycles {slow_text} and "
            f"{sampling['dt_fast_s']:.1f} s in every other cycle, in both cells. The sign "
            "of Current_load under the load is negative in exactly those slow-sampled cycles. "
            "The median gap between the cell voltage and Voltage_load grows in B0005 from "
            f"{b5_early:.2f} V (cycles 1{DASH}{EDGE_CYCLES}) to {b5_late:.2f} V (the last "
            f"{EDGE_CYCLES}) and stays within {b7_span} V in B0007; the label uses neither "
            "channel.",
        ),
        "quality_rest_recovery": (
            "quality",
            f"Capacity jumps by more than {JUMP_AH * 1000:.0f} mAh (cycles "
            f"{cycle_runs(jumps, dash=DASH)}), mostly after long gaps between discharges; the "
            f"largest is at cycle {largest}{after}",
            "Left: scatter of the change in capacity from the previous cycle against the hours "
            "since the previous discharge ended, charge included (log scale), both cells. Most "
            f"cycles follow gaps of about {typical_rest:.0f} h; the jumps above "
            f"+{JUMP_AH * 1000:.0f} mAh (labelled with their cycles) all follow gaps of "
            f"{float(np.min(jump_gaps)):.0f} h or more. Right: "
            f"capacity of both cells around cycle {largest}, the largest jump "
            f"(+{largest_mah * 1000:.0f} mAh in {largest_cell}){after}.",
        ),
        "quality_charge_records": (
            "quality",
            f"Charge records (not modelled): the second sample dips to "
            f"{num(glitch['current_a']['max'], '.1f')} to {num(glitch['current_a']['min'], '.1f')}"
            f" A in {glitch['n']} of {glitch['of']} charges of B0005, charges "
            f"{cycle_runs(out_of_bounds)} hold impossible voltages (charge 170 is a five-row "
            "record "
            f"not drawn), and a discharge is missing "
            f"before charge {cycle_runs(unrecorded)}",
            "Top: current and voltage over the first six samples of every B0005 charge. The "
            f"second sample dips to {num(glitch['current_a']['max'], '.1f')} to "
            f"{num(glitch['current_a']['min'], '.1f')} A in {glitch['n']} of {glitch['of']} "
            f"charges; charges {cycle_runs({*unrecorded, *high})} are drawn bold"
            + "".join(
                f", charge {k} starting at an impossible {v33[k]:.2f} V (removed)" for k in high
            )
            + ". Bottom: the rest voltage at the start of every charge in both cells, rising to "
            f"about {v_rest_late:.2f} V as the cells age; "
            + "; ".join(
                f"charge {k} stands out at {x['v_first']:.2f} V right after a full charge, the "
                "trace of a discharge the file does not record"
                for k, x in unrecorded.items()
            )
            + ".",
        ),
        "quality_rule_demo": (
            "quality",
            "The quality rules on a real cycle with injected defects: the out-of-range value "
            "and the missing samples are filled, the spikes are replaced, and the load step and "
            "the end-of-load knee are left alone",
            f"Voltage, current and temperature of discharge {EXAMPLE_CYCLE} of B0005, dashed with "
            f"four injected defects and solid after the quality rules: a value of "
            f"{DEFECT_SIZE['bound']} V, outside the physical bounds, is removed and filled, "
            f"{DEFECT_SIZE['gap']} "
            f"missing voltage samples are filled, and a +{DEFECT_SIZE['spike_i']} A and a "
            f"+{DEFECT_SIZE['spike_t']:g} °C single-sample spike are replaced; the step at "
            "load-on and the knee at the end of the load are not flagged.",
        ),
        "label_definitions": (
            "label",
            f"Only 1 {MINUS} Q/C_k is 1 when full and 0 at the first sample below {V_CUT} V in "
            "every cycle; the alternatives drift with age, differ between the cells or jump "
            "after rests",
            f"Top: five candidate labels against time through discharge {LATE_CYCLE} of B0007. "
            f"The chosen 1 {MINUS} Q/C_k falls from 1 to 0 at the first sample below {V_CUT} V; "
            f"1 {MINUS} Q/Q_end almost overlaps it; 1 {MINUS} Q/C_1 ends at {bol_end:.2f} because "
            f"the cell has lost capacity; (C_k {MINUS} Q)/{RATED_CAPACITY_AH:g} Ah starts at "
            f"{abs_start:.2f}. Bottom, dot plots over all cycles of both cells at the points "
            f"where the chosen label is fixed: (C_k {MINUS} Q)/{RATED_CAPACITY_AH:g} Ah reads "
            f"{span(abs_full['min'], abs_full['max'])} when full; at {V_CUT} V, "
            f"1 {MINUS} Q/Q_end reads up to {end_cut['max']:.3f} (0 in B0005), 1 {MINUS} Q/C_1 "
            f"up to {bol_cut['max']:.2f}, and 1 {MINUS} Q/C_(k{MINUS}1) reads "
            f"{span(prev_cut['min'], prev_cut['max'], '.3f')}, jumping after "
            "rests.",
        ),
        "label_capacity_check": (
            "label",
            f"C_k reproduces NASA's Capacity field within {worst:.0f} µAh; the integration rule "
            f"moves SOC by at most {s['label']['riemann_gap_max'] * 100:.2f} %",
            "Left: dot plot of C_k minus NASA's Capacity field for every cycle of both cells: "
            f"{100 * within:.0f} % of cycles agree within 1 µAh and the largest gap is "
            f"{worst:.0f} µAh. Right: the largest change in SOC between the trapezoid rule and a "
            f"left Riemann sum per cycle: {span(riemann[slow].min(), riemann[slow].max())} % in "
            f"the cycles sampled every {sampling['dt_slow_s']:.1f} s and "
            f"{span(riemann[~slow].min(), riemann[~slow].max())} % elsewhere.",
        ),
        "split_map": (
            "split",
            f"Test set: {split_cycles['test'] // BLOCK} blocks of {BLOCK} cycles, one per life "
            f"stage, each behind {BUFFER}-cycle buffers on both sides; {split_cycles['pool']} "
            f"pool cycles train the models, tuned with {N_FOLDS} purged validation folds",
            "Top: capacity of both cells with the test blocks shaded, one per life stage. "
            "Middle: one strip per scheme and cell, each cycle coloured by its role (train grey, "
            "test orange, buffer cross-hatched, not used blank): the main scheme trains on "
            f"{split_cycles['pool']} pool cycles of both cells; the temporal scheme trains on "
            f"pool cycles up to {temporal_last} and tests on {' and '.join(temporal_blocks)}; "
            "each cross-cell scheme trains on one cell and tests on both. Bottom: the main "
            f"scheme's {N_FOLDS} validation folds, with the {BUFFER} cycles next to each "
            "validation chunk purged from training.",
        ),
        "split_similarity": (
            "split",
            f"Discharge curves {gap} cycles apart differ by "
            f"{v_rms['B0005'][str(gap)]:.1f}/{v_rms['B0007'][str(gap)]:.1f} mV "
            f"(B0005/B0007), against {v_rms['B0005']['1']:.1f}/{v_rms['B0007']['1']:.1f} mV for "
            f"neighbours; the other cell's same cycle differs by "
            f"{sim['cross_cell_v_rms_median_mv']:.0f} mV and its capacity residual correlates at "
            f"r = {sim['cross_cell_residual_corr']:.2f}",
            "Left: median RMS gap between the voltage curves of two cycles on a common SOC grid "
            "against how many cycles apart they are (log scale), per cell: "
            f"{v_rms['B0005']['1']:.1f}/{v_rms['B0007']['1']:.1f} mV for neighbours, "
            f"{v_rms['B0005'][str(gap)]:.1f}/{v_rms['B0007'][str(gap)]:.1f} mV at {gap} cycles "
            "(the closest a training cycle comes to a test cycle) and "
            f"{v_rms['B0005']['20']:.1f}/{v_rms['B0007']['20']:.1f} mV at 20; the other cell's "
            f"same cycle differs by {sim['cross_cell_v_rms_median_mv']:.0f} mV. Right: "
            "autocorrelation of the capacity residuals, "
            f"{autocorr['B0005']['1']:.2f}/{autocorr['B0007']['1']:.2f} at lag 1 and "
            f"{autocorr['B0005'][str(gap)]:.2f}/{autocorr['B0007'][str(gap)]:.2f} at lag {gap}; "
            "the two cells' same-cycle residuals correlate at "
            f"{sim['cross_cell_residual_corr']:.2f}.",
        ),
    }
    return {
        name: {"title": title, "alt": alt, "topic": TOPIC[kind]}
        for name, (kind, title, alt) in notes.items()
    }
