"""Caption material for the S3 test figures: an action title, alt text and a topic.

Every number is read from the test results through ``HeldOutInputs`` (never typed by hand), and no
caption quotes a timing, so this file is identical on a rerun. A title calls a difference real
only when its paired 95 % interval leaves out zero, and says when it does not; a ranking is stated
as a ranking, not as a verdict (the verdict, with the registered tie criteria, is decision D47).
"""

from __future__ import annotations

import numpy as np

from soc_estimation.figures.common import DASH, num, signed
from soc_estimation.figures.models import fv
from soc_estimation.figures.notes_models import TOPIC
from soc_estimation.figures.test import (
    CC,
    CHARGE,
    GROUPS,
    HIST,
    NOW,
    WINDOW,
    HeldOutInputs,
)

CANDIDATE_SETS = ("inst", "hist", "grid")  # the primary rule's candidates (primary.json)
PROSE_INPUT = {
    "inst": "on V, T now",
    "hist": "on history features",
    "hist+q": "with the charge since load-on",
    "grid": "on the raw window",
}


def prose(name: str) -> str:
    """'hist/SVR' -> 'SVR on history features'; 'grid/ANN' -> 'MLP on the raw window'."""
    if name == CC:
        return "coulomb counting"
    model, fs = next((m, f) for group in GROUPS for n, _, f, m in group if n == name)
    return f"{model} {PROSE_INPUT[fs]}"


def _listed(inp: HeldOutInputs, group: tuple) -> str:
    """'LR 5.91 %, SVR 3.58 %, ANN 27.59 %' for a group of estimators."""
    return ", ".join(f"{model} {num(_rmse(inp, n))} %" for n, _, _, model in group)


def _band(group: str) -> str:
    return str(group).replace("-", DASH)


def _rmse(inp: HeldOutInputs, name: str, scheme: str = "main") -> float:
    return fv(inp.top(scheme).loc[name, "rmse"])


def _ci(inp: HeldOutInputs, name: str, scheme: str = "main") -> str:
    row = inp.top(scheme).loc[name]
    lo, hi = fv(row["rmse_lo"]), fv(row["rmse_hi"])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    return f"{num(lo)}{DASH}{num(hi)}"


def _paired(inp: HeldOutInputs, scheme: str, a: str, b: str) -> tuple[float, float, float] | None:
    """RMSE of a minus RMSE of b with its interval, from whichever order the plan registered."""
    p = inp.paired
    for x, y, sign in ((a, b, 1.0), (b, a, -1.0)):
        keep = (p["scheme"].to_numpy() == scheme) & (p["a"].to_numpy() == x)
        rows = p.loc[keep & (p["b"].to_numpy() == y)]
        if len(rows):
            d, lo, hi = (fv(rows.iloc[0][c]) for c in ("d_rmse", "d_rmse_lo", "d_rmse_hi"))
            return (d, lo, hi) if sign > 0 else (-d, -hi, -lo)
    return None


def _diff_text(d: float, lo: float, hi: float) -> tuple[str, bool]:
    """'+0.04 % [−0.01, +0.09]' and whether the interval leaves out zero."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{signed(d)} % (no interval)", False
    return f"{signed(d)} % [{signed(lo)}, {signed(hi)}]", bool(lo > 0 or hi < 0)


def _sd(sd: float) -> str:
    """Two decimals, or one significant digit when two decimals would print a spread as 0.00."""
    return num(sd, ".2f") if sd >= 0.005 else num(sd, ".1g")


def _seeds(inp: HeldOutInputs, name: str) -> str:
    rows = inp.seed_rows(name)
    fresh = rows.loc[rows["role"].fillna("").astype(str) != "search", "rmse"].to_numpy(dtype=float)
    if len(fresh) < 2:
        return f"{num(fv(fresh.mean()))} %"
    return f"{num(fv(fresh.mean()))} ± {_sd(fv(fresh.std(ddof=1)))} %"


def _primary_seed(inp: HeldOutInputs, name: str) -> float:
    rows = inp.seed_rows(name)
    return fv(rows.loc[rows["role"].astype(str) == "primary", "rmse"].iloc[0])


def _metrics_title(inp: HeldOutInputs) -> str:
    top = inp.top()
    primary = inp.primary["primary"]
    r = _rmse(inp, primary)
    candidates = [n for n in top.index if str(n).split("/")[0] in CANDIDATE_SETS]
    ranked = sorted(candidates, key=lambda n: fv(top.loc[n, "rmse"]))
    rank = ranked.index(primary) + 1
    cc = f"coulomb counting reaches {num(_rmse(inp, CC))} %"
    head = f"On the test set the primary model ({prose(primary)}, chosen on validation)"
    if rank == 1:
        runner = ranked[1]
        pair = _paired(inp, "main", runner, primary)
        gap = f"; the runner-up ({prose(runner)}) reaches {num(_rmse(inp, runner))} %"
        if pair is not None:
            text, _ = _diff_text(*pair)
            gap += f" (paired difference {text})"
        return (
            f"{head} has the lowest RMSE of the {len(candidates)} candidates (inputs V and T "
            f"only; the charge-counting models are not candidates), {num(r)} % SOC "
            f"({_ci(inp, primary)}){gap}; {cc}"
        )
    best = ranked[0]
    pair = _paired(inp, "main", primary, best)
    gap = ""
    if pair is not None:
        text, _ = _diff_text(*pair)
        gap = f" (paired difference {text})"
    return (
        f"{head} reaches {num(r)} % SOC ({_ci(inp, primary)}) and ranks {rank} of "
        f"{len(candidates)} candidates; {prose(best)} is lowest at {num(_rmse(inp, best))} %{gap}; "
        f"{cc}"
    )


def _example_title(inp: HeldOutInputs, cell: str) -> str:
    cycles = [int(c) for c in inp.plan["example_cycles"]["cycles"]]
    primary = inp.primary["primary"]
    pred = inp.pred
    worst, where = 0.0, cycles[0]
    for c in cycles:
        sel = (pred["battery"].astype(str).to_numpy() == cell) & (pred["cycle"].to_numpy() == c)
        p = np.clip(pred.loc[sel, primary].to_numpy(dtype=float), 0.0, 100.0)
        e = float(np.max(np.abs(p - pred.loc[sel, "soc_true"].to_numpy(dtype=float))))
        if e > worst:
            worst, where = e, c
    soh = [inp.soh(cell, c) for c in cycles]
    return (
        f"{cell}, the middle cycle of each test block (SOH {soh[0]:.2f} in "
        f"{inp.block_of(cycles[0])} to {soh[-1]:.2f} in {inp.block_of(cycles[-1])}): the primary "
        f"model ({prose(primary)}) stays within {num(worst)} % SOC of the reference, its largest "
        f"error in cycle {where}"
    )


def _example_alt(cell: str) -> str:
    return (
        f"Four columns, one per test block of {cell} (the middle cycle of T1 to T4, its state of "
        "health in the title), on one time axis in minutes since load-on, so the shorter "
        "discharges of the aged cell show. Top row: the measured (reference) SOC as a thick "
        "line, with LR, SVR and the ANN on history features (circles along the lines), the MLP "
        "(dashed) and the LSTM on the raw window (triangles) and coulomb counting (dotted). "
        "Bottom row: each model's error, predicted minus measured, with a zero line."
    )


def _band_extremes(inp: HeldOutInputs, name: str) -> tuple[str, float, str, float]:
    g = inp.group("soc_band")
    sel = g.loc[g["estimator"].to_numpy() == name]
    r = sel["rmse"].to_numpy(dtype=float)
    bands = sel["group"].astype(str).to_numpy()
    hi, lo = int(np.argmax(r)), int(np.argmin(r))
    return bands[hi], float(r[hi]), bands[lo], float(r[lo])


def _group_rmse(inp: HeldOutInputs, grouping: str, group: str, name: str) -> float:
    g = inp.group(grouping)
    keep = (g["estimator"].to_numpy() == name) & (g["group"].astype(str).to_numpy() == group)
    return fv(g.loc[keep, "rmse"].iloc[0])


def _by_cycle_title(inp: HeldOutInputs) -> str:
    primary = inp.primary["primary"]
    per = inp.per_cycle(primary)
    medians = per.groupby("block", sort=True)["rmse"].median()
    worst = per.loc[per["rmse"].idxmax()]
    lstm = inp.per_cycle("grid/LSTM")
    lstm_worst = lstm.loc[lstm["rmse"].idxmax()]
    parts = ", ".join(f"{num(fv(v))} % in {b}" for b, v in medians.items())
    return (
        f"Per-cycle test RMSE of the primary model ({prose(primary)}): median {parts}; its worst "
        f"cycle is {worst['battery']} cycle {int(worst['cycle'])} at {num(fv(worst['rmse']))} %, "
        f"the LSTM's {lstm_worst['battery']} cycle {int(lstm_worst['cycle'])} at "
        f"{num(fv(lstm_worst['rmse']))} %"
    )


def _schemes_title(inp: HeldOutInputs) -> str:
    primary = inp.primary["primary"]
    s = inp.schemes
    rows = s.loc[s["estimator"].to_numpy() == primary]

    def pick(scheme: str, subset: str) -> str:
        keep = (rows["scheme"].to_numpy() == scheme) & (rows["subset"].astype(str) == subset)
        row = rows.loc[keep].iloc[0]
        text, _ = _diff_text(fv(row["d_rmse"]), fv(row["d_rmse_lo"]), fv(row["d_rmse_hi"]))
        return text

    def rmse(scheme: str, subset: str) -> float:
        keep = (rows["scheme"].to_numpy() == scheme) & (rows["subset"].astype(str) == subset)
        return fv(rows.loc[keep, "rmse_scheme"].iloc[0])

    entries = {e["scheme"]: e for e in inp.plan["cross_scheme"]}
    t3, t4 = entries["temporal"]["rows"]
    cross = entries["cross_B0005"]
    same = f"same cell {cross['same_cell']}"
    other = f"other cell {cross['other_cells'][0]}"
    return (
        f"Trained on early life only (temporal scheme), the primary model ({prose(primary)}) "
        f"changes by {pick('temporal', t3)} on {t3} and {pick('temporal', t4)} on {t4} against "
        f"the main scheme's model; trained on {cross['same_cell']} alone it reaches "
        f"{num(rmse('cross_B0005', other))} % on {cross['other_cells'][0]} against "
        f"{num(rmse('cross_B0005', same))} % on {cross['same_cell']} itself"
    )


def _cost_title(inp: HeldOutInputs) -> str:
    sizes = inp.sizes.loc[inp.sizes["scheme"].to_numpy() == "main"].set_index("estimator")

    def size(name: str) -> str:
        n = int(fv(sizes.loc[name, "parameters"]))
        kb = fv(sizes.loc[name, "file_bytes"]) / 1000
        vectors = int(fv(sizes.loc[name, "support_vectors"]))
        if vectors:
            return (
                f"{n:,} numbers ({kb:.0f} kB): its {vectors:,} support vectors with their "
                "weights, and the input scaler"
            )
        return f"{n:,} parameters ({kb:.0f} kB)"

    return (
        f"Accuracy against cost: the LSTM has {size('grid/LSTM')}, the MLP {size('grid/ANN')} and "
        f"the ANN on history features {size('hist/ANN')}, while SVR on history features stores "
        f"{size('hist/SVR')}; inference times measured on one thread"
    )


def held_figure_notes(inp: HeldOutInputs) -> dict[str, dict[str, str]]:
    """{figure name: {"title", "alt", "topic"}} in the test plan's order."""
    primary = inp.primary["primary"]
    n_rows = len(inp.pred)
    main_text = f"history features: {_listed(inp, HIST)}; raw window: {_listed(inp, WINDOW)}"
    now_text = _listed(inp, NOW)
    charge_text = _listed(inp, CHARGE)
    band_hi, r_hi, band_lo, r_lo = _band_extremes(inp, primary)
    w_min = inp.window_s / 60
    cells = list(inp.plan["example_cycles"]["cells"])
    blocks = list(inp.blocks)
    lstm, mlp, ann = (_rmse(inp, n) for n in ("grid/LSTM", "grid/ANN", "hist/ANN"))
    info, info_counts = _diff_text(*(_paired(inp, "main", "grid/ANN", "hist/ANN") or (np.nan,) * 3))
    arch, arch_counts = _diff_text(
        *(_paired(inp, "main", "grid/LSTM", "grid/ANN") or (np.nan,) * 3)
    )
    verdict = {
        (False, False): "neither interval leaves out zero",
        (True, False): "only the window's interval leaves out zero",
        (False, True): "only the architecture's interval leaves out zero",
        (True, True): "both intervals leave out zero",
    }[(info_counts, arch_counts)]
    return {
        "test_metrics": {
            "title": _metrics_title(inp),
            "alt": "Left: test RMSE with 95 % intervals on a log scale for every estimator of the "
            "main scheme, grouped by input set (V and T now; history features; history plus the "
            "charge drawn since load-on; the raw window), each beside a short tick at its "
            "validation RMSE, with coulomb counting as a dotted vertical line; the primary model's "
            "label says (primary). Right: the test bias (predicted minus measured) with 95 % "
            "intervals "
            "and a zero line.",
            "topic": TOPIC["accuracy"],
        },
        "test_pred_vs_measured": {
            "title": f"Predicted against measured SOC on the {n_rows:,} test rows of both cells "
            f"(RMSE): {main_text}; coulomb counting {num(_rmse(inp, CC))} %",
            "alt": "Six panels of hexagonal bins, a stronger colour where more rows fall "
            "(the faintest "
            "shade is a single row), of predicted "
            "against measured SOC on the test rows, with the identity line: LR, SVR and the ANN "
            "on history features, the MLP and the LSTM on the raw window, and coulomb counting; "
            "each panel gives its RMSE and 95 % interval.",
            "topic": TOPIC["pred"],
        },
        "test_pred_vs_measured_all": {
            "title": f"The other estimators on the same test rows (RMSE): without history: "
            f"{now_text}; with the charge drawn since load-on (a sensitivity check): {charge_text}",
            "alt": "Six panels of hexagonal bins (a stronger colour where more rows fall, "
            "the faintest shade "
            "a single row) of predicted against measured SOC on the test "
            "rows with the identity line: LR, SVR and the ANN on V and T now (top), and on the "
            "history features plus the charge drawn since load-on (bottom), each with its RMSE "
            "and 95 % interval.",
            "topic": TOPIC["pred"],
        },
        "test_example_cycles": {
            "title": _example_title(inp, cells[0]),
            "alt": _example_alt(cells[0]),
            "topic": TOPIC["pred"],
        },
        "test_example_cycles_b0007": {
            "title": _example_title(inp, cells[1]),
            "alt": _example_alt(cells[1]),
            "topic": TOPIC["pred"],
        },
        "test_error_by_soc": {
            "title": f"The test error of the primary model ({prose(primary)}) is largest in the "
            f"{_band(band_hi)} % SOC band ({num(r_hi)} %) and smallest in the "
            f"{_band(band_lo)} % band "
            f"({num(r_lo)} %)",
            "alt": "Left: test RMSE per 10 % band of measured SOC on a log scale for LR, SVR and "
            "the ANN on history features, the MLP (dashed) and the LSTM on the raw window, and "
            "coulomb counting (dotted), each model named at its line's end, with the 95 % "
            "interval of the primary model as a band. Right: the bias per band with a zero line.",
            "topic": TOPIC["accuracy"],
        },
        "test_error_breakdown": {
            "title": f"The test RMSE of the primary model ({prose(primary)}) is "
            f"{num(_group_rmse(inp, 'battery', cells[0], primary))} % on {cells[0]} and "
            f"{num(_group_rmse(inp, 'battery', cells[1], primary))} % on {cells[1]}, "
            f"{num(_group_rmse(inp, 'stage', blocks[0], primary))} % in {blocks[0]} and "
            f"{num(_group_rmse(inp, 'stage', blocks[-1], primary))} % in {blocks[-1]}, and "
            f"{num(_group_rmse(inp, 'since_load', 't < W', primary))} % in the first {w_min:g} "
            f"min of load against {num(_group_rmse(inp, 'since_load', 't >= W', primary))} % "
            "after",
            "alt": "Three panels of test RMSE on a log scale with 95 % intervals for LR, SVR and "
            "the ANN on history features and the MLP and the LSTM on the raw window: by cell, by "
            "test block T1 to T4 (one block per group, so no interval) and by time since load-on "
            f"(the first {w_min:g} minutes against the rest).",
            "topic": TOPIC["accuracy"],
        },
        "test_error_by_cycle": {
            "title": _by_cycle_title(inp),
            "alt": "Two panels, one per cell: the RMSE of every test cycle on a log scale, the "
            "four test blocks side by side with the training cycles between them left out, for "
            "LR, SVR and the ANN on history features, the MLP (dashed) and the LSTM on the raw "
            "window, and coulomb counting (dotted), each model named at the right; a cycle RMSE "
            "below 0.01 % SOC is drawn at the bottom of the axis, labelled '≤ 0.01'.",
            "topic": TOPIC["accuracy"],
        },
        "test_sequence": {
            "title": f"On the test set (main) the LSTM reaches {num(lstm)} % SOC "
            f"({_ci(inp, 'grid/LSTM')}), the MLP on the same raw window {num(mlp)} % and S2's ANN "
            f"on history features {num(ann)} %; the raw window changes the MLP by {info} and "
            f"the LSTM architecture changes it by {arch}: {verdict}",
            "alt": "Left: test RMSE with 95 % intervals on a log scale for each scheme (main, "
            "temporal, cross-cell trained on B0005, cross-cell trained on B0007) and five "
            "estimators: the ANN on V and T now, SVR and the ANN on history features, and "
            "the MLP and the LSTM on the raw window. Right: for each scheme the paired RMSE "
            "difference of the MLP on "
            "the raw window minus the ANN on history features, and of the LSTM minus the MLP, "
            "with 95 % intervals, a zero line and a grey band of plus or minus the seed SD of "
            "the difference; the temporal scheme is tested on two blocks and has no interval.",
            "topic": TOPIC["inputs"],
        },
        "test_schemes": {
            "title": _schemes_title(inp),
            "alt": "Three rows of panels, one per supplementary scheme (temporal: trained on "
            "early life, tested on T3, T4 and both; cross-cell trained on B0005; cross-cell "
            "trained on B0007, each on the same and the other cell). Left: for LR, SVR and the "
            "ANN on history features and the MLP and the LSTM on the raw window, the test RMSE "
            "of the main scheme's model (hollow) and of this scheme's model (filled) on the "
            "same rows, joined by a line, on a log scale. Right: their paired difference, this "
            "scheme minus main, with its 95 % interval and a zero line; the temporal scheme is "
            "tested on two blocks and has no interval.",
            "topic": TOPIC["accuracy"],
        },
        "test_cost": {
            "title": _cost_title(inp),
            "alt": "Two panels on log-log scales with the test RMSE of every main-scheme "
            "estimator on the vertical axis: against the time per row when predicting in batches "
            "on one thread, inputs included (left), and against the number of parameters "
            "(right); colour is the model and the marker the input set; coulomb counting is a "
            "dotted horizontal line.",
            "topic": TOPIC["accuracy"],
        },
        "test_seeds": {
            "title": f"Over seeds 1–4 the test RMSE of the LSTM is {_seeds(inp, 'grid/LSTM')}, of "
            f"the MLP {_seeds(inp, 'grid/ANN')} and of S2's ANN on history features "
            f"{_seeds(inp, 'hist/ANN')}; the frozen seed 1 gives "
            f"{num(_primary_seed(inp, 'grid/LSTM'))} %, {num(_primary_seed(inp, 'grid/ANN'))} % "
            f"and {num(_primary_seed(inp, 'hist/ANN'))} %",
            "alt": "Test RMSE of seeds 0 to 4 in the main scheme for S2's ANN on history "
            "features and for the MLP and the LSTM on the raw window, the networks of the "
            "validation seed panel: seeds 1 to 4 filled, the search seed hollow, the frozen seed "
            "1 ringed, a grey band of the mean plus or minus one SD of seeds 1 to 4, and a grey "
            "tick at the validation RMSE of seed 1.",
            "topic": TOPIC["accuracy"],
        },
    }
