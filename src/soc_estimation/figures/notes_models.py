"""Caption material for every S2 figure: an action title with its numbers, alt text, topic.

Every number is read from the S2 result files through ``ModelInputs`` (never typed by hand), so
captions change when the results do. Timings (``*_timing.csv``)
vary from run to run, so no caption quotes one and this file is identical on a rerun. A title
states a pattern (the error falls, errors gather, history helps) only when the numbers it reads
show it; the neutral wording is used otherwise.
"""

from __future__ import annotations

import numpy as np

from soc_estimation.figures.common import DASH, num
from soc_estimation.figures.models import (
    EXAMPLES,
    LONG_REST_H,
    MODELS,
    ModelInputs,
    _clipped,
    _per_cycle_rmse,
    fv,
)

TOPIC = {
    "inputs": "5 algorithms (inputs)",
    "hyper": "6 hyperparameters",
    "accuracy": "7 accuracy",
    "pred": "8 predicted vs measured",
}
WORST_CYCLES = 5


def _rmse(inp: ModelInputs, name: str) -> float:
    return fv(inp.top().loc[name, "rmse"])


def _minutes(seconds: list[float]) -> str:
    """[75, 150, 300, 600] -> '1.25, 2.5, 5 and 10'."""
    parts = [f"{s / 60:g}" for s in seconds]
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _went(before: float, after: float) -> str:
    return "lowers" if after < before else "does not lower"


def _window_notes(inp: ModelInputs) -> dict[str, str]:
    w = inp.window_s
    w_min = w / 60
    late_min = fv(inp.spec["late_s"]) / 60
    main = inp.screen.loc[inp.screen["scheme"].to_numpy() == "main"]
    late = main.groupby(["window_s", "model"])["rmse_late"].mean().unstack("model")
    vlate = main.groupby(["window_s", "model"])["rmse_vlate"].mean().unstack("model")
    selectable = sorted(fv(x) for x in inp.spec["selectable_w"])
    longest = fv(max(main["window_s"]))
    ann_now, ann_w = fv(late.loc[0.0, "ANN"]), fv(late.loc[w, "ANN"])
    ann_vw, ann_vlong = fv(vlate.loc[w, "ANN"]), fv(vlate.loc[longest, "ANN"])
    steps = [0.0, *selectable]
    falls = all(bool(np.all(np.diff(late.loc[steps, m].to_numpy(dtype=float)) < 0)) for m in MODELS)
    rule = str(inp.spec["choice"]["main"]["rule"])
    chosen = "the longest window allowed" if w == max(selectable) else f"chosen by the {rule} rule"
    curve = (
        f"every line falls as the window grows up to {max(selectable) / 60:g} minutes"
        if falls
        else "the lines show how each model's error changes with the window"
    )
    beyond = (
        f"the ANN still falls from {num(ann_vw)} % to {num(ann_vlong)} %, so the cap, not the "
        "data, ends the curve"
        if ann_vlong < ann_vw
        else f"the ANN goes from {num(ann_vw)} % to {num(ann_vlong)} %"
    )
    return {
        "title": f"Recent history {_went(ann_now, ann_w)} the error (ANN, rows {late_min:g}+ min "
        f"after load-on: {num(ann_now)} % with V, T now, {num(ann_w)} % with history); "
        f"W = {w_min:g} min is {chosen}",
        "alt": "Top: voltage of one discharge against time, with the "
        f"{w_min:g}-minute look-back window shaded and the points read {_minutes(inp.ladder)} "
        "minutes back. Bottom: validation RMSE on a log scale against the look-back window for "
        f"LR, SVR and ANN on rows at least {late_min:g} minutes (left) and {longest / 60:g} "
        f"minutes (right) after load-on; {curve}. Windows longer than "
        f"{max(selectable) / 60:g} minutes are shaded as diagnostics: on rows at least "
        f"{longest / 60:g} minutes after load-on {beyond}.",
    }


def _cycle_share(inp: ModelInputs, name: str, k: int) -> tuple[float, int]:
    """Share (%) of the squared error that the k worst cell-cycles hold, and the cell-cycles."""
    err = _clipped(inp, name) - inp.oof["soc_true"].to_numpy(dtype=float)
    frame = inp.oof.loc[:, ["battery", "cycle"]].assign(se=err * err)
    sse = frame.groupby(["battery", "cycle"])["se"].sum().sort_values(ascending=False)
    return 100.0 * fv(sse.iloc[:k].sum()) / fv(sse.sum()), len(sse)


def model_figure_notes(inp: ModelInputs) -> dict[str, dict[str, str]]:
    """{figure name: {"title", "alt", "topic"}} in reading order."""
    w_min = inp.window_s / 60
    sel = inp.summary["selected"]["main"]["hist"]
    svr, ann, lr = sel["SVR"], sel["ANN"], sel["LR"]
    cc = _rmse(inp, "cc_prev")
    ab = inp.ablation.set_index(["ablation", "model"])
    audit = inp.summary["svr_audit"]
    trials = inp.tuning("ann_trials")
    best_trial = int(trials.loc[trials["rmse"].idxmin(), "trial"])
    curves = inp.tuning("ann_curves")
    chosen_curve = curves.loc[curves["trial"].to_numpy() == best_trial]
    mean_val = chosen_curve.groupby("epoch")["val_rmse"].mean()
    epoch_min, epoch_last = int(mean_val.idxmin()), int(mean_val.index.max())
    seeds = inp.summary["ann_seeds"]["main/hist"]
    fresh = ", ".join(str(s) for s in seeds["fresh_seeds"])
    lr_trials = inp.tuning("lr_trials")
    lr_span = fv(lr_trials["rmse"].max() - lr_trials["rmse"].min())
    weak = lr_trials.loc[lr_trials["alpha"] <= 100.0, "rmse"]
    lr_flat = fv(weak.max() - weak.min())
    alpha = "OLS (α = 0)" if lr["alpha"] == 0 else f"α = {num(lr['alpha'], 'g')}"
    bands = inp.group("soc_band")
    ann_bands = bands.loc[bands["estimator"].to_numpy() == "hist/ANN"].set_index("group")["rmse"]
    worst_band = str(ann_bands.idxmax())
    stage = inp.group("stage")
    ann_stage = stage.loc[stage["estimator"].to_numpy() == "hist/ANN"].set_index("group")["rmse"]
    per = _per_cycle_rmse(inp, "hist/ANN")
    worst = per.loc[per["rmse"].idxmax()]
    share, n_units = _cycle_share(inp, "hist/ANN", WORST_CYCLES)
    gathered = share > 3 * 100.0 * WORST_CYCLES / n_units
    gap = inp.facts["gap_before_h"].to_numpy(dtype=float)
    rested = inp.facts.loc[np.nan_to_num(gap) > LONG_REST_H, "cycle"].astype(int)
    rested_cycles = sorted(set(rested.tolist()))
    check = inp.eval_config["interval_check"]["estimators"].values()
    jackknife = min(fv(v["coverage_validation"]["chunk_jackknife"]) for v in check)
    by_cycle = max(fv(v["coverage_validation"]["cycle_bootstrap"]) for v in check)
    d20 = inp.summary["d20"]
    at_lag = inp.resid[(inp.resid["scheme"] == "main") & (inp.resid["lag"] == d20["lag"])]
    at_top = at_lag[np.isclose(at_lag["acf_implied"], at_lag["acf_implied"].max())]
    tied = ", ".join(
        f"{e} {b}" for e, b in zip(at_top["estimator"], at_top["battery"], strict=True)
    )
    if len(at_top) > 1:  # equal values come from the same capped phi: the estimate is a floor
        phi_top = num(fv(at_top["phi"].max()), ".2f")
        tied += f", tied at φ = {phi_top}, the top of the bias correction's range"
    persists = (
        "errors persist across whole chunks, so the intervals leave out one chunk at a time, "
        if d20["flag"]
        else "the intervals leave out one chunk at a time, "
    )
    ex = ", ".join(f"{b} cycle {c}" for b, c in EXAMPLES)
    d_abl = {
        k: num(fv(ab.loc[(k, "ANN"), "d_rmse"]), "+.2f") for k in ("hist+I", "hist-T", "hist-V")
    }
    regret = fv(audit["regret"])
    shortcut = (
        "chose the best audited setting"
        if regret <= 0
        else f"chose a setting {num(regret, '.3f')} % above the best audited one"
    )
    edges = [k for k in ("C", "gamma") if audit[f"{'c' if k == 'C' else k}_on_grid_edge"]]
    edge_note = (
        f"; {' and '.join('γ' if k == 'gamma' else k for k in edges)} on the edge of the grid"
        if edges
        else ""
    )
    net = f"{ann['n_layers']} × {ann['width']} {ann['activation']}, {ann['epochs']} epochs"
    hist = {m: num(_rmse(inp, f"hist/{m}")) for m in MODELS}
    inst = {m: num(_rmse(inp, f"inst/{m}")) for m in MODELS}
    closer = all(_rmse(inp, f"hist/{m}") < _rmse(inp, f"inst/{m}") for m in MODELS)
    rest_note = (
        f" (rests over {LONG_REST_H:g} h before cycles {', '.join(map(str, rested_cycles))})"
        if rested_cycles
        else ""
    )
    return {
        "features_window": {**_window_notes(inp), "topic": TOPIC["inputs"]},
        "features_sets": {
            "title": f"History {_went(_rmse(inp, 'inst/ANN'), _rmse(inp, 'hist/ANN'))} the ANN's "
            f"error ({num(_rmse(inp, 'inst/ANN'))} % to {num(_rmse(inp, 'hist/ANN'))} %); "
            f"counting charge from load-on gives {num(_rmse(inp, 'hist+q/ANN'))} %, coulomb "
            f"counting alone {num(cc)} %",
            "alt": "Left: dot plot of validation RMSE with 95 % intervals, one row per model, "
            "hollow circles for V and T now, filled circles for the main inputs with "
            f"{w_min:g} minutes of history, diamonds with charge since load-on added; a dotted "
            "vertical line marks coulomb counting. Right: change in RMSE when the current is "
            f"added ({d_abl['hist+I']} % for the ANN), the temperature terms dropped "
            f"({d_abl['hist-T']} %) or the voltage terms dropped ({d_abl['hist-V']} %).",
            "topic": TOPIC["inputs"],
        },
        "tuning_lr": {
            "title": "From OLS to α = 100 the linear model's RMSE moves by "
            f"{num(lr_flat, '.3f')} % "
            f"at most (stronger ridges raise it, by up to {num(lr_span, '.3f')} %); {alpha} gives "
            f"{num(_rmse(inp, 'hist/LR'))} % with the main inputs",
            "alt": "Left: validation RMSE of linear regression against ridge strength from "
            "ordinary least squares to 10^4, one line per input set; a ring marks the lowest "
            "point of each. Right: horizontal bars of the chosen model's weights on the "
            "standardized inputs.",
            "topic": TOPIC["hyper"],
        },
        "tuning_svr_grid": {
            "title": f"Chosen SVR: C = {num(svr['C'], '.4g')}, γ = {num(svr['gamma'], '.4g')}, "
            f"ε = {num(svr['epsilon'], 'g')} % SOC, {num(_rmse(inp, 'hist/SVR'))} % on all rows"
            f"{edge_note}",
            "alt": "Left: heat map of stage-1 validation RMSE over C (columns) and gamma (rows), "
            "best epsilon per cell, a stronger colour meaning lower error; boxes mark the "
            "pairs rescored in "
            "stage 2 and a star the chosen one. Right: for each stage-2 pair, the RMSE on a "
            "quarter of the rows (hollow) and on all rows (filled).",
            "topic": TOPIC["hyper"],
        },
        "tuning_svr_cost": {
            "title": f"Searching the SVR on a quarter of the rows {shortcut} (rank agreement "
            f"ρ = {num(fv(audit['spearman_all']))} over {audit['configs']} audited settings)",
            "alt": "Four panels. (a) Time of the four folds run one after another against "
            "training rows, log axes, with a fitted power law. (b) Validation RMSE against "
            "training rows for the chosen setting. (c) RMSE on a quarter of the rows against "
            "RMSE on all rows for the stage-2 settings, the next best and random stage-1 "
            "settings, with the identity line. (d) RMSE against time for the exact SVR on "
            "fewer rows and for Nyström features with a ridge fit (best ridge strength joined, "
            "the others hollow).",
            "topic": TOPIC["hyper"],
        },
        "tuning_ann_search": {
            "title": f"The TPE search reaches {num(fv(trials['rmse'].min()))} % at trial "
            f"{best_trial} of {len(trials)}: {net}",
            "alt": "Top: validation RMSE of every trial on a log scale, hollow for the random "
            "start and filled for TPE, with the best-so-far step line and a star on the chosen "
            "trial. Below: six scatter plots of RMSE against learning rate, weight decay, "
            "dropout, width, hidden layers and epochs.",
            "topic": TOPIC["hyper"],
        },
        "tuning_ann_curves": {
            "title": "Search seed 0: its mean validation error is lowest at logged epoch "
            f"{epoch_min} of "
            f"{epoch_last}; seeds {fresh} give {num(fv(seeds['mean_fresh_seeds']))} ± "
            f"{num(fv(seeds['sd_fresh_seeds']))} % (search seed {num(fv(seeds['search_seed']))} %, "
            f"frozen primary seed {num(fv(seeds['primary_seed']))} %)",
            "alt": "Left: validation RMSE per fold and its mean, and training RMSE, against "
            "epoch for the chosen network trained with the search seed 0, log scale. Right: "
            "validation RMSE of the chosen "
            "settings trained with each seed: the search seed hollow, a ring on the frozen "
            "primary seed, and the mean and standard deviation of the seeds the search never "
            "used shaded.",
            "topic": TOPIC["hyper"],
        },
        "val_pred_vs_measured": {
            "title": ("With history every model moves closer to the diagonal: " if closer else "")
            + f"ANN {hist['ANN']} %, SVR {hist['SVR']} %, LR {hist['LR']} % "
            f"(V, T now: {inst['ANN']}, {inst['SVR']}, {inst['LR']} %)",
            "alt": "Six density plots of predicted against measured SOC on every validation row, "
            "rows for V and T now and for the main inputs, columns for LR, SVR and ANN, each with "
            "the identity line and its RMSE and interval.",
            "topic": TOPIC["pred"],
        },
        "val_error_by_soc": {
            "title": f"The ANN's error is largest in the {worst_band} % SOC band "
            f"({num(fv(ann_bands.max()))} % there)",
            "alt": "Left: RMSE with 95 % bands per 10 % band of measured SOC for LR, SVR, ANN and "
            "coulomb counting. Right: the mean signed error per band with a zero line.",
            "topic": TOPIC["accuracy"],
        },
        "val_error_breakdown": {
            "title": "The ANN's error by life stage: "
            + ", ".join(f"{k} {num(fv(v))} %" for k, v in ann_stage.items()),
            "alt": "Three dot plots of RMSE for LR, SVR and ANN with the main inputs: by cell and "
            f"for rows in the first {w_min:g} minutes after load-on against later rows, with 95 % "
            "intervals from leaving out one validation chunk at a time, and by life stage L1 to L4 "
            "without intervals, because each stage spans only two chunks.",
            "topic": TOPIC["accuracy"],
        },
        "val_error_by_cycle": {
            "title": ("Errors gather in a few cycles: " if gathered else "")
            + f"the ANN's {WORST_CYCLES} worst of {n_units} cell-cycles hold {share:.0f} % of its "
            f"squared error; the worst is {worst['battery']} cycle {int(worst['cycle'])} at "
            f"{num(fv(worst['rmse']))} %{rest_note}",
            "alt": "Three panels, LR, SVR and ANN: per-cycle RMSE on a log scale against cycle "
            "number for both cells, one segment per validation chunk, life stages shaded, and "
            f"dotted lines at cycles that came more than {LONG_REST_H:g} hours after the "
            "previous discharge.",
            "topic": TOPIC["accuracy"],
        },
        "val_example_cycles": {
            "title": f"Three validation discharges ({ex}): measured SOC, the three models with "
            "the main inputs and coulomb counting, and their errors",
            "alt": "Top row: measured SOC (thick) and the predictions of LR, SVR, ANN and coulomb "
            "counting against time since load-on for three discharges. Bottom row: their errors "
            "with a zero line.",
            "topic": TOPIC["pred"],
        },
        "val_residual_autocorr": {
            "title": f"Largest AR(1)-implied lag-{d20['lag']} autocorrelation of the per-cycle "
            f"errors {num(fv(d20['max_acf_implied']))} ({tied}; D20 limit "
            f"{num(fv(d20['limit']), 'g')}): {persists}covering at least "
            f"{100 * jackknife:.0f} % in simulation against at most {100 * by_cycle:.0f} % "
            "when cycles are resampled",
            "alt": "Left: autocorrelation of the per-cycle mean residual against the distance "
            f"between cycles, 1 to {d20['lag']}, for LR, SVR and ANN and both cells: lines show "
            "the AR(1) fit (phi to the power of the distance, phi debiased from the lag-1 "
            "value; models with the same phi share one line), markers the raw sample values, and "
            "a dash-dot line the D20 limit of "
            f"{num(fv(d20['limit']), 'g')}. Right: simulated coverage of 95 % intervals for "
            "the three models, with cycles resampled (cycle bootstrap) or one chunk left out at a "
            "time (chunk jackknife), for the validation chunks and for the four test blocks of S3, "
            "with the nominal line.",
            "topic": TOPIC["accuracy"],
        },
    }


__all__ = ["DASH", "model_figure_notes"]
