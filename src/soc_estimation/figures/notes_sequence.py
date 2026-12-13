"""Caption material for the S3 validation figures: an action title, alt text and a topic.

Every number is read from the S3 result files through ``SeqInputs`` (never typed by hand), and no
caption quotes a timing, so this file is identical on a rerun. A title calls a difference real
only when its paired 95 % interval leaves out zero, and says when it does not.
"""

from __future__ import annotations

import numpy as np

from soc_estimation.figures.common import DASH, num, signed
from soc_estimation.figures.models import fv
from soc_estimation.figures.notes_models import TOPIC
from soc_estimation.figures.sequence import SeqInputs


def _rmse(inp: SeqInputs, name: str, scheme: str = "main") -> float:
    return fv(inp.top(scheme).loc[name, "rmse"])


def _ci(inp: SeqInputs, name: str, scheme: str = "main") -> str:
    row = inp.top(scheme).loc[name]
    return f"{num(fv(row['rmse_lo']))}{DASH}{num(fv(row['rmse_hi']))}"


def _diff(inp: SeqInputs, scheme: str, a: str, b: str) -> tuple[str, bool]:
    """'+0.04 % [−0.01, +0.09]' and whether the interval leaves out zero."""
    row = inp.pair(scheme, a, b)
    d, lo, hi = (fv(row[c]) for c in ("d_rmse", "d_rmse_lo", "d_rmse_hi"))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{signed(d)} % (no interval)", False
    return f"{signed(d)} % [{signed(lo)}, {signed(hi)}]", bool(lo > 0 or hi < 0)


def _seeds(inp: SeqInputs, name: str) -> str:
    rows = inp.seed_rows(name)
    fresh = rows.loc[rows["role"].fillna("").astype(str) != "search", "rmse"].to_numpy(dtype=float)
    if len(fresh) < 2:
        return f"{num(fv(fresh.mean()))} %"
    return f"{num(fv(fresh.mean()))} ± {num(fv(fresh.std(ddof=1)))} %"


def _frozen(inp: SeqInputs, name: str) -> float:
    """Validation RMSE of seed 1, the frozen model (role ``primary`` in the seed table)."""
    rows = inp.seed_rows(name)
    return fv(rows.loc[rows["role"].astype(str) == "primary", "rmse"].iloc[0])


def sequence_figure_notes(inp: SeqInputs) -> dict[str, dict[str, str]]:
    """{figure name: {"title", "alt", "topic"}} in reading order."""
    cfg = inp.summary["selected"]["main"]["LSTM"]
    trials = inp.tuning("lstm_trials")
    best = trials.loc[trials["rmse"].idxmin()]
    curves = inp.tuning("lstm_curves")
    chosen = curves.loc[curves["trial"].to_numpy() == int(best["trial"])]
    mean_val = chosen.groupby("epoch")["val_rmse"].mean()
    first, last = fv(mean_val.iloc[0]), fv(mean_val.iloc[-1])
    trend = "falls" if last < first else "does not fall"
    lstm, mlp, ann = (_rmse(inp, n) for n in ("grid/LSTM", "grid/ANN", "hist/ANN"))
    info, info_counts = _diff(inp, "main", "grid/ANN", "hist/ANN")
    arch, arch_counts = _diff(inp, "main", "grid/LSTM", "grid/ANN")
    verdict = {
        (False, False): "neither interval leaves out zero",
        (True, False): "only the window's interval leaves out zero",
        (False, True): "only the architecture's interval leaves out zero",
        (True, True): "both intervals leave out zero",
    }[(info_counts, arch_counts)]
    net = f"{cfg['n_layers']} × {cfg['hidden']} LSTM ({cfg['epochs']} epochs)"
    return {
        "tuning_lstm_search": {
            "title": f"The LSTM search: {len(trials)} trials on the four folds (random start-up, "
            f"then TPE); the chosen "
            f"{net} reached {num(fv(best['rmse']))} % SOC with the search seed",
            "alt": "Top: validation RMSE of every LSTM trial on a log scale, random start-up "
            "trials hollow and TPE trials filled, with the best-so-far step line and a star on the "
            "chosen trial. Below: the RMSE of every trial against the learning rate, weight "
            "decay, dropout, hidden units, number of LSTM layers and epochs.",
            "topic": TOPIC["hyper"],
        },
        "tuning_lstm_curves": {
            "title": f"The chosen {net}, search seed 0: its mean fold validation error {trend} "
            f"from {num(first)} % "
            f"to {num(last)} %; over seeds 1–4 the LSTM gives {_seeds(inp, 'grid/LSTM')}, the "
            f"MLP on the same window {_seeds(inp, 'grid/ANN')} and S2's ANN on history features "
            f"{_seeds(inp, 'hist/ANN')}; the frozen seed 1 gives "
            f"{num(_frozen(inp, 'grid/LSTM'))} %, {num(_frozen(inp, 'grid/ANN'))} % and "
            f"{num(_frozen(inp, 'hist/ANN'))} %",
            "alt": "Left: validation RMSE of the chosen LSTM against the epoch for each of the "
            "four folds (faint) and their mean (solid), with the training RMSE on every fourth "
            "training row (dashed), log scale. Right: the validation RMSE of seeds 0 to 4 for S2's "
            "ANN on history features, the MLP on the raw window and the LSTM on the raw window; "
            "the search seed is hollow, the frozen seed 1 is ringed, the band is the mean plus or "
            "minus one SD of seeds 1-4.",
            "topic": TOPIC["hyper"],
        },
        "val_sequence": {
            "title": f"On validation (main) the LSTM reaches {num(lstm)} % SOC "
            f"({_ci(inp, 'grid/LSTM')}), the MLP on the same raw window {num(mlp)} % and S2's ANN "
            f"on history features {num(ann)} %; the raw window changes the MLP by {info} and "
            f"the LSTM architecture changes it by {arch}: {verdict}",
            "alt": "Left: validation RMSE with 95 % intervals on a log scale for each scheme "
            "(main, temporal, cross-cell trained on B0005, cross-cell trained on B0007) and five "
            "estimators: the ANN on V and T now, SVR and the ANN on history features, and the MLP "
            "and the LSTM on the raw 10-minute window. Right: for each scheme the paired RMSE "
            "difference of the MLP on the raw window minus the ANN on history features, and of "
            "the LSTM minus the MLP on the same window, with 95 % intervals, a zero line and a "
            "grey band of plus or minus the seed SD of the difference; the temporal scheme has "
            "one validation fold and no interval.",
            "topic": TOPIC["inputs"],
        },
    }
