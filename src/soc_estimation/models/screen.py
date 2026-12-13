"""Window-length screen (decision D27): how far back may every model look?

For each candidate W the three models are fitted with fixed, reasonable settings (no tuning)
on the scheme's folds: OLS; an RBF SVR (C = 100, gamma = 1/d, epsilon = 0.3) on every 4th
training row; and an MLP with a fixed recipe, averaged over seeds. They are scored on the
validation rows at least ``LATE_S`` = 600 s after load-on, where no candidate window reaches
back to load-on, so the choice rests on what recent history says about the cell and not on
knowing that the discharge started from full. The score of a fold is the mean over the three
models of RMSE(W) / RMSE(instantaneous inputs). RMSE is also kept on the rows at least as far
from load-on as the longest window screened (``rmse_vlate``), where even the diagnostic windows
never reach load-on.

``choose_window`` takes the lowest mean score among the selectable windows, then prefers the
shortest selectable window whose paired fold differences from that best window average at
most one standard error (the one-standard-error rule on paired differences). With one fold
(the temporal scheme) there is no standard error and the lowest score is taken. Windows
longer than 600 s are screened as diagnostics only and are never chosen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from soc_estimation.models import linear, svr
from soc_estimation.models.ann import AnnModel
from soc_estimation.models.budget import LATE_S, Budget
from soc_estimation.models.data import Pool
from soc_estimation.models.features import FeatureSpec, since_load, tabular_features
from soc_estimation.models.search import clipped_rmse, run_grid


def fold_scores(table: pd.DataFrame) -> pd.DataFrame:
    """(fold × window) mean over models of RMSE(W) / RMSE(instantaneous) on late rows."""
    inst = table[table["window_s"] == 0.0].set_index(["model", "fold"])["rmse_late"]
    rest = table[table["window_s"] > 0.0]
    base = inst.reindex(pd.MultiIndex.from_arrays([rest["model"], rest["fold"]])).to_numpy()
    ratio = rest.assign(ratio=rest["rmse_late"].to_numpy(dtype=float) / base)
    return ratio.pivot_table(index="fold", columns="window_s", values="ratio", aggfunc="mean")


def choose_window(table: pd.DataFrame) -> tuple[float, dict]:
    scores = fold_scores(table)
    flags = table.drop_duplicates("window_s").set_index("window_s")["selectable"]
    selectable = sorted(float(w) for w in scores.columns if bool(flags.loc[w]))
    means = {float(w): float(scores[w].to_numpy(dtype=float).mean()) for w in scores.columns}
    best = min(selectable, key=lambda w: (means[w], w))
    details: dict[str, object] = {
        "best_window_s": best,
        "scores": {f"{w:g}": means[w] for w in sorted(means)},
        "n_folds": int(len(scores)),
    }
    if len(scores) < 2:
        details["rule"] = "argmin (one fold)"
        return best, details
    gaps = {}
    chosen = best
    for w in selectable:
        d = (scores[w] - scores[best]).to_numpy(dtype=float)
        mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        gaps[f"{w:g}"] = {"mean": mean, "se": se}
        if mean <= se and w < chosen:
            chosen = w
    details["rule"] = "paired one-standard-error"
    details["differences"] = gaps
    return chosen, details


def screen(pool: Pool, budget: Budget) -> pd.DataFrame:
    """RMSE of the three fixed models per window, fold and row group (all, late)."""
    y = 100.0 * pool.rows["soc"].to_numpy(dtype=float)
    since = since_load(pool.rows)
    windows = [0.0, *budget.selectable_w, *budget.diagnostic_w]
    late, vlate = since >= LATE_S, since >= max(windows)
    masks = pool.fold_masks()
    keys = pool.rows.loc[:, ["battery", "cycle"]]
    out = []
    for w in windows:
        spec = FeatureSpec("inst" if w == 0 else f"hist{w:g}", window_s=w)
        x = tabular_features(pool.rows, spec).to_numpy(dtype=float)
        preds: dict[str, list[np.ndarray]] = {"LR": [], "SVR": [], "ANN": []}
        for train, val in masks:
            preds["LR"].append(linear.make_linear(0.0).fit(x[train], y[train]).predict(x[val]))
            seeds = [
                AnnModel(budget.screen_ann, seed=s).fit(x[train], y[train]).predict(x[val])
                for s in budget.screen_seeds
            ]
            preds["ANN"].append(np.mean(seeds, axis=0))

        def svr_fold(cfg: dict, x: np.ndarray = x) -> dict:
            train, val = masks[cfg["fold"]]
            rows = svr.every_nth(keys, train, budget.screen_svr_every)
            model = svr.make_svr(C=100.0, gamma=1.0 / x.shape[1], epsilon=0.3)
            return {"pred": model.fit(x[rows], y[rows]).predict(x[val])}

        fits = run_grid([{"fold": f} for f in range(len(masks))], svr_fold, budget.workers)
        preds["SVR"] = list(fits["pred"])
        for model, per_fold in preds.items():
            for f, ((_, val), pred) in enumerate(zip(masks, per_fold, strict=True)):
                lv, vv = late[val], vlate[val]
                ratio_rmse = {
                    "rmse_all": clipped_rmse(pred, y[val]),
                    "rmse_late": clipped_rmse(pred[lv], y[val][lv]) if lv.any() else np.nan,
                    "rmse_vlate": clipped_rmse(pred[vv], y[val][vv]) if vv.any() else np.nan,
                    "n_vlate": int(vv.sum()),
                }
                out.append(
                    {
                        "scheme": pool.scheme,
                        "window_s": w,
                        "selectable": w == 0.0 or w in budget.selectable_w,
                        "model": model,
                        "fold": f,
                        "n_rows": int(val.sum()),
                        "n_late": int(lv.sum()),
                        **ratio_rmse,
                    }
                )
    return pd.DataFrame(out)
