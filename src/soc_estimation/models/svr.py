"""RBF support vector regression and its two-stage grid search (decision D33).

Inputs are standardized and the target stays in % SOC, so epsilon is the half-width of the
error band the model ignores, in % SOC. Exact libsvm training time grows about with the square
of the number of rows, so the grid is searched in two stages: every configuration on a
systematic quarter of each fold's training rows (``every_nth``), then the best distinct
(C, gamma) pairs (``top_pairs``), each with its best epsilon, on all the fold's rows. When the
best C or gamma sits on the edge of the grid, the grid grows one step past it
(``extend_grid``), except that C never grows past ``C_MAX`` = 1e4, the top of the grid: libsvm's
training time climbs steeply with C (a stage-2 setting at C = 1e4 took up to 5,345 s against
195 s at C = 100) and one job of the first full run that grew C past 1e4 had not finished after
15 hours (docs/evidence/svr-time-by-c-s2-run1.md). ``make_nystroem`` is the
kernel-approximation alternative measured against it: Nyström features of the same RBF kernel
with a ridge (least-squares) fit, because liblinear's epsilon-insensitive solver did not
converge on these features (decision D33).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def _half_decades(lo: int, hi: int) -> list[float]:
    return [float(f"{10 ** (k / 2):.4g}") for k in range(lo, hi + 1)]


GRID: dict[str, list[float]] = {
    "C": _half_decades(0, 8),  # 1 … 1e4
    "gamma": _half_decades(-5, 1),  # 0.003162 … 3.162
    "epsilon": [0.1, 0.3, 1.0],
}
C_MAX = max(GRID["C"])  # extend_grid never grows C past this
CACHE_MB = 500
NYSTROEM_ALPHAS = (1e-3, 1e-1, 10.0)


def make_svr(C: float, gamma: float, epsilon: float, cache_mb: int = CACHE_MB) -> Pipeline:
    svr = SVR(kernel="rbf", C=C, epsilon=epsilon, cache_size=cache_mb).set_params(gamma=gamma)
    return Pipeline([("scale", StandardScaler()), ("svr", svr)])


def make_nystroem(gamma: float, n_components: int, alpha: float, seed: int = 0) -> Pipeline:
    """Nyström features of the RBF kernel with ``gamma`` and a ridge fit (approximate KRR)."""
    nys = Nystroem(kernel="rbf", gamma=gamma, n_components=n_components, random_state=seed)
    return Pipeline([("scale", StandardScaler()), ("map", nys), ("fit", Ridge(alpha=alpha))])


def every_nth(keys: pd.DataFrame, mask: np.ndarray, n: int) -> np.ndarray:
    """Every n-th of the masked rows of each cycle, counted from each cycle's first one."""
    picked = np.flatnonzero(mask)
    sub = keys.iloc[picked]
    position = sub.groupby(["battery", "cycle"], sort=False).cumcount().to_numpy()
    out = np.zeros(len(mask), dtype=bool)
    out[picked[position % n == 0]] = True
    return out


def top_pairs(trials: pd.DataFrame, k: int) -> pd.DataFrame:
    """The k best (C, gamma) pairs by RMSE, each with the epsilon that served it best."""
    order = trials.sort_values(by=["rmse", "C", "gamma", "epsilon"], kind="stable")
    best = order.drop_duplicates(subset=["C", "gamma"], keep="first")
    return best.head(k).reset_index(drop=True)


def extend_grid(
    grid: dict[str, list[float]], best: dict[str, float], c_max: float = C_MAX
) -> dict[str, list[float]]:
    """The grid grown one geometric step past any edge of C or gamma that holds the best value.

    C does not grow past ``c_max``; gamma and the lower end of C have no limit.
    """
    out = {k: list(v) for k, v in grid.items()}
    for name in ("C", "gamma"):
        values = sorted(out[name])
        if len(values) < 2:
            continue
        ratio = values[1] / values[0]
        grown = float(f"{values[-1] * ratio:.4g}")
        if np.isclose(best[name], values[-1]) and (name != "C" or grown <= c_max * (1 + 1e-9)):
            values.append(grown)
        if np.isclose(best[name], values[0]):
            values.insert(0, float(f"{values[0] / ratio:.4g}"))
        out[name] = values
    return out
