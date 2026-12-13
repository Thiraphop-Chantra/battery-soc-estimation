"""Confidence intervals that take whole chunks of cycles as the units (decision D30).

Model errors on these cells persist over many cycles: they follow the cell's ageing, so a model's
mean error moves from one validation chunk to the next while it hardly changes inside a chunk.
On S2's validation data the chunk-demeaned lag-1 autocorrelation of per-cycle mean residuals
reached 0.70, beyond what the short-chunk correction below can map, and the cycle bootstrap S2
first used, widened to its simulated coverage, gave RMSE intervals below zero
(docs/evidence/cycle-bootstrap-s2-run2.md). Resampling cycles inside chunks misses the variation
between chunks, which is most of the uncertainty. Here the unit is the chunk (a validation chunk on
the CV, a test block in S3), and both cells of a cycle number go together: ``cluster_weights``
gives the delete-one-chunk weights, ``replicate_metrics`` the leave-one-out metrics from the
per-cycle sufficient statistics, and ``jackknife_ci`` a t(G - 1) interval from them (the
jackknife cluster variance, MacKinnon, Nielsen and Webb 2023), on the log scale for RMSE and MAE so
the interval stays positive. A group held by fewer than ``MIN_CLUSTERS`` chunks gets no interval.

``coverage_study`` simulates data shaped like the real errors (log MSE per cycle = a chunk effect
plus an AR(1) inside the chunk) and reports how often these intervals and a plain stratified
circular block bootstrap over cycles (``block_weights``, ``percentile_ci``; Künsch 1989, Politis
and Romano 1992; blocks of four, not widened) cover the true RMSE. ``chunk_spreads`` estimates the
two SDs of that model from real per-cycle values, allowing for the AR(1) inside chunks.
``debias_rho`` corrects a lag-1 autocorrelation measured inside short chunks, which is biased
toward zero; the D20 check (``residuals.persistence``) uses it too.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

MIN_CLUSTERS = 3


def block_weights(
    units: pd.DataFrame, block: int, n_boot: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cycle numbers (sorted) and an (n_boot × n_cycles) matrix of how often each is drawn."""
    u = units.loc[:, ["cycle", "stratum"]].drop_duplicates()
    if u["cycle"].duplicated().any():
        raise ValueError("a cycle number belongs to two strata")
    cycles = np.sort(u["cycle"].to_numpy(dtype=np.int64))
    column = {int(c): i for i, c in enumerate(cycles)}
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, len(cycles)), dtype=np.int64)
    for _, group in u.groupby("stratum", sort=True):
        members = np.sort(group["cycle"].to_numpy(dtype=np.int64))
        m = len(members)
        b = max(1, min(block, m))
        n_blocks = -(-m // b)
        starts = rng.integers(0, m, size=(n_boot, n_blocks))
        drawn = ((starts[:, :, None] + np.arange(b)) % m).reshape(n_boot, -1)[:, :m]
        flat = (np.arange(n_boot)[:, None] * m + drawn).ravel()
        counts = np.bincount(flat, minlength=n_boot * m).reshape(n_boot, m)
        weights[:, [column[int(c)] for c in members]] += counts
    return cycles, weights


def replicate_metrics(
    stats: pd.DataFrame, cycles: np.ndarray, weights: np.ndarray
) -> dict[str, np.ndarray]:
    """RMSE, MAE, bias, R² and cycle-weighted RMSE of every bootstrap replicate."""
    column = {int(c): i for i, c in enumerate(cycles)}
    w = weights[:, [column[int(c)] for c in stats["cycle"]]].astype(float)
    s = {k: stats[k].to_numpy(dtype=float) for k in ("n", "sum_e", "sum_e2", "sum_abs", "sum_y")}
    sum_y2 = stats["sum_y2"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = w @ s["n"]
        sse = w @ s["sum_e2"]
        sum_y = w @ s["sum_y"]
        sst = w @ sum_y2 - sum_y * sum_y / n
        drawn = w.sum(axis=1)
        return {
            "rmse": np.sqrt(sse / n),
            "mae": (w @ s["sum_abs"]) / n,
            "bias": (w @ s["sum_e"]) / n,
            "r2": np.where(sst > 0, 1.0 - sse / sst, np.nan),
            "rmse_cycle": np.sqrt((w @ (s["sum_e2"] / s["n"])) / drawn),
        }


def percentile_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval of resampled values (NaN ignored)."""
    tail = 100.0 * (1.0 - level) / 2.0
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    lo, hi = (float(q) for q in np.percentile(finite, [tail, 100.0 - tail]))
    return lo, hi


def cluster_weights(units: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Cycle numbers (sorted), chunk labels (sorted) and a (G × n_cycles) 0/1 matrix whose row
    g leaves out chunk g. A cycle number covers both cells, so they always go together."""
    u = units.loc[:, ["cycle", "stratum"]].drop_duplicates()
    if u["cycle"].duplicated().any():
        raise ValueError("a cycle number belongs to two strata")
    u = u.sort_values(by="cycle")
    cycles = u["cycle"].to_numpy(dtype=np.int64)
    member = u["stratum"].astype(str).to_numpy()
    clusters = sorted(set(member.tolist()))
    weights = np.stack([(member != c).astype(np.int64) for c in clusters])
    return cycles, clusters, weights


def jackknife_ci(
    loo: np.ndarray,
    point: float,
    level: float,
    log: bool = False,
    min_clusters: int = MIN_CLUSTERS,
) -> tuple[float, float]:
    """t(G - 1) interval around ``point`` from its delete-one-chunk estimates ``loo``.

    The jackknife variance is (G - 1) / G times the sum of squared deviations of the G
    estimates from their mean. With ``log`` the interval is built for log(point) and mapped back,
    so it stays positive. Fewer than ``min_clusters`` finite estimates give no interval.
    """
    v = np.asarray(loo, dtype=float)
    v = v[np.isfinite(v)]
    g = v.size
    if g < min_clusters or not np.isfinite(point):
        return float("nan"), float("nan")
    centre = float(point)
    if log:
        if point <= 0 or bool(np.any(v <= 0)):
            return float("nan"), float("nan")
        v, centre = np.log(v), float(np.log(point))
    se = float(np.sqrt((g - 1) / g * np.sum((v - v.mean()) ** 2)))
    half = float(stats.t.ppf(0.5 + level / 2.0, g - 1)) * se
    lo, hi = centre - half, centre + half
    return (float(np.exp(lo)), float(np.exp(hi))) if log else (lo, hi)


def _ar1(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    """A stationary AR(1) series with unit variance."""
    x = np.empty(n)
    x[0] = rng.normal()
    scale = np.sqrt(1.0 - rho * rho)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + scale * rng.normal()
    return x


def _two_level(
    rng: np.random.Generator, sizes: Sequence[int], sigma_b: float, sigma_w: float, rho_w: float
) -> np.ndarray:
    """Log MSE per cycle: a chunk effect plus an AR(1) inside each chunk."""
    return np.concatenate([sigma_b * rng.normal() + sigma_w * _ar1(rng, s, rho_w) for s in sizes])


def coverage_study(
    sizes: Sequence[int],
    sigma_b: float,
    sigma_w: float,
    rho_w: float,
    n_sim: int,
    n_boot: int,
    seed: int,
    level: float = 0.95,
    block: int = 4,
) -> dict[str, float]:
    """Share of simulated data sets whose interval covers the true RMSE, per method.

    Each cycle's log MSE is a chunk effect (SD ``sigma_b``) plus an AR(1) inside the chunk
    (SD ``sigma_w``, lag-1 correlation ``rho_w``); every cycle has the same rows, so the true
    RMSE is sqrt(exp((sigma_b² + sigma_w²) / 2)). ``chunk_jackknife`` is ``jackknife_ci`` on
    the log scale; ``cycle_bootstrap`` is the plain percentile interval of the stratified
    circular block bootstrap over cycles with blocks of ``block`` cycles.
    """
    rng = np.random.default_rng(seed)
    sizes = [int(s) for s in sizes]
    labels = [f"s{i:02d}" for i in range(len(sizes))]
    units = pd.DataFrame({"cycle": np.arange(sum(sizes)), "stratum": np.repeat(labels, sizes)})
    _, _, leave_out = cluster_weights(units)
    truth = float(np.sqrt(np.exp((sigma_b**2 + sigma_w**2) / 2.0)))
    hits = {"chunk_jackknife": 0, "cycle_bootstrap": 0}
    for _ in range(n_sim):
        mse = np.exp(_two_level(rng, sizes, sigma_b, sigma_w, rho_w))
        est = float(np.sqrt(mse.mean()))
        loo = np.sqrt((leave_out @ mse) / leave_out.sum(axis=1))
        lo, hi = jackknife_ci(loo, est, level, log=True)
        hits["chunk_jackknife"] += int(lo <= truth <= hi)
        _, w = block_weights(units, block, n_boot, int(rng.integers(0, 2**31)))
        lo, hi = percentile_ci(np.sqrt((w @ mse) / w.sum(axis=1)), level)
        hits["cycle_bootstrap"] += int(lo <= truth <= hi)
    return {k: v / n_sim for k, v in hits.items()}


def _persistence_factor(n: int, rho: float) -> float:
    """n × Var(mean of n AR(1) values) / Var(one value) = 1 + 2 Σ_{k<n} (1 - k/n) ρ^k."""
    k = np.arange(1, n)
    return float(1.0 + 2.0 * np.sum((1.0 - k / n) * rho**k))


def chunk_spreads(series: Sequence[np.ndarray], rho: float) -> tuple[float, float]:
    """SD of the chunk effect and SD of the AR(1) inside chunks, from one series per chunk.

    Moments that allow for the AR(1): the pooled within-chunk sum of squares has expectation
    σ_w² Σ (n_j - c_j) and the variance of the chunk means σ_b² + σ_w² · mean(c_j / n_j), with
    c_j = ``_persistence_factor(n_j, rho)``. Ignoring the persistence would shrink σ_w and
    inflate σ_b.
    """
    xs = [np.asarray(x, dtype=float) for x in series]
    n = np.array([x.size for x in xs], dtype=float)
    c = np.array([_persistence_factor(int(k), rho) for k in n])
    within_df = float(np.sum(n - c))
    if len(xs) < 2 or within_df <= 0:
        return float("nan"), float("nan")
    var_w = float(sum(np.sum((x - x.mean()) ** 2) for x in xs)) / within_df
    means = np.array([x.mean() for x in xs])
    var_b = max(0.0, float(means.var(ddof=1)) - var_w * float(np.mean(c / n)))
    return float(np.sqrt(var_b)), float(np.sqrt(var_w))


def pooled_lag1(series: Sequence[np.ndarray]) -> float:
    """Pearson correlation of neighbouring values, each series demeaned, pairs never crossing."""
    a, b = [], []
    for x in series:
        x = np.asarray(x, dtype=float)
        x = x - x.mean()
        a.append(x[:-1])
        b.append(x[1:])
    a_all, b_all = np.concatenate(a), np.concatenate(b)
    if a_all.size < 3 or a_all.std() == 0 or b_all.std() == 0:
        return float("nan")
    return float(np.corrcoef(a_all, b_all)[0, 1])


def debias_rho(
    observed: float,
    strata_sizes: Sequence[int],
    n_sim: int = 300,
    seed: int = 0,
    grid: Sequence[float] = tuple(np.round(np.linspace(0.0, 0.95, 20), 4)),
) -> float:
    """The AR(1) coefficient whose expected ``pooled_lag1`` in these strata equals ``observed``."""
    rng = np.random.default_rng(seed)
    sizes = [int(s) for s in strata_sizes]
    expected = [
        float(np.mean([pooled_lag1([_ar1(rng, s, r) for s in sizes]) for _ in range(n_sim)]))
        for r in grid
    ]
    return invert_curve(observed, expected, grid)


def invert_curve(observed: float, expected: Sequence[float], grid: Sequence[float]) -> float:
    """The grid value whose expected estimate is ``observed``, by linear interpolation.

    The expected estimate rises with the true value, but a simulated curve can dip by Monte
    Carlo noise, and ``np.interp`` needs rising points: a dip is lifted to the running maximum
    and ties are split by a negligible step. Values beyond either end clamp to that end.
    """
    e = np.maximum.accumulate(np.asarray(expected, dtype=float))
    if bool(np.any(np.diff(e) <= 0)):
        e = e + 1e-12 * np.arange(e.size)
    return float(np.interp(observed, e, np.asarray(grid, dtype=float)))
