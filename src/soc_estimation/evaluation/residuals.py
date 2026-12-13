"""Residuals per cycle and their autocorrelation across cycles (the D20 buffer check).

``per_cycle`` gives each cell-cycle's mean residual and mean squared error. ``autocorrelation``
correlates a per-cycle value with the same value ``lag`` cycles later, using only pairs inside
one stratum (one validation chunk: the cycles a single fold model predicted). With
``demean=True`` each stratum's mean is removed first, so a fold model's overall bias does not
inflate every lag. Like S1's capacity check, the statistic is the Pearson correlation of the
pairs.

Inside 11-cycle chunks the demeaned estimate is useless at long lags: at lag 6 the pairs sit on
opposite sides of the chunk mean, so even a strongly persistent series gives a negative value.
``persistence`` therefore reports, per cell, the AR(1)-implied autocorrelation phi**k, with phi
the lag-1 estimate debiased for the chunk length by simulation (``bootstrap.debias_rho``), next
to the demeaned and the raw within-chunk estimates. The D20 gate reads the implied value.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from soc_estimation.evaluation.bootstrap import debias_rho


def per_cycle(frame: pd.DataFrame, err: np.ndarray) -> pd.DataFrame:
    """Mean residual, mean squared error and row count per cell-cycle."""
    e = np.asarray(err, dtype=float)
    df = frame.loc[:, ["battery", "cycle", "stratum"]].copy()
    df["mean_resid"] = e
    df["mse"] = e * e
    df["n"] = 1
    return (
        df.groupby(["battery", "cycle", "stratum"], sort=True, observed=True)
        .agg(mean_resid=("mean_resid", "mean"), mse=("mse", "mean"), n=("n", "sum"))
        .reset_index()
    )


def autocorrelation(
    cycles: pd.DataFrame,
    value: str,
    lags: Sequence[int] = (1, 2, 3, 4, 5, 6),
    demean: bool = True,
) -> pd.DataFrame:
    """Correlation of ``value`` at cycle k and k + lag, pairs inside one stratum, per cell."""
    out = []
    for battery, g in cycles.groupby("battery", sort=True):
        v = g[value].to_numpy(dtype=float)
        if demean:
            v = v - g.groupby("stratum")[value].transform("mean").to_numpy(dtype=float)
        lookup = {
            (s, int(c)): x for s, c, x in zip(g["stratum"].astype(str), g["cycle"], v, strict=True)
        }
        for lag in lags:
            pairs = [
                (x, lookup[(s, c + lag)]) for (s, c), x in lookup.items() if (s, c + lag) in lookup
            ]
            acf = float("nan")
            if len(pairs) >= 3:
                a, b = np.array(pairs).T
                if a.std() > 0 and b.std() > 0:
                    acf = float(np.corrcoef(a, b)[0, 1])
            out.append({"battery": battery, "lag": lag, "n_pairs": len(pairs), "acf": acf})
    return pd.DataFrame(out, columns=["battery", "lag", "n_pairs", "acf"])


def persistence(
    cycles: pd.DataFrame,
    value: str,
    lags: Sequence[int] = (1, 2, 3, 4, 5, 6),
    n_sim: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    """Per cell and lag: demeaned and raw within-stratum autocorrelation, phi and phi**lag."""
    lags = sorted(set(lags) | {1})
    out = []
    for battery, g in cycles.groupby("battery", sort=True):
        sizes = [int(n) for n in g.groupby("stratum", sort=True).size()]
        dem = autocorrelation(g, value, lags, demean=True).set_index("lag")
        raw = autocorrelation(g, value, lags, demean=False).set_index("lag")
        lag1 = float(dem.loc[1, "acf"])
        phi = debias_rho(lag1, sizes, n_sim, seed) if np.isfinite(lag1) else float("nan")
        for lag in lags:
            out.append(
                {
                    "battery": battery,
                    "lag": lag,
                    "n_pairs": int(dem.loc[lag, "n_pairs"]),
                    "acf_demeaned": float(dem.loc[lag, "acf"]),
                    "acf_raw": float(raw.loc[lag, "acf"]),
                    "phi": phi,
                    "acf_implied": phi**lag,
                }
            )
    return pd.DataFrame(out)
