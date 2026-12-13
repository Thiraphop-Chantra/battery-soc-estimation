"""``evaluate``: metrics with chunk-level CIs for every estimator, breakdown and estimator pair.

Every interval comes from leaving out one chunk at a time (a validation chunk on the CV, a test
block in S3; both cells of a cycle number go together) and a t(G - 1) quantile, on the log scale
for RMSE, MAE and cycle-weighted RMSE so it stays positive, and for R² on the scale of
log(1 - R²), which moves with the MSE, so it stays below 1 (``bootstrap.jackknife_ci``, decision
D30). Every estimator uses the same left-out chunks, so differences between estimators are
paired. A group held by fewer than ``EvalConfig.min_clusters`` chunks (a life stage spans two
validation chunks and one test block) gets no interval; ``n_chunks`` says how many held it. The
metrics table has one row per estimator × grouping × group with the point value and the CI of
RMSE, MAE, bias, R² and cycle-weighted RMSE, plus row, cycle and chunk counts and max |error|. R²
is left out inside SOC bands, where the true SOC hardly varies. Max |error| and the 95th
percentile of |error| are point values with their location (``extras``). ``interval_check``
simulates how often these intervals, and a plain cycle bootstrap (blocks of four, not widened),
cover the truth on data shaped like a set of real errors. JSON files are written by
``json_text``: a missing value (an interval that does not exist) is null, never a bare NaN.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation.evaluation import bootstrap, residuals
from soc_estimation.evaluation.metrics import add_group_columns, extras, summarize, unit_stats
from soc_estimation.evaluation.predictions import PredictionSet

GROUPINGS: dict[str, tuple[str, ...]] = {
    "all": (),
    "battery": ("battery",),
    "stage": ("stage",),
    "soc_band": ("soc_band",),
    "battery_stage": ("battery", "stage"),
    "since_load": ("since_load",),
    "chunk": ("stratum",),  # one validation chunk (S2) or test block (S3) each
}
WITH_CI = ("rmse", "mae", "bias", "r2", "rmse_cycle")
LOG_SCALE = ("rmse", "mae", "rmse_cycle")


@dataclass(frozen=True)
class EvalConfig:
    level: float = 0.95
    band_width: float = 10.0
    window_s: float | None = None  # splits rows into t < W and t >= W after load-on
    min_clusters: int = bootstrap.MIN_CLUSTERS  # fewer chunks in a group: no interval
    method: str = "delete-one-chunk jackknife, t(G-1); log scale for RMSE, MAE and cycle RMSE"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Evaluation:
    metrics: pd.DataFrame
    paired: pd.DataFrame
    extras: pd.DataFrame
    config: EvalConfig


def _label(key: object) -> str:
    if isinstance(key, tuple):
        return "/".join(str(k) for k in key)
    return str(key)


def evaluate(
    ps: PredictionSet, config: EvalConfig, pairs: Sequence[tuple[str, str]] | None = None
) -> Evaluation:
    frame = add_group_columns(ps.frame, config.window_s, config.band_width)
    groupings = {
        k: v for k, v in GROUPINGS.items() if k != "since_load" or config.window_s is not None
    }
    cycles, clusters, weights = bootstrap.cluster_weights(frame)
    position = {c: i for i, c in enumerate(clusters)}
    rows, overall = [], {}
    for name in ps.estimators:
        err = ps.errors(name)
        for grouping, by in groupings.items():
            stats = unit_stats(frame, err, by)
            groups = [("all", stats)] if not by else list(stats.groupby(list(by), sort=True))
            for key, sub in groups:
                point = summarize(sub)
                held = [position[str(c)] for c in sorted(set(sub["stratum"].astype(str)))]
                loo = {
                    k: v[held] for k, v in bootstrap.replicate_metrics(sub, cycles, weights).items()
                }
                if grouping == "soc_band":
                    point["r2"] = float("nan")
                    loo["r2"] = np.full(len(held), np.nan)
                row: dict[str, object] = {
                    "estimator": name,
                    "grouping": grouping,
                    "group": _label(key),
                    "n_rows": point["n_rows"],
                    "n_cycles": point["n_cycles"],
                    "n_chunks": len(held),
                }
                for metric in WITH_CI:
                    lo, hi = _interval(metric, loo[metric], point[metric], config)
                    row[metric], row[f"{metric}_lo"], row[f"{metric}_hi"] = point[metric], lo, hi
                row["max_abs"] = point["max_abs"]
                rows.append(row)
                if grouping == "all":
                    overall[name] = (point, loo)
    paired = []
    for a, b in pairs if pairs is not None else itertools.combinations(ps.estimators, 2):
        (pa, ra), (pb, rb) = overall[a], overall[b]
        entry: dict[str, object] = {"a": a, "b": b}
        for metric in ("rmse", "mae"):
            diff = pa[metric] - pb[metric]
            lo, hi = bootstrap.jackknife_ci(
                ra[metric] - rb[metric], diff, config.level, min_clusters=config.min_clusters
            )
            entry[f"d_{metric}"] = diff
            entry[f"d_{metric}_lo"], entry[f"d_{metric}_hi"] = lo, hi
        paired.append(entry)
    extra_rows = [
        {"estimator": name, **extras(frame, ps.errors(name)), "clip_rate": ps.clip_rate(name)}
        for name in ps.estimators
    ]
    return Evaluation(
        metrics=pd.DataFrame(rows),
        paired=pd.DataFrame(paired),
        extras=pd.DataFrame(extra_rows),
        config=config,
    )


def _interval(
    metric: str, loo: np.ndarray, point: float, config: EvalConfig
) -> tuple[float, float]:
    if metric == "r2":
        # 1 - R² is SSE / SST: the interval is built for log(1 - R²) and mapped back
        lo, hi = bootstrap.jackknife_ci(
            1.0 - np.asarray(loo, dtype=float),
            1.0 - point,
            config.level,
            log=True,
            min_clusters=config.min_clusters,
        )
        return 1.0 - hi, 1.0 - lo
    return bootstrap.jackknife_ci(
        loo, point, config.level, log=metric in LOG_SCALE, min_clusters=config.min_clusters
    )


def interval_check(
    ps: PredictionSet,
    estimators: Sequence[str],
    config: EvalConfig,
    test_sizes: Sequence[int] = (10, 10, 10, 10),
    n_sim: int = 500,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Simulated coverage of the chunk intervals and of a plain cycle bootstrap, per estimator.

    From each estimator's log MSE per cycle number (cells pooled): ``rho_within`` is the lag-1
    autocorrelation inside chunks after the short-chunk correction (``debias_rho``, at most
    0.95), and ``sigma_between`` and ``sigma_within`` are the SDs of the chunk effect and of the
    AR(1) inside chunks, estimated with that persistence allowed for (``chunk_spreads``).
    ``bootstrap.coverage_study`` then simulates data with those values in the validation layout
    (these chunks) and in S3's test layout (``test_sizes``).
    """
    units = ps.frame.loc[:, ["stratum", "cycle"]].drop_duplicates()
    sizes = [int(n) for n in units.groupby("stratum", sort=True).size()]
    out: dict = {
        "n_chunks": len(sizes),
        "chunk_sizes": sizes,
        "test_sizes": [int(n) for n in test_sizes],
        "level": config.level,
        "n_sim": n_sim,
        "n_boot": n_boot,
        "estimators": {},
    }
    for i, name in enumerate(estimators):
        pc = residuals.per_cycle(ps.frame, ps.errors(name))
        pc["sse"] = pc["mse"] * pc["n"]
        unit = (
            pc.groupby(["stratum", "cycle"], sort=True)
            .agg(sse=("sse", "sum"), n=("n", "sum"))
            .reset_index()
        )
        n = unit["n"].to_numpy(dtype=float)
        unit["log_mse"] = np.log(np.maximum(unit["sse"].to_numpy(dtype=float) / n, 1e-12))
        series = [g["log_mse"].to_numpy(dtype=float) for _, g in unit.groupby("stratum")]
        observed = bootstrap.pooled_lag1(series)
        rho_w = 0.0
        if np.isfinite(observed):
            debiased = bootstrap.debias_rho(observed, sizes, n_sim, seed + 7 * i)
            rho_w = float(min(0.95, max(0.0, debiased)))
        sigma_b, sigma_w = bootstrap.chunk_spreads(series, rho_w)
        study = {
            layout: bootstrap.coverage_study(
                layout_sizes, sigma_b, sigma_w, rho_w, n_sim, n_boot, seed + 7 * i + k, config.level
            )
            for k, (layout, layout_sizes) in enumerate(
                (("coverage_validation", sizes), ("coverage_test", list(test_sizes))), start=1
            )
        }
        out["estimators"][name] = {
            "sigma_between": sigma_b,
            "sigma_within": sigma_w,
            "rho_within_observed": observed,
            "rho_within": rho_w,
            **study,
        }
    return out


def write_evaluations(
    evaluations: Mapping[str, Evaluation],
    out_dir: Path,
    notes: Mapping[str, str] | None = None,
) -> list[Path]:
    """metrics.csv (overall), metrics_by_group.csv, paired_differences.csv and metrics.json.

    ``notes`` attaches a caveat to a scheme in metrics.json (for example, a score from one fold).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    overall, groups, paired, nested = [], [], [], {}
    for scheme, ev in evaluations.items():
        table = ev.metrics.assign(scheme=scheme)
        top = table[table["grouping"] == "all"].merge(
            ev.extras.drop(columns="max_abs"), on="estimator", how="left"
        )
        overall.append(top)
        groups.append(table[table["grouping"] != "all"])
        paired.append(ev.paired.assign(scheme=scheme))
        estimators = {}
        for row in top.to_dict("records"):
            entry: dict[str, object] = {
                m: {"value": row[m], "ci": [row[f"{m}_lo"], row[f"{m}_hi"]]} for m in WITH_CI
            }
            for key in ("n_rows", "n_cycles", "max_abs", "p95_abs", "clip_rate"):
                entry[key] = row[key]
            entry["max_location"] = {
                k: row[f"max_{k}"] for k in ("battery", "cycle", "sample", "soc_true", "error")
            }
            estimators[str(row["estimator"])] = entry
        nested[scheme] = {
            "note": (notes or {}).get(scheme, ""),
            "config": ev.config.as_dict(),
            "estimators": estimators,
        }

    def first(df: pd.DataFrame) -> pd.DataFrame:
        return df.loc[:, ["scheme", *[c for c in df.columns if c != "scheme"]]]

    files = {
        "metrics.csv": first(pd.concat(overall, ignore_index=True)),
        "metrics_by_group.csv": first(pd.concat(groups, ignore_index=True)),
        "paired_differences.csv": first(pd.concat(paired, ignore_index=True)),
    }
    written = []
    for name, df in files.items():
        df.to_csv(out_dir / name, index=False, lineterminator="\n")
        written.append(out_dir / name)
    path = out_dir / "metrics.json"
    path.write_text(json_text(nested))
    written.append(path)
    return written


def json_text(obj: object) -> str:
    """Indented JSON with NumPy values as plain ones and NaN or infinity as null."""
    return json.dumps(_plain(obj), indent=2, allow_nan=False) + "\n"


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    return value
