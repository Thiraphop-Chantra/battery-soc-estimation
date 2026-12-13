"""Hyperparameter searches of LR, SVR and ANN on one scheme's folds (decisions D32-D34).

Each search keeps every trial (parameters, fold RMSEs and the pooled RMSE of clipped
predictions, the selection objective) and returns the selected parameters with that
configuration's out-of-fold predictions, which the evaluation scores.

- LR: an exhaustive grid over ridge alpha (0 = OLS). Polynomial degrees 2-3 can be scored as
  an alternative the decision log mentions; they are never selectable.
- SVR: a two-stage grid. Stage 1 scores the whole grid on every 4th training row of each cycle
  and grows the grid past an edge that holds the best C or gamma (C never past 1e4,
  ``svr.C_MAX``). Stage 2 rescores the best
  distinct (C, gamma) pairs, each with its best epsilon, on every training row; the best of
  stage 2 is selected. With ``audit`` the shortcut is checked at full size: every stage-2
  setting, the next best and some random stage-1 settings. With ``slots`` the folds of every
  setting run in parallel threads and each fit waits for a free slot (``search.Slots``), which
  changes when fits run, never what they compute; the per-setting seconds then include that
  wait. ``svr_cost`` measures the cost of
  the chosen setting on its own: a learning curve, and Nyström approximations of its kernel
  with a ridge fit at a few sizes and alphas.
- ANN: a seeded TPE search; each trial is a 4-fold cross-validation of one configuration
  trained with seed 0, its per-epoch validation RMSE logged for learning curves. The selected
  configuration is retrained with every seed; seed 0 must reproduce its trial exactly. Seed 0
  won the search on its own noise, so its score is optimistic: the primary model is seed 1,
  the first seed the search never used, fixed in advance (``Budget.ann_primary_seed``).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from soc_estimation.models import linear, svr
from soc_estimation.models.ann import AnnConfig, AnnModel
from soc_estimation.models.budget import SEED, Budget
from soc_estimation.models.search import (
    CVResult,
    Masks,
    Slots,
    cross_validate,
    run_grid,
    run_optuna,
)


@dataclass
class Tuned:
    model: str
    params: dict
    trials: pd.DataFrame
    oof: np.ndarray  # raw out-of-fold predictions of the selected configuration
    extra_oof: dict[str, np.ndarray] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    timing: pd.DataFrame = field(default_factory=pd.DataFrame)


def _scores(res: CVResult) -> dict[str, float]:
    return {**{f"fold{i}_rmse": r for i, r in enumerate(res.fold_rmse)}, "rmse": res.rmse}


def _split_timing(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    timing = table.loc[:, ["trial", "seconds"]].reset_index(drop=True)
    return table.drop(columns="seconds").reset_index(drop=True), timing


# --- linear regression -------------------------------------------------------------------------


def tune_lr(
    x: np.ndarray, y: np.ndarray, masks: Masks, budget: Budget, alternatives: bool = False
) -> Tuned:
    results: dict[float, CVResult] = {}
    for alpha in budget.lr_alphas:
        results[alpha] = cross_validate(lambda a=alpha: linear.make_linear(a), x, y, masks)
    trials = pd.DataFrame(
        [{"trial": i, "alpha": a, **_scores(r)} for i, (a, r) in enumerate(results.items())]
    )
    order = list(budget.lr_alphas)
    best = min(order, key=lambda a: (results[a].rmse, order.index(a)))
    tables = {}
    if alternatives:
        rows = []
        for degree in budget.lr_degrees:

            def make(d: int = degree) -> Pipeline:
                return Pipeline(
                    [
                        ("poly", PolynomialFeatures(d, include_bias=False)),
                        ("scale", StandardScaler()),
                        ("reg", LinearRegression()),
                    ]
                )

            rows.append({"degree": degree, **_scores(cross_validate(make, x, y, masks))})
        tables["lr_alternatives"] = pd.DataFrame(rows)
    return Tuned("LR", {"alpha": float(best)}, trials, results[best].oof, tables=tables)


# --- support vector regression -----------------------------------------------------------------


def _key(c: dict) -> tuple[float, float, float]:
    return (float(c["C"]), float(c["gamma"]), float(c["epsilon"]))


def tune_svr(
    x: np.ndarray,
    y: np.ndarray,
    masks: Masks,
    keys: pd.DataFrame,
    budget: Budget,
    audit: bool = False,
    slots: Slots | None = None,
) -> Tuned:
    fold_workers = len(masks) if slots is not None else 1

    def subsample(every: int) -> Callable[[np.ndarray], np.ndarray] | None:
        if every <= 1:
            return None
        return lambda m: svr.every_nth(keys, m, every)

    def scorer(every: int, keep_oof: bool = False) -> Callable[[dict], dict]:
        def score(cfg: dict) -> dict:
            started = time.perf_counter()
            res = cross_validate(
                lambda: svr.make_svr(cfg["C"], cfg["gamma"], cfg["epsilon"]),
                x,
                y,
                masks,
                subsample=subsample(every),
                fold_workers=fold_workers,
                slots=slots,
            )
            out: dict[str, object] = {**_scores(res), "seconds": time.perf_counter() - started}
            if keep_oof:
                out["oof"] = res.oof
            return out

        return score

    grid = {k: list(v) for k, v in budget.svr_grid.items()}
    done: dict[tuple[float, float, float], dict] = {}
    for rnd in range(budget.svr_extend + 1):
        configs = [
            {"C": c, "gamma": g, "epsilon": e}
            for c, g, e in itertools.product(grid["C"], grid["gamma"], grid["epsilon"])
            if (c, g, e) not in done
        ]
        if configs:
            table = run_grid(configs, scorer(budget.svr_every), budget.workers)
            for row in table.drop(columns="trial").to_dict("records"):
                done[_key(row)] = {**row, "round": rnd}
        best = min(done.values(), key=lambda r: (r["rmse"], _key(r)))
        grown = svr.extend_grid(grid, best)
        if grown == grid:
            break
        grid = grown
    stage1 = pd.DataFrame(sorted(done.values(), key=_key))
    stage1.insert(0, "stage", 1)
    top = svr.top_pairs(stage1, budget.svr_top)
    configs = [
        {"C": r["C"], "gamma": r["gamma"], "epsilon": r["epsilon"]} for _, r in top.iterrows()
    ]
    stage2 = run_grid(configs, scorer(budget.svr_full_every, keep_oof=True), budget.workers)
    stage2 = stage2.drop(columns="trial")
    stage2.insert(0, "stage", 2)
    chosen = stage2.loc[stage2["rmse"].idxmin()]
    oof = np.asarray(chosen["oof"], dtype=float)
    trials = pd.concat([stage1, stage2.drop(columns="oof")], ignore_index=True)
    trials.insert(0, "trial", np.arange(len(trials)))
    trials, timing = _split_timing(trials)
    params = {k: float(chosen[k]) for k in ("C", "gamma", "epsilon")}
    tables = _svr_audit(x, y, masks, keys, budget, stage1, stage2, params, slots) if audit else {}
    return Tuned("SVR", params, trials, oof, tables=tables, timing=timing)


def _svr_audit(
    x: np.ndarray,
    y: np.ndarray,
    masks: Masks,
    keys: pd.DataFrame,
    budget: Budget,
    stage1: pd.DataFrame,
    stage2: pd.DataFrame,
    params: dict,
    slots: Slots | None = None,
) -> dict[str, pd.DataFrame]:
    """Full-size scores of the stage-2, the next best and some random stage-1 settings."""

    def rows(every: int) -> Callable[[np.ndarray], np.ndarray] | None:
        return None if every <= 1 else (lambda m: svr.every_nth(keys, m, every))

    # every stage-2 configuration (so the chosen one), the best other stage-1 ones, and a
    # random sample of the rest; stage 2 already scored its own at full size
    ranked = stage1.sort_values(by=["rmse", "C", "gamma", "epsilon"], kind="stable")
    known = {_key(r): r["rmse"] for r in stage2.to_dict("records")}
    in_stage2 = np.array([_key(r) in known for r in ranked.to_dict("records")], dtype=bool)
    others = ranked.loc[~in_stage2]
    top = others.head(budget.svr_audit_top)
    rest = others.iloc[budget.svr_audit_top :]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(rest), size=min(budget.svr_audit_random, len(rest)), replace=False)
    chosen = pd.concat(
        [
            ranked.loc[in_stage2].assign(picked="stage 2"),
            top.assign(picked="top"),
            rest.iloc[np.sort(pick)].assign(picked="random"),
        ],
        ignore_index=True,
    )

    def full(cfg: dict) -> dict:
        if _key(cfg) in known:
            return {"rmse_full": known[_key(cfg)]}
        res = cross_validate(
            lambda: svr.make_svr(cfg["C"], cfg["gamma"], cfg["epsilon"]),
            x,
            y,
            masks,
            subsample=rows(budget.svr_full_every),
            fold_workers=len(masks) if slots is not None else 1,
            slots=slots,
        )
        return {"rmse_full": res.rmse}

    configs = [
        {"C": r["C"], "gamma": r["gamma"], "epsilon": r["epsilon"]} for _, r in chosen.iterrows()
    ]
    audit = run_grid(configs, full, budget.workers).drop(columns="trial")
    audit.insert(0, "picked", chosen["picked"].to_numpy())
    audit.insert(4, "rmse_stage1", chosen["rmse"].to_numpy())

    return {"svr_audit": audit}


def svr_cost(
    x: np.ndarray,
    y: np.ndarray,
    masks: Masks,
    keys: pd.DataFrame,
    params: dict,
    budget: Budget,
) -> dict[str, pd.DataFrame]:
    """The cost study of the chosen SVR: a learning curve and Nyström + ridge approximations.

    Folds run one after another, so "seconds" is the wall-clock time of four fits and their
    predictions; the run step calls this alone, after every other job, so the timings compare
    like with like. Every Nyström alpha is kept and the best per size is flagged.
    """

    def rows(every: int) -> Callable[[np.ndarray], np.ndarray] | None:
        return None if every <= 1 else (lambda m: svr.every_nth(keys, m, every))

    curve = []
    for every in budget.svr_curve_every:
        support: list[int] = []
        started = time.perf_counter()
        res = cross_validate(
            lambda: svr.make_svr(params["C"], params["gamma"], params["epsilon"]),
            x,
            y,
            masks,
            subsample=rows(every),
            on_fold=lambda _, m, out=support: out.append(_n_support(m)),
        )
        seconds = time.perf_counter() - started
        train_rows = int(
            np.mean([(m if every <= 1 else svr.every_nth(keys, m, every)).sum() for m, _ in masks])
        )
        curve.append(
            {
                "every": every,
                "train_rows": train_rows,
                "rmse": res.rmse,
                "n_support": int(np.mean(support)),
                "seconds": seconds,
            }
        )
    nys_rows = []
    for n in budget.nystroem:  # one at a time: a 4000-column map of 36k rows takes 1.1 GB
        sized = []
        for alpha in svr.NYSTROEM_ALPHAS:
            started = time.perf_counter()
            res = cross_validate(
                lambda n=n, alpha=alpha: svr.make_nystroem(params["gamma"], n, alpha),
                x,
                y,
                masks,
                subsample=rows(budget.svr_full_every),
            )
            seconds = time.perf_counter() - started
            sized.append({"n_components": n, "alpha": alpha, "rmse": res.rmse, "seconds": seconds})
        best = min(range(len(sized)), key=lambda i: (sized[i]["rmse"], i))
        nys_rows += [{**r, "best": i == best} for i, r in enumerate(sized)]
    return {"svr_learning_curve": pd.DataFrame(curve), "svr_nystroem": pd.DataFrame(nys_rows)}


# --- neural network ----------------------------------------------------------------------------


def _n_support(model: object) -> int:
    return int(cast(Pipeline, model).named_steps["svr"].support_.size)


def suggest(trial: optuna.Trial, space: dict[str, object]) -> AnnConfig:
    def pair(name: str) -> tuple:
        return tuple(cast(tuple, space[name]))

    def pick(name: str) -> Any:
        return trial.suggest_categorical(name, list(pair(name)))

    return AnnConfig(
        n_layers=trial.suggest_int("n_layers", *pair("n_layers")),
        width=int(pick("width")),
        activation=str(pick("activation")),
        dropout=trial.suggest_float("dropout", *pair("dropout")),
        weight_decay=trial.suggest_float("weight_decay", *pair("weight_decay"), log=True),
        lr=trial.suggest_float("lr", *pair("lr"), log=True),
        batch_size=int(pick("batch_size")),
        epochs=int(pick("epochs")),
    )


def tune_ann(
    x: np.ndarray, y: np.ndarray, masks: Masks, budget: Budget, n_trials: int, n_startup: int
) -> Tuned:
    curves: list[dict] = []
    timing: list[dict] = []
    seed0 = budget.ann_seeds[0]

    def objective(trial: optuna.Trial) -> float:
        cfg = suggest(trial, budget.ann_space)
        started = time.perf_counter()
        res = cross_validate(
            lambda: AnnModel(cfg, seed=seed0),
            x,
            y,
            masks,
            pass_validation=True,
            on_fold=lambda i, m: curves.extend(
                {"trial": trial.number, "fold": i, **p}
                for p in m.curve  # type: ignore[attr-defined]
            ),
        )
        timing.append({"trial": trial.number, "seconds": time.perf_counter() - started})
        for i, r in enumerate(res.fold_rmse):
            trial.set_user_attr(f"fold{i}_rmse", r)
        return res.rmse

    trials = run_optuna(objective, n_trials, SEED, n_startup).rename(columns={"value": "rmse"})
    best = trials.loc[trials["rmse"].idxmin()]
    cfg = AnnConfig(
        **cast(dict[str, Any], {k: _plain(best[k]) for k in AnnConfig.__dataclass_fields__})
    )
    primary = budget.ann_primary_seed
    oofs, rows = {}, []
    for s in budget.ann_seeds:
        res = cross_validate(lambda s=s: AnnModel(cfg, seed=s), x, y, masks)
        oofs[s] = res.oof
        role = "search" if s == seed0 else ("primary" if s == primary else "")
        rows.append({"seed": s, "role": role, **_scores(res)})
    if rows[0]["rmse"] != best["rmse"]:
        raise RuntimeError(
            f"seed {seed0} gave RMSE {rows[0]['rmse']!r}, its trial {best['rmse']!r}: "
            "ANN training is not deterministic"
        )
    return Tuned(
        "ANN",
        cfg.as_dict(),
        trials,
        oofs[primary],
        extra_oof={f"seed{s}": oofs[s] for s in budget.ann_seeds if s != primary},
        tables={"ann_curves": pd.DataFrame(curves), "ann_seeds": pd.DataFrame(rows)},
        timing=pd.DataFrame(timing),
    )


def _plain(value: object) -> object:
    """Optuna's table holds numpy scalars; the config wants plain ints, floats and strings."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def fit_final(model: str, params: dict, x: np.ndarray, y: np.ndarray, seed: int = SEED):
    """The selected configuration fitted on every given row."""
    if model == "LR":
        return linear.make_linear(params["alpha"]).fit(x, y)
    if model == "SVR":
        return svr.make_svr(params["C"], params["gamma"], params["epsilon"]).fit(x, y)
    return AnnModel(AnnConfig(**params), seed=seed).fit(x, y)
