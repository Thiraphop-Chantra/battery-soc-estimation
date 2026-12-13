"""``soc-pipeline models``: every S2 output from the processed rows and the shared split.

1. Window screen of every scheme and the window each scheme uses (``results/features``).
2. For every scheme × feature set × model: the search (``results/tuning/<scheme>/<set>``) and
   the final fit on the scheme's whole training pool, frozen in ``models/s2`` with its entry in
   ``results/models/frozen.json``. The SVR jobs run two at a time in background threads beside
   the LR and ANN jobs (``run_side_by_side``); the first failure on either side stops the rest.
   Every SVR fit takes a slot (``search.Slots``): ``workers`` slots while the ANN trains on its
   own threads, then those threads' cores as well once the ANN jobs are done. Slots and threads
   decide only when a fit runs, so the results do not depend on them.
3. The SVR cost study of the main scheme, alone, so its timings are not disturbed.
4. Ablations on the main scheme: the chosen hyperparameters of ``hist`` with the current added,
   or the temperature or the voltage terms taken away (no re-tuning); the SVR ones run in the
   background beside the LR and ANN ones.
5. Evaluation of every scheme on the rows its folds validate, with intervals from leaving out
   one validation chunk at a time (frozen in ``eval_config.json`` for S3, where the test blocks
   are the chunks); a simulation on the main scheme's ``hist`` models records how well they
   cover. The D20 gate reads the AR(1)-implied lag-6 persistence of the per-cycle residuals.
6. The contract for S3 (``protocol.json``) and the headline numbers (``summary.json``).

Only ``load_pool`` reads rows, so no test or buffer row is ever read. Every job is cached in
``scratch/s2-cache`` under a key of the code it uses, the library versions, its settings and
its inputs (``cache.py``); ``resume`` reuses what is unchanged. Timing goes to
``*_timing.csv`` files; every other output is identical on a rerun.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from soc_estimation import paths, toolenv
from soc_estimation.data.split import load_split
from soc_estimation.evaluation.metrics import summarize, unit_stats
from soc_estimation.evaluation.predictions import PredictionSet
from soc_estimation.evaluation.report import (
    EvalConfig,
    Evaluation,
    evaluate,
    interval_check,
    json_text,
    write_evaluations,
)
from soc_estimation.evaluation.residuals import per_cycle, persistence
from soc_estimation.models import freeze, linear, reference, svr
from soc_estimation.models.ann import THREADS, AnnConfig, AnnModel, torch_setup
from soc_estimation.models.budget import LATE_S, SCHEMES, Budget, budget_settings
from soc_estimation.models.cache import Cache
from soc_estimation.models.data import Pool, load_pool
from soc_estimation.models.features import GRID_STEP_S, LADDER_S, FeatureSpec, tabular_features
from soc_estimation.models.screen import choose_window, screen
from soc_estimation.models.search import CVResult, Slots, cross_validate
from soc_estimation.models.tune import Tuned, fit_final, svr_cost, tune_ann, tune_lr, tune_svr

log = logging.getLogger("soc_estimation.models")

MODELS = ("LR", "SVR", "ANN")
SLUG = {"inst": "inst", "hist": "hist", "hist+q": "hist_q"}
ABLATIONS = ("hist+I", "hist-T", "hist-V")
EVAL_SEED = 20261023
MAIN_ESTIMATORS = ("hist/LR", "hist/SVR", "hist/ANN")
D20_LIMIT = 0.5
D20_LAG = 6
SVR_JOBS_AT_ONCE = 2
# the modules whose source code each cached job depends on (cache keys hash only these)
JOB_MODULES = {
    "screen": ("features", "data", "linear", "svr", "ann", "search", "screen", "budget"),
    "tune": ("linear", "svr", "ann", "search", "tune", "budget"),
    "final": ("linear", "svr", "ann", "tune", "budget"),
    "ablation": ("linear", "svr", "ann", "search", "budget"),
    "cost": ("svr", "search", "tune", "budget"),
}


def feature_sets(scheme: str, window: float) -> dict[str, FeatureSpec]:
    out = {"inst": FeatureSpec("inst", 0.0), "hist": FeatureSpec("hist", window)}
    if scheme == "main":
        out["hist+q"] = FeatureSpec("hist+q", window, charge=True)
    return out


def ablation_sets(window: float) -> dict[str, FeatureSpec]:
    return {
        "hist+I": FeatureSpec("hist+I", window, current=True),
        "hist-T": FeatureSpec("hist-T", window, signals=("voltage_v",)),
        "hist-V": FeatureSpec("hist-V", window, signals=("temperature_c",)),
    }


def run_side_by_side[T, U](
    background: Sequence[Callable[[], T]],
    foreground: Sequence[Callable[[], U]],
    background_workers: int = 1,
    after_foreground: Callable[[], None] | None = None,
) -> tuple[list[T], list[U]]:
    """Run ``background`` jobs in ``background_workers`` threads while ``foreground`` jobs run here.

    Results come back in the order the jobs were given. ``after_foreground`` runs once the last
    foreground job has finished, before waiting for the background, and never after a failure.
    The first failure on either side stops the rest: a background job not yet started is skipped
    (a worker that frees up does not start it), the foreground stops before its next job, and
    the failure is raised as soon as it is seen and the jobs already running have finished.
    """
    stop = threading.Event()

    def guarded(job: Callable[[], T]) -> Callable[[], T]:
        def run() -> T:
            if stop.is_set():
                raise _Skipped
            try:
                return job()
            except BaseException:
                stop.set()
                raise

        return run

    with ThreadPoolExecutor(max_workers=max(1, background_workers)) as pool:
        futures: list[Future[T]] = [pool.submit(guarded(job)) for job in background]
        try:
            done: list[U] = []
            for job in foreground:
                _raise_failure(futures)
                done.append(job())
            _raise_failure(futures)
            if after_foreground is not None:
                after_foreground()
            pending: set[Future[T]] = set(futures)
            while pending:
                _, pending = wait(pending, return_when=FIRST_EXCEPTION)
                _raise_failure(futures)
            return [f.result() for f in futures], done
        except BaseException:
            stop.set()
            for f in futures:
                f.cancel()
            raise


class _Skipped(Exception):
    """A background job left unstarted because another job failed."""


def _raise_failure(futures: Sequence[Future]) -> None:
    """Raise the first failure among the finished jobs, in the order they were given."""
    for f in futures:
        if f.done() and not f.cancelled():
            error = f.exception()
            if error is not None and not isinstance(error, _Skipped):
                raise error


# --- small writers -----------------------------------------------------------------------------


def write_json(obj: object, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(obj))
    return path


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


TIMING_KEYS = {
    "svr_learning_curve": ["every"],
    "svr_nystroem": ["n_components", "alpha"],
}


def _write_tables(folder: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Each table as CSV (Parquet for the ANN curves), its "seconds" in a *_timing.csv beside."""
    for name, table in tables.items():
        if name == "ann_curves":
            folder.mkdir(parents=True, exist_ok=True)
            table.to_parquet(folder / "ann_curves.parquet", index=False)
            continue
        if "seconds" in table.columns:
            keys = TIMING_KEYS.get(name, [c for c in table.columns if c != "seconds"][:1])
            write_csv(table.loc[:, [*keys, "seconds"]], folder / f"{name}_timing.csv")
            table = table.drop(columns="seconds")
        write_csv(table, folder / f"{name}.csv")


def _write_tuning(folder: Path, results: dict[str, Tuned]) -> None:
    for model, t in results.items():
        stem = model.lower()
        write_csv(t.trials, folder / f"{stem}_trials.csv")
        if not t.timing.empty:
            write_csv(t.timing, folder / f"{stem}_timing.csv")
        _write_tables(folder, t.tables)
    write_json({m: t.params for m, t in results.items()}, folder / "selected.json")


# --- jobs --------------------------------------------------------------------------------------


def _target(pool: Pool) -> np.ndarray:
    return 100.0 * pool.rows["soc"].to_numpy(dtype=float)


def _every(pool: Pool, n: int) -> np.ndarray:
    everything = np.ones(len(pool.rows), dtype=bool)
    return everything if n <= 1 else svr.every_nth(pool.rows, everything, n)


def _mask_arrays(pool: Pool) -> list[np.ndarray]:
    return [np.stack([train, val]).astype(np.uint8) for train, val in pool.fold_masks()]


def _pool_arrays(pool: Pool) -> list[np.ndarray]:
    """Everything the screen reads from the pool: keys, time, signals, label and folds."""
    rows = pool.rows
    battery = pd.factorize(rows["battery"].astype(str), sort=True)[0]
    numbers = rows.loc[:, ["cycle", "sample"]].to_numpy(dtype=np.int64)
    values = rows.loc[:, ["time_s", "voltage_v", "temperature_c", "current_a", "soc"]]
    return [battery, numbers, values.to_numpy(dtype=float), *_mask_arrays(pool)]


def _in_slot[T](slots: Slots | None, compute: Callable[[], T]) -> T:
    if slots is None:
        return compute()
    with slots.take():
        return compute()


def _tune(
    model: str, scheme: str, fs: str, x, y, pool: Pool, budget: Budget, slots: Slots | None
) -> Tuned:
    masks = pool.fold_masks()
    main_hist = scheme == "main" and fs == "hist"
    if model == "LR":
        return tune_lr(x, y, masks, budget, alternatives=main_hist)
    if model == "SVR":
        return tune_svr(x, y, masks, pool.rows, budget, audit=main_hist, slots=slots)
    n_trials, n_startup = budget.ann_budget(scheme, fs)
    return tune_ann(x, y, masks, budget, n_trials, n_startup)


def _fit_finals(
    scheme: str,
    fs: str,
    model: str,
    t: Tuned,
    x: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray,
    budget: Budget,
    cache: Cache,
    slots: Slots | None = None,
) -> list[tuple[int | None, object]]:
    """The selected configuration fitted on the scheme's training pool (every seed for the ANN)."""
    settings = {"model": model, "params": t.params}
    if model != "ANN":
        fitted = cache.get(
            f"final_{scheme}_{SLUG[fs]}_{model}",
            settings,
            [x[rows], y[rows]],
            lambda: _in_slot(
                slots if model == "SVR" else None,
                lambda: fit_final(model, t.params, x[rows], y[rows]),
            ),
            JOB_MODULES["final"],
        )
        return [(None, fitted)]
    out = []
    for seed in budget.ann_seeds:
        fitted = cache.get(
            f"final_{scheme}_{SLUG[fs]}_ANN_seed{seed}",
            {**settings, "seed": seed},
            [x[rows], y[rows]],
            lambda seed=seed: fit_final("ANN", t.params, x[rows], y[rows], seed),
            JOB_MODULES["final"],
        )
        out.append((seed, fitted))
    return out


def _save_finals(
    scheme: str,
    fs: str,
    spec: FeatureSpec,
    model: str,
    t: Tuned,
    fitted: list[tuple[int | None, object]],
    budget: Budget,
    layout: paths.Layout,
) -> dict[str, dict]:
    folder = layout.models / scheme / SLUG[fs]
    rel = str(folder.relative_to(layout.root))
    if model != "ANN":
        entry = freeze.save(fitted[0][1], folder / f"{model}.joblib", spec, t.params)
        return {f"{fs}/{model}": {**entry, "folder": rel}}
    seeds = {
        seed: {
            **freeze.save(m, folder / f"ANN_seed{seed}.pt", spec, {**t.params, "seed": seed}),
            "folder": rel,
        }
        for seed, m in fitted
    }
    primary = seeds[budget.ann_primary_seed]
    return {f"{fs}/{model}": {**primary, "seeds": list(seeds.values())}}


def _ablations(
    pool: Pool, window: float, tuned: dict, budget: Budget, cache: Cache, slots: Slots
) -> dict[str, np.ndarray]:
    """Out-of-fold predictions of every ablation; the SVR ones run beside the LR and ANN ones."""
    y = _target(pool)
    masks = pool.fold_masks()
    jobs: dict[str, tuple[str, Callable[[], CVResult]]] = {}
    for name, spec in ablation_sets(window).items():
        x = tabular_features(pool.rows, spec).to_numpy(dtype=float)
        for model in MODELS:
            params = tuned[("main", "hist", model)].params

            def make(model=model, params=params):
                if model == "LR":
                    return linear.make_linear(params["alpha"])
                if model == "SVR":
                    return svr.make_svr(params["C"], params["gamma"], params["epsilon"])
                return AnnModel(AnnConfig(**params), seed=budget.ann_primary_seed)

            every = budget.svr_full_every if model == "SVR" else 1
            sub = None if every <= 1 else (lambda m, e=every: svr.every_nth(pool.rows, m, e))
            shared = slots if model == "SVR" else None
            workers = len(masks) if model == "SVR" else 1

            def run(
                name=name,
                model=model,
                params=params,
                make=make,
                x=x,
                sub=sub,
                every=every,
                shared=shared,
                workers=workers,
            ) -> CVResult:
                return cache.get(
                    f"ablation_main_{name}_{model}",
                    {
                        "model": model,
                        "params": params,
                        "seed": budget.ann_primary_seed,
                        "every": every,
                    },
                    [x, y, *_mask_arrays(pool)],
                    lambda: cross_validate(
                        make, x, y, masks, subsample=sub, fold_workers=workers, slots=shared
                    ),
                    JOB_MODULES["ablation"],
                )

            jobs[f"{name}/{model}"] = (model, run)
    names = list(jobs)
    background = [n for n in names if jobs[n][0] == "SVR"]
    foreground = [n for n in names if jobs[n][0] != "SVR"]
    bg, fg = run_side_by_side(
        [jobs[n][1] for n in background],
        [jobs[n][1] for n in foreground],
        background_workers=SVR_JOBS_AT_ONCE,
    )
    results = dict(zip(background, bg, strict=True)) | dict(zip(foreground, fg, strict=True))
    return {n: results[n].oof for n in names}


def _pairs(names: list[str]) -> list[tuple[str, str]]:
    have = set(names)
    out = []
    for fs in ("inst", "hist", "hist+q"):
        for a, b in (("ANN", "SVR"), ("ANN", "LR"), ("SVR", "LR")):
            if f"{fs}/{a}" in have and f"{fs}/{b}" in have:
                out.append((f"{fs}/{a}", f"{fs}/{b}"))
    for m in MODELS:
        for a, b in (
            (f"hist/{m}", f"inst/{m}"),
            (f"hist+q/{m}", f"hist/{m}"),
            (f"hist/{m}", "cc_prev"),
            *((f"{ab}/{m}", f"hist/{m}") for ab in ABLATIONS),
        ):
            if a in have and b in have:
                out.append((a, b))
    return out


def _seed_metrics(
    scheme: str, fs: str, t: Tuned, ps: PredictionSet, val: np.ndarray, budget: Budget
) -> list[dict]:
    oofs = {
        budget.ann_primary_seed: t.oof,
        **{int(k.removeprefix("seed")): v for k, v in t.extra_oof.items()},
    }
    rows = []
    for seed in sorted(oofs):
        err = np.clip(oofs[seed][val], 0.0, 100.0) - ps.truth
        m = summarize(unit_stats(ps.frame, err))
        role = "search" if seed == budget.ann_seeds[0] else ""
        role = "primary" if seed == budget.ann_primary_seed else role
        rows.append(
            {
                "scheme": scheme,
                "feature_set": fs,
                "seed": seed,
                "role": role,
                **{k: m[k] for k in ("rmse", "mae", "bias", "r2", "rmse_cycle", "max_abs")},
            }
        )
    return rows


def _residual_table(scheme: str, ps: PredictionSet, budget: Budget) -> list[dict]:
    """Persistence of every estimator's per-cycle mean residual (ablations left out)."""
    rows = []
    for name in ps.estimators:
        if name.split("/")[0] in ABLATIONS:
            continue
        pc = per_cycle(ps.frame, ps.errors(name))
        table = persistence(pc, "mean_resid", n_sim=budget.calib_sim, seed=EVAL_SEED)
        rows += [{"scheme": scheme, "estimator": name, **r} for r in table.to_dict("records")]
    return rows


def _ablation_table(ev: Evaluation) -> pd.DataFrame:
    top = ev.metrics[ev.metrics["grouping"] == "all"].set_index("estimator")
    paired = ev.paired.set_index(["a", "b"])
    rows = []
    for name in top.index:
        group = str(name).split("/")[0]
        if group not in ABLATIONS:
            continue
        model = str(name).split("/")[1]
        d = paired.loc[(name, f"hist/{model}")]
        rows.append(
            {
                "ablation": group,
                "model": model,
                "rmse": top.loc[name, "rmse"],
                "rmse_lo": top.loc[name, "rmse_lo"],
                "rmse_hi": top.loc[name, "rmse_hi"],
                "rmse_hist": top.loc[f"hist/{model}", "rmse"],
                "d_rmse": d["d_rmse"],
                "d_rmse_lo": d["d_rmse_lo"],
                "d_rmse_hi": d["d_rmse_hi"],
            }
        )
    return pd.DataFrame(rows)


def _keys_sha(pool: Pool) -> str:
    text = "\n".join(f"{b},{c}" for b, c in sorted(pool.keys))
    return hashlib.sha256(text.encode()).hexdigest()


def _scheme_notes(pools: dict[str, Pool]) -> dict[str, str]:
    """Caveats attached to a scheme's validation score."""
    pool = pools["temporal"]
    val = pool.rows.loc[pool.validation_fold() >= 0, "cycle"].astype(int)
    return {
        "temporal": f"score from one forward validation fold (cycles {val.min()}-{val.max()}): "
        "no fold spread, and optimistic as the only fold the settings were chosen on"
    }


# --- the run -----------------------------------------------------------------------------------


def run_models(
    root: Path = paths.ROOT,
    budget: Budget | None = None,
    resume: bool = False,
    stop_after: str | None = None,
    figures: bool = True,
) -> dict:
    from soc_estimation.models.budget import FULL

    budget = budget or FULL
    toolenv.bootstrap()
    torch_setup()
    layout = paths.Layout(Path(root))
    split = load_split(layout.root)
    cache = Cache(layout.cache, resume)
    started = time.perf_counter()
    pools = {s: load_pool(split, s, layout.root) for s in SCHEMES}
    settings = budget_settings(budget)
    # SVR fits share these slots: ``workers`` beside the ANN's own threads, all of them after
    slots = Slots(budget.workers)

    # 1. window screens -------------------------------------------------------------------
    screens, windows, choices = {}, {}, {}
    for s in SCHEMES:
        pool = pools[s]
        log.info("screen %s (%d rows)", s, len(pool.rows))
        screens[s] = cache.get(
            f"screen_{s}",
            {"budget": settings, "late_s": LATE_S},
            _pool_arrays(pool),
            lambda pool=pool: screen(pool, budget),
            JOB_MODULES["screen"],
        )
        windows[s], choices[s] = choose_window(screens[s])
        log.info("  window %s: %g s (%s)", s, windows[s], choices[s]["rule"])
    write_csv(
        pd.concat(screens.values(), ignore_index=True),
        layout.results_features / "window_selection.csv",
    )
    specs = {s: feature_sets(s, windows[s]) for s in SCHEMES}
    write_json(
        {
            "signals": ["voltage_v", "temperature_c"],
            "grid_step_s": GRID_STEP_S,
            "ladder_s": list(LADDER_S),
            "late_s": LATE_S,
            "selectable_w": list(budget.selectable_w),
            "diagnostic_w": list(budget.diagnostic_w),
            "windows_s": windows,
            "choice": choices,
            "feature_sets": {
                s: {fs: spec.as_dict() for fs, spec in v.items()} for s, v in specs.items()
            },
            "ablations": {
                fs: spec.as_dict() for fs, spec in ablation_sets(windows["main"]).items()
            },
        },
        layout.results_features / "feature_spec.json",
    )
    if stop_after == "screen":
        return {"windows_s": windows}

    # 2. searches and frozen models ---------------------------------------------------------
    jobs = [(sc, fs, spec) for sc in SCHEMES for fs, spec in specs[sc].items()]
    inputs = {
        (sc, fs): tabular_features(pools[sc].rows, spec).to_numpy(dtype=float)
        for sc, fs, spec in jobs
    }
    targets = {sc: _target(pools[sc]) for sc in SCHEMES}
    finals = {sc: _every(pools[sc], budget.final_every) for sc in SCHEMES}
    masks = {sc: _mask_arrays(pools[sc]) for sc in SCHEMES}

    def job(sc: str, fs: str, spec: FeatureSpec, m: str) -> tuple[Tuned, list]:
        x, y, pool = inputs[(sc, fs)], targets[sc], pools[sc]
        t0 = time.perf_counter()
        t = cache.get(
            f"tune_{sc}_{SLUG[fs]}_{m}",
            {"model": m, "budget": settings, "scheme": sc, "spec": spec.as_dict()},
            [x, y, *masks[sc]],
            lambda: _tune(m, sc, fs, x, y, pool, budget, slots),
            JOB_MODULES["tune"],
        )
        fitted = _fit_finals(sc, fs, m, t, x, y, finals[sc], budget, cache, slots)
        log.info(
            "tuned %s %s %s: RMSE %.3f %s (%.0f s)",
            sc,
            fs,
            m,
            float(t.trials["rmse"].to_numpy(dtype=float).min()),
            t.params,
            time.perf_counter() - t0,
        )
        return t, fitted

    def bind(sc: str, fs: str, spec: FeatureSpec, m: str) -> Callable[[], tuple[Tuned, list]]:
        return lambda: job(sc, fs, spec, m)

    # the SVR jobs run two at a time in background threads, their fits in the shared slots,
    # while the LR and ANN jobs run here; once those are done, the ANN's cores join the slots
    svr_done, rest_done = run_side_by_side(
        [bind(sc, fs, spec, "SVR") for sc, fs, spec in jobs],
        [bind(sc, fs, spec, m) for sc, fs, spec in jobs for m in ("LR", "ANN")],
        background_workers=SVR_JOBS_AT_ONCE,
        after_foreground=lambda: slots.resize(budget.workers + THREADS),
    )
    done = dict(zip([(sc, fs, "SVR") for sc, fs, _ in jobs], svr_done, strict=True)) | dict(
        zip([(sc, fs, m) for sc, fs, _ in jobs for m in ("LR", "ANN")], rest_done, strict=True)
    )
    tuned = {k: v[0] for k, v in done.items()}
    frozen: dict[str, dict] = {}
    for sc in SCHEMES:
        estimators: dict[str, dict] = {}
        for fs, spec in specs[sc].items():
            results = {m: tuned[(sc, fs, m)] for m in MODELS}
            _write_tuning(layout.results_tuning / sc / SLUG[fs], results)
            for m in MODELS:
                fitted = done[(sc, fs, m)][1]
                estimators.update(_save_finals(sc, fs, spec, m, results[m], fitted, budget, layout))
        frozen[sc] = {
            "window_s": windows[sc],
            "train_rows": int(finals[sc].sum()),
            "train_cycles": len(pools[sc].keys),
            "train_keys_sha256": _keys_sha(pools[sc]),
            "estimators": estimators,
        }
    write_json(
        {
            "budget": budget.name,
            "torch_threads": THREADS,
            "fingerprint": toolenv.fingerprint(),
            "schemes": frozen,
        },
        layout.results_models / "frozen.json",
    )

    # 3. SVR cost study, alone -------------------------------------------------------------
    params = tuned[("main", "hist", "SVR")].params
    x_main = inputs[("main", "hist")]
    cost = cache.get(
        "cost_main_hist_SVR",
        {"params": params, "budget": settings},
        [x_main, targets["main"], *masks["main"]],
        lambda: svr_cost(
            x_main, targets["main"], pools["main"].fold_masks(), pools["main"].rows, params, budget
        ),
        JOB_MODULES["cost"],
    )
    _write_tables(layout.results_tuning / "main" / SLUG["hist"], cost)
    log.info("SVR cost study done")

    # 4. ablations: the ANN ones train on their own threads again --------------------------
    slots.resize(budget.workers)
    ablations = _ablations(pools["main"], windows["main"], tuned, budget, cache, slots)

    # 5. evaluation -----------------------------------------------------------------------
    psets: dict[str, PredictionSet] = {}
    seeds: dict[str, dict[str, np.ndarray]] = {s: {} for s in SCHEMES}
    for s in SCHEMES:
        pool = pools[s]
        val = pool.validation_fold() >= 0
        preds = {f"{fs}/{m}": tuned[(s, fs, m)].oof[val] for fs in specs[s] for m in MODELS}
        preds["cc_prev"] = reference.cc_prev(pool.rows)[val]
        if s == "main":
            preds.update({k: v[val] for k, v in ablations.items()})
        psets[s] = PredictionSet.build(pool.oof_frame(), preds, allowed=pool.keys)
        for fs in specs[s]:
            for k, v in tuned[(s, fs, "ANN")].extra_oof.items():
                seeds[s][f"{fs}/ANN_{k}"] = v[val]
    eval_config = EvalConfig()
    check = interval_check(
        psets["main"],
        list(MAIN_ESTIMATORS),
        eval_config,
        n_sim=budget.calib_sim,
        n_boot=budget.calib_boot,
        seed=EVAL_SEED,
    )
    log.info(
        "intervals: %s; simulated coverage %s",
        eval_config.method,
        {k: v["coverage_validation"] for k, v in check["estimators"].items()},
    )
    evaluations = {
        s: evaluate(
            psets[s], replace(eval_config, window_s=windows[s]), _pairs(list(psets[s].estimators))
        )
        for s in SCHEMES
    }
    notes = _scheme_notes(pools)
    out = layout.results_validation
    write_evaluations(evaluations, out, notes=notes)
    write_csv(_ablation_table(evaluations["main"]), out / "ablation.csv")
    seed_rows, resid_rows = [], []
    keep = ["battery", "cycle", "sample", "fold", "stage", "stratum", "since_load_s", "soc_true"]
    for s in SCHEMES:
        val = pools[s].validation_fold() >= 0
        for fs in specs[s]:
            seed_rows += _seed_metrics(s, fs, tuned[(s, fs, "ANN")], psets[s], val, budget)
        resid_rows += _residual_table(s, psets[s], budget)
        frame = psets[s].frame.loc[:, keep].copy()
        for name in psets[s].estimators:
            frame[name] = psets[s].raw(name)
        for name, v in seeds[s].items():
            frame[name] = v
        frame.to_parquet(out / f"oof_{s}.parquet", index=False, compression="zstd")
    write_csv(pd.DataFrame(seed_rows), out / "ann_seed_metrics.csv")
    resid = pd.DataFrame(resid_rows)
    write_csv(resid, out / "residual_autocorr.csv")
    write_json(
        {
            "config": eval_config.as_dict(),
            "windows_s": windows,
            "checked_on": {"scheme": "main", "estimators": list(MAIN_ESTIMATORS)},
            "interval_check": check,
            "clip": [0.0, 100.0],
            "chunks": "validation chunk (S2) / test block (S3); both cells of a cycle together",
            "notes": notes,
        },
        out / "eval_config.json",
    )

    # 6. S3 contract and headline numbers ------------------------------------------------------
    write_json(_protocol(windows, budget, eval_config), layout.results_models / "protocol.json")
    summary = _summary(
        budget,
        windows,
        choices,
        evaluations,
        tuned,
        specs,
        seed_rows,
        resid,
        eval_config,
        check,
        notes,
    )
    write_json(summary, out / "summary.json")
    log.info("S2 done in %.0f s", time.perf_counter() - started)
    if figures:
        from soc_estimation.figures.models import render_models

        render_models(layout)
    return summary


def _protocol(windows: dict, budget: Budget, eval_config: EvalConfig) -> dict:
    return {
        "inputs": {
            "signals": ["voltage_v", "temperature_c"],
            "current": "not an input (decision D25)",
            "window_s": windows,
            "grid_step_s": GRID_STEP_S,
            "reading": "nearest own sample to t - k * grid_step_s, held at the segment's first "
            "value before load-on; segments end at a gap in sample numbers",
            "lstm_input": "features.history_grid(rows, window_s) of V and T, oldest step first",
            "scaling": "z-score fitted on the training rows of each fold, then of the pool",
        },
        "training": {
            "search": "Optuna TPE, multivariate, seed 0, sequential, in memory",
            "trials": budget.ann_trials,
            "random_startup": budget.ann_startup,
            "seeds": list(budget.ann_seeds),
            "search_seed": budget.ann_seeds[0],
            "primary_seed": budget.ann_primary_seed,
            "epochs": "a searched hyperparameter; no early stopping on validation folds; the "
            "pool fit uses the same number of epochs",
            "threads": THREADS,
            "selection": "pooled out-of-fold RMSE of predictions clipped to [0, 100] % SOC",
        },
        "evaluation": {
            "config": eval_config.as_dict(),
            "window_s": windows,
            "config_per_scheme": "replace(EvalConfig(**config), window_s=window_s[scheme]); "
            "without W the since_load grouping is left out",
            "clip": [0.0, 100.0],
            "chunks_in_s3": "test blocks T1-T4: leave one out at a time, both cells together, "
            "t(G-1) quantile; a group held by fewer than 3 blocks gets no interval: each life "
            "stage, and every group of the temporal scheme, which is tested on T3 and T4 only",
            "groupings": [
                "all",
                "battery",
                "stage",
                "soc_band",
                "battery_stage",
                "since_load",
                "chunk",
            ],
            "predictions": "pass keyed Series with their labels to PredictionSet.build",
            "test_use": "once, every scheme and estimator together",
        },
    }


def _spearman(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 3:
        return float("nan")
    return float(cast(Any, spearmanr(a, b)).statistic)


def _summary(
    budget: Budget,
    windows: dict,
    choices: dict,
    evaluations: dict[str, Evaluation],
    tuned: dict,
    specs: dict,
    seed_rows: list[dict],
    resid: pd.DataFrame,
    eval_config: EvalConfig,
    check: dict,
    notes: dict[str, str],
) -> dict:
    schemes = {}
    for s, ev in evaluations.items():
        top = ev.metrics[ev.metrics["grouping"] == "all"].set_index("estimator")
        schemes[s] = {
            "note": notes.get(s, ""),
            "rows": int(top["n_rows"].iloc[0]),
            "cycles": int(top["n_cycles"].iloc[0]),
            "estimators": {
                str(name): {
                    "rmse": row["rmse"],
                    "rmse_ci": [row["rmse_lo"], row["rmse_hi"]],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "rmse_cycle": row["rmse_cycle"],
                    "max_abs": row["max_abs"],
                }
                for name, row in top.iterrows()
            },
        }
    seeds_df = pd.DataFrame(seed_rows)
    ann_seeds = {}
    for key, g in seeds_df.groupby(["scheme", "feature_set"], sort=False):
        s, fs = cast(tuple[str, str], key)
        rmse = g.set_index("seed")["rmse"]
        fresh = g.loc[g["seed"] != budget.ann_seeds[0], "rmse"].to_numpy(dtype=float)
        ann_seeds[f"{s}/{fs}"] = {
            "search_seed": float(rmse.loc[budget.ann_seeds[0]]),
            "primary_seed": float(rmse.loc[budget.ann_primary_seed]),
            "mean_fresh_seeds": float(fresh.mean()),
            "sd_fresh_seeds": float(fresh.std(ddof=1)) if len(fresh) > 1 else float("nan"),
            "fresh_seeds": [int(x) for x in g.loc[g["seed"] != budget.ann_seeds[0], "seed"]],
        }
    svr_main = tuned[("main", "hist", "SVR")]
    audit = svr_main.tables["svr_audit"]
    chosen = svr_main.params
    is_chosen = (
        (audit["C"] == chosen["C"])
        & (audit["gamma"] == chosen["gamma"])
        & (audit["epsilon"] == chosen["epsilon"])
    )
    chosen_full = float(audit.loc[is_chosen, "rmse_full"].iloc[0])
    top_set = audit[audit["picked"].isin(["stage 2", "top"])]
    stage1 = svr_main.trials[svr_main.trials["stage"] == 1]
    main_hist = resid[(resid["scheme"] == "main") & (resid["estimator"].isin(MAIN_ESTIMATORS))]
    lag = main_hist[main_hist["lag"] == D20_LAG]
    worst = lag.loc[lag["acf_implied"].idxmax()]
    return {
        "budget": budget.name,
        "windows_s": windows,
        "window_choice": choices,
        "selected": {
            s: {fs: {m: tuned[(s, fs, m)].params for m in MODELS} for fs in specs[s]}
            for s in SCHEMES
        },
        "schemes": schemes,
        "ann_seeds": ann_seeds,
        "svr_audit": {
            "configs": int(len(audit)),
            "chosen_rmse_full": chosen_full,
            "best_audited_rmse_full": float(audit["rmse_full"].min()),
            "regret": chosen_full - float(audit["rmse_full"].min()),
            "spearman_all": _spearman(audit["rmse_stage1"], audit["rmse_full"]),
            "spearman_top": _spearman(top_set["rmse_stage1"], top_set["rmse_full"]),
            "c_on_grid_edge": bool(chosen["C"] in (stage1["C"].min(), stage1["C"].max())),
            "gamma_on_grid_edge": bool(
                chosen["gamma"] in (stage1["gamma"].min(), stage1["gamma"].max())
            ),
        },
        "svr_c_at_cap": sorted(
            f"{sc}/{fs}"
            for (sc, fs, m), t in tuned.items()
            if m == "SVR" and bool(np.isclose(t.params["C"], svr.C_MAX))
        ),
        "intervals": {
            "method": eval_config.method,
            "level": eval_config.level,
            "min_chunks": eval_config.min_clusters,
            "chunks": check["n_chunks"],
            "coverage": {
                name: {"validation": v["coverage_validation"], "test": v["coverage_test"]}
                for name, v in check["estimators"].items()
            },
        },
        "d20": {
            "lag": D20_LAG,
            "limit": D20_LIMIT,
            "max_acf_implied": float(worst["acf_implied"]),
            "phi": float(worst["phi"]),
            "where": f"{worst['estimator']} {worst['battery']}",
            "max_acf_raw": float(np.nanmax(lag["acf_raw"].to_numpy(dtype=float))),
            "max_acf_demeaned": float(np.nanmax(lag["acf_demeaned"].to_numpy(dtype=float))),
            "flag": bool(worst["acf_implied"] > D20_LIMIT),
        },
    }
