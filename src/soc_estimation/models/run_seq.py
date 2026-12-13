"""``soc-pipeline sequence``: S3's grid models on validation, frozen, with the plan for the test.

1. Every scheme's training pool (``load_pool``), its folds and the window inputs on the grid
   (``sequence.grid_inputs``; W from S2's ``feature_spec.json``). The full budget must equal S2's
   contract (``protocol.json → training``) and the windows its inputs (``check_protocol``).
2. For every scheme the LSTM search (``sequence.tune_lstm``, each trial and each seed stored as
   it finishes), the grid/ANN search (S2's ``tune.tune_ann`` on the flat window with the budget
   of S2's ``hist`` set), and the final fit of every seed on the scheme's whole pool. Every job is
   cached in ``scratch/s3-cache`` under a key of the code of ``SEQ_JOB_MODULES``, the library
   versions, the settings without worker counts, and the inputs (``cache.Cache``).
3. A run limited with ``schemes`` or ``models`` only fills that cache, so separate processes can
   share the long work; only an unlimited run writes the outputs below, so a partial run never
   leaves a half-built registry.
4. The frozen models (``models/s3/<scheme>/grid``) with ``results/models/frozen_s3.json``, and the
   search tables (``results/tuning/<scheme>/grid``).
5. Selection: every estimator scored on the same validation rows with S2's evaluation system and
   frozen settings, S2's from their out-of-fold files and S3's from their searches
   (``results/selection``); the seed spread of every network; the residual persistence (D20) of
   the grid models.
6. The primary model, by the rule registered before any LSTM result existed (``primary_choice``),
   and the test plan (``build_test_plan``): estimators, pairs, cross-scheme comparisons, figures,
   example cycles and the criteria of the verdict, fixed before the test set is opened.
7. Figures of the S3 validation results (``figures.sequence``).

The LSTM trains on one intra-op thread per fit with its folds in parallel threads; the grid/ANN
jobs run S2's code unchanged (four threads, folds one after another), and never at the same time
as an LSTM fit in one process, because S2's ANN seeds torch's global generator.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation import paths, toolenv
from soc_estimation.data.split import Split, load_split
from soc_estimation.evaluation.predictions import BASE_COLUMNS, KEY_COLUMNS, PredictionSet
from soc_estimation.evaluation.report import EvalConfig, Evaluation, evaluate, write_evaluations
from soc_estimation.evaluation.residuals import per_cycle, persistence
from soc_estimation.models import freeze, run
from soc_estimation.models.ann import THREADS
from soc_estimation.models.budget import SCHEMES
from soc_estimation.models.cache import Cache
from soc_estimation.models.data import Pool, load_pool
from soc_estimation.models.features import GRID_STEP_S, SIGNALS
from soc_estimation.models.sequence import (
    FULL_SEQ,
    GridSpec,
    SeqBudget,
    fit_final_lstm,
    grid_inputs,
    seq_settings,
    tune_lstm,
)
from soc_estimation.models.tune import Tuned, fit_final, tune_ann

log = logging.getLogger("soc_estimation.models")

GRID = "grid"
SEQ_MODELS = ("LSTM", "ANN")
SEQ_JOB_MODULES = {
    "LSTM": ("lstm", "sequence", "search", "tune", "budget", "features", "data"),
    "ANN": ("ann", "sequence", "search", "tune", "budget", "features", "data"),
}
S3_PAIRS = (
    ("grid/LSTM", "hist/ANN"),
    ("grid/LSTM", "hist/SVR"),
    ("grid/LSTM", "hist/LR"),
    ("grid/LSTM", "grid/ANN"),
    ("grid/LSTM", "cc_prev"),
    ("grid/ANN", "hist/ANN"),
    ("grid/ANN", "cc_prev"),
)
CANDIDATE_SETS = ("inst", "hist", "grid")  # V and T only; hist+q counts charge from load-on
PRIMARY_RULE = (
    "lowest validation RMSE (pooled out-of-fold, clipped) on the main scheme among the frozen "
    "models whose inputs are V and T alone (inst/*, hist/*, grid/*), seed 1 for the networks; "
    "hist+q (charge counted from load-on) and coulomb counting are not candidates; when the gap "
    "to the runner-up sits inside its paired 95 % interval, below the seed SD or below the label "
    "resolution (0.3 % SOC, D11), the choice is reported as a tie and no tie-break is applied"
)
TEST_FIGURES = (
    "test_metrics",
    "test_pred_vs_measured",
    "test_pred_vs_measured_all",
    "test_example_cycles",
    "test_example_cycles_b0007",
    "test_error_by_soc",
    "test_error_breakdown",
    "test_error_by_cycle",
    "test_sequence",
    "test_schemes",
    "test_cost",
    "test_seeds",
)
LABEL_RESOLUTION = (0.3, 0.4)  # % SOC (decision D11)
VERDICT_CRITERIA = (
    "Main-scheme test RMSE with 95 % intervals from leaving out one test block at a time; a "
    "difference between two models counts only when its paired interval excludes zero.",
    "A difference below the label resolution (0.3-0.4 % SOC, D11) or below the seed SD of "
    "seeds 1-4 is reported as a tie, whatever its sign.",
    "The test ranking is set beside the validation ranking; a reversal is reported, not "
    "explained away.",
    "Transfer: the temporal scheme's T3 (near) and T4 (far) RMSE against the main scheme's on "
    "the same rows, and each cross scheme's other-cell RMSE against its same-cell RMSE and the "
    "main scheme's.",
    "Cost: inference time per row and model size beside accuracy; at equal accuracy the "
    "cheaper model suits a battery management system better.",
    "The verdict names the model that suits and the evidence for it, also when the LSTM does "
    "not win.",
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def s3_pairs(names: Sequence[str]) -> list[tuple[str, str]]:
    """S2's comparisons plus the grid models against S2's history models and each other."""
    have = set(names)
    return run._pairs(list(names)) + [(a, b) for a, b in S3_PAIRS if a in have and b in have]


def plan_pairs(names: Sequence[str], primary: str) -> list[tuple[str, str]]:
    """The selection's pairs plus the primary model against every other candidate and coulomb
    counting, so the test verdict can read a paired interval for whichever model comes second."""
    pairs = s3_pairs(names)
    seen = {frozenset(p) for p in pairs}
    others = [n for n in names if n != primary and str(n).split("/")[0] in CANDIDATE_SETS]
    for other in [*others, "cc_prev"]:
        if other in names and frozenset((primary, other)) not in seen:
            pairs.append((primary, other))
            seen.add(frozenset((primary, other)))
    return pairs


def diverged_trials(trials: pd.DataFrame) -> list[int]:
    """Trials with a fold whose RMSE is not finite (a fit that diverged to NaN)."""
    cols = [c for c in trials.columns if c.startswith("fold") or c == "rmse"]
    bad = ~np.isfinite(trials.loc[:, cols].to_numpy(dtype=float)).all(axis=1)
    return [int(t) for t in trials.loc[bad, "trial"]]


def check_trials(trials: pd.DataFrame, label: str) -> list[int]:
    """Refuse a search whose chosen trial had a diverged fold; return the diverged trials.

    S2's cross-validation pools only the finite out-of-fold predictions, so a fold that
    diverged would drop out of the score and its trial could rank on the other folds.
    """
    bad = diverged_trials(trials)
    chosen = int(trials.loc[trials["rmse"].idxmin(), "trial"])
    if chosen in bad:
        raise ValueError(f"{label}: the chosen trial {chosen} has a diverged fold")
    return bad


def check_protocol(budget: SeqBudget, protocol: dict, windows: dict[str, float]) -> None:
    """Refuse a budget or a window that differs from S2's contract for S3."""
    t, inputs = protocol["training"], protocol["inputs"]
    problems = []
    if t["trials"] != budget.ann.ann_trials:
        problems.append(f"trials {budget.ann.ann_trials} against the protocol's {t['trials']}")
    if t["random_startup"] != budget.ann.ann_startup:
        problems.append(
            f"random start-up trials {budget.ann.ann_startup} against {t['random_startup']}"
        )
    if t["seeds"] != list(budget.seeds) or t["search_seed"] != budget.seeds[0]:
        problems.append(f"seeds {list(budget.seeds)} against {t['seeds']}")
    if t["primary_seed"] != budget.primary_seed:
        problems.append(f"primary seed {budget.primary_seed} against {t['primary_seed']}")
    if list(inputs["signals"]) != list(SIGNALS):
        problems.append(f"signals {list(SIGNALS)} against {inputs['signals']}")
    if float(inputs["grid_step_s"]) != GRID_STEP_S:
        problems.append(f"grid step {GRID_STEP_S} s against {inputs['grid_step_s']} s")
    for scheme, w in windows.items():
        if float(inputs["window_s"][scheme]) != float(w):
            problems.append(f"window of {scheme} {w} s against {inputs['window_s'][scheme]} s")
    if problems:
        raise ValueError("S3 differs from results/models/protocol.json: " + "; ".join(problems))


# --- jobs --------------------------------------------------------------------------------------


def _spec(model: str, window: float) -> GridSpec:
    return GridSpec(window_s=window, layout="sequence" if model == "LSTM" else "flat")


def _job(
    scheme: str, model: str, pool: Pool, window: float, budget: SeqBudget, cache: Cache
) -> tuple[Tuned, list[tuple[int, object]]]:
    spec = _spec(model, window)
    x = grid_inputs(pool.rows, spec)
    y = run._target(pool)
    masks = pool.fold_masks()
    arrays = [x, y, *run._mask_arrays(pool)]
    n_trials, n_startup = budget.trials(scheme)
    settings = {
        "budget": seq_settings(budget),
        "scheme": scheme,
        "spec": spec.as_dict(),
        "model": model,
        "trials": [n_trials, n_startup],
    }
    modules = SEQ_JOB_MODULES[model]
    log.info("%s grid/%s: %d rows, %d trials", scheme, model, len(y), n_trials)

    def store(key: str, params: dict, compute: Callable[[], dict]) -> dict:
        def logged() -> dict:
            out = compute()
            seconds = out.get("seconds", float("nan"))
            log.info("  %s grid/LSTM %s: RMSE %.4f (%.0f s)", scheme, key, out["rmse"], seconds)
            return out

        return cache.get(
            f"{scheme}_grid_LSTM_{key}", {**settings, "key": key}, arrays, logged, modules
        )

    def search() -> Tuned:
        if model == "LSTM":
            return tune_lstm(x, y, masks, budget, n_trials, n_startup, store=store)
        return tune_ann(x, y, masks, budget.ann, n_trials, n_startup)

    started = time.perf_counter()
    tuned = cache.get(f"tune_{scheme}_grid_{model}", settings, arrays, search, modules)
    log.info(
        "tuned %s grid/%s: RMSE %.3f %s (%.0f s)",
        scheme,
        model,
        float(tuned.trials["rmse"].to_numpy(dtype=float).min()),
        tuned.params,
        time.perf_counter() - started,
    )
    rows = run._every(pool, budget.final_every)

    def fit(seed: int) -> object:
        def compute() -> object:
            if model == "LSTM":
                return fit_final_lstm(tuned.params, x[rows], y[rows], seed)
            return fit_final("ANN", tuned.params, x[rows], y[rows], seed)

        return cache.get(
            f"final_{scheme}_grid_{model}_seed{seed}",
            {**settings, "params": tuned.params, "seed": seed},
            [x[rows], y[rows]],
            compute,
            modules,
        )

    if model == "LSTM":
        with ThreadPoolExecutor(max_workers=len(budget.seeds)) as threads:
            fitted = list(threads.map(fit, budget.seeds))
    else:  # S2's ANN seeds torch's global generator: one fit at a time
        fitted = [fit(seed) for seed in budget.seeds]
    return tuned, list(zip(budget.seeds, fitted, strict=True))


# --- writers -----------------------------------------------------------------------------------


def _write_tuning(folder: Path, results: dict[str, Tuned]) -> None:
    for model, t in results.items():
        stem = model.lower()
        run.write_csv(t.trials, folder / f"{stem}_trials.csv")
        if not t.timing.empty:
            run.write_csv(t.timing, folder / f"{stem}_timing.csv")
        for name, table in t.tables.items():
            if name.endswith("_curves"):
                folder.mkdir(parents=True, exist_ok=True)
                table.to_parquet(folder / f"{name}.parquet", index=False)
            else:
                run.write_csv(table, folder / f"{name}.csv")
    run.write_json({m: t.params for m, t in results.items()}, folder / "selected.json")


def _freeze(
    scheme: str,
    window: float,
    done: dict[tuple[str, str], tuple[Tuned, list[tuple[int, object]]]],
    budget: SeqBudget,
    layout: paths.Layout,
) -> dict[str, dict]:
    folder = layout.models_s3 / scheme / GRID
    rel = str(folder.relative_to(layout.root))
    estimators = {}
    for model in SEQ_MODELS:
        tuned, fitted = done[(scheme, model)]
        spec = _spec(model, window)
        seeds = {
            seed: {
                **freeze.save(
                    m, folder / f"{model}_seed{seed}.pt", spec, {**tuned.params, "seed": seed}
                ),
                "folder": rel,
            }
            for seed, m in fitted
        }
        estimators[f"{GRID}/{model}"] = {
            **seeds[budget.primary_seed],
            "seeds": list(seeds.values()),
        }
    return estimators


# --- selection ---------------------------------------------------------------------------------


def _s2_predictions(path: Path) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """S2's out-of-fold predictions of its frozen estimators (no ablation, no extra seed)."""
    oof = pd.read_parquet(path)
    index = pd.MultiIndex.from_frame(oof.loc[:, list(KEY_COLUMNS)])
    names = [
        c
        for c in oof.columns
        if c not in BASE_COLUMNS and "_seed" not in c and c.split("/")[0] not in run.ABLATIONS
    ]
    truth = oof["soc_true"].to_numpy(dtype=float)
    preds = {n: pd.Series(oof[n].to_numpy(dtype=float), index=index) for n in names}
    labels = {n: pd.Series(truth, index=index) for n in names}
    return preds, labels


def seed_cycles(
    name: str, tuned: Tuned, ps: PredictionSet, val: np.ndarray, budget: run.Budget
) -> pd.DataFrame:
    """Every seed's RMSE and mean residual on each validated cell-cycle, from the same clipped
    out-of-fold predictions as ``seed_metrics.csv``: where one seed fails and the others do not."""
    oofs = {
        budget.ann_primary_seed: tuned.oof,
        **{int(k.removeprefix("seed")): v for k, v in tuned.extra_oof.items()},
    }
    parts = []
    for seed in sorted(oofs):
        err = np.clip(oofs[seed][val], 0.0, 100.0) - ps.truth
        pc = per_cycle(ps.frame, err)
        role = "search" if seed == budget.ann_seeds[0] else ""
        role = "primary" if seed == budget.ann_primary_seed else role
        pc["rmse"] = np.sqrt(pc["mse"].to_numpy(dtype=float))
        parts.append(pc.assign(estimator=name, seed=seed, role=role))
    out = pd.concat(parts, ignore_index=True)
    cols = ["estimator", "seed", "role", "battery", "cycle", "stratum", "n", "rmse", "mean_resid"]
    return out.loc[:, cols]


SEED_SPREAD_LIMIT = 1.0  # % SOC; descriptive only, set after the seed results were seen (D42)


def unstable_cycles(
    by_cycle: pd.DataFrame, frozen: pd.DataFrame, limit: float = SEED_SPREAD_LIMIT
) -> dict:
    """Per scheme and window network: the cell-cycles whose RMSE differs by more than ``limit``
    between seeds, each seed's pooled RMSE on the other cycles, and every frozen model's RMSE on
    those same cycles (``frozen``: one row per estimator and cell-cycle). Describes where the
    seeds disagree; it changes no choice."""
    out = {}
    groups = by_cycle.loc[:, ["scheme", "estimator"]].drop_duplicates()
    for scheme, name in sorted(groups.itertuples(index=False, name=None)):
        g = by_cycle.loc[(by_cycle["scheme"] == scheme) & (by_cycle["estimator"] == name)]
        wide = g.pivot_table(index=["battery", "cycle"], columns="seed", values="rmse")
        spread = (wide.max(axis=1) - wide.min(axis=1)).rename("spread").reset_index()
        flagged = spread.loc[spread["spread"] > limit]
        listed = set(zip(flagged["battery"].astype(str), flagged["cycle"].astype(int), strict=True))
        pairs = zip(g["battery"].astype(str), g["cycle"].astype(int), strict=True)
        rest = g.loc[[p not in listed for p in pairs]]
        seeds = rest["seed"].to_numpy(dtype=int)
        n = rest["n"].to_numpy(dtype=float)
        sq = n * rest["rmse"].to_numpy(dtype=float) ** 2
        without = {
            str(k): float(np.sqrt(sq[seeds == k].sum() / n[seeds == k].sum()))
            for k in sorted(set(seeds.tolist()))
        }
        f = frozen.loc[frozen["scheme"] == scheme]
        f_pairs = zip(f["battery"].astype(str), f["cycle"].astype(int), strict=True)
        f = f.loc[[p not in listed for p in f_pairs]]
        f_n = f["n"].to_numpy(dtype=float)
        f_sq = f_n * f["rmse"].to_numpy(dtype=float) ** 2
        f_names = f["estimator"].astype(str).to_numpy()
        frozen_without = {
            k: float(np.sqrt(f_sq[f_names == k].sum() / f_n[f_names == k].sum()))
            for k in sorted(set(f_names.tolist()))
        }
        out[f"{scheme}/{name}"] = {
            "limit_pct_soc": limit,
            "cycles": [
                {"battery": b, "cycle": int(cy), "spread": float(v)}
                for b, cy, v in flagged.itertuples(index=False, name=None)
            ],
            "rmse_without": without,
            "n_rows_without": int(n[seeds == seeds[0]].sum()) if len(seeds) else 0,
            "frozen_rmse_without": frozen_without,
        }
    return out


def primary_choice(
    metrics: pd.DataFrame,
    seeds: pd.DataFrame,
    gap_ci: Callable[[str, str], tuple[float, float]],
    fresh: Sequence[int],
) -> dict:
    """The primary model by ``PRIMARY_RULE`` from the main scheme's overall metrics.

    ``metrics`` has one row per estimator (``rmse``, ``rmse_lo``, ``rmse_hi``); ``seeds`` holds
    each network's per-seed RMSE; ``gap_ci(a, b)`` gives the paired 95 % interval of
    RMSE(a) - RMSE(b); ``fresh`` are the seeds the search never used. The record states the gap
    as runner-up minus primary and its interval in the same direction.
    """
    sets = [str(n).split("/")[0] for n in metrics["estimator"]]
    cand = metrics.loc[[s in CANDIDATE_SETS for s in sets]]
    ranked = cand.sort_values(by=["rmse", "estimator"], kind="stable").reset_index(drop=True)

    def spread(name: str) -> tuple[float, float]:
        sel = seeds.loc[(seeds["estimator"] == name) & seeds["seed"].isin(list(fresh)), "rmse"]
        values = sel.to_numpy(dtype=float)
        if len(values) < 2:
            return float("nan"), float("nan")
        return float(values.mean()), float(values.std(ddof=1))

    ranking = []
    for row in ranked.to_dict("records"):
        mean, sd = spread(str(row["estimator"]))
        ranking.append(
            {
                "estimator": str(row["estimator"]),
                "rmse": float(row["rmse"]),
                "rmse_ci": [float(row["rmse_lo"]), float(row["rmse_hi"])],
                "seed_mean": mean,
                "seed_sd": sd,
            }
        )
    best, runner = ranking[0], ranking[1]
    d_lo, d_hi = gap_ci(best["estimator"], runner["estimator"])
    lo, hi = -d_hi, -d_lo
    gap = runner["rmse"] - best["rmse"]
    sds = [r["seed_sd"] for r in (best, runner) if np.isfinite(r["seed_sd"])]
    seed_sd = max(sds) if sds else float("nan")
    inside_ci = not (np.isfinite(lo) and lo > 0.0)
    below_label = gap < LABEL_RESOLUTION[0]
    tie = bool(inside_ci or below_label or (np.isfinite(seed_sd) and gap < seed_sd))
    return {
        "rule": PRIMARY_RULE,
        "scheme": "main",
        "primary": best["estimator"],
        "runner_up": runner["estimator"],
        "gap_rmse": gap,
        "gap_ci": [lo, hi],
        "seed_sd": seed_sd,
        "label_resolution_pct_soc": LABEL_RESOLUTION[0],
        "tie": tie,
        "ranking": ranking,
    }


def build_test_plan(
    split: Split,
    estimators: dict[str, list[str]],
    pairs: dict[str, list[tuple[str, str]]],
    primary: str,
) -> dict:
    """What the one opening of the test set will compute and show, fixed before it happens."""
    blocks = split.spec["test_blocks"]
    cells = list(split.spec["batteries"])
    schemes = split.spec["schemes"]
    return {
        "primary": primary,
        "estimators": estimators,
        "pairs": {s: [list(p) for p in v] for s, v in pairs.items()},
        "chunks": "test blocks T1-T4, both cells of a cycle together (protocol.json evaluation)",
        "cross_scheme": [
            {
                "scheme": "temporal",
                "against": "main",
                "rows": ["T3", "T4"],
                "question": schemes["temporal"]["question"],
                "hyperparameters": "chosen on the temporal scheme's own forward fold (D35)",
            },
            *(
                {
                    "scheme": f"cross_{cell}",
                    "against": "main",
                    "same_cell": cell,
                    "other_cells": [c for c in cells if c != cell],
                    "question": schemes[f"cross_{cell}"]["question"],
                    "hyperparameters": f"chosen on folds inside {cell}'s own pool (D35)",
                }
                for cell in cells
            ),
        ],
        "figures": list(TEST_FIGURES),
        "example_cycles": {
            "rule": "the middle cycle (the 5th of 10) of each test block, in both cells",
            "cells": cells,
            "cycles": [int(a) + (int(b) - int(a)) // 2 for a, b in blocks.values()],
        },
        "verdict_criteria": list(VERDICT_CRITERIA),
        "label_resolution_pct_soc": list(LABEL_RESOLUTION),
    }


def _pair_entry(ev: Evaluation, a: str, b: str) -> dict:
    rows = ev.paired.loc[(ev.paired["a"] == a) & (ev.paired["b"] == b)]
    row = rows.iloc[0]
    return {
        "a": a,
        "b": b,
        "d_rmse": float(row["d_rmse"]),
        "d_rmse_ci": [float(row["d_rmse_lo"]), float(row["d_rmse_hi"])],
    }


def _seed_summary(rows: pd.DataFrame, primary: int, search: int) -> dict:
    by = rows.set_index("seed")["rmse"]
    fresh = rows.loc[rows["seed"] != search, "rmse"].to_numpy(dtype=float)
    return {
        "search_seed": float(by.loc[search]),
        "primary_seed": float(by.loc[primary]),
        "mean_fresh_seeds": float(fresh.mean()),
        "sd_fresh_seeds": float(fresh.std(ddof=1)) if len(fresh) > 1 else float("nan"),
    }


# --- the run -----------------------------------------------------------------------------------


def run_sequence(
    root: Path = paths.ROOT,
    budget: SeqBudget | None = None,
    resume: bool = False,
    schemes: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    figures: bool = True,
) -> dict:
    budget = budget or FULL_SEQ
    layout = paths.Layout(Path(root))
    if budget.name != FULL_SEQ.name and layout.root.resolve() == paths.ROOT.resolve():
        raise ValueError(
            f"a {budget.name} run would write its cache, models and results into the project: "
            "give it another root with --out"
        )
    toolenv.bootstrap()
    protocol = _json(layout.results_models / "protocol.json")
    windows = {
        s: float(w)
        for s, w in _json(layout.results_features / "feature_spec.json")["windows_s"].items()
    }
    if budget.name == FULL_SEQ.name:
        check_protocol(budget, protocol, windows)
    todo_schemes = tuple(schemes) if schemes else SCHEMES
    todo_models = tuple(models) if models else SEQ_MODELS
    unknown = sorted(set(todo_schemes) - set(SCHEMES)) + sorted(set(todo_models) - set(SEQ_MODELS))
    if unknown:
        raise ValueError(f"unknown schemes or models: {unknown}")
    partial = set(todo_schemes) != set(SCHEMES) or set(todo_models) != set(SEQ_MODELS)
    split = load_split(layout.root)
    cache = Cache(layout.cache_s3, resume)
    started = time.perf_counter()
    pools = {s: load_pool(split, s, layout.root) for s in todo_schemes}
    done = {
        (s, m): _job(s, m, pools[s], windows[s], budget, cache)
        for s in todo_schemes
        for m in todo_models
    }
    diverged = {
        f"{s}/{GRID}/{m}": check_trials(t.trials, f"{s} grid/{m}")
        for (s, m), (t, _) in done.items()
    }
    if partial:
        log.info(
            "partial run (%s × %s): cache filled, no outputs written", todo_schemes, todo_models
        )
        return {"partial": True, "schemes": list(todo_schemes), "models": list(todo_models)}

    # 4. frozen models and search tables ----------------------------------------------------
    s2_frozen = _json(layout.results_models / "frozen.json")
    frozen: dict[str, dict] = {}
    for s in SCHEMES:
        pool = pools[s]
        keys_sha = run._keys_sha(pool)
        if keys_sha != s2_frozen["schemes"][s]["train_keys_sha256"]:
            raise ValueError(f"{s}: the training cycles differ from S2's frozen models")
        _write_tuning(layout.results_tuning / s / GRID, {m: done[(s, m)][0] for m in SEQ_MODELS})
        frozen[s] = {
            "window_s": windows[s],
            "train_rows": int(run._every(pool, budget.final_every).sum()),
            "train_cycles": len(pool.keys),
            "train_keys_sha256": keys_sha,
            "estimators": _freeze(s, windows[s], done, budget, layout),
        }
    run.write_json(
        {
            "budget": budget.name,
            "torch_threads": {"LSTM": 1, "ANN": THREADS},
            "fingerprint": toolenv.fingerprint(),
            "schemes": frozen,
        },
        layout.results_models / "frozen_s3.json",
    )

    # 5. selection: every estimator on the same validation rows -------------------------------
    eval_cfg = _json(layout.results_validation / "eval_config.json")
    config = EvalConfig(**eval_cfg["config"])
    s2_seeds = pd.read_csv(
        layout.results_validation / "ann_seed_metrics.csv", float_precision="round_trip"
    )
    evaluations: dict[str, Evaluation] = {}
    psets: dict[str, PredictionSet] = {}
    seed_rows: list[dict] = []
    cycle_parts: list[pd.DataFrame] = []
    frozen_parts: list[pd.DataFrame] = []
    resid_rows: list[dict] = []
    keep = ["battery", "cycle", "sample", "fold", "stage", "stratum", "since_load_s", "soc_true"]
    out = layout.results_selection
    for s in SCHEMES:
        pool = pools[s]
        val = pool.validation_fold() >= 0
        base = pool.oof_frame()
        # keyed by the pool's own validated rows, so PredictionSet checks they are base's rows
        index = pd.MultiIndex.from_frame(pool.rows.loc[val, list(KEY_COLUMNS)])
        preds, labels = _s2_predictions(layout.results_validation / f"oof_{s}.parquet")
        for m in SEQ_MODELS:
            preds[f"{GRID}/{m}"] = pd.Series(done[(s, m)][0].oof[val], index=index)
        ps = PredictionSet.build(base, preds, allowed=pool.keys, labels=labels)
        psets[s] = ps
        evaluations[s] = evaluate(ps, replace(config, window_s=windows[s]), s3_pairs(ps.estimators))
        for name in ps.estimators:
            pc = per_cycle(ps.frame, ps.errors(name))
            pc["rmse"] = np.sqrt(pc["mse"].to_numpy(dtype=float))
            frozen_parts.append(pc.assign(scheme=s, estimator=name))
        prior = s2_seeds.loc[s2_seeds["scheme"] == s].copy()
        prior["estimator"] = [f"{fs}/ANN" for fs in prior["feature_set"]]
        seed_rows += prior.to_dict("records")
        frame = ps.frame.loc[:, keep].copy()
        for m in SEQ_MODELS:
            tuned = done[(s, m)][0]
            rows = run._seed_metrics(s, GRID, tuned, ps, val, budget.ann)
            seed_rows += [{**r, "estimator": f"{GRID}/{m}"} for r in rows]
            name = f"{GRID}/{m}"
            per_seed = seed_cycles(name, tuned, ps, val, budget.ann)
            cycle_parts.append(per_seed.assign(scheme=s))
            pc = per_cycle(ps.frame, ps.errors(name))
            table = persistence(pc, "mean_resid", n_sim=budget.ann.calib_sim, seed=run.EVAL_SEED)
            resid_rows += [{"scheme": s, "estimator": name, **r} for r in table.to_dict("records")]
            frame[name] = ps.raw(name)
            for k, v in tuned.extra_oof.items():
                frame[f"{name}_{k}"] = v[val]
        out.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out / f"oof_{s}.parquet", index=False, compression="zstd")
    write_evaluations(evaluations, out, notes=eval_cfg.get("notes", {}))
    seeds = pd.DataFrame(seed_rows).loc[
        :,
        [
            "scheme",
            "estimator",
            "feature_set",
            "seed",
            "role",
            "rmse",
            "mae",
            "bias",
            "r2",
            "rmse_cycle",
            "max_abs",
        ],
    ]
    run.write_csv(seeds, out / "seed_metrics.csv")
    by_cycle = pd.concat(cycle_parts, ignore_index=True)
    by_cycle = by_cycle.loc[:, ["scheme", *by_cycle.columns.drop("scheme")]]
    run.write_csv(by_cycle, out / "seed_cycles.csv")
    frozen_cycles = pd.concat(frozen_parts, ignore_index=True).loc[
        :, ["scheme", "estimator", "battery", "cycle", "stratum", "n", "rmse", "mean_resid"]
    ]
    run.write_csv(frozen_cycles, out / "cycle_metrics.csv")
    resid = pd.DataFrame(resid_rows)
    run.write_csv(resid, out / "residual_autocorr.csv")

    # 6. primary model and the test plan ------------------------------------------------------
    main = evaluations["main"].metrics
    top = main.loc[main["grouping"] == "all"].reset_index(drop=True)
    main_seeds = seeds.loc[seeds["scheme"] == "main"]

    def gap_ci(a: str, b: str) -> tuple[float, float]:
        ps = psets["main"]
        pair = PredictionSet.build(
            ps.frame.loc[:, list(BASE_COLUMNS)], {a: ps.raw(a), b: ps.raw(b)}
        )
        ev = evaluate(pair, replace(config, window_s=windows["main"]), [(a, b)])
        entry = _pair_entry(ev, a, b)
        return entry["d_rmse_ci"][0], entry["d_rmse_ci"][1]

    fresh = [k for k in budget.seeds if k != budget.seeds[0]]
    primary = primary_choice(top, main_seeds, gap_ci, fresh)
    run.write_json(primary, layout.results_models / "primary.json")
    names = {s: [*psets[s].estimators] for s in SCHEMES}
    pairs = {s: plan_pairs(names[s], primary["primary"]) for s in SCHEMES}
    plan = build_test_plan(split, names, pairs, primary["primary"])
    run.write_json(plan, layout.results_models / "test_plan.json")
    summary = _summary(budget, windows, done, evaluations, seeds, resid, primary)
    summary["diverged_trials"] = diverged
    summary["seed_unstable_cycles"] = unstable_cycles(by_cycle, frozen_cycles)
    run.write_json(summary, out / "summary.json")
    log.info(
        "S3 sequence stage done in %.0f s; primary model %s",
        time.perf_counter() - started,
        primary["primary"],
    )

    # 7. figures ------------------------------------------------------------------------------
    if figures:
        from soc_estimation.figures.sequence import render_sequence

        render_sequence(layout)
    return summary


def _summary(
    budget: SeqBudget,
    windows: dict[str, float],
    done: dict[tuple[str, str], tuple[Tuned, list[tuple[int, object]]]],
    evaluations: dict[str, Evaluation],
    seeds: pd.DataFrame,
    resid: pd.DataFrame,
    primary: dict,
) -> dict:
    schemes, effects, seed_info = {}, {}, {}
    for s, ev in evaluations.items():
        top = ev.metrics[ev.metrics["grouping"] == "all"].set_index("estimator")
        schemes[s] = {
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
        effects[s] = {
            "information": _pair_entry(ev, "grid/ANN", "hist/ANN"),
            "architecture": _pair_entry(ev, "grid/LSTM", "grid/ANN"),
            "lstm_vs_hist_ann": _pair_entry(ev, "grid/LSTM", "hist/ANN"),
        }
        for m in SEQ_MODELS:
            rows = seeds.loc[(seeds["scheme"] == s) & (seeds["estimator"] == f"{GRID}/{m}")]
            seed_info[f"{s}/{GRID}/{m}"] = _seed_summary(rows, budget.primary_seed, budget.seeds[0])
    lag6 = resid.loc[(resid["scheme"] == "main") & (resid["lag"] == run.D20_LAG)]
    worst = lag6.loc[lag6["acf_implied"].idxmax()]
    return {
        "budget": budget.name,
        "windows_s": windows,
        "selected": {s: {m: done[(s, m)][0].params for m in SEQ_MODELS} for s in windows},
        "schemes": schemes,
        "seeds": seed_info,
        "effects": effects,
        "d20_grid": {
            "lag": run.D20_LAG,
            "limit": run.D20_LIMIT,
            "max_acf_implied": float(worst["acf_implied"]),
            "where": f"{worst['estimator']} {worst['battery']}",
            "flag": bool(worst["acf_implied"] > run.D20_LIMIT),
        },
        "primary": {k: primary[k] for k in ("primary", "runner_up", "gap_rmse", "gap_ci", "tie")},
    }
