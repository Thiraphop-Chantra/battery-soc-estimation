"""``soc-pipeline test``: the one opening of the test set (S3).

1. The seal: a root other than the project is scored only when it holds decoy test rows or
   the project's test set has been opened (``seal.check_root``); at the project root the
   registries carry the full budget and the first opening needs ``open_first``
   (``seal.check_project``, ``soc-pipeline test --open``). The frozen registry (S2's and S3's
   models, the primary model, the test plan, the evaluation settings, the protocol and the
   split) must be complete, committed when the root is the project's git top level, and
   unchanged since the test set was first opened; ``opening.json`` is written before anything
   is computed (``seal.open_or_check``).
2. For every scheme: its test rows (``rows.load_test``), every frozen estimator and every seed
   predicted one cycle at a time (``models.infer``), coulomb counting, a ``PredictionSet`` whose
   keys must be the scheme's test cycles, and S2's evaluation with its frozen settings, the test
   blocks T1-T4 being the chunks, on the pairs the test plan registered.
3. The results in ``results/test``: metrics, breakdowns and paired differences, every network
   seed, the comparisons of the temporal and cross-cell schemes with the main one on the same
   rows, model sizes, inference times (``inference_timing.csv``, which changes from run to run),
   the raw predictions (``pred_<scheme>.parquet``) and the headline numbers (``summary.json``).
   They are written to a fresh folder first and replace the stored ones only when every file
   but the inference times is identical, or a fix note names the bug (``seal.guard_outputs``).
4. The figures and the workbook, which is read back and checked against these files.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from soc_estimation import paths, toolenv
from soc_estimation.data.split import load_split
from soc_estimation.evaluation.metrics import summarize, unit_stats
from soc_estimation.evaluation.predictions import BASE_COLUMNS, KEY_COLUMNS, PredictionSet
from soc_estimation.evaluation.report import (
    EvalConfig,
    Evaluation,
    evaluate,
    json_text,
    write_evaluations,
)
from soc_estimation.models import infer, reference
from soc_estimation.models.budget import SCHEMES
from soc_estimation.models.freeze import Predictor
from soc_estimation.testset import cost, rows, seal

log = logging.getLogger("soc_estimation.testset")

NETWORKS = ("ANN", "LSTM")
METRIC_KEY = ("scheme", "estimator")
SCHEME_COLUMNS = ("rmse", "rmse_lo", "rmse_hi")


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _is_network(name: str) -> bool:
    return name.split("/")[-1] in NETWORKS


def _seed_rows(
    scheme: str,
    estimators: Mapping[str, Sequence[tuple[int | None, Predictor, dict]]],
    ps: PredictionSet,
    seeds: dict[str, np.ndarray],
) -> list[dict]:
    out = []
    for name, models in estimators.items():
        if not _is_network(name):
            continue
        for k, (seed, _, _) in enumerate(models):
            raw = ps.raw(name) if k == 0 else seeds[f"{name}_seed{seed}"]
            err = np.clip(raw, 0.0, 100.0) - ps.truth
            m = summarize(unit_stats(ps.frame, err))
            role = "search" if seed == 0 else ("primary" if k == 0 else "")
            out.append(
                {
                    "scheme": scheme,
                    "estimator": name,
                    "seed": seed,
                    "role": role,
                    **{
                        key: m[key]
                        for key in ("rmse", "mae", "bias", "r2", "rmse_cycle", "max_abs")
                    },
                }
            )
    return out


def _frame(held: rows.HeldOut, ps: PredictionSet, seeds: dict[str, np.ndarray]) -> pd.DataFrame:
    r = held.rows
    frame = pd.DataFrame(
        {
            "battery": r["battery"].astype(str).to_numpy(),
            "cycle": r["cycle"].to_numpy(dtype=np.int64),
            "sample": r["sample"].to_numpy(dtype=np.int64),
            "block": ps.frame["stratum"].to_numpy(),
            "time_s": r["time_s"].to_numpy(dtype=float),
            "since_load_s": ps.frame["since_load_s"].to_numpy(dtype=float),
            "voltage_v": r["voltage_v"].to_numpy(dtype=float),
            "current_a": r["current_a"].to_numpy(dtype=float),
            "temperature_c": r["temperature_c"].to_numpy(dtype=float),
            "soc_true": ps.truth,
        }
    )
    for name in ps.estimators:
        frame[name] = ps.raw(name)
    for name, values in seeds.items():
        frame[name] = values
    return frame


def _keyed(ps: PredictionSet, name: str) -> pd.Series:
    index = pd.MultiIndex.from_frame(ps.frame.loc[:, list(KEY_COLUMNS)])
    return pd.Series(ps.raw(name), index=index)


def _paired_on(
    a: PredictionSet,
    b: PredictionSet,
    name: str,
    mask: np.ndarray,
    config: EvalConfig,
) -> dict:
    """Metrics of ``name`` from scheme a and from scheme b on a's masked rows, paired by block."""
    base = a.frame.loc[mask, list(BASE_COLUMNS)].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(base.loc[:, list(KEY_COLUMNS)])
    preds = {
        "scheme": _keyed(a, name).reindex(index),
        "main": _keyed(b, name).reindex(index),
    }
    pair = PredictionSet.build(base, preds)
    ev = evaluate(pair, config, [("scheme", "main")])
    top = ev.metrics[ev.metrics["grouping"] == "all"].set_index("estimator")
    d = ev.paired.iloc[0]
    out: dict[str, object] = {
        "rows": int(top.loc["scheme", "n_rows"]),
        "blocks": int(top.loc["scheme", "n_chunks"]),
    }
    for who in ("scheme", "main"):
        for col in SCHEME_COLUMNS:
            out[f"{col}_{who}"] = float(top.loc[who, col])
    out.update(
        {
            "d_rmse": float(d["d_rmse"]),
            "d_rmse_lo": float(d["d_rmse_lo"]),
            "d_rmse_hi": float(d["d_rmse_hi"]),
        }
    )
    return out


def _schemes_table(plan: dict, psets: dict[str, PredictionSet], config: EvalConfig) -> pd.DataFrame:
    """Each supplementary scheme against the main scheme's models on the same test rows."""
    main = psets["main"]
    out = []
    for entry in plan["cross_scheme"]:
        scheme = entry["scheme"]
        ps = psets[scheme]
        names = [n for n in ps.estimators if n in main.estimators]
        if scheme == "temporal":
            blocks = ps.frame["stratum"].astype(str).to_numpy()
            subsets = [(b, blocks == b) for b in entry["rows"]]
            subsets.append(("+".join(entry["rows"]), np.isin(blocks, entry["rows"])))
        else:
            cells = ps.frame["battery"].astype(str).to_numpy()
            subsets = [(f"same cell {entry['same_cell']}", cells == entry["same_cell"])]
            subsets += [(f"other cell {c}", cells == c) for c in entry["other_cells"]]
        for label, mask in subsets:
            for name in names:
                out.append(
                    {
                        "scheme": scheme,
                        "against": "main",
                        "subset": label,
                        "estimator": name,
                        **_paired_on(ps, main, name, mask, config),
                        "hyperparameters": entry["hyperparameters"],
                    }
                )
    return pd.DataFrame(out)


def _summary(
    opening: dict,
    primary: dict,
    evaluations: dict[str, Evaluation],
    validation: pd.DataFrame,
    seeds: pd.DataFrame,
    sizes: pd.DataFrame,
    schemes: pd.DataFrame,
) -> dict:
    out_schemes, effects, seed_info = {}, {}, {}
    for s, ev in evaluations.items():
        top = ev.metrics[ev.metrics["grouping"] == "all"].set_index("estimator")
        out_schemes[s] = {
            "rows": int(top["n_rows"].iloc[0]),
            "cycles": int(top["n_cycles"].iloc[0]),
            "estimators": {
                str(n): {
                    "rmse": row["rmse"],
                    "rmse_ci": [row["rmse_lo"], row["rmse_hi"]],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "rmse_cycle": row["rmse_cycle"],
                    "max_abs": row["max_abs"],
                }
                for n, row in top.iterrows()
            },
        }
        paired = ev.paired.set_index(["a", "b"])

        def pair(a: str, b: str, paired: pd.DataFrame = paired) -> dict:
            row = paired.loc[(a, b)]
            return {"d_rmse": row["d_rmse"], "d_rmse_ci": [row["d_rmse_lo"], row["d_rmse_hi"]]}

        effects[s] = {
            "information": pair("grid/ANN", "hist/ANN"),
            "architecture": pair("grid/LSTM", "grid/ANN"),
            "lstm_vs_hist_ann": pair("grid/LSTM", "hist/ANN"),
        }
    for key, g in seeds.groupby(["scheme", "estimator"], sort=False):
        s, name = cast(tuple[str, str], key)
        fresh = g.loc[g["role"] != "search", "rmse"].to_numpy(dtype=float)
        seed_info[f"{s}/{name}"] = {
            "search_seed": float(g.loc[g["role"] == "search", "rmse"].iloc[0]),
            "primary_seed": float(g.loc[g["role"] == "primary", "rmse"].iloc[0]),
            "mean_fresh_seeds": float(fresh.mean()),
            "sd_fresh_seeds": float(fresh.std(ddof=1)) if len(fresh) > 1 else float("nan"),
        }
    val = validation.loc[validation["scheme"] == "main"].set_index("estimator")["rmse"]
    main_top = out_schemes["main"]["estimators"]
    return {
        "registry_sha256": opening["registry_sha256"],
        "primary": {k: primary[k] for k in ("primary", "runner_up", "tie")},
        "schemes": out_schemes,
        "validation_vs_test": {
            n: {"validation": float(val.loc[n]), "test": main_top[n]["rmse"]}
            for n in main_top
            if n in val.index
        },
        "effects": effects,
        "seeds": seed_info,
        "model_size": {
            str(r["estimator"]): {
                "parameters": int(r["parameters"]),
                "file_bytes": int(r["file_bytes"]),
            }
            for r in sizes.loc[sizes["scheme"] == "main"].to_dict("records")
        },
        "supplementary": schemes.loc[
            schemes["estimator"].isin(["grid/LSTM", "grid/ANN", "hist/ANN", "hist/SVR"])
        ].to_dict("records"),
    }


def held_out_notes(plan: dict, eval_cfg: dict) -> dict[str, str]:
    """Caveats attached to a scheme's test metrics (the validation notes do not apply)."""
    need = int(eval_cfg["config"]["min_clusters"])
    out = {}
    for entry in plan["cross_scheme"]:
        blocks = entry.get("rows")
        if blocks and len(blocks) < need:
            out[entry["scheme"]] = (
                f"tested on {' and '.join(blocks)} only: {len(blocks)} test blocks, fewer than "
                f"the {need} an interval needs"
            )
    return out


def run_test(
    root: Path = paths.ROOT,
    fix_note: str | None = None,
    figures: bool = True,
    workbook: bool = True,
    open_first: bool = False,
) -> dict:
    toolenv.bootstrap()
    layout = paths.Layout(Path(root))
    started = time.perf_counter()
    seal.check_root(layout)
    seal.check_project(layout, open_first)
    opening = seal.open_or_check(layout, fix_note)  # before anything is computed
    log.info("test set %s (registry %s)", opening["status"], opening["registry_sha256"][:12])
    split = load_split(layout.root)
    plan = _json(layout.results_models / "test_plan.json")
    primary = _json(layout.results_models / "primary.json")
    eval_cfg = _json(layout.results_validation / "eval_config.json")
    config = EvalConfig(**eval_cfg["config"])
    windows = {s: float(w) for s, w in eval_cfg["windows_s"].items()}
    evaluations: dict[str, Evaluation] = {}
    psets: dict[str, PredictionSet] = {}
    frames: dict[str, pd.DataFrame] = {}
    seed_rows: list[dict] = []
    size_rows: list[dict] = []
    timing = pd.DataFrame()
    for s in SCHEMES:
        held = rows.load_test(split, s, layout.root)
        estimators = infer.load_estimators(layout, s)
        if sorted([*estimators, "cc_prev"]) != sorted(plan["estimators"][s]):
            raise ValueError(f"{s}: the frozen estimators differ from the test plan")
        base = held.base_frame()
        index = pd.MultiIndex.from_frame(base.loc[:, list(KEY_COLUMNS)])
        preds: dict[str, pd.Series] = {}
        seeds: dict[str, np.ndarray] = {}
        for name, models in estimators.items():
            for k, (seed, model, entry) in enumerate(models):
                raw = infer.predict_by_cycle(model, entry, held.rows)
                if k == 0:
                    preds[name] = pd.Series(raw, index=index)
                else:
                    seeds[f"{name}_seed{seed}"] = raw
            _, model, entry = models[0]
            size_rows.append({"scheme": s, **cost.model_size(name, entry, model, layout.root)})
        preds["cc_prev"] = pd.Series(reference.cc_prev(held.rows), index=index)
        ps = PredictionSet.build(
            base, {n: preds[n] for n in plan["estimators"][s]}, allowed=held.keys
        )
        psets[s] = ps
        pairs = [(str(a), str(b)) for a, b in plan["pairs"][s]]
        evaluations[s] = evaluate(ps, replace(config, window_s=windows[s]), pairs)
        seed_rows += _seed_rows(s, estimators, ps, seeds)
        frames[s] = _frame(held, ps, seeds)
        if s == "main":
            timing = cost.inference_timing(estimators, held.rows)
        log.info("scored %s: %d rows, %d estimators", s, len(base), len(ps.estimators))
    schemes = _schemes_table(plan, psets, config)

    # every result goes to a fresh folder first; the guard compares it with the stored one
    fresh = layout.root / "scratch" / "test-fresh"
    if fresh.exists():
        shutil.rmtree(fresh)
    write_evaluations(evaluations, fresh, notes=held_out_notes(plan, eval_cfg))
    seeds_table = pd.DataFrame(seed_rows)
    sizes = pd.DataFrame(size_rows)
    for name, table in (
        ("seed_metrics.csv", seeds_table),
        ("schemes.csv", schemes),
        ("model_size.csv", sizes),
        ("inference_timing.csv", timing),
    ):
        table.to_csv(fresh / name, index=False, lineterminator="\n")
    for s, frame in frames.items():
        frame.to_parquet(fresh / f"pred_{s}.parquet", index=False, compression="zstd")
    validation = pd.read_csv(layout.results_selection / "metrics.csv")
    summary = _summary(opening, primary, evaluations, validation, seeds_table, sizes, schemes)
    (fresh / "summary.json").write_text(json_text(summary))
    seal.guard_outputs(layout, fresh, fix_note, METRIC_KEY)
    out = layout.results_test
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(fresh.iterdir()):
        shutil.copyfile(path, out / path.name)
    shutil.rmtree(fresh)
    log.info("test stage done in %.0f s", time.perf_counter() - started)
    if figures:
        from soc_estimation.figures.test import render_test

        render_test(layout)
    if workbook:
        from soc_estimation.testset.workbook import verify_workbook, write_test_workbook

        path = write_test_workbook(layout)
        problems = verify_workbook(path, layout)
        if problems:
            raise ValueError(f"the workbook does not match results/test: {problems[:5]}")
        log.info("workbook written and verified: %s", path)
    return summary
