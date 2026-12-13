"""S3's sequence inputs, budget and LSTM search (decisions D38-D40).

The feature set ``grid`` is the protocol's LSTM input: V and T on the 18.75 s grid over the
last W seconds of the row's own cycle, oldest step first (``features.history_grid``). It comes
in two layouts of the same values: ``sequence`` (rows × steps × signals) for the LSTM, and
``flat`` (rows × steps·signals, all V steps then all T steps) for the LSTM's control, S2's MLP
(``ann.AnnModel``) on the same window. ``GridSpec`` describes either one in a frozen entry, like
S2's ``FeatureSpec``.

The search follows S2's ANN search (``tune.tune_ann``) step for step: a seeded multivariate TPE
over ``LSTM_SPACE``, each trial a cross-validation of one configuration trained with seed 0 with
its learning curves logged; the chosen configuration is retrained with every seed, seed 0 must
reproduce its trial exactly, and seed 1 (fixed before the search) gives the primary numbers.
The grid set gets the budget of S2's ``hist`` set: ``SeqBudget.trials`` asks S2's budget for the
``hist`` entry, because asking for ``grid`` would fall to the smaller budget S2 gave the sets
without history.

Two things differ from the ANN search, neither of which changes a result: the folds of an LSTM
fit run in parallel threads (``fold_workers``) and the seeds are retrained ``seed_workers`` at a
time, which is safe because an ``LstmModel`` never draws from torch's global generator; and a
``store`` supplied by the runner can keep each trial and each seed's cross-validation as it
finishes, so a stopped search resumes where it stopped. The seeded sampler proposes the same
configurations again as long as the stored values come back unchanged; a stored trial whose
parameters differ from the ones proposed now is refused rather than reused.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, cast

import numpy as np
import optuna
import pandas as pd

from soc_estimation.models.budget import FULL, QUICK, SEED, Budget, budget_settings
from soc_estimation.models.features import GRID_STEP_S, SIGNALS, history_grid
from soc_estimation.models.lstm import LstmConfig, LstmModel
from soc_estimation.models.search import Masks, cross_validate, run_optuna
from soc_estimation.models.tune import Tuned

SHORT = {"voltage_v": "V", "temperature_c": "T"}

LSTM_SPACE: dict[str, object] = {
    "n_layers": (1, 2),
    "hidden": (16, 32, 64, 128),
    "dropout": (0.0, 0.3),
    "weight_decay": (1e-6, 1e-2),
    "lr": (1e-4, 1e-2),
    "batch_size": (512, 1024, 2048),
    "epochs": (50, 100, 200, 400),
}
LSTM_SPACE_QUICK: dict[str, object] = {**LSTM_SPACE, "hidden": (4, 8), "epochs": (1, 2)}

# a store keeps one finished computation under a key; tune_lstm checks what comes back
Store = Callable[[str, dict, Callable[[], dict]], dict]


@dataclass(frozen=True)
class GridSpec:
    name: str = "grid"
    window_s: float = 600.0
    step: float = GRID_STEP_S
    signals: tuple[str, ...] = SIGNALS
    layout: str = "sequence"  # or "flat"

    @property
    def offsets(self) -> list[float]:
        """Look-back of each step in seconds, oldest first."""
        k = int(round(self.window_s / self.step)) + 1
        return [self.step * j for j in range(k - 1, -1, -1)]

    @property
    def columns(self) -> list[str]:
        """Input names in the flat layout: every step of the first signal, then the next."""
        return [f"{SHORT[s]}_t-{o:g}" for s in self.signals for o in self.offsets]

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "signals": list(self.signals),
            "steps": len(self.offsets),
            "offsets_s": self.offsets,
            "columns": self.columns,
        }


def flat(x: np.ndarray) -> np.ndarray:
    """(rows × steps × signals) to (rows × signals·steps): all steps of a signal side by side."""
    return np.ascontiguousarray(np.transpose(x, (0, 2, 1)).reshape(len(x), -1))


def grid_inputs(rows: pd.DataFrame, spec: GridSpec) -> np.ndarray:
    x = history_grid(rows, spec.window_s, spec.step, spec.signals)
    return flat(x) if spec.layout == "flat" else x


@dataclass(frozen=True)
class SeqBudget:
    name: str
    ann: Budget  # S2's budget: the ANN space, trial counts, seeds and the primary seed
    lstm_space: dict[str, object] = field(default_factory=lambda: dict(LSTM_SPACE))
    fold_workers: int = 4  # folds of one LSTM cross-validation trained at once (threads)
    seed_workers: int = 2  # seeds retrained at once, each with its own fold threads
    final_every: int = 1  # final fits use every n-th training row (quick runs only)

    def trials(self, scheme: str) -> tuple[int, int]:
        """(trials, random start-up trials): the budget S2 gave the ``hist`` set."""
        return self.ann.ann_budget(scheme, "hist")

    @property
    def seeds(self) -> tuple[int, ...]:
        return self.ann.ann_seeds

    @property
    def primary_seed(self) -> int:
        return self.ann.ann_primary_seed


def seq_settings(budget: SeqBudget) -> dict:
    """The budget as it keys cached jobs: everything except the worker counts."""
    return {
        "name": budget.name,
        "ann": budget_settings(budget.ann),
        "lstm_space": {k: list(cast(tuple, v)) for k, v in budget.lstm_space.items()},
        "final_every": budget.final_every,
    }


FULL_SEQ = SeqBudget(name="full", ann=FULL)
QUICK_SEQ = SeqBudget(
    name="quick", ann=QUICK, lstm_space=dict(LSTM_SPACE_QUICK), fold_workers=2, final_every=16
)


def suggest_lstm(trial: optuna.Trial, space: dict[str, object]) -> LstmConfig:
    def pair(name: str) -> tuple:
        return tuple(cast(tuple, space[name]))

    def pick(name: str) -> Any:
        return trial.suggest_categorical(name, list(pair(name)))

    return LstmConfig(
        n_layers=trial.suggest_int("n_layers", *pair("n_layers")),
        hidden=int(pick("hidden")),
        dropout=trial.suggest_float("dropout", *pair("dropout")),
        weight_decay=trial.suggest_float("weight_decay", *pair("weight_decay"), log=True),
        lr=trial.suggest_float("lr", *pair("lr"), log=True),
        batch_size=int(pick("batch_size")),
        epochs=int(pick("epochs")),
    )


def _plain(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _config_key(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


def _scores(fold_rmse: tuple[float, ...], rmse: float) -> dict[str, float]:
    return {**{f"fold{i}_rmse": r for i, r in enumerate(fold_rmse)}, "rmse": rmse}


def tune_lstm(
    x: np.ndarray,
    y: np.ndarray,
    masks: Masks,
    budget: SeqBudget,
    n_trials: int,
    n_startup: int,
    store: Store | None = None,
) -> Tuned:
    """The seeded TPE search of the LSTM, its seed retraining and the primary predictions."""

    def kept(key: str, params: dict, compute: Callable[[], dict]) -> dict:
        return compute() if store is None else store(key, params, compute)

    curves: list[dict] = []
    timing: list[dict] = []
    seed0 = budget.seeds[0]

    def objective(trial: optuna.Trial) -> float:
        cfg = suggest_lstm(trial, budget.lstm_space)
        params = cfg.as_dict()

        def compute() -> dict:
            started = time.perf_counter()
            logged: list[dict] = []
            res = cross_validate(
                lambda: LstmModel(cfg, seed=seed0),
                x,
                y,
                masks,
                pass_validation=True,
                on_fold=lambda i, m: logged.extend(
                    {"fold": i, **p}
                    for p in m.curve  # type: ignore[attr-defined]
                ),
                fold_workers=budget.fold_workers,
            )
            return {
                "params": params,
                "fold_rmse": res.fold_rmse,
                "rmse": res.rmse,
                "curves": logged,
                "seconds": time.perf_counter() - started,
            }

        out = kept(f"trial_{trial.number:03d}", params, compute)
        if out["params"] != params:
            raise RuntimeError(
                f"trial {trial.number} replayed with other parameters ({out['params']} stored, "
                f"{params} proposed): the search is not deterministic"
            )
        curves.extend({"trial": trial.number, **p} for p in out["curves"])
        timing.append({"trial": trial.number, "seconds": out["seconds"]})
        for i, r in enumerate(out["fold_rmse"]):
            trial.set_user_attr(f"fold{i}_rmse", r)
        return float(out["rmse"])

    trials = run_optuna(objective, n_trials, SEED, n_startup).rename(columns={"value": "rmse"})
    best = trials.loc[trials["rmse"].idxmin()]
    cfg = LstmConfig(
        **cast(dict[str, Any], {k: _plain(best[k]) for k in LstmConfig.__dataclass_fields__})
    )
    chosen = cfg.as_dict()

    def seed_run(s: int) -> dict:
        def compute() -> dict:
            res = cross_validate(
                lambda: LstmModel(cfg, seed=s), x, y, masks, fold_workers=budget.fold_workers
            )
            return {
                "params": {**chosen, "seed": s},
                "oof": res.oof,
                **_scores(res.fold_rmse, res.rmse),
            }

        out = kept(f"seed{s}_{_config_key(chosen)}", {**chosen, "seed": s}, compute)
        if out["params"] != {**chosen, "seed": s}:
            raise RuntimeError(f"seed {s} came back with other parameters: {out['params']}")
        return out

    with ThreadPoolExecutor(max_workers=max(1, budget.seed_workers)) as pool:
        runs = dict(zip(budget.seeds, pool.map(seed_run, budget.seeds), strict=True))
    primary = budget.primary_seed
    rows = []
    for s in budget.seeds:
        role = "search" if s == seed0 else ("primary" if s == primary else "")
        scores = {k: v for k, v in runs[s].items() if k.startswith("fold") or k == "rmse"}
        rows.append({"seed": s, "role": role, **scores})
    if rows[0]["rmse"] != best["rmse"]:
        raise RuntimeError(
            f"seed {seed0} gave RMSE {rows[0]['rmse']!r}, its trial {best['rmse']!r}: "
            "LSTM training is not deterministic"
        )
    return Tuned(
        "LSTM",
        chosen,
        trials,
        np.asarray(runs[primary]["oof"], dtype=float),
        extra_oof={
            f"seed{s}": np.asarray(runs[s]["oof"], dtype=float)
            for s in budget.seeds
            if s != primary
        },
        tables={"lstm_curves": pd.DataFrame(curves), "lstm_seeds": pd.DataFrame(rows)},
        timing=pd.DataFrame(timing),
    )


def fit_final_lstm(params: dict, x: np.ndarray, y: np.ndarray, seed: int) -> LstmModel:
    """The selected configuration fitted on every given row."""
    return LstmModel(LstmConfig(**params), seed=seed).fit(x, y)
