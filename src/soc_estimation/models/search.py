"""Cross-validation and the hyperparameter searches shared by every model.

``cross_validate`` fits a fresh estimator on each fold's training rows and predicts its
validation rows; the score is the RMSE of the clipped predictions pooled over every validated
row (the same number the evaluation reports), with the per-fold RMSEs kept for the trial log.
It can fit the folds in parallel threads (``fold_workers``) for estimators without random
state (SVR, LR), never for the ANN, whose dropout draws from torch's process-wide generator.
``Slots`` caps how many such fits run at once across every thread that shares it (one slot is
one single-threaded libsvm fit), and the cap can be raised while jobs run, so the SVR jobs fill
the cores the ANN leaves free; the cap only decides when a fit runs, never what it computes.
``run_grid`` scores a list of configurations, in parallel threads when asked (libsvm releases
the GIL and uses no multithreaded BLAS), and returns them in their given order.
``run_optuna`` runs a seeded TPE search sequentially and returns every trial without Optuna's
time stamps, so two runs give the same table.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd

Masks = Sequence[tuple[np.ndarray, np.ndarray]]


def clipped_rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.clip(pred, 0.0, 100.0) - y) ** 2)))


class Slots:
    """At most ``n`` fits at once among the threads that share it; ``resize`` changes n."""

    def __init__(self, n: int) -> None:
        self._cond = threading.Condition()
        self._capacity = max(1, n)
        self._free = self._capacity

    @property
    def capacity(self) -> int:
        return self._capacity

    @contextmanager
    def take(self) -> Iterator[None]:
        with self._cond:
            while self._free <= 0:
                self._cond.wait()
            self._free -= 1
        try:
            yield
        finally:
            with self._cond:
                self._free += 1
                self._cond.notify()

    def resize(self, n: int) -> None:
        with self._cond:
            n = max(1, n)
            self._free += n - self._capacity
            self._capacity = n
            self._cond.notify_all()


@dataclass(frozen=True)
class CVResult:
    oof: np.ndarray  # raw out-of-fold predictions; NaN on rows no fold validates
    fold_rmse: tuple[float, ...]
    rmse: float  # pooled over every validated row, clipped predictions


def cross_validate(
    make: Callable[[], object],
    x: np.ndarray,
    y: np.ndarray,
    masks: Masks,
    subsample: Callable[[np.ndarray], np.ndarray] | None = None,
    pass_validation: bool = False,
    on_fold: Callable[[int, object], None] | None = None,
    fold_workers: int = 1,
    slots: Slots | None = None,
) -> CVResult:
    def fit_predict(train: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, object]:
        fit_rows = subsample(train) if subsample is not None else train
        model = make()
        if pass_validation:
            model.fit(x[fit_rows], y[fit_rows], x_val=x[val], y_val=y[val])  # type: ignore[attr-defined]
        else:
            model.fit(x[fit_rows], y[fit_rows])  # type: ignore[attr-defined]
        return np.asarray(model.predict(x[val]), dtype=float), model  # type: ignore[attr-defined]

    def fold(train: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, object]:
        if slots is None:
            return fit_predict(train, val)
        with slots.take():
            return fit_predict(train, val)

    if fold_workers > 1:
        with ThreadPoolExecutor(max_workers=fold_workers) as pool:
            done = list(pool.map(lambda m: fold(*m), masks))
    else:
        done = [fold(train, val) for train, val in masks]
    oof = np.full(len(y), np.nan)
    fold_rmse = []
    for i, ((_, val), (pred, model)) in enumerate(zip(masks, done, strict=True)):
        oof[val] = pred
        fold_rmse.append(clipped_rmse(pred, y[val]))
        if on_fold is not None:
            on_fold(i, model)
    scored = np.isfinite(oof)
    return CVResult(oof, tuple(fold_rmse), clipped_rmse(oof[scored], y[scored]))


def run_grid(
    configs: Sequence[dict], score: Callable[[dict], dict], workers: int = 1
) -> pd.DataFrame:
    """One row per configuration, in the given order: ``trial``, the config, then its scores."""
    if workers <= 1:
        results = [score(c) for c in configs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(score, configs))
    rows = [
        {"trial": i, **cfg, **res}
        for i, (cfg, res) in enumerate(zip(configs, results, strict=True))
    ]
    return pd.DataFrame(rows)


def run_optuna(
    objective: Callable[[optuna.Trial], float],
    n_trials: int,
    seed: int,
    n_startup: int,
) -> pd.DataFrame:
    """Every trial of a sequential, seeded TPE search: number, value, params, state, user attrs."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=n_startup, multivariate=True
        )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    table = study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))
    table = table.rename(columns={"number": "trial"})
    table.columns = [c.removeprefix("params_").removeprefix("user_attrs_") for c in table.columns]
    return table.reset_index(drop=True)
