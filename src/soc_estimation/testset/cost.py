"""Size and inference time of every frozen estimator (S3).

``parameters`` counts the numbers a model stores to predict: weights and biases of a network
(and its input and target scaling), the support vectors, dual coefficients and intercept of
SVR, the coefficients and intercept of LR, and the input scaling of both. ``inference_timing``
times each primary model on the test rows on one thread: building its inputs (features or the
window), predicting every row in per-cycle batches, and predicting one row on its own, as a
battery management system would every few seconds (median of repeated runs). Timings change
from run to run, so they are kept apart from the results that must reproduce.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation.models import infer
from soc_estimation.models.ann import AnnModel
from soc_estimation.models.freeze import Predictor
from soc_estimation.models.lstm import LstmModel, lstm_setup

SINGLE_ROW_REPEATS = 200


def parameters(model: object) -> int:
    if isinstance(model, AnnModel | LstmModel):
        weights = sum(int(p.numel()) for p in model.net.parameters())
        return weights + 2 * len(model.x_mean) + 2
    steps = dict(getattr(model, "named_steps", {}))
    scaler = steps.get("scale")
    count = 2 * int(np.size(scaler.mean_)) if scaler is not None else 0
    reg = steps.get("svr") or steps.get("reg")
    if reg is None:
        raise TypeError(f"cannot count the parameters of {type(model).__name__}")
    if hasattr(reg, "support_vectors_"):
        return count + int(
            reg.support_vectors_.size + reg.dual_coef_.size + np.size(reg.intercept_)
        )
    return count + int(np.size(reg.coef_) + np.size(reg.intercept_))


def model_size(name: str, entry: dict, model: object, root: Path) -> dict:
    steps = dict(getattr(model, "named_steps", {}))
    svr = steps.get("svr")
    return {
        "estimator": name,
        "kind": entry["kind"],
        "parameters": parameters(model),
        "support_vectors": int(svr.support_vectors_.shape[0]) if svr is not None else 0,
        "file_bytes": (root / entry["folder"] / entry["file"]).stat().st_size,
    }


def _median_time(call: Callable[[], object], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        times.append(time.perf_counter() - started)
    return float(np.median(times))


def inference_timing(
    estimators: Mapping[str, Sequence[tuple[int | None, Predictor, dict]]],
    rows: pd.DataFrame,
    repeats: int = 5,
) -> pd.DataFrame:
    """One row per estimator: input building, batch prediction and single-row latency."""
    lstm_setup()  # one thread, as every prediction of the test stage
    out = []
    n = len(rows)
    for name, models in estimators.items():
        _, model, entry = models[0]
        feature_s = _median_time(lambda e=entry: infer.inputs_for(e, rows), repeats)
        x = infer.inputs_for(entry, rows)
        bounds = infer.cycle_bounds(rows)

        def batch(m=model, x=x, bounds=bounds) -> None:
            for a, z in bounds:
                m.predict(x[a:z])

        batch_s = _median_time(batch, repeats)
        one = x[:1]
        single_s = _median_time(
            lambda m=model, one=one: m.predict(one),
            SINGLE_ROW_REPEATS,
        )
        out.append(
            {
                "estimator": name,
                "rows": n,
                "feature_us_per_row": 1e6 * feature_s / n,
                "batch_us_per_row": 1e6 * batch_s / n,
                "single_row_ms": 1e3 * single_s,
                "threads": 1,
            }
        )
    return pd.DataFrame(out)
