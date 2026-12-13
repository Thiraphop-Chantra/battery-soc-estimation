"""Predictions of several estimators on one shared set of rows (S2 out of fold, S3 test).

A ``PredictionSet`` holds the row keys, the columns the breakdowns need, the true SOC in % SOC
and two columns per estimator: the prediction clipped to the physical range [0, 100] %, which
every metric scores, and the raw value (``<name>__raw``). Building one refuses duplicate keys,
missing values, predictions that do not cover exactly the same rows, (when ``allowed`` is given)
rows from cycles outside the allowed set, and (when ``labels`` is given) an estimator whose own
copy of the true SOC differs from the row table, so a comparison can only ever be made on one
shared set of rows from the cycles the caller is entitled to.

Predictions passed as a Series indexed by (battery, cycle, sample) are matched by key; a plain
array is matched by position and must come from the base frame's own row order. Estimators
built elsewhere (the S3 LSTM) should pass keyed Series together with their labels.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEY_COLUMNS = ("battery", "cycle", "sample")
BASE_COLUMNS = (*KEY_COLUMNS, "scheme", "fold", "stage", "stratum", "since_load_s", "soc_true")
RAW = "__raw"
LOW, HIGH = 0.0, 100.0  # % SOC
LABEL_TOL = 1e-9  # % SOC


def _aligned(values: object, index: pd.MultiIndex, name: str) -> np.ndarray:
    """Predictions in the order of ``index``: a keyed Series is matched by key, else by position."""
    if isinstance(values, pd.Series) and isinstance(values.index, pd.MultiIndex):
        if not values.index.is_unique or set(values.index.tolist()) != set(index.tolist()):
            raise ValueError(f"{name}: predictions do not cover the same rows as the others")
        return values.reindex(index).to_numpy(dtype=float)
    out = np.asarray(values, dtype=float).ravel()
    if len(out) != len(index):
        raise ValueError(f"{name}: {len(out)} predictions for {len(index)} rows")
    return out


@dataclass(frozen=True)
class PredictionSet:
    frame: pd.DataFrame
    estimators: tuple[str, ...]

    @classmethod
    def build(
        cls,
        base: pd.DataFrame,
        predictions: Mapping[str, object],
        allowed: Iterable[tuple[str, int]] | None = None,
        labels: Mapping[str, object] | None = None,
    ) -> PredictionSet:
        """Rows of ``base`` (``BASE_COLUMNS``) with one clipped and one raw column per estimator."""
        missing = [c for c in BASE_COLUMNS if c not in base.columns]
        if missing:
            raise ValueError(f"base rows lack the columns {missing}")
        frame = base.loc[:, list(BASE_COLUMNS)].reset_index(drop=True).copy()
        if frame.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError("duplicate row keys (battery, cycle, sample)")
        if not np.isfinite(frame["soc_true"].to_numpy(dtype=float)).all():
            raise ValueError("true SOC is not finite on every row")
        if allowed is not None:
            permitted = {(str(b), int(c)) for b, c in allowed}
            present = set(
                zip(frame["battery"].astype(str), frame["cycle"].astype(int), strict=True)
            )
            outside = sorted(present - permitted)
            if outside:
                raise ValueError(f"rows outside the allowed cycles: {outside[:5]}")
        index = pd.MultiIndex.from_frame(frame.loc[:, list(KEY_COLUMNS)])
        truth = frame["soc_true"].to_numpy(dtype=float)
        for name, values in (labels or {}).items():
            given = _aligned(values, index, f"{name} labels")
            if not np.allclose(given, truth, rtol=0.0, atol=LABEL_TOL):
                worst = float(np.max(np.abs(given - truth)))
                raise ValueError(f"{name}: its label differs from the row table by up to {worst:g}")
        names = []
        for name, values in predictions.items():
            raw = _aligned(values, index, name)
            if not np.isfinite(raw).all():
                raise ValueError(f"{name}: predictions are not finite on every row")
            frame[name] = np.clip(raw, LOW, HIGH)
            frame[name + RAW] = raw
            names.append(name)
        return cls(frame, tuple(names))

    @property
    def truth(self) -> np.ndarray:
        return self.frame["soc_true"].to_numpy(dtype=float)

    def scored(self, name: str) -> np.ndarray:
        """The clipped predictions every metric uses."""
        return self.frame[name].to_numpy(dtype=float)

    def raw(self, name: str) -> np.ndarray:
        return self.frame[name + RAW].to_numpy(dtype=float)

    def errors(self, name: str) -> np.ndarray:
        """Scored prediction minus the true SOC, in % SOC."""
        return self.scored(name) - self.truth

    def clip_rate(self, name: str) -> float:
        return float(np.mean(self.scored(name) != self.raw(name)))
