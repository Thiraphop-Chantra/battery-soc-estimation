"""Inputs and predictions of frozen estimators on rows a caller has already read (S3).

``inputs_for`` rebuilds an estimator's inputs from the spec in its frozen entry: S2's tabular
``FeatureSpec`` or S3's ``GridSpec`` (sequence or flat). ``predict_by_cycle`` predicts one cycle
at a time on one intra-op thread: float32 products round differently with the number of rows
in a batch, so predicting each cycle in its own batch makes a cycle's predictions the same
whatever other cycles are passed with it (the test stage and the new-file command then agree
to the bit). ``load_estimators`` loads every frozen estimator of a scheme, S2's and S3's, with
every seed, each checked against its file and parameter hashes.

Nothing here reads rows from disk: the test stage (``testset``) and the new-file command load
them, which keeps this module inside the rule that ``models/`` never reads test rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation import paths
from soc_estimation.models import freeze
from soc_estimation.models.features import FeatureSpec, tabular_features
from soc_estimation.models.lstm import lstm_setup
from soc_estimation.models.sequence import GridSpec, grid_inputs

Spec = FeatureSpec | GridSpec


def spec_of(entry: dict) -> Spec:
    f = entry["features"]
    if f["name"] == "grid":
        return GridSpec(
            window_s=float(f["window_s"]),
            step=float(f["step"]),
            signals=tuple(f["signals"]),
            layout=str(f["layout"]),
        )
    return FeatureSpec(
        name=str(f["name"]),
        window_s=float(f["window_s"]),
        signals=tuple(f["signals"]),
        charge=bool(f["charge"]),
        current=bool(f["current"]),
    )


def inputs_for(entry: dict, rows: pd.DataFrame) -> np.ndarray:
    """The estimator's inputs for every row (rows sorted by battery, cycle and sample)."""
    spec = spec_of(entry)
    if isinstance(spec, GridSpec):
        return grid_inputs(rows, spec)
    return tabular_features(rows, spec).to_numpy(dtype=float)


def cycle_bounds(rows: pd.DataFrame) -> list[tuple[int, int]]:
    """Start and end positions of each cell-cycle; its rows must be contiguous."""
    b = rows["battery"].astype(str).to_numpy()
    c = rows["cycle"].to_numpy(dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (c[1:] != c[:-1])])
    if len(starts) != len(set(zip(b, c, strict=True))):
        raise ValueError("rows of a cycle must be contiguous")
    ends = np.r_[starts[1:], len(rows)]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def predict_by_cycle(model: freeze.Predictor, entry: dict, rows: pd.DataFrame) -> np.ndarray:
    """Raw predictions (% SOC) in the rows' order, each cycle predicted in its own batch."""
    lstm_setup()
    x = inputs_for(entry, rows)
    out = np.empty(len(rows))
    for a, z in cycle_bounds(rows):
        out[a:z] = np.asarray(model.predict(x[a:z]), dtype=float)
    return out


def frozen_entries(layout: paths.Layout, scheme: str) -> dict[str, dict]:
    """Every frozen entry of a scheme: S2's ``frozen.json``, then S3's ``frozen_s3.json``."""
    out: dict[str, dict] = {}
    for name in ("frozen.json", "frozen_s3.json"):
        registry = json.loads((layout.results_models / name).read_text())
        out.update(registry["schemes"][scheme]["estimators"])
    return out


def load_estimators(
    layout: paths.Layout, scheme: str
) -> dict[str, list[tuple[int | None, freeze.Predictor, dict]]]:
    """{estimator: [(seed, model, entry), ...]} with the primary model first; hashes checked."""
    out: dict[str, list[tuple[int | None, freeze.Predictor, dict]]] = {}
    for name, entry in frozen_entries(layout, scheme).items():
        models = [(entry["params"].get("seed"), freeze.load(entry, _folder(layout, entry)), entry)]
        for seed_entry in entry.get("seeds", []):
            seed = seed_entry["params"]["seed"]
            if seed != models[0][0]:
                models.append(
                    (seed, freeze.load(seed_entry, _folder(layout, seed_entry)), seed_entry)
                )
        out[name] = models
    return out


def _folder(layout: paths.Layout, entry: dict) -> Path:
    return layout.root / entry["folder"]
