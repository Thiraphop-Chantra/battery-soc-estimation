"""Frozen models for S3 (decision D36): saved files plus an entry that can verify them.

``save`` writes a scikit-learn model with joblib or an ``AnnModel`` or ``LstmModel`` (S3) with
``torch.save`` and returns an entry with the file's SHA-256, a SHA-256 of the fitted parameters
themselves (so a refit can be compared with the frozen model whatever the file format), the
input spec, the input scaling fitted on the training pool and the hyperparameters. ``load``
refuses a file whose either hash differs from the entry. A scikit-learn model is written without
pickle's memo (``_dump``), so the same model gives the same file in any run, fitted or loaded
from a cache.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import torch
from joblib.numpy_pickle import NumpyPickler

from soc_estimation.models.ann import AnnModel
from soc_estimation.models.features import FeatureSpec
from soc_estimation.models.lstm import LstmModel


class Predictor(Protocol):
    def predict(self, x: np.ndarray) -> np.ndarray: ...


class Spec(Protocol):
    """Any input spec that describes itself (``FeatureSpec``, S3's ``GridSpec``)."""

    def as_dict(self) -> dict: ...


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(model: object, path: Path) -> None:
    """joblib's file format with pickle's memo switched off, so the bytes follow the values.

    The memo writes an object once and refers back to it whenever the very same object comes
    again, so the bytes followed object identity: names or dtypes that were one object in a
    freshly fitted model were separate (equal) objects in the same model loaded from the cache,
    and a resumed run wrote other files than the run that fitted it (found 2026-10-25). With the
    memo off every value is written in full. ``joblib.load`` reads the file as usual; models
    must not refer to themselves (scikit-learn estimators do not).
    """
    with open(path, "wb") as f:
        pickler = NumpyPickler(f)
        pickler.fast = True
        pickler.dump(model)


def _fitted_attributes(obj: object, prefix: str, out: list[tuple[str, object]]) -> None:
    steps = getattr(obj, "steps", None)
    if steps is not None:
        for name, step in steps:
            _fitted_attributes(step, f"{prefix}{name}.", out)
        return
    inner = getattr(obj, "regressor_", None)
    if inner is not None:
        _fitted_attributes(inner, f"{prefix}regressor.", out)
    for name in sorted(vars(obj)):
        if name.endswith("_") and not name.startswith("_") and name != "regressor_":
            out.append((prefix + name, getattr(obj, name)))


def param_sha(model: object) -> str:
    h = hashlib.sha256()
    if isinstance(model, AnnModel | LstmModel):
        state = model.state()
        items = [(k, v) for k, v in state["weights"].items()]
        items += [(k, state[k]) for k in ("x_mean", "x_std", "y_mean", "y_std")]
    else:
        items = []
        _fitted_attributes(model, "", items)
    for name, value in items:
        h.update(name.encode())
        if isinstance(value, torch.Tensor):
            h.update(value.detach().cpu().numpy().tobytes())
        elif isinstance(value, (np.ndarray, np.generic, int, float, bool)):
            h.update(np.ascontiguousarray(np.asarray(value)).tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def scaling(model: object) -> dict:
    """Mean and scale of the inputs (and of the target for the ANN and the LSTM, whose input
    scaling is per signal) fitted on the pool."""
    if isinstance(model, AnnModel | LstmModel):
        return {
            "mean": np.asarray(model.x_mean, dtype=float).tolist(),
            "scale": np.asarray(model.x_std, dtype=float).tolist(),
            "target_mean": float(model.y_mean),
            "target_scale": float(model.y_std),
        }
    scaler = getattr(model, "named_steps", {}).get("scale")
    if scaler is None:
        return {}
    return {
        "mean": np.asarray(scaler.mean_, dtype=float).tolist(),
        "scale": np.asarray(scaler.scale_, dtype=float).tolist(),
    }


def save(model: object, path: Path, spec: FeatureSpec | Spec, params: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, AnnModel | LstmModel):
        torch.save(model.state(), path)
        kind = "ann" if isinstance(model, AnnModel) else "lstm"
    else:
        _dump(model, path)
        kind = "sklearn"
    return {
        "file": path.name,
        "kind": kind,
        "file_sha256": _file_sha(path),
        "param_sha256": param_sha(model),
        "features": spec.as_dict(),
        "scaler": scaling(model),
        "params": params,
    }


def load(entry: dict, folder: Path) -> Predictor:
    path = Path(folder) / entry["file"]
    if _file_sha(path) != entry["file_sha256"]:
        raise ValueError(f"{path}: file hash differs from the frozen entry")
    if entry["kind"] == "ann":
        model: Predictor = AnnModel.from_state(torch.load(path, weights_only=False))
    elif entry["kind"] == "lstm":
        model = LstmModel.from_state(torch.load(path, weights_only=False))
    else:
        model = joblib.load(path)
    if param_sha(model) != entry["param_sha256"]:
        raise ValueError(f"{path}: parameter hash differs from the frozen entry")
    return model
