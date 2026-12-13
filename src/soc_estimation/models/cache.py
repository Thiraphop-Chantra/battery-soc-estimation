"""Resume cache for the long S2 run.

A finished job (a window screen, a search, a final fit, an ablation, the cost study) is stored
under ``scratch/s2-cache`` with a key: the SHA-256 of the source modules the job uses (plus the
split and table code every job depends on), the versions of the numerical libraries, the
job's settings (the budget without the worker count, which changes no result) and its input
arrays (features, targets and fold masks). With ``resume`` a stored result is reused only when
its key matches; any change in that code, a library, the settings or the data recomputes the
job, while a change elsewhere (the run step, the evaluation, the figures) does not. Without
``resume`` every job is computed again and stored. Files are written atomically, so a run
stopped mid-write leaves no entry behind.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

import joblib
import numpy as np

T = TypeVar("T")
PKG = Path(__file__).resolve().parents[1]
ALWAYS = ("data/split.py", "data/tables.py")
LIBRARIES = ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "torch", "optuna")


def code_sha(modules: Sequence[str], root: Path = PKG) -> str:
    """SHA-256 of ``models/<module>.py`` for each listed module and of the always-used files."""
    h = hashlib.sha256()
    for rel in sorted({*(f"models/{m}.py" for m in modules), *ALWAYS}):
        path = root / rel
        h.update(rel.encode())
        h.update(path.read_bytes() if path.exists() else b"<missing>")
    return h.hexdigest()


def versions() -> dict[str, str]:
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def job_key(settings: object, arrays: Sequence[np.ndarray], modules: Sequence[str]) -> str:
    h = hashlib.sha256(code_sha(modules).encode())
    h.update(json.dumps(versions(), sort_keys=True).encode())
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Cache:
    def __init__(self, folder: Path, resume: bool) -> None:
        self.folder = folder
        self.resume = resume

    def get(
        self,
        name: str,
        settings: object,
        arrays: Sequence[np.ndarray],
        compute: Callable[[], T],
        modules: Sequence[str],
    ) -> T:
        key = job_key(settings, arrays, modules)
        path = self.folder / f"{name}.joblib"
        stamp = self.folder / f"{name}.key"
        if self.resume and path.exists() and stamp.exists() and stamp.read_text() == key:
            return joblib.load(path)
        value = compute()
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp.unlink(missing_ok=True)
        tmp = path.with_suffix(".joblib.tmp")
        joblib.dump(value, tmp)
        os.replace(tmp, path)
        tmp_stamp = stamp.with_suffix(".key.tmp")
        tmp_stamp.write_text(key)
        os.replace(tmp_stamp, stamp)
        return value
