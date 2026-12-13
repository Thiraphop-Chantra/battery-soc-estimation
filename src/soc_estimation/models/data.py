"""Training-pool rows of one scheme, read so that no other row ever leaves the file.

``load_pool`` asks Parquet for the scheme's training cells and cycles only (``role == "train"``
in ``split_schemes.csv``) and only in-window rows, then checks that it received exactly those
cell-cycles. Test, buffer and other-scheme rows are filtered out inside the reader and never
become part of a DataFrame. S2 code reads rows only through this function.

``Pool.fold_masks`` gives each fold's training and validation rows; ``Pool.oof_frame`` gives
the rows the scheme's folds validate, with the columns a ``PredictionSet`` needs: the fold that
validates each row, its life stage (L1-L4), its stratum (validation chunk c0-c7) and the time
since load-on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation import paths
from soc_estimation.data.split import Fold, Key, Split, cv_folds, scheme_rows
from soc_estimation.data.tables import FILES
from soc_estimation.models.features import since_load

ROW_COLUMNS = (
    "battery",
    "cycle",
    "sample",
    "time_s",
    "voltage_v",
    "current_a",
    "temperature_c",
    "soc",
    "soc_prev",
)


def train_keys(split: Split, scheme: str) -> frozenset[Key]:
    roles = scheme_rows(split, scheme)
    sel = roles.loc[roles["role"].to_numpy() == "train"]
    return frozenset(zip(sel["battery"].astype(str), sel["cycle"].astype(int), strict=True))


@dataclass(frozen=True)
class Pool:
    scheme: str
    rows: pd.DataFrame  # in-window training rows, sorted by battery, cycle and sample
    keys: frozenset[Key]
    folds: tuple[Fold, ...]
    cycles: pd.DataFrame  # one row per training cell-cycle: stage and chunk

    def _key_index(self) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays(
            [self.rows["battery"].astype(str), self.rows["cycle"].astype(int)]
        )

    def fold_masks(self) -> list[tuple[np.ndarray, np.ndarray]]:
        index = self._key_index()
        return [
            (
                np.asarray(index.isin(sorted(f.train)), dtype=bool),
                np.asarray(index.isin(sorted(f.val)), dtype=bool),
            )
            for f in self.folds
        ]

    def validation_fold(self) -> np.ndarray:
        """Index of the fold that validates each row, -1 where no fold does."""
        out = np.full(len(self.rows), -1, dtype=np.int64)
        for i, (_, val) in enumerate(self.fold_masks()):
            out[val] = i
        return out

    def oof_frame(self) -> pd.DataFrame:
        """The validated rows with the columns of ``PredictionSet``'s base frame."""
        fold = self.validation_fold()
        info = self.cycles.set_index(["battery", "cycle"])
        index = self._key_index()
        stage = info["stage"].reindex(index).to_numpy()
        chunk = info["chunk"].reindex(index).to_numpy()
        base = pd.DataFrame(
            {
                "battery": self.rows["battery"].astype(str).to_numpy(),
                "cycle": self.rows["cycle"].to_numpy(dtype=np.int64),
                "sample": self.rows["sample"].to_numpy(dtype=np.int64),
                "scheme": self.scheme,
                "fold": fold,
                "stage": [f"L{int(s)}" for s in stage],
                "stratum": [f"c{int(c)}" for c in chunk],
                "since_load_s": since_load(self.rows),
                "soc_true": 100.0 * self.rows["soc"].to_numpy(dtype=float),
            }
        )
        return base.loc[fold >= 0].reset_index(drop=True)


def load_pool(split: Split, scheme: str, root: Path = paths.ROOT) -> Pool:
    """In-window rows of ``scheme``'s training cycles, and nothing else."""
    keys = train_keys(split, scheme)
    cells = sorted({b for b, _ in keys})
    numbers = sorted({c for _, c in keys})
    if len(keys) != len(cells) * len(numbers):
        raise ValueError(f"{scheme}: the training cycles differ between cells")
    path = paths.Layout(Path(root)).processed / FILES["rows"]
    rows = pd.read_parquet(
        path,
        columns=list(ROW_COLUMNS),
        filters=[("battery", "in", cells), ("cycle", "in", numbers), ("in_window", "==", True)],
    )
    found = set(zip(rows["battery"].astype(str), rows["cycle"].astype(int), strict=True))
    if found != keys:
        missing, extra = sorted(keys - found), sorted(found - keys)
        raise ValueError(f"{scheme} pool: missing {missing[:5]}, unexpected {extra[:5]}")
    rows = rows.sort_values(by=["battery", "cycle", "sample"], ignore_index=True)
    info = split.cycles.loc[:, ["battery", "cycle", "stage", "chunk"]]
    pairs = pd.MultiIndex.from_arrays([info["battery"].astype(str), info["cycle"].astype(int)])
    cycles = info.loc[np.asarray(pairs.isin(sorted(keys)), dtype=bool)].reset_index(drop=True)
    return Pool(scheme, rows, keys, tuple(cv_folds(split, scheme)), cycles)


def load_pool_cycles(
    split: Split, scheme: str, root: Path = paths.ROOT, columns: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Per-cycle facts (``columns`` of the cycles table) of the scheme's training cycles only."""
    keys = train_keys(split, scheme)
    cells = sorted({b for b, _ in keys})
    numbers = sorted({c for _, c in keys})
    path = paths.Layout(Path(root)).processed / FILES["cycles"]
    facts = pd.read_parquet(
        path,
        columns=["battery", "cycle", *columns],
        filters=[("battery", "in", cells), ("cycle", "in", numbers)],
    )
    found = set(zip(facts["battery"].astype(str), facts["cycle"].astype(int), strict=True))
    if found != keys:
        raise ValueError(f"{scheme} cycles: missing {sorted(keys - found)[:5]}")
    return facts.sort_values(by=["battery", "cycle"], ignore_index=True)
