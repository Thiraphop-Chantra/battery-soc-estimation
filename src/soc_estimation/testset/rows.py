"""Test rows of one scheme, read so that no other row ever leaves the file (S3).

``load_test`` mirrors S2's ``models.data.load_pool``: it asks Parquet for the scheme's test cells
and cycles only (``role == "test"`` in ``split_schemes.csv``) and only in-window rows, then checks
that it received exactly those cell-cycles. Pool, buffer and other-scheme rows never become part
of a DataFrame. ``HeldOut.base_frame`` gives the rows with the columns a ``PredictionSet`` needs:
on the test set the life stage and the uncertainty chunk are both the test block (T1-T4), and no
fold validates a test row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation import paths
from soc_estimation.data.split import Key, Split, scheme_rows
from soc_estimation.data.tables import FILES
from soc_estimation.models.data import ROW_COLUMNS
from soc_estimation.models.features import since_load


def held_out_keys(split: Split, scheme: str) -> frozenset[Key]:
    roles = scheme_rows(split, scheme)
    sel = roles.loc[roles["role"].to_numpy() == "test"]
    return frozenset(zip(sel["battery"].astype(str), sel["cycle"].astype(int), strict=True))


@dataclass(frozen=True)
class HeldOut:
    scheme: str
    rows: pd.DataFrame  # in-window test rows, sorted by battery, cycle and sample
    keys: frozenset[Key]
    cycles: pd.DataFrame  # one row per test cell-cycle: its test block

    def blocks(self) -> np.ndarray:
        """The test block (T1-T4) of every row."""
        info = self.cycles.set_index(["battery", "cycle"])["test_block"]
        index = pd.MultiIndex.from_arrays(
            [self.rows["battery"].astype(str), self.rows["cycle"].astype(int)]
        )
        return info.reindex(index).astype(str).to_numpy()

    def base_frame(self) -> pd.DataFrame:
        """The rows with ``PredictionSet``'s base columns; stage and stratum are the test block."""
        block = self.blocks()
        return pd.DataFrame(
            {
                "battery": self.rows["battery"].astype(str).to_numpy(),
                "cycle": self.rows["cycle"].to_numpy(dtype=np.int64),
                "sample": self.rows["sample"].to_numpy(dtype=np.int64),
                "scheme": self.scheme,
                "fold": np.full(len(self.rows), -1, dtype=np.int64),
                "stage": block,
                "stratum": block,
                "since_load_s": since_load(self.rows),
                "soc_true": 100.0 * self.rows["soc"].to_numpy(dtype=float),
            }
        )


def load_test(split: Split, scheme: str, root: Path = paths.ROOT) -> HeldOut:
    """In-window rows of ``scheme``'s test cycles, and nothing else."""
    keys = held_out_keys(split, scheme)
    cells = sorted({b for b, _ in keys})
    numbers = sorted({c for _, c in keys})
    if len(keys) != len(cells) * len(numbers):
        raise ValueError(f"{scheme}: the test cycles differ between cells")
    path = paths.Layout(Path(root)).processed / FILES["rows"]
    rows = pd.read_parquet(
        path,
        columns=list(ROW_COLUMNS),
        filters=[("battery", "in", cells), ("cycle", "in", numbers), ("in_window", "==", True)],
    )
    found = set(zip(rows["battery"].astype(str), rows["cycle"].astype(int), strict=True))
    if found != keys:
        missing, extra = sorted(keys - found), sorted(found - keys)
        raise ValueError(f"{scheme} test rows: missing {missing[:5]}, unexpected {extra[:5]}")
    rows = rows.sort_values(by=["battery", "cycle", "sample"], ignore_index=True)
    info = split.cycles.loc[:, ["battery", "cycle", "test_block"]]
    pairs = pd.MultiIndex.from_arrays([info["battery"].astype(str), info["cycle"].astype(int)])
    cycles = info.loc[np.asarray(pairs.isin(sorted(keys)), dtype=bool)].reset_index(drop=True)
    return HeldOut(scheme, rows, keys, cycles)


def has_cycle_facts(root: Path) -> bool:
    """Whether ``root`` holds S1's processed cycle facts."""
    return (paths.Layout(Path(root)).processed / FILES["cycles"]).exists()


def held_out_facts(
    split: Split, scheme: str, root: Path = paths.ROOT, columns: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Per-cycle facts (``columns`` of the cycles table) of the scheme's test cycles only."""
    keys = held_out_keys(split, scheme)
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
        raise ValueError(f"{scheme} test cycles: missing {sorted(keys - found)[:5]}")
    return facts.sort_values(by=["battery", "cycle"], ignore_index=True)
