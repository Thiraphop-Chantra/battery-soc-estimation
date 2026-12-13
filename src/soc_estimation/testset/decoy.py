"""Decoy test rows for development and the dress rehearsal (S3): no real test row in a copy.

``make_decoy`` replaces, in a copy of the project (never the project itself), the processed rows
and cycle facts of every test cycle with those of a training-pool cycle renumbered in its place:
each test block takes the first cycles of its life stage (T1 ← cycles 1-10, T2 ← 43-52, …), read
from the split. It leaves a marker, ``data/processed/decoy.json``. Until the project's test set
has been opened, the test stage scores a root other than the project only when it carries this
marker (``seal.check_root``), so a rehearsal with the real frozen models never scores a real test
row by mistake.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from soc_estimation import paths
from soc_estimation.data.split import Split, load_split
from soc_estimation.data.tables import FILES

MARKER = "decoy.json"


def decoy_sources(split: Split) -> dict[int, int]:
    """{test cycle: training-pool cycle standing in for it}, the same in every cell."""
    stages = list(split.spec["stages"].values())
    out: dict[int, int] = {}
    for first, last in split.spec["test_blocks"].values():
        start = next(int(a) for a, b in stages if int(a) <= int(first) <= int(b))
        for k, cycle in enumerate(range(int(first), int(last) + 1)):
            out[cycle] = start + k
    roles = split.cycles.loc[:, ["cycle", "main_role"]]
    pool = set(roles.loc[roles["main_role"] == "pool", "cycle"].astype(int))
    if not set(out.values()) <= pool:
        raise ValueError(
            f"decoy sources outside the training pool: {sorted(set(out.values()) - pool)}"
        )
    return out


def is_decoy(layout: paths.Layout) -> bool:
    return (layout.processed / MARKER).exists()


def make_decoy(root: Path) -> dict[int, int]:
    """Replace every test cycle's processed rows and facts under ``root``; returns the sources."""
    root = Path(root)
    if root.resolve() == Path(paths.ROOT).resolve():
        raise ValueError("decoy rows are written into a copy, never into the project")
    layout = paths.Layout(root)
    sources = decoy_sources(load_split(root))
    for name in (FILES["rows"], FILES["cycles"]):
        path = layout.processed / name
        table = pd.read_parquet(path)
        test = table["cycle"].isin(list(sources)).to_numpy()
        copies = [
            table.loc[table["cycle"] == source].assign(cycle=cycle)
            for cycle, source in sorted(sources.items())
        ]
        keys = ["battery", "cycle", "sample"] if "sample" in table.columns else ["battery", "cycle"]
        out = pd.concat([table.loc[~test], *copies], ignore_index=True)
        out.sort_values(by=keys, ignore_index=True).to_parquet(path, index=False)
    record = {
        "rule": "each test cycle holds the training-pool cycle given here, renumbered",
        "sources": {str(k): v for k, v in sorted(sources.items())},
    }
    (layout.processed / MARKER).write_text(json.dumps(record, indent=2) + "\n")
    return sources
