"""Train/validation/test split by whole cycles, shared by every later session (D19-D22).

The unit is the discharge number k, and every cell's cycle k always gets the same role: the
two cells ran together, so their cycle k shares the rest history and the capacity residuals
of the two cells correlate at 0.94 cycle by cycle.

Main layout (``main_role``):
- the cycle sequence is cut into four life stages (quarters, L1-L4);
- one 10-cycle test block is centred in each stage (T1-T4);
- 5 buffer cycles on each side of every test block are never used, so every test cycle is
  at least 6 cycles from any training cycle (the cycle-to-cycle similarity levels off there);
- the remaining cycles form the training pool. Each run of pool cycles inside one stage is
  a chunk, and fold f of the 4-fold CV validates the chunks whose index is f modulo 4.
  Pool cycles within 5 of a validation cycle are purged from that fold's training set.

Schemes (all score the same test rows, so the test set is used once in S3):
- ``main``: train on the pool of both cells, test T1-T4.
- ``temporal``: train on pool cycles up to the first chunk of L3, test T3 and T4; tuned by
  forward validation on that chunk with earlier pool cycles (minus the purge) as training.
- ``cross_<cell>``: train on that cell's pool only, test T1-T4 of every cell; the same cell is
  the equal-data control, the other cell is the transfer test.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soc_estimation import paths

N_STAGES = 4
BLOCK = 10
BUFFER = 5
N_FOLDS = 4
SCHEMES = ("main", "temporal", "cross_B0005", "cross_B0007")  # for the B0005/B0007 data

QUESTIONS = {
    "main": "How accurate is SOC on unseen cycles of the cells the model was trained on, per "
    "cell and per life stage?",
    "temporal": "How much accuracy is lost when the cell ages beyond the cycles seen in "
    "training (T3 near, T4 far)?",
    "cross": "Does a model trained on one cell carry over to a cell it never saw? The same "
    "cell's test rows are the equal-data control.",
}

CYCLE_DTYPES = {
    "battery": "str",
    "cycle": "int64",
    "stage": "int64",
    "main_role": "str",
    "test_block": "str",
    "chunk": "Int64",
    "fold": "Int64",
}
SCHEME_DTYPES = {"scheme": "str", "battery": "str", "cycle": "int64", "role": "str"}
FILES = ("split_cycles.csv", "split_schemes.csv", "split_spec.json")

Key = tuple[str, int]


@dataclass(frozen=True)
class Fold:
    name: str
    train: frozenset[Key]
    val: frozenset[Key]
    purge: frozenset[Key]


@dataclass(frozen=True)
class Split:
    cycles: pd.DataFrame  # one row per cell and cycle: stage, main_role, test_block, chunk, fold
    schemes: pd.DataFrame  # one row per scheme, cell and cycle: role in the final fit
    spec: dict


FINAL_ROLE = {"pool": "train", "test": "test", "buffer": "buffer"}


def _where(df: pd.DataFrame, mask) -> pd.DataFrame:
    """Rows where ``mask`` is true; a missing comparison (NA) counts as false."""
    if isinstance(mask, pd.Series):
        mask = mask.to_numpy(dtype=bool, na_value=False)
    return df.loc[np.asarray(mask, dtype=bool)]


def _values(column: object) -> list:
    """Sorted distinct non-missing values as plain Python scalars."""
    values = pd.Series(column).dropna().unique()
    return sorted(v.item() if hasattr(v, "item") else v for v in values)


def _ranges(values) -> list[list[int]]:
    """Sorted integers as [first, last] runs."""
    out: list[list[int]] = []
    for v in sorted(int(x) for x in values):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def _layout(n: int) -> pd.DataFrame:
    """Stage, main role, test block, chunk and fold of cycles 1..n (same for every cell)."""
    numbers = np.arange(1, n + 1)
    stage = np.zeros(n, dtype=int)
    test_block: list[str | None] = [None] * n
    for s, part in enumerate(np.array_split(numbers, N_STAGES), start=1):
        stage[part - 1] = s
        first = int(part[0]) + (len(part) - BLOCK) // 2
        for c in range(first, first + BLOCK):
            test_block[c - 1] = f"T{s}"
    is_test = np.array([b is not None for b in test_block])
    test_cycles = numbers[is_test]
    near = np.array([np.abs(test_cycles - c).min() <= BUFFER for c in numbers])
    role = np.where(is_test, "test", np.where(near, "buffer", "pool"))
    chunk: list[int | None] = [None] * n
    current = -1
    for i, c in enumerate(numbers):
        if role[i] != "pool":
            continue
        new = i == 0 or role[i - 1] != "pool" or stage[i - 1] != stage[i]
        current += int(new)
        chunk[c - 1] = current
    return pd.DataFrame(
        {
            "cycle": numbers,
            "stage": stage,
            "main_role": role,
            "test_block": test_block,
            "chunk": pd.array(chunk, dtype="Int64"),
            "fold": pd.array([None if k is None else k % N_FOLDS for k in chunk], dtype="Int64"),
        }
    )


def _check_cells(cycles: pd.DataFrame) -> tuple[list[str], int]:
    cells = sorted(cycles["battery"].unique().tolist())
    numbers = {b: sorted(g["cycle"].astype(int).tolist()) for b, g in cycles.groupby("battery")}
    first = numbers[cells[0]]
    if any(v != first for v in numbers.values()):
        raise ValueError("cells do not have the same cycle numbers; cycles cannot be paired")
    n = len(first)
    if first != list(range(1, n + 1)):
        raise ValueError("cycle numbers must run 1..n without gaps")
    if "aligned" in cycles and not np.asarray(cycles["aligned"], dtype=bool).all():
        bad = sorted(cycles.loc[~cycles["aligned"].astype(bool), "cycle"].unique().tolist())
        raise ValueError(f"cells are not aligned in time at cycles {bad[:10]}; cannot pair them")
    return cells, n


def _scheme_names(cells: list[str]) -> list[str]:
    return ["main", "temporal", *[f"cross_{b}" for b in cells]]


def _temporal_chunks(layout: pd.DataFrame) -> tuple[int, list[int]]:
    """The forward-validation chunk (first pool chunk of stage 3) and the chunks before it."""
    pool = _where(layout, layout["main_role"] == "pool")
    val = int(pool.loc[pool["stage"] == 3, "chunk"].min())
    return val, list(range(val))


def _roles(layout: pd.DataFrame, cells: list[str], scheme: str) -> pd.DataFrame:
    frames = []
    val_chunk, _ = _temporal_chunks(layout)
    for b in cells:
        role = pd.Series([FINAL_ROLE[r] for r in layout["main_role"]], index=layout.index)
        if scheme == "temporal":
            late_pool = (layout["main_role"] == "pool") & (layout["chunk"] > val_chunk)
            early_test = (layout["main_role"] == "test") & layout["test_block"].isin(["T1", "T2"])
            role = role.mask(late_pool.fillna(False) | early_test, "unused")
        elif scheme.startswith("cross_") and b != scheme.removeprefix("cross_"):
            role = role.mask(layout["main_role"] == "pool", "unused")
        frames.append(
            pd.DataFrame({"scheme": scheme, "battery": b, "cycle": layout["cycle"], "role": role})
        )
    return pd.concat(frames, ignore_index=True)


def _folds_from(layout: pd.DataFrame, cells: list[str], scheme: str) -> list[Fold]:
    pool = _where(layout, layout["main_role"] == "pool")
    pool_cycles = pool["cycle"].to_numpy()
    if scheme == "temporal":
        val_chunk, earlier = _temporal_chunks(layout)
        groups = [("forward", pool.loc[pool["chunk"] == val_chunk, "cycle"].to_numpy())]
        candidates = pool.loc[pool["chunk"].isin(earlier), "cycle"].to_numpy()
    else:
        groups = [
            (f"F{f}", pool.loc[pool["fold"] == f, "cycle"].to_numpy()) for f in range(N_FOLDS)
        ]
        candidates = pool_cycles
    use = cells if not scheme.startswith("cross_") else [scheme.removeprefix("cross_")]
    folds = []
    for name, val in groups:
        rest = np.setdiff1d(candidates, val)
        near = np.array([np.abs(val - c).min() <= BUFFER for c in rest], dtype=bool)
        purge, train = rest[near], rest[~near]

        def keys(xs) -> frozenset[Key]:
            return frozenset((b, int(c)) for b in use for c in xs)

        folds.append(Fold(f"{scheme}/{name}", keys(train), keys(val), keys(purge)))
    return folds


def _csv(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def _spec(layout: pd.DataFrame, cells: list[str], texts: dict[str, str]) -> dict:
    stages = {
        f"L{k}": _ranges(_where(layout, layout["stage"] == k)["cycle"])[0]
        for k in _values(layout["stage"])
    }
    blocks = {
        k: _ranges(_where(layout, layout["test_block"] == k)["cycle"])[0]
        for k in _values(layout["test_block"])
    }
    chunks = {
        f"c{k}": _ranges(_where(layout, layout["chunk"] == k)["cycle"])[0]
        for k in _values(layout["chunk"])
    }
    schemes = {}
    for scheme in _scheme_names(cells):
        source = [scheme.removeprefix("cross_")] if scheme.startswith("cross_") else cells[:1]
        roles = _roles(layout, source, scheme)
        folds = _folds_from(layout, cells, scheme)
        kind = "cross" if scheme.startswith("cross_") else scheme
        schemes[scheme] = {
            "question": QUESTIONS[kind],
            "train_cells": [scheme.removeprefix("cross_")] if kind == "cross" else cells,
            "final_train_cycles": _ranges(roles.loc[roles["role"] == "train", "cycle"]),
            "test_cycles": _ranges(roles.loc[roles["role"] == "test", "cycle"]),
            "folds": [
                {
                    "name": f.name,
                    "val": _ranges({c for _, c in f.val}),
                    "purge": _ranges({c for _, c in f.purge}),
                    "train": _ranges({c for _, c in f.train}),
                }
                for f in folds
            ],
        }
    return {
        "version": 1,
        "unit": "discharge number, the same role for every cell",
        "rule": {"stages": N_STAGES, "block": BLOCK, "buffer": BUFFER, "folds": N_FOLDS},
        "n_cycles": int(np.asarray(layout["cycle"]).max()),
        "batteries": cells,
        "stages": stages,
        "test_blocks": blocks,
        "buffers": _ranges(layout.loc[layout["main_role"] == "buffer", "cycle"]),
        "chunks": chunks,
        "schemes": schemes,
        "files": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()},
    }


def build_split(cycles: pd.DataFrame) -> Split:
    """The split of the cycle table (needs battery, cycle and, if present, aligned)."""
    cells, n = _check_cells(cycles)
    layout = _layout(n)
    per_cell = pd.concat([layout.assign(battery=b) for b in cells], ignore_index=True)
    per_cell = per_cell.reindex(columns=list(CYCLE_DTYPES)).astype(CYCLE_DTYPES)
    schemes = pd.concat([_roles(layout, cells, s) for s in _scheme_names(cells)], ignore_index=True)
    schemes = schemes.astype(SCHEME_DTYPES)
    texts = {FILES[0]: _csv(per_cell), FILES[1]: _csv(schemes)}
    return Split(per_cell, schemes, _spec(layout, cells, texts))


def cv_folds(split: Split, scheme: str) -> list[Fold]:
    """Tuning folds of a scheme: 4 purged folds (main, cross_*) or one forward fold (temporal)."""
    layout = _where(split.cycles, split.cycles["battery"] == split.spec["batteries"][0])
    layout = layout.drop(columns="battery").reset_index(drop=True)
    return _folds_from(layout, list(split.spec["batteries"]), scheme)


def scheme_rows(split: Split, scheme: str) -> pd.DataFrame:
    """Role of every cell and cycle in the final fit of ``scheme``."""
    rows = _where(split.schemes, split.schemes["scheme"] == scheme)
    if rows.empty:
        raise KeyError(f"unknown scheme {scheme!r}; known: {sorted(split.spec['schemes'])}")
    return rows.reset_index(drop=True)


def write_split(split: Split, layout: paths.Layout) -> list[Path]:
    out_dir = layout.results_split
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = {FILES[0]: _csv(split.cycles), FILES[1]: _csv(split.schemes)}
    written = []
    for name, text in texts.items():
        (out_dir / name).write_text(text)
        written.append(out_dir / name)
    (out_dir / FILES[2]).write_text(json.dumps(split.spec, indent=2) + "\n")
    written.append(out_dir / FILES[2])
    return written


def load_split(root: Path = paths.ROOT) -> Split:
    """The shared split files; raises ValueError when a CSV no longer matches its hash."""
    out_dir = paths.Layout(Path(root)).results_split
    spec = json.loads((out_dir / FILES[2]).read_text())
    changed = [
        name
        for name in FILES[:2]
        if hashlib.sha256((out_dir / name).read_bytes()).hexdigest() != spec["files"][name]
    ]
    if changed:
        raise ValueError(f"split files changed since they were built: {changed}")
    cycles = pd.read_csv(out_dir / FILES[0]).astype(CYCLE_DTYPES)
    schemes = pd.read_csv(out_dir / FILES[1]).astype(SCHEME_DTYPES)
    return Split(cycles, schemes, spec)
