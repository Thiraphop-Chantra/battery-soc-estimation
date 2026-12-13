"""Train/validation/test split (D19-D22): layout, distances, folds, schemes and the shared files."""

import itertools

import numpy as np
import pandas as pd
import pytest

from soc_estimation.data.split import (
    SCHEMES,
    build_split,
    cv_folds,
    load_split,
    scheme_rows,
    write_split,
)
from soc_estimation.paths import Layout

T_BLOCKS = {"T1": range(17, 27), "T2": range(59, 69), "T3": range(101, 111), "T4": range(143, 153)}
TEST = set(itertools.chain(*T_BLOCKS.values()))
BUFFERS = set().union(
    *(
        range(a, b + 1)
        for a, b in [
            (12, 16),
            (27, 31),
            (54, 58),
            (69, 73),
            (96, 100),
            (111, 115),
            (138, 142),
            (153, 157),
        ]
    )
)
POOL = set(range(1, 169)) - TEST - BUFFERS
CELLS = ("B0005", "B0007")


def cycles_table(n=168, cells=CELLS, shift=None):
    start = pd.date_range("2008-04-02 15:25", periods=n, freq="5h")
    frames = []
    for cell in cells:
        s = start.to_series().reset_index(drop=True)
        if shift and cell == cells[-1]:
            s[shift] += pd.Timedelta(minutes=10)
        frames.append(pd.DataFrame({"battery": cell, "cycle": np.arange(1, n + 1), "start": s}))
    out = pd.concat(frames, ignore_index=True)
    out["aligned"] = out.groupby("cycle").start.transform(lambda x: x.max() == x.min())
    out["valid"] = True
    return out


@pytest.fixture(scope="module")
def split():
    return build_split(cycles_table())


def role_sets(split, scheme):
    rows = scheme_rows(split, scheme)
    return {r: set(zip(g.battery, g.cycle, strict=True)) for r, g in rows.groupby("role")}


def test_main_layout(split):
    c = split.cycles[split.cycles.battery == "B0005"].set_index("cycle")
    assert set(c.index[c.main_role == "test"]) == TEST
    assert set(c.index[c.main_role == "buffer"]) == BUFFERS
    assert set(c.index[c.main_role == "pool"]) == POOL and len(POOL) == 88
    for name, block in T_BLOCKS.items():
        assert set(c.index[c.test_block == name]) == set(block)
    stage_of_block = c[c.main_role == "test"].groupby("test_block").stage.unique()
    assert {k: v.tolist() for k, v in stage_of_block.items()} == {
        "T1": [1],
        "T2": [2],
        "T3": [3],
        "T4": [4],
    }
    assert c.stage.value_counts().sort_index().tolist() == [42, 42, 42, 42]


def test_both_cells_share_the_main_roles(split):
    wide = split.cycles.pivot(index="cycle", columns="battery", values="main_role")
    assert (wide["B0005"] == wide["B0007"]).all()


def _min_distance(a, b):
    return min(abs(x[1] - y[1]) for x in a for y in b)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_training_is_at_least_six_cycles_from_test(split, scheme):
    roles = role_sets(split, scheme)
    assert _min_distance(roles["train"], roles["test"]) >= 6


def test_main_folds(split):
    folds = cv_folds(split, "main")
    assert len(folds) == 4
    chunks = split.cycles[split.cycles.battery == "B0005"].dropna(subset=["chunk"])
    chunk_of = dict(zip(chunks.cycle, chunks.chunk.astype(int), strict=True))
    validated = []
    for f, fold in enumerate(folds):
        val_chunks = {chunk_of[c] for _, c in fold.val}
        assert val_chunks == {f, f + 4}
        assert _min_distance(fold.train, fold.val) >= 6
        assert not (fold.train & fold.val) and not (fold.train & fold.purge)
        validated += sorted(fold.val)
        assert {b for b, _ in fold.train} == set(CELLS)
    assert sorted(validated) == sorted((b, c) for b in CELLS for c in POOL)
    per_cell = [len({c for b, c in fold.train if b == "B0005"}) for fold in folds]
    assert per_cell == [61, 56, 56, 61]


def test_main_fold_purges(split):
    purged = [sorted({c for _, c in f.purge}) for f in cv_folds(split, "main")]
    assert purged == [
        list(range(80, 85)),
        list(range(43, 48)) + list(range(127, 132)),
        list(range(38, 43)) + list(range(122, 127)),
        list(range(85, 90)),
    ]


def test_temporal_scheme(split):
    roles = role_sets(split, "temporal")
    train = {c for _, c in roles["train"]}
    assert len(train) == 55 and max(train) == 95
    assert {c for _, c in roles["test"]} == set(T_BLOCKS["T3"]) | set(T_BLOCKS["T4"])
    (fold,) = cv_folds(split, "temporal")
    assert {c for _, c in fold.val} == set(range(85, 96))
    tune = {c for _, c in fold.train}
    assert len(tune) == 39 and max(tune) == 79
    assert {c for _, c in fold.purge} == set(range(80, 85))


@pytest.mark.parametrize(
    ("scheme", "source", "target"),
    [("cross_B0005", "B0005", "B0007"), ("cross_B0007", "B0007", "B0005")],
)
def test_cross_cell_schemes(split, scheme, source, target):
    roles = role_sets(split, scheme)
    assert roles["train"] == {(source, c) for c in POOL}
    assert roles["test"] == {(b, c) for b in CELLS for c in TEST}
    assert {(target, c) for c in POOL} <= roles["unused"]
    for fold in cv_folds(split, scheme):
        assert {b for b, _ in fold.train | fold.val | fold.purge} == {source}


def test_no_test_cycle_is_trained_or_tuned_on_anywhere(split):
    test = {(b, c) for b in CELLS for c in TEST}
    for scheme in SCHEMES:
        assert not (role_sets(split, scheme)["train"] & test)
        for fold in cv_folds(split, scheme):
            assert not ((fold.train | fold.val) & test)


def test_one_role_per_scheme_cell_and_cycle(split):
    rows = split.schemes
    assert not rows.duplicated(["scheme", "battery", "cycle"]).any()
    assert len(rows) == len(SCHEMES) * len(CELLS) * 168
    assert set(rows.role) <= {"train", "test", "buffer", "unused"}


def test_build_is_deterministic():
    a, b = build_split(cycles_table()), build_split(cycles_table())
    pd.testing.assert_frame_equal(a.cycles, b.cycles)
    pd.testing.assert_frame_equal(a.schemes, b.schemes)
    assert a.spec == b.spec


def test_unaligned_cells_are_rejected():
    with pytest.raises(ValueError, match="aligned"):
        build_split(cycles_table(shift=40))


def test_cells_with_different_cycle_counts_are_rejected():
    uneven = cycles_table()
    uneven = uneven.loc[~((uneven.battery == "B0007") & (uneven.cycle == 168)).to_numpy()]
    with pytest.raises(ValueError, match="same cycle numbers"):
        build_split(uneven)


def test_written_split_reads_back_and_detects_edits(split, tmp_path):
    layout = Layout(tmp_path)
    write_split(split, layout)
    back = load_split(tmp_path)
    pd.testing.assert_frame_equal(back.cycles, split.cycles)
    pd.testing.assert_frame_equal(back.schemes, split.schemes)
    path = layout.results_split / "split_schemes.csv"
    path.write_text(path.read_text().replace(",test", ",train", 1))
    with pytest.raises(ValueError, match="changed"):
        load_split(tmp_path)


def test_every_window_row_of_the_real_data_has_a_role(real_tables):
    s = build_split(real_tables.cycles)
    rows = real_tables.rows[real_tables.rows.in_window][["battery", "cycle"]]
    for scheme in SCHEMES:
        joined = rows.merge(scheme_rows(s, scheme), on=["battery", "cycle"], how="left")
        assert joined.role.notna().all() and len(joined) == len(rows)
    main = rows.merge(s.cycles, on=["battery", "cycle"])
    assert main.main_role.value_counts().to_dict() == {
        "pool": 50_156,
        "buffer": 21_535,
        "test": 21_190,
    }
