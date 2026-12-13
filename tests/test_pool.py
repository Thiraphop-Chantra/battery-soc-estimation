"""Training-pool rows of a scheme: only its training cycles are ever read (decision D21, D22)."""

import numpy as np
import pandas as pd
import pytest
from conftest import raw_present

from soc_estimation import paths
from soc_estimation.data.split import load_split
from soc_estimation.models.data import load_pool

needs_processed = pytest.mark.skipif(
    not (paths.DATA_PROCESSED / "discharge_rows.parquet").exists() or not raw_present(),
    reason="data/processed not built",
)


def expected_keys(scheme: str) -> set[tuple[str, int]]:
    """The scheme's training cycles, read straight from split_schemes.csv."""
    table = pd.read_csv(paths.RESULTS / "split" / "split_schemes.csv")
    sel = table[(table["scheme"] == scheme) & (table["role"] == "train")]
    return set(zip(sel["battery"].astype(str), sel["cycle"].astype(int), strict=True))


@needs_processed
@pytest.mark.parametrize(
    ("scheme", "cells", "cycles"),
    [("main", 2, 88), ("temporal", 2, 55), ("cross_B0005", 1, 88), ("cross_B0007", 1, 88)],
)
def test_pool_holds_exactly_the_schemes_training_cycles(scheme, cells, cycles):
    pool = load_pool(load_split(), scheme)
    found = set(zip(pool.rows["battery"], pool.rows["cycle"].astype(int), strict=True))
    assert found == expected_keys(scheme)
    assert len(found) == cells * cycles


@needs_processed
def test_main_pool_has_the_pool_rows_of_the_split_summary():
    pool = load_pool(load_split(), "main")
    assert len(pool.rows) == 50_156  # results/data/summary.json -> split.window_rows.pool


def synthetic_root(tmp_path, keys_with_rows: dict[tuple[str, int], float]):
    """A project root whose rows file holds one row per given (battery, cycle)."""
    rows = pd.DataFrame(
        [
            {
                "battery": b,
                "cycle": c,
                "sample": 0,
                "time_s": 0.0,
                "voltage_v": v,
                "current_a": -2.0,
                "temperature_c": 24.0,
                "soc": 0.5,
                "soc_prev": 0.5,
                "in_window": True,
            }
            for (b, c), v in keys_with_rows.items()
        ]
    )
    out = tmp_path / "data" / "processed"
    out.mkdir(parents=True)
    rows.to_parquet(out / "discharge_rows.parquet", index=False)
    return tmp_path


@needs_processed
def test_rows_of_test_and_buffer_cycles_never_reach_the_pool(tmp_path):
    split = load_split()
    pool_keys = expected_keys("main")
    every = {
        (b, int(c)) for b, c in zip(split.cycles["battery"], split.cycles["cycle"], strict=True)
    }
    values = {k: (4.0 if k in pool_keys else np.nan) for k in every}  # test and buffer poisoned
    pool = load_pool(split, "main", root=synthetic_root(tmp_path, values))
    assert set(zip(pool.rows["battery"], pool.rows["cycle"].astype(int), strict=True)) == pool_keys
    assert np.isfinite(pool.rows["voltage_v"].to_numpy(dtype=float)).all()


@needs_processed
def test_a_rows_file_missing_a_training_cycle_is_refused(tmp_path):
    keys = sorted(expected_keys("main"))
    values = {k: 4.0 for k in keys[1:]}
    with pytest.raises(ValueError, match="missing"):
        load_pool(load_split(), "main", root=synthetic_root(tmp_path, values))


@needs_processed
def test_every_main_pool_row_is_validated_by_exactly_one_fold():
    pool = load_pool(load_split(), "main")
    counts = np.zeros(len(pool.rows), dtype=int)
    for train, val in pool.fold_masks():
        assert not (train & val).any()
        counts += val
    assert (counts == 1).all()


@needs_processed
def test_out_of_fold_frame_carries_fold_stage_and_stratum():
    pool = load_pool(load_split(), "main")
    base = pool.oof_frame()
    first = base[(base["battery"] == "B0005") & (base["cycle"] == 1)].iloc[0]
    assert (first["stage"], first["stratum"], first["fold"]) == ("L1", "c0", 0)
    assert first["soc_true"] == pytest.approx(100 * pool.rows["soc"].iloc[0])
    assert len(base) == len(pool.rows)
    temporal = load_pool(load_split(), "temporal").oof_frame()
    assert set(temporal["cycle"]) == set(range(85, 96))  # the forward fold only


@needs_processed
def test_pool_cycle_facts_cover_only_training_cycles():
    from soc_estimation.models.data import load_pool_cycles

    facts = load_pool_cycles(load_split(), "main", columns=("gap_before_h",))
    found = set(zip(facts["battery"], facts["cycle"].astype(int), strict=True))
    assert found == expected_keys("main")
    assert list(facts.columns) == ["battery", "cycle", "gap_before_h"]
