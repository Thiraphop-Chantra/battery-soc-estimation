"""The S3 test stage: test rows only, a seal before any score, every model on every row."""

import numpy as np
import pandas as pd
import pytest
from test_pool import synthetic_root

from soc_estimation import paths
from soc_estimation.data.split import load_split
from soc_estimation.evaluation.predictions import BASE_COLUMNS
from soc_estimation.testset import rows as test_rows

needs_processed = pytest.mark.skipif(
    not (paths.DATA_PROCESSED / "discharge_rows.parquet").exists(),
    reason="data/processed not built",
)


def scheme_test_keys(scheme: str) -> set[tuple[str, int]]:
    """The scheme's test cycles, read straight from split_schemes.csv."""
    table = pd.read_csv(paths.RESULTS / "split" / "split_schemes.csv")
    sel = table[(table["scheme"] == scheme) & (table["role"] == "test")]
    return set(zip(sel["battery"].astype(str), sel["cycle"].astype(int), strict=True))


def every_key(split) -> set[tuple[str, int]]:
    return {
        (b, int(c)) for b, c in zip(split.cycles["battery"], split.cycles["cycle"], strict=True)
    }


@pytest.mark.parametrize(
    ("scheme", "n_keys"), [("main", 80), ("temporal", 40), ("cross_B0005", 80), ("cross_B0007", 80)]
)
def test_held_out_rows_are_exactly_the_schemes_test_cycles(tmp_path, scheme, n_keys):
    split = load_split()
    wanted = scheme_test_keys(scheme)
    values = {k: (4.0 if k in wanted else np.nan) for k in every_key(split)}  # others poisoned
    held = test_rows.load_test(split, scheme, root=synthetic_root(tmp_path, values))
    found = set(zip(held.rows["battery"], held.rows["cycle"].astype(int), strict=True))
    assert found == wanted and len(found) == n_keys
    assert np.isfinite(held.rows["voltage_v"].to_numpy(dtype=float)).all()


def test_a_rows_file_missing_a_test_cycle_is_refused(tmp_path):
    split = load_split()
    keys = sorted(scheme_test_keys("main"))
    values = {k: 4.0 for k in keys[1:]}
    with pytest.raises(ValueError, match="missing"):
        test_rows.load_test(split, "main", root=synthetic_root(tmp_path, values))


def test_the_base_frame_names_the_test_block_as_stage_and_stratum(tmp_path):
    split = load_split()
    values = {k: 4.0 for k in scheme_test_keys("temporal")}
    held = test_rows.load_test(split, "temporal", root=synthetic_root(tmp_path, values))
    base = held.base_frame()
    assert list(base.columns) == list(BASE_COLUMNS)
    first = base.loc[(base["battery"] == "B0005") & (base["cycle"] == 101)].iloc[0]
    assert (first["stage"], first["stratum"], first["fold"], first["scheme"]) == (
        "T3",
        "T3",
        -1,
        "temporal",
    )
    assert first["soc_true"] == pytest.approx(50.0)  # synthetic rows carry soc = 0.5
    assert set(base["stratum"]) == {"T3", "T4"}


def test_held_out_facts_are_the_test_cycles_only(tmp_path):
    split = load_split()
    wanted = scheme_test_keys("main")
    facts = pd.DataFrame(
        [
            {"battery": b, "cycle": c, "soh": 0.9 if (b, c) in wanted else np.nan}
            for b, c in sorted(every_key(split))
        ]
    )
    out = tmp_path / "data" / "processed"
    out.mkdir(parents=True)
    facts.to_parquet(out / "discharge_cycles.parquet", index=False)
    got = test_rows.held_out_facts(split, "main", tmp_path, columns=("soh",))
    assert set(zip(got["battery"], got["cycle"].astype(int), strict=True)) == wanted
    assert np.isfinite(got["soh"].to_numpy(dtype=float)).all()  # no other cycle came through


# --- the seal ----------------------------------------------------------------------------------

from soc_estimation.paths import Layout  # noqa: E402
from soc_estimation.testset import seal  # noqa: E402


@pytest.fixture
def sealed(tmp_path):
    """A root holding a minimal registry (the seal hashes bytes and reads the primary model)."""
    for rel in seal.REGISTRY:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '{"primary": "grid/LSTM"}\n' if rel.endswith("primary.json") else f"{rel}\n"
        )
    return Layout(tmp_path)


def test_the_seal_refuses_an_incomplete_registry(sealed):
    (sealed.results_models / "test_plan.json").unlink()
    with pytest.raises(seal.SealError, match="incomplete"):
        seal.open_or_check(sealed)
    assert not (sealed.results_test / seal.OPENING).exists()


def test_the_opening_is_recorded_once_and_a_rerun_of_the_same_registry_passes(sealed):
    first = seal.open_or_check(sealed)
    assert first["status"] == "opened" and first["primary"] == "grid/LSTM"
    stored = (sealed.results_test / seal.OPENING).read_bytes()
    assert seal.open_or_check(sealed)["status"] == "rerun"
    assert (sealed.results_test / seal.OPENING).read_bytes() == stored


def test_a_changed_registry_needs_a_fix_note(sealed):
    seal.open_or_check(sealed)
    (sealed.results_models / "frozen_s3.json").write_text("retrained\n")
    with pytest.raises(seal.SealError, match="--fix"):
        seal.open_or_check(sealed)
    fixed = seal.open_or_check(sealed, fix_note="bug: wrong scaler")
    assert fixed["status"] == "fixed" and fixed["fixes"][0]["note"] == "bug: wrong scaler"
    assert seal.open_or_check(sealed)["status"] == "rerun"


METRIC_FILES = ("metrics.csv", "metrics_by_group.csv", "paired_differences.csv")


def _results(folder, rmse: float, estimators=("grid/LSTM",)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    n = len(estimators)
    frame = pd.DataFrame(
        {
            "scheme": ["main"] * n,
            "estimator": list(estimators),
            "rmse": [rmse] * n,
            "mae": [rmse / 2] * n,
        }
    )
    for name in METRIC_FILES:
        frame.to_csv(folder / name, index=False)


def test_changed_results_need_a_fix_note_and_a_fix_keeps_before_and_after(sealed, tmp_path):
    _results(sealed.results_test, 0.50)
    fresh = tmp_path / "fresh"
    _results(fresh, 0.55)
    with pytest.raises(seal.SealError, match="differ"):
        seal.guard_outputs(sealed, fresh, None, ("scheme", "estimator"))
    assert (sealed.root / "scratch" / "test-diagnosis" / "metrics.csv").exists()
    seal.guard_outputs(sealed, fresh, "bug: clip", ("scheme", "estimator"))
    fixes = pd.read_csv(sealed.results_test / seal.FIXES)
    assert fixes.loc[0, "rmse_before"] == 0.50 and fixes.loc[0, "rmse_after"] == 0.55
    assert fixes.loc[0, "note"] == "bug: clip"


def test_a_changed_seed_table_needs_a_fix_note_and_the_fix_names_the_file(sealed, tmp_path):
    _results(sealed.results_test, 0.50)
    (sealed.results_test / "seed_metrics.csv").write_text("seed,rmse\n1,0.50\n")
    fresh = tmp_path / "fresh"
    _results(fresh, 0.50)
    (fresh / "seed_metrics.csv").write_text("seed,rmse\n1,0.52\n")
    with pytest.raises(seal.SealError, match="seed_metrics.csv"):
        seal.guard_outputs(sealed, fresh, None, ("scheme", "estimator"))
    seal.guard_outputs(sealed, fresh, "bug: seed loading", ("scheme", "estimator"))
    fixes = pd.read_csv(sealed.results_test / seal.FIXES)
    assert set(fixes["changed_files"]) == {"seed_metrics.csv"}


def test_a_fix_keeps_estimators_that_appear_or_disappear(sealed, tmp_path):
    _results(sealed.results_test, 0.50, estimators=("grid/LSTM", "hist/SVR"))
    fresh = tmp_path / "fresh"
    _results(fresh, 0.60, estimators=("grid/LSTM", "grid/ANN"))
    seal.guard_outputs(sealed, fresh, "bug: estimator list", ("scheme", "estimator"))
    fixes = pd.read_csv(sealed.results_test / seal.FIXES).set_index("estimator")
    assert set(fixes.index) == {"grid/LSTM", "hist/SVR", "grid/ANN"}
    assert np.isnan(fixes.loc["hist/SVR", "rmse_after"])
    assert np.isnan(fixes.loc["grid/ANN", "rmse_before"])


def test_inference_times_are_not_compared(sealed, tmp_path):
    _results(sealed.results_test, 0.50)
    (sealed.results_test / "inference_timing.csv").write_text("estimator,us\nx,1.0\n")
    fresh = tmp_path / "fresh"
    _results(fresh, 0.50)
    (fresh / "inference_timing.csv").write_text("estimator,us\nx,1.7\n")
    seal.guard_outputs(sealed, fresh, None, ("scheme", "estimator"))
    assert not (sealed.results_test / seal.FIXES).exists()


def test_identical_results_and_a_first_opening_pass_the_guard(sealed, tmp_path):
    fresh = tmp_path / "fresh"
    _results(fresh, 0.50)
    seal.guard_outputs(sealed, fresh, None, ("scheme", "estimator"))  # nothing stored yet
    _results(sealed.results_test, 0.50)
    seal.guard_outputs(sealed, fresh, None, ("scheme", "estimator"))
    assert not (sealed.results_test / seal.FIXES).exists()


def test_an_uncommitted_registry_is_refused_at_the_git_top_level(sealed, monkeypatch):
    assert seal.uncommitted(sealed) == []  # a temporary root is not a git top level
    monkeypatch.setattr(seal, "uncommitted", lambda layout: ["results/models/primary.json"])
    with pytest.raises(seal.SealError, match="commit"):
        seal.open_or_check(sealed)


def _git(root, *args):
    import subprocess

    who = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *who, "-C", str(root), *args], check=True, capture_output=True)


def test_the_commit_check_reads_a_real_repository(sealed, tmp_path):
    import subprocess

    git_dir = tmp_path.parent / f"{tmp_path.name}-gitdir"
    subprocess.run(
        ["git", "init", "-q", "--separate-git-dir", str(git_dir), str(sealed.root)],
        check=True,
        capture_output=True,
    )
    assert set(seal.uncommitted(sealed)) == set(seal.REGISTRY)  # nothing tracked yet
    _git(sealed.root, "add", *seal.REGISTRY)
    assert set(seal.uncommitted(sealed)) == set(seal.REGISTRY)  # staged, not committed
    _git(sealed.root, "commit", "-q", "-m", "registry")
    assert seal.uncommitted(sealed) == []
    (sealed.results_models / "primary.json").write_text('{"primary": "hist/SVR"}\n')
    assert seal.uncommitted(sealed) == ["results/models/primary.json"]


def test_the_commit_check_fails_closed_when_git_cannot_run(sealed, monkeypatch):
    (sealed.root / ".git").mkdir()
    monkeypatch.setattr(seal, "_git_top", lambda root: None)
    with pytest.raises(seal.SealError, match="git"):
        seal.uncommitted(sealed)


# --- the stage on a decoy root ------------------------------------------------------------------

import json  # noqa: E402
import shutil  # noqa: E402

from conftest import stage_outputs  # noqa: E402

from soc_estimation import pipeline  # noqa: E402
from soc_estimation.testset import decoy  # noqa: E402

STAGE = ["test", "--no-figures", "--no-workbook"]


@pytest.fixture(scope="module")
def tested(decoy_tested):
    return decoy_tested


def test_decoy_sources_come_from_the_split_and_are_training_cycles():
    split = load_split()
    sources = decoy.decoy_sources(split)
    blocks = split.spec["test_blocks"].values()
    assert set(sources) == {c for a, b in blocks for c in range(a, b + 1)}
    pool = split.cycles.loc[split.cycles["main_role"] == "pool", "cycle"].astype(int)
    assert set(sources.values()) <= set(pool)
    assert (sources[17], sources[26], sources[59], sources[143]) == (1, 10, 43, 127)


def test_make_decoy_refuses_the_project_root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="project"):
        decoy.make_decoy(tmp_path)


@needs_processed
def test_decoy_root_holds_no_real_test_row(decoy_root):
    split = load_split(decoy_root)
    assert decoy.is_decoy(Layout(decoy_root))
    rows = pd.read_parquet(decoy_root / "data/processed/discharge_rows.parquet")
    real = pd.read_parquet(paths.DATA_PROCESSED / "discharge_rows.parquet")
    for (battery, cycle), source in (
        ((b, c), s) for b in split.spec["batteries"] for c, s in decoy.decoy_sources(split).items()
    ):
        got = rows.loc[((rows["battery"] == battery) & (rows["cycle"] == cycle)).to_numpy()]
        want = real.loc[((real["battery"] == battery) & (real["cycle"] == source)).to_numpy()]
        assert len(got) == len(want) > 0, (battery, cycle)
        np.testing.assert_array_equal(
            got["voltage_v"].to_numpy(dtype=float), want["voltage_v"].to_numpy(dtype=float)
        )


def _stop_before_rows(monkeypatch):
    from soc_estimation.testset import run as test_run

    def stopped(*args, **kwargs):
        raise RuntimeError("stopped before any test row was read")

    monkeypatch.setattr(test_run.rows, "load_test", stopped)
    return test_run


@needs_processed
def test_a_root_with_real_test_rows_is_refused_before_the_projects_opening(
    quick_root_s3, tmp_path, monkeypatch
):
    test_run = _stop_before_rows(monkeypatch)
    root = tmp_path / "real"
    shutil.copytree(quick_root_s3, root)
    project = tmp_path / "project"
    monkeypatch.setattr(paths, "ROOT", project)
    with pytest.raises(seal.SealError, match="decoy"):
        test_run.run_test(root, figures=False, workbook=False)
    assert not (root / "results/test/opening.json").exists()
    (project / "results/test").mkdir(parents=True)
    (project / "results/test/opening.json").write_text("{}\n")  # the project's opening
    with pytest.raises(RuntimeError, match="stopped"):
        test_run.run_test(root, figures=False, workbook=False)


def _budgets(root, name: str) -> None:
    for file in ("frozen.json", "frozen_s3.json"):
        path = root / "results/models" / file
        registry = json.loads(path.read_text())
        if isinstance(registry["budget"], dict):
            registry["budget"]["name"] = name
        else:
            registry["budget"] = name
        path.write_text(json.dumps(registry, indent=2) + "\n")


@needs_processed
def test_the_project_root_needs_full_budgets_and_an_explicit_first_opening(
    decoy_root, tmp_path, monkeypatch
):
    test_run = _stop_before_rows(monkeypatch)
    root = tmp_path / "project"
    shutil.copytree(decoy_root, root)
    shutil.rmtree(root / "results/test", ignore_errors=True)  # decoy_tested opens decoy_root
    monkeypatch.setattr(paths, "ROOT", root)
    with pytest.raises(seal.SealError, match="full"):  # quick registries
        test_run.run_test(root, open_first=True, figures=False, workbook=False)
    _budgets(root, "full")
    with pytest.raises(seal.SealError, match="--open"):
        test_run.run_test(root, figures=False, workbook=False)
    assert not (root / "results/test/opening.json").exists()
    with pytest.raises(RuntimeError, match="stopped"):
        test_run.run_test(root, open_first=True, figures=False, workbook=False)
    assert (root / "results/test/opening.json").exists()


@needs_processed
def test_test_metrics_carry_test_notes_not_validation_ones(tested):
    notes = json.loads((tested / "results/test/metrics.json").read_text())
    text = json.dumps(notes)
    assert "validation fold" not in text and "T3" in text and "T4" in text


@needs_processed
def test_every_estimator_predicts_every_test_row_of_its_scheme(tested):
    plan = json.loads((tested / "results/models/test_plan.json").read_text())
    rows = pd.read_parquet(tested / "data/processed/discharge_rows.parquet")
    window = rows.loc[rows["in_window"].to_numpy(dtype=bool)]
    for scheme, cycles in (("main", 40), ("temporal", 20)):
        pred = pd.read_parquet(tested / f"results/test/pred_{scheme}.parquet")
        wanted = window[window["cycle"].isin(sorted(set(pred["cycle"])))]
        assert pred["cycle"].nunique() == cycles and len(pred) == len(wanted)
        for name in plan["estimators"][scheme]:
            assert np.isfinite(pred[name].to_numpy(dtype=float)).all(), name
        assert {"grid/LSTM_seed0", "grid/ANN_seed2", "hist/ANN_seed0"} <= set(pred.columns)
    assert set(pd.read_parquet(tested / "results/test/pred_temporal.parquet")["block"]) == {
        "T3",
        "T4",
    }


@needs_processed
def test_test_intervals_follow_the_frozen_config(tested):
    m = pd.read_csv(tested / "results/test/metrics.csv")
    main = m[(m["scheme"] == "main") & (m["estimator"] == "grid/LSTM")].iloc[0]
    temporal = m[(m["scheme"] == "temporal") & (m["estimator"] == "grid/LSTM")].iloc[0]
    assert np.isfinite(main["rmse_lo"]) and main["n_chunks"] == 4
    assert np.isnan(temporal["rmse_lo"]) and temporal["n_chunks"] == 2
    groups = pd.read_csv(tested / "results/test/metrics_by_group.csv")
    stage = groups.loc[((groups["scheme"] == "main") & (groups["grouping"] == "stage")).to_numpy()]
    assert set(stage["group"]) == {"T1", "T2", "T3", "T4"}
    assert bool(np.isnan(stage["rmse_lo"].to_numpy(dtype=float)).all())


@needs_processed
def test_cost_tables_cover_every_estimator(tested):
    plan = json.loads((tested / "results/models/test_plan.json").read_text())
    sizes = pd.read_csv(tested / "results/test/model_size.csv")
    for scheme, names in plan["estimators"].items():
        models = [n for n in names if n != "cc_prev"]
        got = sizes[sizes["scheme"] == scheme].set_index("estimator")
        assert set(models) <= set(got.index)
        assert (got.loc[models, "parameters"] > 0).all() and (
            got.loc[models, "file_bytes"] > 0
        ).all()
    timing = pd.read_csv(tested / "results/test/inference_timing.csv")
    assert set(plan["estimators"]["main"]) - {"cc_prev"} <= set(timing["estimator"])
    assert bool((timing[["batch_us_per_row", "single_row_ms"]].to_numpy() > 0).all())


@needs_processed
def test_a_rerun_with_the_same_registry_is_byte_identical(tested, tmp_path):
    again = tmp_path / "again"
    shutil.copytree(tested, again)
    assert pipeline.main([*STAGE, "--out", str(again)]) == 0
    a, b = stage_outputs(tested), stage_outputs(again)
    assert len(a) == 13 and sorted(a) == sorted(b)
    assert [k for k in a if a[k] != b[k]] == []


@needs_processed
def test_results_depend_only_on_test_rows_and_frozen_models(tested, tmp_path):
    poisoned = tmp_path / "poisoned"
    shutil.copytree(tested, poisoned)
    for rel in ("results/test",):
        shutil.rmtree(poisoned / rel)
    path = poisoned / "data/processed/discharge_rows.parquet"
    rows = pd.read_parquet(path)
    other = ~rows["cycle"].isin(list(decoy.decoy_sources(load_split(poisoned)))).to_numpy()
    for col in ("voltage_v", "current_a", "temperature_c", "soc", "soc_prev", "time_s"):
        rows.loc[other, col] = np.nan
    rows.to_parquet(path, index=False)
    assert pipeline.main([*STAGE, "--out", str(poisoned)]) == 0
    a, b = stage_outputs(tested), stage_outputs(poisoned)
    assert sorted(a) == sorted(b) and [k for k in a if a[k] != b[k]] == []


@needs_processed
def test_a_changed_registry_needs_a_fix_note_end_to_end(tested, tmp_path):
    fixed = tmp_path / "fixed"
    shutil.copytree(tested, fixed)
    plan = fixed / "results/models/test_plan.json"
    plan.write_text(plan.read_text().replace('"primary"', '"primary" ', 1))
    with pytest.raises(seal.SealError, match="--fix"):
        pipeline.main([*STAGE, "--out", str(fixed)])
    assert pipeline.main([*STAGE, "--out", str(fixed), "--fix", "test: plan reformatted"]) == 0
    opening = json.loads((fixed / "results/test/opening.json").read_text())
    assert opening["fixes"][0]["note"] == "test: plan reformatted"


@needs_processed
def test_the_opening_is_written_before_anything_is_computed(quick_root_s3, tmp_path, monkeypatch):
    from soc_estimation.testset import run as test_run

    root = tmp_path / "early"
    shutil.copytree(quick_root_s3, root)
    decoy.make_decoy(root)

    def broken(*args, **kwargs):
        raise RuntimeError("stopped before any prediction")

    monkeypatch.setattr(test_run.rows, "load_test", broken)
    with pytest.raises(RuntimeError, match="stopped"):
        test_run.run_test(root, figures=False, workbook=False)
    assert (root / "results/test/opening.json").exists()
    assert not (root / "results/test/metrics.csv").exists()
