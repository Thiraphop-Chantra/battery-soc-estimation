"""Every test runs with the project environment (caches inside .cache/, TinyTeX on PATH)."""

import pytest

from soc_estimation import paths, toolenv

toolenv.bootstrap()

BATTERIES = ("B0005", "B0007")


def raw_present() -> bool:
    return all((paths.DATA_RAW / f"{b}.mat").exists() for b in BATTERIES)


@pytest.fixture(scope="session")
def real_discharges():
    """Cleaned discharge cycles of both cells, by battery (skips when data/raw is absent)."""
    if not raw_present():
        pytest.skip("raw .mat files not present")
    from soc_estimation.data.nasa_mat import read_mat
    from soc_estimation.data.quality import clean_cycle

    return {
        b: [clean_cycle(c) for c in read_mat(paths.DATA_RAW / f"{b}.mat") if c.kind == "discharge"]
        for b in BATTERIES
    }


@pytest.fixture(scope="session")
def real_tables():
    """Tables built from data/raw (skips when it is absent)."""
    if not raw_present():
        pytest.skip("raw .mat files not present")
    from soc_estimation.data.tables import build_tables

    return build_tables(paths.DATA_RAW)


@pytest.fixture(scope="session")
def real_split(real_tables):
    from soc_estimation.data.split import build_split

    return build_split(real_tables.cycles)


SPLIT_FILES = ("split_cycles.csv", "split_schemes.csv", "split_spec.json")


def processed_present() -> bool:
    return (paths.DATA_PROCESSED / "discharge_rows.parquet").exists()


def _copy_split(root):
    import shutil

    out = root / "results" / "split"
    out.mkdir(parents=True)
    for name in SPLIT_FILES:
        shutil.copy(paths.RESULTS / "split" / name, out / name)


@pytest.fixture(scope="session")
def quick_root_a(tmp_path_factory):
    """A quick S2 run (3 workers) on copies of the processed tables; figures drawn too."""
    import shutil

    from soc_estimation import pipeline

    if not processed_present():
        pytest.skip("data/processed not built")
    root = tmp_path_factory.mktemp("quick_a")
    _copy_split(root)
    out = root / "data" / "processed"
    out.mkdir(parents=True)
    for name in ("discharge_rows.parquet", "discharge_cycles.parquet"):
        shutil.copy(paths.DATA_PROCESSED / name, out / name)
    assert pipeline.main(["models", "--quick", "--out", str(root), "--workers", "3"]) == 0
    return root


S3_OUTPUTS = (
    "results/tuning/main/grid",
    "results/tuning/temporal/grid",
    "results/tuning/cross_B0005/grid",
    "results/tuning/cross_B0007/grid",
    "results/selection",
    "results/models/frozen_s3.json",
    "results/models/primary.json",
    "results/models/test_plan.json",
    "models/s3",
)


def s3_outputs(root) -> dict[str, bytes]:
    """Every S3 sequence-stage file under ``root`` except timing files, by relative path."""
    files = {}
    for rel in S3_OUTPUTS:
        path = root / rel
        found = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for p in found:
            if not p.name.endswith("_timing.csv"):
                files[str(p.relative_to(root))] = p.read_bytes()
    return files


@pytest.fixture(scope="session")
def quick_root_s3(quick_root_a, tmp_path_factory):
    """A quick S3 sequence run on a copy of the quick S2 root (two fold threads)."""
    import shutil

    from soc_estimation import pipeline

    root = tmp_path_factory.mktemp("quick_s3") / "root"
    shutil.copytree(quick_root_a, root)
    args = ["sequence", "--quick", "--no-figures", "--workers", "2", "--out", str(root)]
    assert pipeline.main(args) == 0
    return root


@pytest.fixture(scope="session")
def decoy_root(quick_root_s3, tmp_path_factory):
    """The quick S3 root with decoy test rows: no real test row exists in it."""
    import shutil

    from soc_estimation.testset.decoy import make_decoy

    root = tmp_path_factory.mktemp("decoy") / "root"
    shutil.copytree(quick_root_s3, root)
    make_decoy(root)
    return root


TEST_OUTPUTS = (
    "results/test/opening.json",
    "results/test/metrics.csv",
    "results/test/metrics_by_group.csv",
    "results/test/paired_differences.csv",
    "results/test/metrics.json",
    "results/test/seed_metrics.csv",
    "results/test/schemes.csv",
    "results/test/model_size.csv",
    "results/test/summary.json",
    "results/test/pred_main.parquet",
    "results/test/pred_temporal.parquet",
    "results/test/pred_cross_B0005.parquet",
    "results/test/pred_cross_B0007.parquet",
)


def stage_outputs(root) -> dict[str, bytes]:
    """The test stage's result files under ``root`` (inference timings left out)."""
    return {rel: (root / rel).read_bytes() for rel in TEST_OUTPUTS if (root / rel).exists()}


@pytest.fixture(scope="session")
def decoy_tested(decoy_root):
    """The decoy root after one run of the test stage (no figures, no workbook)."""
    from soc_estimation import pipeline

    assert pipeline.main(["test", "--no-figures", "--no-workbook", "--out", str(decoy_root)]) == 0
    return decoy_root
