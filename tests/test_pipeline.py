"""soc-pipeline data: one command from data/raw to processed tables, split and statistics."""

import json

import pytest
from conftest import raw_present

from soc_estimation import paths, pipeline
from soc_estimation.data.tables import FILES
from soc_estimation.paths import Layout

needs_raw = pytest.mark.skipif(not raw_present(), reason="raw .mat files not present")


def _expected_hashes() -> dict[str, str]:
    lines = paths.RAW_HASHES.read_text().splitlines()
    return {line.split()[1].rsplit("/", 1)[-1]: line.split()[0] for line in lines if line.strip()}


@needs_raw
def test_pipeline_writes_expected_files(tmp_path, capsys):
    assert pipeline.main(["data", "--out", str(tmp_path), "--no-figures"]) == 0
    layout = Layout(tmp_path)
    assert sorted(p.name for p in layout.processed.iterdir()) == sorted(FILES.values())
    split_files = {p.name for p in layout.results_split.iterdir()}
    assert {"split_cycles.csv", "split_schemes.csv", "split_spec.json"} <= split_files
    summary = json.loads((layout.results_data / "summary.json").read_text())
    assert summary["rows"]["window_total"] == 92_881
    assert summary["provenance"]["raw_sha256"] == _expected_hashes()
    assert "numpy" in summary["provenance"]["tools"]
    assert not layout.figures.exists()
    printed = capsys.readouterr().out
    assert "92,881" in printed and "21,190" in printed


@needs_raw
def test_rerun_is_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pipeline.run_data(paths.DATA_RAW, a, figures=False)
    pipeline.run_data(paths.DATA_RAW, b, figures=False)
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert len(files) > 20
    for f in files:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


@needs_raw
def test_raw_hash_mismatch_is_reported(tmp_path):
    expected = tmp_path / "raw.sha256"
    expected.write_text("aaa  data/raw/B0005.mat\n")
    found = pipeline.check_raw({"B0005.mat": "bbb", "B0006.mat": "ccc"}, expected)
    assert found == [
        "B0005.mat: SHA-256 differs from raw.sha256",
        "B0006.mat: not listed in raw.sha256",
    ]
    assert pipeline.check_raw(_expected_hashes()) == []
