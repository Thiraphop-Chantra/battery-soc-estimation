"""Resume cache of the S2 run: what invalidates a stored job, and what does not."""

from dataclasses import replace

import numpy as np
import pytest

from soc_estimation.models import cache
from soc_estimation.models.budget import FULL, budget_settings


def fake_package(root):
    (root / "models").mkdir(parents=True)
    (root / "data").mkdir()
    for name in ("a", "b"):
        (root / "models" / f"{name}.py").write_text(f"X = '{name}'\n")
    (root / "data" / "split.py").write_text("S = 1\n")
    (root / "data" / "tables.py").write_text("T = 1\n")


def test_code_hash_follows_only_the_modules_a_job_uses(tmp_path):
    fake_package(tmp_path)
    base = cache.code_sha(("a",), root=tmp_path)
    (tmp_path / "models" / "b.py").write_text("X = 'changed'\n")
    assert cache.code_sha(("a",), root=tmp_path) == base
    (tmp_path / "models" / "a.py").write_text("X = 'changed'\n")
    changed = cache.code_sha(("a",), root=tmp_path)
    assert changed != base
    (tmp_path / "data" / "split.py").write_text("S = 2\n")  # the split code always counts
    assert cache.code_sha(("a",), root=tmp_path) != changed


def test_library_versions_are_part_of_the_key(monkeypatch):
    x = np.arange(3.0)
    before = cache.job_key({"a": 1}, [x], ("search",))
    monkeypatch.setattr(cache, "versions", lambda: {"torch": "0.0"})
    assert cache.job_key({"a": 1}, [x], ("search",)) != before


def test_the_worker_count_does_not_change_the_settings_that_key_a_job():
    assert budget_settings(replace(FULL, workers=1)) == budget_settings(replace(FULL, workers=8))
    assert budget_settings(replace(FULL, svr_top=3)) != budget_settings(FULL)


def test_a_failed_job_leaves_no_cache_entry(tmp_path):
    def boom():
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        cache.Cache(tmp_path, resume=True).get("job", {}, [np.zeros(2)], boom, ("search",))
    assert list(tmp_path.iterdir()) == []


def test_cache_reuses_a_job_only_when_resuming_and_its_key_matches(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"value": len(calls)}

    x = np.arange(5.0)
    mods = ("search",)
    cache.Cache(tmp_path, resume=False).get("job", {"a": 1}, [x], compute, mods)
    assert cache.Cache(tmp_path, resume=True).get("job", {"a": 1}, [x], compute, mods) == {
        "value": 1
    }
    assert cache.Cache(tmp_path, resume=True).get("job", {"a": 2}, [x], compute, mods) == {
        "value": 2
    }
    assert cache.Cache(tmp_path, resume=True).get("job", {"a": 2}, [x + 1], compute, mods) == {
        "value": 3
    }
    assert cache.Cache(tmp_path, resume=False).get("job", {"a": 2}, [x + 1], compute, mods) == {
        "value": 4
    }
