"""The seal on the test set (S3): it is opened once, after every model is frozen.

``registry_sha`` hashes what the opening depends on and no code: S2's and S3's frozen-model
registries, the primary model, the test plan, the evaluation settings, the protocol and the split
files (dates and code are left out, so a rerun of the same registry is recognised).
``open_or_check`` runs before anything is computed. The first time it writes
``results/test/opening.json``; when the root is the project's git top level, it first refuses a
registry that is not committed. Later runs must find the same registry, unless ``fix_note``
names a bug or leakage fix, which ``opening.json`` then records. ``guard_outputs`` refuses
results that differ from the stored ones without such a note (the new run goes to a scratch
folder for diagnosis), and with a note keeps every estimator's metrics before and after in
``fixes.csv``.

Two checks come before any of this. ``check_root``: until the project's test set has been
opened, a root other than the project may be scored only when it holds decoy test rows
(``testset.decoy``). ``check_project``: at the project root the registries must have been
frozen with the full budget, and the first opening needs an explicit ``--open``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from soc_estimation import paths
from soc_estimation.testset import decoy

REGISTRY = (
    "results/models/frozen.json",
    "results/models/frozen_s3.json",
    "results/models/primary.json",
    "results/models/test_plan.json",
    "results/models/protocol.json",
    "results/validation/eval_config.json",
    "results/split/split_spec.json",
    "results/split/split_cycles.csv",
    "results/split/split_schemes.csv",
)
OPENING = "opening.json"
FIXES = "fixes.csv"
UNCOMPARED = ("inference_timing.csv",)  # results that change from run to run
BUDGETS = ("frozen.json", "frozen_s3.json")


class SealError(RuntimeError):
    """The test set may not be scored in this state."""


def registry_sha(layout: paths.Layout) -> str:
    h = hashlib.sha256()
    missing = [rel for rel in REGISTRY if not (layout.root / rel).exists()]
    if missing:
        raise SealError(
            f"the frozen registry is incomplete, missing {missing}: run the S2 and S3 stages first"
        )
    for rel in REGISTRY:
        h.update(rel.encode())
        h.update((layout.root / rel).read_bytes())
    return h.hexdigest()


def check_root(layout: paths.Layout) -> None:
    """Refuse to score a root other than the project unless it holds decoy test rows or the
    project's test set has been opened (its real test rows are then no longer held out)."""
    project = paths.Layout(Path(paths.ROOT))
    if layout.root.resolve() == project.root.resolve() or decoy.is_decoy(layout):
        return
    if (project.results_test / OPENING).exists():
        return
    raise SealError(
        f"{layout.root} may hold real test rows (it has no decoy marker) and the project's "
        "test set has not been opened: score a decoy copy instead (testset.decoy.make_decoy)"
    )


def check_project(layout: paths.Layout, open_first: bool) -> None:
    """At the project root: registries frozen with the full budget, and the first opening
    asked for explicitly."""
    if layout.root.resolve() != Path(paths.ROOT).resolve():
        return
    for name in BUDGETS:
        path = layout.results_models / name
        if not path.exists():
            continue  # registry_sha names what is missing
        budget = json.loads(path.read_text()).get("budget")
        label = budget.get("name") if isinstance(budget, dict) else budget
        if label != "full":
            raise SealError(
                f"{name} was frozen with the {label!r} budget; the project's test set is scored "
                "only with the full one"
            )
    if not (layout.results_test / OPENING).exists() and not open_first:
        raise SealError(
            "the test set has not been opened: open it once, after the seal commit, with "
            "`soc-pipeline test --open`"
        )


def _git_top(root: Path) -> Path | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return Path(out.stdout.strip()).resolve() if out.returncode == 0 else None


def uncommitted(layout: paths.Layout) -> list[str]:
    """Registry files with local changes or not tracked, when the root is the git top level."""
    root = layout.root.resolve()
    top = _git_top(root)
    if top is None and (root / ".git").exists():
        raise SealError("git could not be run, so the registry's commit cannot be checked")
    if top != root:
        return []
    bad = []
    for rel in REGISTRY:
        tracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", rel], capture_output=True
        )
        changed = subprocess.run(
            ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", rel], capture_output=True
        )
        if tracked.returncode != 0 or changed.returncode != 0:
            bad.append(rel)
    return bad


def open_or_check(layout: paths.Layout, fix_note: str | None = None) -> dict:
    """Write or check the opening record before anything is computed; returns it."""
    sha = registry_sha(layout)
    bad = uncommitted(layout)
    if bad:
        raise SealError(f"commit the frozen registry before the test set is opened: {bad}")
    out = layout.results_test
    path = out / OPENING
    primary = json.loads((layout.results_models / "primary.json").read_text())["primary"]
    if not path.exists():
        record = {
            "registry_sha256": sha,
            "registry": list(REGISTRY),
            "primary": primary,
            "fixes": [],
            "rule": "the test set is opened once; a changed registry or changed results need a "
            "fix note (a bug or leakage), recorded here and in fixes.csv",
        }
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n")
        return {**record, "status": "opened"}
    record = json.loads(path.read_text())
    if record["registry_sha256"] == sha:
        return {**record, "status": "rerun"}
    if not fix_note:
        raise SealError(
            "the frozen registry changed after the test set was opened; only a bug or leakage "
            "fix may change it: rerun with --fix NOTE"
        )
    record["fixes"].append({"from": record["registry_sha256"], "to": sha, "note": fix_note})
    record["registry_sha256"] = sha
    record["primary"] = primary
    path.write_text(json.dumps(record, indent=2) + "\n")
    return {**record, "status": "fixed"}


def _stored(folder: Path) -> list[str]:
    if not folder.exists():
        return []
    skip = (*UNCOMPARED, OPENING, FIXES)
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.name not in skip)


def guard_outputs(
    layout: paths.Layout, fresh: Path, fix_note: str | None, metrics_key: tuple[str, ...]
) -> list[str]:
    """Compare every fresh result file (folder ``fresh``) with the stored one before it replaces
    it; inference times change from run to run and are not compared. Returns the changed files.

    No stored results (the first opening) or identical files pass. Different files without a fix
    note stop the run and stay in ``scratch/test-diagnosis`` for inspection; with a note, every
    estimator's overall metrics before and after (also an estimator that appears or disappears)
    and the changed files go to ``fixes.csv``.
    """
    out = layout.results_test
    stored = _stored(out)
    if not stored:
        return []
    names = sorted(set(stored) | set(_stored(fresh)))
    changed = [
        n
        for n in names
        if not ((out / n).exists() and (fresh / n).exists())
        or (out / n).read_bytes() != (fresh / n).read_bytes()
    ]
    if not changed:
        return []
    if not fix_note:
        diag = layout.root / "scratch" / "test-diagnosis"
        if diag.exists():
            shutil.rmtree(diag)
        shutil.copytree(fresh, diag)
        raise SealError(
            f"the test results differ from the ones stored at the opening in {changed} (the new "
            f"ones are in {diag}); only a bug or leakage fix may change them: rerun with --fix NOTE"
        )
    columns = [*metrics_key, "rmse", "mae"]
    before = pd.read_csv(out / "metrics.csv").loc[:, columns]
    after = pd.read_csv(fresh / "metrics.csv").loc[:, columns]
    merged = before.merge(
        after, on=list(metrics_key), how="outer", suffixes=("_before", "_after"), sort=True
    )
    merged.insert(0, "note", fix_note)
    merged["changed_files"] = ";".join(changed)
    path = out / FIXES
    if path.exists():
        merged = pd.concat([pd.read_csv(path), merged], ignore_index=True)
    merged.to_csv(path, index=False, lineterminator="\n")
    return changed
