"""One command per stage of the work; S1 adds ``data``, S2 adds ``models`` and ``all``.

``uv run soc-pipeline data [--raw DIR] [--out ROOT] [--no-figures]`` rebuilds, under ROOT
(the project by default), data/processed/ (Parquet tables), results/split/ (the shared split),
results/data/ (statistics, quality catalogue, summary.json) and results/figures/ (both
themes). It warns when the raw files differ from config/raw_data.sha256 and stores their hashes
and the tool versions in summary.json, so every result can be traced to its inputs. A rerun
writes byte-identical files.

``uv run soc-pipeline models [--out ROOT] [--quick] [--workers N] [--resume]
[--stop-after screen] [--no-figures]`` runs S2 from data/processed and results/split under
ROOT: window screens, the LR / SVR / ANN searches of every scheme, frozen models, the
validation evaluation and figures (``soc_estimation.models.run``). ``--quick`` uses tiny
budgets for tests.

``uv run soc-pipeline sequence [--out ROOT] [--quick] [--workers N] [--resume]
[--schemes S,..] [--models LSTM,ANN] [--no-figures | --figures-only]`` runs S3's validation
stage: the LSTM and the MLP on the raw window (feature set ``grid``), searched and frozen like
S2's models, every estimator scored on the validation rows, the primary model and the test plan
(``soc_estimation.models.run_seq``). ``--workers`` is the number of LSTM folds trained at once;
``--schemes`` and ``--models`` limit a run to part of the jobs, which then only fills the cache.

``uv run soc-pipeline test [--out ROOT] [--open] [--fix NOTE] [--no-figures | --figures-only]
[--no-workbook]`` opens the test set once (``soc_estimation.testset.run``): the first opening
in the project needs ``--open``; it refuses an incomplete, uncommitted or changed registry
(``--fix`` records a bug or leakage fix) and, before the project's opening, any other root
that does not hold decoy test rows; it scores every frozen model of every scheme on its test
rows, and writes results/test, the test figures and the workbook in deliverables/, which it
reads back and checks.

``uv run soc-pipeline all [--stop-after data|models|sequence|test]`` runs ``data``, ``models``,
``sequence`` and ``test``; it never opens the project's test set for the first time.

``uv run soc-pipeline predict --mat FILE [--mat FILE ...] [--out DIR] [--root ROOT]`` predicts
every row of new NASA-format battery files with the main scheme's frozen models into the
deliverable's layout, one ``Prediction_result_<cell>.xlsx`` per file (default folder
scratch/predict); test cycles of B0005 and B0007 stay withheld until the test set is opened
(``soc_estimation.testset.predict``). It exits with 1 when a file has nothing to predict.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

from soc_estimation import paths, toolenv

log = logging.getLogger("soc_estimation.pipeline")


def raw_hashes(raw_dir: Path) -> dict[str, str]:
    """SHA-256 of the files the data stage reads: every .mat file and README.txt."""
    files = sorted(Path(raw_dir).glob("*.mat")) + sorted(Path(raw_dir).glob("README.txt"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_raw(hashes: dict[str, str], expected_file: Path = paths.RAW_HASHES) -> list[str]:
    """Raw files whose hash differs from, or is missing in, the recorded hashes."""
    expected = {}
    for line in expected_file.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[Path(name.strip()).name] = digest
    problems = []
    for name, digest in hashes.items():
        if name not in expected:
            problems.append(f"{name}: not listed in {expected_file.name}")
        elif expected[name] != digest:
            problems.append(f"{name}: SHA-256 differs from {expected_file.name}")
    return problems


def run_data(raw_dir: Path = paths.DATA_RAW, root: Path = paths.ROOT, figures: bool = True) -> dict:
    """Build every S1 output under ``root`` from the files in ``raw_dir``; returns summary.json."""
    toolenv.bootstrap()  # caches inside .cache/ before matplotlib and pandas load
    from soc_estimation.data import split as split_mod
    from soc_estimation.data import stats
    from soc_estimation.data import tables as tables_mod

    raw_dir, layout = Path(raw_dir), paths.Layout(Path(root))
    hashes = raw_hashes(raw_dir)
    for problem in check_raw(hashes):
        log.warning("raw data: %s", problem)
    tables = tables_mod.build_tables(raw_dir)
    tables_mod.validate(tables)
    tables_mod.write(tables, layout)
    split = split_mod.build_split(tables.cycles)
    split_mod.write_split(split, layout)
    provenance = {"raw_sha256": hashes, "tools": toolenv.fingerprint()}
    summary = stats.write_stats(tables, split, layout, provenance=provenance)
    if figures:
        from soc_estimation.figures import render_all
        from soc_estimation.figures.common import Inputs

        render_all(Inputs(tables, split, summary, raw_dir), layout)
    return summary


def _report(summary: dict, root: Path, figures: bool) -> str:
    rows, split = summary["rows"], summary["split"]["window_rows"]
    return "\n".join(
        [
            f"outputs under {root}",
            f"discharge rows: {sum(rows['discharge'].values()):,}; modelling window: "
            f"{rows['window_total']:,}; past the cutoff: {sum(rows['beyond_cutoff'].values()):,}",
            f"capacity check: largest |C_k - Capacity| = "
            f"{summary['capacity_check_max_abs_ah']:.1e} Ah",
            f"split window rows: pool {split['pool']:,}, test {split['test']:,}, "
            f"buffer {split['buffer']:,}",
            f"excluded cycles: {summary['quality']['excluded_cycles']}; "
            f"figures: {'written' if figures else 'skipped'}",
        ]
    )


def _models_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--quick", action="store_true", help="tiny budgets for tests (numbers mean nothing)"
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="threads: parallel SVR fits (models), LSTM folds trained at once (sequence)",
    )
    p.add_argument("--resume", action="store_true", help="reuse finished jobs of an earlier run")


def run_models_stage(args: argparse.Namespace) -> dict:
    from dataclasses import replace

    from soc_estimation.models.budget import FULL, QUICK
    from soc_estimation.models.run import run_models

    budget = QUICK if args.quick else FULL
    if args.workers:
        budget = replace(budget, workers=args.workers)
    logging.getLogger("soc_estimation.models").setLevel(logging.INFO)
    return run_models(
        args.out,
        budget,
        resume=args.resume,
        stop_after=getattr(args, "stop_after", None),
        figures=not args.no_figures,
    )


def run_sequence_stage(args: argparse.Namespace) -> dict:
    from dataclasses import replace

    from soc_estimation.models.run_seq import run_sequence
    from soc_estimation.models.sequence import FULL_SEQ, QUICK_SEQ

    budget = QUICK_SEQ if args.quick else FULL_SEQ
    if args.workers:
        budget = replace(budget, fold_workers=args.workers, seed_workers=min(2, args.workers))
    logging.getLogger("soc_estimation.models").setLevel(logging.INFO)
    return run_sequence(
        args.out,
        budget,
        resume=args.resume,
        schemes=_names(getattr(args, "schemes", None)),
        models=_names(getattr(args, "models", None)),
        figures=not args.no_figures,
    )


def run_test_stage(args: argparse.Namespace) -> dict:
    from soc_estimation.testset.run import run_test

    logging.getLogger("soc_estimation.testset").setLevel(logging.INFO)
    return run_test(
        args.out,
        fix_note=getattr(args, "fix", None),
        figures=not args.no_figures,
        workbook=not getattr(args, "no_workbook", False),
        open_first=bool(getattr(args, "open", False)),
    )


def run_predict_stage(args: argparse.Namespace) -> int:
    from soc_estimation.testset.predict import PredictError, predict_mat

    logging.getLogger("soc_estimation.testset").setLevel(logging.INFO)
    failed = 0
    for mat in args.mat:
        try:
            path = predict_mat(mat, out=args.out, root=args.root)
        except PredictError as error:
            log.error("%s", error)
            failed += 1
            continue
        print(f"{mat} -> {path}")
    return 1 if failed else 0


def _names(text: str | None) -> list[str] | None:
    return [t.strip() for t in text.split(",") if t.strip()] if text else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="soc-pipeline", description="Rebuild a stage.")
    stages = parser.add_subparsers(dest="stage", required=True)
    data = stages.add_parser(
        "data", help="raw .mat files -> processed tables, split, statistics and figures (S1)"
    )
    data.add_argument("--raw", type=Path, default=paths.DATA_RAW, help="folder of the .mat files")
    data.add_argument("--out", type=Path, default=paths.ROOT, help="output root (the project)")
    data.add_argument("--no-figures", action="store_true", help="skip the figures")
    models = stages.add_parser(
        "models", help="window screen, LR/SVR/ANN searches, evaluation, frozen models (S2)"
    )
    models.add_argument("--out", type=Path, default=paths.ROOT, help="output root (the project)")
    models.add_argument("--no-figures", action="store_true", help="skip the figures")
    models.add_argument("--stop-after", choices=["screen"], default=None, help="stop early")
    models.add_argument(
        "--figures-only", action="store_true", help="only redraw the S2 figures from results/"
    )
    _models_options(models)
    sequence = stages.add_parser(
        "sequence", help="LSTM and MLP on the raw window, selection, primary model, test plan (S3)"
    )
    sequence.add_argument("--out", type=Path, default=paths.ROOT, help="output root (the project)")
    sequence.add_argument("--no-figures", action="store_true", help="skip the figures")
    sequence.add_argument(
        "--figures-only", action="store_true", help="only redraw the S3 validation figures"
    )
    sequence.add_argument("--schemes", default=None, help="comma-separated schemes (cache only)")
    sequence.add_argument("--models", default=None, help="LSTM, ANN or both (cache only)")
    _models_options(sequence)
    test = stages.add_parser("test", help="open the test set once: scores, figures, workbook (S3)")
    test.add_argument("--out", type=Path, default=paths.ROOT, help="output root (the project)")
    test.add_argument(
        "--open", action="store_true", help="open the project's test set for the first time"
    )
    test.add_argument("--fix", default=None, help="note of the bug or leakage fix that reruns it")
    test.add_argument("--no-figures", action="store_true", help="skip the figures")
    test.add_argument("--figures-only", action="store_true", help="only redraw the test figures")
    test.add_argument("--no-workbook", action="store_true", help="skip the workbook")
    everything = stages.add_parser("all", help="data, models, sequence, then test")
    everything.add_argument("--raw", type=Path, default=paths.DATA_RAW)
    everything.add_argument("--out", type=Path, default=paths.ROOT)
    everything.add_argument("--no-figures", action="store_true")
    everything.add_argument(
        "--stop-after",
        choices=["data", "models", "sequence", "test"],
        default=None,
        help="stop early",
    )
    _models_options(everything)
    predict = stages.add_parser(
        "predict", help="every model's SOC for new .mat files, in the deliverable's layout (S3)"
    )
    predict.add_argument(
        "--mat", type=Path, action="append", required=True, help="a battery file (repeatable)"
    )
    predict.add_argument("--out", type=Path, default=None, help="folder of the workbooks")
    predict.add_argument(
        "--root", type=Path, default=paths.ROOT, help="project whose frozen models are used"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.stage == "predict":
        return run_predict_stage(args)
    stop = getattr(args, "stop_after", None) if args.stage == "all" else None
    if args.stage in ("data", "all"):
        summary = run_data(args.raw, args.out, figures=not args.no_figures)
        print(_report(summary, args.out, figures=not args.no_figures))
        if stop == "data":
            return 0
    if args.stage == "models" and args.figures_only:
        toolenv.bootstrap()
        from soc_estimation.figures.models import render_models

        written = render_models(paths.Layout(args.out))
        print(f"S2 figures: {len(written)} files under {paths.Layout(args.out).figures}")
    elif args.stage in ("models", "all"):
        result = run_models_stage(args)
        print(f"S2 outputs under {args.out}; windows: {result.get('windows_s')}")
        if stop == "models":
            return 0
    if args.stage == "sequence" and args.figures_only:
        toolenv.bootstrap()
        from soc_estimation.figures.sequence import render_sequence

        written = render_sequence(paths.Layout(args.out))
        print(f"S3 validation figures: {len(written)} files under {paths.Layout(args.out).figures}")
    elif args.stage in ("sequence", "all"):
        result = run_sequence_stage(args)
        if result.get("partial"):
            print(f"S3 partial run cached {result['schemes']} × {result['models']}")
            return 0
        print(f"S3 sequence outputs under {args.out}; primary: {result['primary']['primary']}")
        if stop == "sequence":
            return 0
    if args.stage == "test" and args.figures_only:
        toolenv.bootstrap()
        from soc_estimation.figures.test import render_test

        written = render_test(paths.Layout(args.out))
        print(f"S3 test figures: {len(written)} files under {paths.Layout(args.out).figures}")
    elif args.stage in ("test", "all"):
        result = run_test_stage(args)
        main = result["schemes"]["main"]["estimators"][result["primary"]["primary"]]
        print(
            f"S3 test results under {args.out}; primary {result['primary']['primary']}: "
            f"test RMSE {main['rmse']:.3f} % SOC"
        )
        if stop == "test":
            return 0
    return 0
