"""Standard project paths. Code takes folders from here instead of hard-coding strings."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_INTERIM = DATA / "interim"
DATA_PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
REPORT = ROOT / "report"
DECK = ROOT / "deck"
DECK_DESIGN = DECK / "design"
DECK_SCENES = DECK / "scenes"
STUDY = ROOT / "study"
DELIVERABLES = ROOT / "deliverables"
DOCS = ROOT / "docs"
CONFIG = ROOT / "config"
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
VENDOR = ROOT / "vendor"
SCRATCH = ROOT / "scratch"
BUILD = ROOT / "build"
TOOLS = ROOT / ".tools"
DOWNLOADS = TOOLS / "downloads"
CACHE = ROOT / ".cache"

SETUP_CHECK_OUT = SCRATCH / "setup-check"
VERDICTS = DOCS / "setup-check-verdicts.toml"
TOOLCHAIN = CONFIG / "toolchain.toml"
RAW_HASHES = CONFIG / "raw_data.sha256"
SOURCES = ROOT / "SOURCES.md"


@dataclass(frozen=True)
class Layout:
    """Output folders of the pipeline under one root (the project, or any other folder)."""

    root: Path

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def excel(self) -> Path:
        return self.root / "data" / "excel"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def results_data(self) -> Path:
        return self.results / "data"

    @property
    def results_split(self) -> Path:
        return self.results / "split"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def results_features(self) -> Path:
        return self.results / "features"

    @property
    def results_tuning(self) -> Path:
        return self.results / "tuning"

    @property
    def results_validation(self) -> Path:
        return self.results / "validation"

    @property
    def results_models(self) -> Path:
        return self.results / "models"

    @property
    def models(self) -> Path:
        return self.root / "models" / "s2"

    @property
    def cache(self) -> Path:
        return self.root / "scratch" / "s2-cache"

    @property
    def models_s3(self) -> Path:
        return self.root / "models" / "s3"

    @property
    def cache_s3(self) -> Path:
        return self.root / "scratch" / "s3-cache"

    @property
    def results_selection(self) -> Path:
        return self.results / "selection"

    @property
    def results_test(self) -> Path:
        return self.results / "test"

    @property
    def results_raw_excel(self) -> Path:
        return self.results / "raw_excel"

    @property
    def deliverables(self) -> Path:
        return self.root / "deliverables"


PROJECT = Layout(ROOT)
