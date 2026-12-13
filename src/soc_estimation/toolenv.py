"""Process environment for every entry point: caches inside the project, TinyTeX on PATH.

A shell may set the cache variables already, but a fresh Terminal does not, so each entry
point calls ``bootstrap()`` before importing matplotlib, torch, manim,
playwright or pythainlp. Values that are already set are kept.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path

from soc_estimation import paths

TINYTEX = paths.TOOLS / "TinyTeX"
TEX_BIN = TINYTEX / "bin" / "universal-darwin"
CHROME_APP = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
HOMEBREW_CAIRO_PC = Path("/opt/homebrew/lib/pkgconfig/cairo.pc")

# Variable -> sub-folder of .cache/ ("" means .cache/ itself). The first block covers the
# common libraries; the second the others the project uses.
_CACHE_VARS = {
    "PROJECT_CACHE_DIR": "",
    "XDG_CACHE_HOME": "",
    "PIP_CACHE_DIR": "pip",
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "MPLCONFIGDIR": "matplotlib",
    "IPYTHONDIR": "ipython",
    "NUMBA_CACHE_DIR": "numba",
    "PLAYWRIGHT_BROWSERS_PATH": "ms-playwright",
    # PyThaiNLP would otherwise create ~/pythainlp-data. PYTHAINLP_DATA_DIR is its deprecated
    # name, and setting both raises an error, so only the new name is used.
    "PYTHAINLP_DATA": "pythainlp-data",
    "TYPST_PACKAGE_CACHE_PATH": "typst/packages",
}


def bootstrap() -> None:
    """Point caches into .cache/, select the Agg backend and put TinyTeX on PATH."""
    for var, sub in _CACHE_VARS.items():
        os.environ.setdefault(var, str(paths.CACHE / sub) if sub else str(paths.CACHE))
    os.environ.setdefault("MPLBACKEND", "Agg")
    if TEX_BIN.is_dir():
        parts = os.environ.get("PATH", "").split(os.pathsep)
        if str(TEX_BIN) not in parts:
            os.environ["PATH"] = os.pathsep.join([str(TEX_BIN), *parts])


def cache_vars() -> dict[str, str]:
    """The cache variables bootstrap() manages, with their current values."""
    return {var: os.environ.get(var, "") for var in _CACHE_VARS}


def tex_tool(name: str) -> Path | None:
    """Path of a TeX program (latex, dvisvgm, xelatex …) from the project's TinyTeX."""
    candidate = TEX_BIN / name
    return candidate if candidate.exists() else None


def chrome_executable() -> Path | None:
    """Google Chrome, which Playwright drives through channel="chrome" for H.264 video."""
    return CHROME_APP if CHROME_APP.exists() else None


def homebrew_cairo() -> bool:
    """True when Homebrew's cairo and pkg-config are present, so pycairo can be built."""
    return HOMEBREW_CAIRO_PC.exists() and shutil.which("pkg-config") is not None


def fingerprint() -> dict[str, str]:
    """Versions that results depend on; stored next to every result file."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": str(os.cpu_count()),
    }
    for dist in (
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "torch",
        "optuna",
        "matplotlib",
        "openpyxl",
        "manim",
        "manim-slides",
        "av",
        "playwright",
        "typst",
        "pymupdf",
        "pythainlp",
        "icu4py",
        "uharfbuzz",
        "fonttools",
    ):
        try:
            info[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    return info


MANIM_SUBCOMMANDS = {"cache", "cfg", "checkhealth", "init", "plugins", "render"}
MANIM_GROUP_OPTIONS = {"--version", "--help", "-h", "--show-splash", "--hide-splash"}


def manim_args(args: list[str]) -> list[str]:
    """Add ``--silent`` to render calls.

    Without it manim asks pypi.org for its latest version after every render: the library
    default is ``notify_outdated_version = True``, and a ``-c`` cfg file brings that default
    back. The command-line flag wins over every cfg file."""
    i = 0
    while i < len(args) and args[i] in MANIM_GROUP_OPTIONS:
        i += 1
    head, rest = args[:i], args[i:]
    if not rest or set(head) & {"--version", "--help", "-h"}:
        return args
    if rest[0] == "render":
        return [*head, "render", "--silent", *rest[1:]]
    if rest[0] in MANIM_SUBCOMMANDS:
        return args
    return [*head, "render", "--silent", *rest]  # render is manim's default subcommand


def manim_main() -> None:
    """Entry point ``soc-manim``: the manim command line with the project environment."""
    bootstrap()
    from manim.__main__ import main

    sys.argv[1:] = manim_args(sys.argv[1:])
    sys.exit(main())
