"""Colours and figure themes, defined once for every figure of the project (decision D24).

Each signal (voltage, current, temperature, SOC) and each model has one colour, used for its
line, marker and label in every figure and slide. On black the signals use manim's own colours
(BLUE_C, YELLOW_D, RED_E, GREEN_C) so figures and animations match, and the models use
manim-like shades; the white theme keeps every hue and changes its lightness until it reads on
white. Linear regression, the baseline model, is neutral grey. Both themes pass the dataviz
skill's gates (``tests/test_style.py``): normal-vision difference >= 15 and colour-blind
difference >= 8 between colours shown together, >= 12 between a model and a signal, and >= 3:1
contrast for data marks. Cells are told apart by line style and marker, never by hue; split
roles use neutrals with hatching, the test set orange.

``save_figure`` renders one figure function in both themes and writes PDF (report), PNG and
SVG (slides) without time stamps, so a rerun gives identical files.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from soc_estimation.colorcheck import contrast  # noqa: E402
from soc_estimation.paths import Layout  # noqa: E402

log = logging.getLogger(__name__)

SIGNAL_LABEL = {
    "voltage": "Voltage (V)",
    "current": "Current (A)",
    "temperature": "Temperature (°C)",
    "soc": "SOC",
}
SIGNAL_COLUMN = {
    "voltage": "voltage_v",
    "current": "current_a",
    "temperature": "temperature_c",
    "soc": "soc",
}
MODELS = ("LR", "SVR", "ANN", "LSTM")
# S2: feature sets differ by marker shape and fill, never by hue (hue is the model's identity);
# S3 adds the raw window "grid" (a triangle: the square is B0007's marker) outside FEATURE_SETS,
# which the S2 figures iterate
FEATURE_SETS = ("inst", "hist", "hist+q")
FEATURE_SET_MARKER = {
    "inst": ("o", False),
    "hist": ("o", True),
    "hist+q": ("D", True),
    "grid": ("^", True),
}
REFERENCE_TEXT = "coulomb counting"
CMU_FACES = ("cmunrm.otf", "cmunbx.otf", "cmunti.otf", "cmunbi.otf")


@dataclass(frozen=True)
class CellStyle:
    color: str
    linestyle: str
    marker: str


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    text: str
    muted: str
    grid: str
    spine: str
    band: str  # faint fill for alternating life stages
    signal: dict[str, str]
    model: dict[str, str]
    cell: dict[str, CellStyle]
    role: dict[str, str]
    hatch: dict[str, str] = field(
        default_factory=lambda: {"val": "////", "buffer": "xxxx", "purge": "...."}
    )

    def hatch_colour(self, role: str) -> str:
        """Hatch lines in the muted colour or the background, whichever stands out from the fill."""
        fill = self.role[role]
        return max((self.muted, self.bg), key=lambda c: contrast(c, fill))

    def rc(self, font: str) -> dict:
        return {
            "font.family": font,
            "font.weight": 500,  # CMU Serif's regular face declares weight 500
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": self.bg,
            "axes.facecolor": self.bg,
            "savefig.facecolor": self.bg,
            "axes.edgecolor": self.spine,
            "axes.linewidth": 0.8,
            "axes.labelcolor": self.text,
            "axes.titlecolor": self.text,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": self.grid,
            "grid.linewidth": 0.5,
            "xtick.color": self.spine,
            "ytick.color": self.spine,
            "xtick.labelcolor": self.muted,
            "ytick.labelcolor": self.muted,
            "text.color": self.text,
            "lines.linewidth": 1.4,
            "hatch.color": self.muted,
            "hatch.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "soc-estimation",
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }


LIGHT = Theme(
    name="light",
    bg="#FFFFFF",
    text="#222222",
    muted="#555555",
    grid="#E6E6E6",
    spine="#9A9A9A",
    band="#F4F4F4",
    signal={"voltage": "#2695AC", "current": "#AD8F07", "temperature": "#DB0010", "soc": "#347500"},
    model={"LR": "#707070", "SVR": "#795FE2", "ANN": "#67102A", "LSTM": "#911682"},
    cell={"B0005": CellStyle("#222222", "-", "o"), "B0007": CellStyle("#222222", "--", "s")},
    role={
        "train": "#8C8C8C",
        "val": "#4D4D4D",
        "test": "#C25400",
        "buffer": "#D9D9D9",
        "purge": "#E8E8E8",
        "unused": "#F4F4F4",
    },
)

DARK = Theme(
    name="dark",
    bg="#000000",
    text="#E8E8E8",
    muted="#A8A8A8",
    grid="#262626",
    spine="#6A6A6A",
    band="#121212",
    # manim BLUE_C, YELLOW_D, RED_E, GREEN_C
    signal={"voltage": "#58C4DD", "current": "#F4D345", "temperature": "#CF5044", "soc": "#83C167"},
    # LR: neutral baseline grey; SVR violet, ANN rose, LSTM magenta (custom shades, manim-like)
    model={"LR": "#8C8C8C", "SVR": "#7866D2", "ANN": "#FDA9B6", "LSTM": "#EC73D8"},
    cell={"B0005": CellStyle("#E8E8E8", "-", "o"), "B0007": CellStyle("#E8E8E8", "--", "s")},
    role={
        "train": "#7A7A7A",
        "val": "#D0D0D0",
        "test": "#FF862F",  # manim ORANGE
        "buffer": "#3A3A3A",
        "purge": "#2A2A2A",
        "unused": "#141414",
    },
)

THEMES = {"light": LIGHT, "dark": DARK}


# pure black / white: the text inks (#222222, #E8E8E8) sit within ΔE 15 of ANN's colours
REFERENCE_INK = {"light": "#000000", "dark": "#FFFFFF"}


def reference_style(theme: Theme) -> dict:
    """Coulomb counting, a reference and not a model: a fine dotted line in the extreme ink."""
    return {"color": REFERENCE_INK[theme.name], "linestyle": (0, (1, 1.6)), "linewidth": 1.1}


SEED_BAND_SHARE = 0.78  # share of the background in the grey of a seed-spread band


def seed_band(theme: Theme) -> str:
    """Grey of a band showing the spread over seeds: visible on white and on black, behind
    the data marks (#dadada, #252525)."""
    return mix(theme.muted, theme.bg, SEED_BAND_SHARE)


def feature_marker(theme: Theme, model: str, feature_set: str, size: float = 5.0) -> dict:
    """Marker of a model under a feature set: hollow (inst), filled circle, filled diamond."""
    marker, filled = FEATURE_SET_MARKER[feature_set]
    colour = theme.model[model]
    return {
        "marker": marker,
        "markersize": size,
        "markeredgecolor": colour,
        "markerfacecolor": colour if filled else theme.bg,
        "markeredgewidth": 1.1,
    }


def feature_set_text(feature_set: str, window_s: float) -> str:
    """Legend label of a feature set; the history label names the chosen window."""
    return {
        "inst": "V, T now",
        "hist": f"V, T + {window_s / 60:g} min history",
        "hist+q": "+ charge since load-on",
        "grid": f"V, T over the last {window_s / 60:g} min",
    }[feature_set]


def mix(colour: str, other: str, share_other: float) -> str:
    """Blend two colours in sRGB; share_other = 1 gives ``other``."""
    (r1, g1, b1), (r2, g2, b2) = to_rgb(colour), to_rgb(other)
    w = share_other
    return to_hex(((1 - w) * r1 + w * r2, (1 - w) * g1 + w * g2, (1 - w) * b1 + w * b2))


RAMP_FAINT_CONTRAST = 3.2  # the faintest step of a cycle ramp still reads as a data mark


def faint_mark(theme: Theme, colour: str) -> str:
    """``colour`` moved toward the background only as far as a data mark allows
    (RAMP_FAINT_CONTRAST): context lines beside the strong line that summarises them, and the
    faint end of a density ramp."""
    faint = colour
    for share in np.linspace(0.0, 0.9, 91):
        candidate = mix(colour, theme.bg, float(share))
        if contrast(candidate, theme.bg) < RAMP_FAINT_CONTRAST:
            break
        faint = candidate
    return faint


def ramp(theme: Theme, signal: str) -> LinearSegmentedColormap:
    """Single-hue sequential colour map for cycle number: faint (early) to strong (late).

    The faint end is the signal's colour moved toward the background only as far as
    RAMP_FAINT_CONTRAST allows; the strong end is the colour moved toward the text colour. Every
    step therefore stays a visible data mark (WCAG 3:1) on white and on black, in even steps.
    """
    colour = theme.signal[signal]
    faint = colour
    for share in np.linspace(0.0, 0.8, 81):
        candidate = mix(colour, theme.bg, float(share))
        if contrast(candidate, theme.bg) < RAMP_FAINT_CONTRAST:
            break
        faint = candidate
    strong = mix(colour, theme.text, 0.65)
    return LinearSegmentedColormap.from_list(f"{signal}_{theme.name}", [faint, strong])


_FONT: str | None = None


def font_family() -> str:
    """CMU Serif from the project's TinyTeX (registered once), as in manim; serif otherwise."""
    global _FONT
    if _FONT is None:
        found = []
        if shutil.which("kpsewhich"):
            for face in CMU_FACES:
                hit = subprocess.run(["kpsewhich", face], capture_output=True, text=True)
                if hit.stdout.strip():
                    found.append(hit.stdout.strip())
        for path in found:
            font_manager.fontManager.addfont(path)
        _FONT = "CMU Serif" if len(found) == len(CMU_FACES) else "serif"
        if _FONT == "serif":
            log.warning("CMU Serif not found in TinyTeX; figures fall back to the default serif")
    # CMU Serif declares weight 500; matplotlib keeps the family but logs a fallback warning.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    # fontTools subsets the CMU fonts for PDF and notes two harmless things: it drops their
    # "TeX " table, and their fixed "modified" date reads as an old timestamp.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    return _FONT


LAYOUT_DIGITS = 4  # positions rounded to 1e-4 of the figure, about 0.02 pt: far below sight


def freeze_layout(fig: Figure, digits: int = LAYOUT_DIGITS) -> None:
    """Run the layout engine once, then pin every subfigure and axes at its rounded position.

    The constrained-layout solver (kiwisolver) can differ in the last bits between runs, which
    changed SVG coordinates from one rerun to the next; rounding and switching the engine off
    gives every saved format one deterministic layout.
    """
    fig.draw_without_rendering()
    pending = list(fig.subfigs)
    while pending:
        sub = pending.pop(0)
        p0, p1 = np.round(sub.bbox_relative.get_points(), digits)
        sub.bbox_relative.p0, sub.bbox_relative.p1 = p0, p1
        pending.extend(sub.subfigs)
    for ax in fig.axes:
        x0, y0, width, height = (float(v) for v in np.round(ax.get_position().bounds, digits))
        ax.set_position((x0, y0, width, height))
    fig.set_layout_engine("none")


SAVE_METADATA = {
    "pdf": {"CreationDate": None, "ModDate": None},
    "svg": {"Date": None},
    "png": {},
}


def save_figure(
    make: Callable[[Theme], Figure],
    name: str,
    layout: Layout,
    formats: tuple[str, ...] = ("pdf", "png", "svg"),
) -> list[Path]:
    """Render ``make(theme)`` in both themes into ``layout.figures/<theme>/<name>.<ext>``."""
    written = []
    font = font_family()
    for theme in (DARK, LIGHT):
        out_dir = layout.figures / theme.name
        out_dir.mkdir(parents=True, exist_ok=True)
        with plt.rc_context(theme.rc(font)):
            fig = make(theme)
            freeze_layout(fig)
            for ext in formats:
                path = out_dir / f"{name}.{ext}"
                fig.savefig(path, metadata=SAVE_METADATA[ext], facecolor=theme.bg)
                written.append(path)
            plt.close(fig)
    return written
