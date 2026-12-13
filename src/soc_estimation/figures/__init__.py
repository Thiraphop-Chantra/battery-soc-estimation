"""S1 figures, each drawn by one function ``(Inputs, Theme) -> Figure``.

``FIGURES`` lists them in reading order; ``render_all`` writes each in both themes and the
caption material (``figure_notes.json``) next to them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

from matplotlib.figure import Figure

from soc_estimation.figures import explore, quality, split
from soc_estimation.figures.common import Inputs
from soc_estimation.figures.notes import figure_notes
from soc_estimation.paths import Layout
from soc_estimation.style import Theme, save_figure

FIGURES: dict[str, Callable[[Inputs, Theme], Figure]] = {
    "data_cycle_anatomy": explore.data_cycle_anatomy,
    "data_cycles_across_life": explore.data_cycles_across_life,
    "data_lifetime": explore.data_lifetime,
    "data_voltage_soc": explore.data_voltage_soc,
    "data_distributions": explore.data_distributions,
    "quality_end_of_discharge": quality.quality_end_of_discharge,
    "quality_acquisition": quality.quality_acquisition,
    "quality_rest_recovery": quality.quality_rest_recovery,
    "quality_charge_records": quality.quality_charge_records,
    "quality_rule_demo": quality.quality_rule_demo,
    "label_definitions": quality.label_definitions,
    "label_capacity_check": quality.label_capacity_check,
    "split_map": split.split_map,
    "split_similarity": split.split_similarity,
}
NOTES_FILE = "figure_notes.json"

__all__ = ["FIGURES", "Inputs", "figure_notes", "render_all"]


def render_all(
    inputs: Inputs, layout: Layout, formats: tuple[str, ...] = ("pdf", "png", "svg")
) -> list[Path]:
    """Every figure in both themes, then figure_notes.json; returns the paths written."""
    written: list[Path] = []
    for name, make in FIGURES.items():
        written += save_figure(partial(make, inputs), name, layout, formats)
    notes = layout.figures / NOTES_FILE
    text = json.dumps(figure_notes(inputs), indent=2, ensure_ascii=False)
    notes.write_text(text + "\n", encoding="utf-8")
    written.append(notes)
    return written
