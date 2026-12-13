"""Palette and figure themes (D24): completeness, contrast, colour-blind separation, saving."""

import hashlib
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pytest

from soc_estimation import colorcheck, style
from soc_estimation.paths import Layout

THEMES = ("light", "dark")


def test_colour_math_matches_the_dataviz_validator():
    # values printed by the dataviz skill's validate_palette.py in this session (S1 planning)
    assert colorcheck.delta_e("#83C167", "#FC6255", "deutan") == pytest.approx(4.6, abs=0.1)
    assert colorcheck.delta_e("#83C167", "#58C4DD") == pytest.approx(15.7, abs=0.1)
    assert colorcheck.contrast("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert colorcheck.delta_e("#123456", "#123456") == 0.0


def test_palette_is_complete():
    for name in THEMES:
        t = style.THEMES[name]
        assert set(t.signal) == {"voltage", "current", "temperature", "soc"}
        assert set(t.model) == {"LR", "SVR", "ANN", "LSTM"}
        assert set(t.cell) == {"B0005", "B0007"}
        assert set(t.role) == {"train", "val", "test", "buffer", "purge", "unused"}
        for colour in [*t.signal.values(), *t.model.values(), *(c.color for c in t.cell.values())]:
            assert colour.startswith("#") and len(colour) == 7


def test_dark_signal_colours_are_manim_colours():
    manim = {"#58C4DD", "#F4D345", "#CF5044", "#83C167"}  # BLUE_C, YELLOW_D, RED_E, GREEN_C
    assert set(style.THEMES["dark"].signal.values()) == manim


@pytest.mark.parametrize("name", THEMES)
def test_data_marks_reach_3_to_1_against_the_background(name):
    t = style.THEMES[name]
    marks = [*t.signal.values(), *t.model.values(), *(c.color for c in t.cell.values())]
    marks += [t.role["train"], t.role["test"], t.role["val"]]
    for colour in marks:
        assert colorcheck.contrast(colour, t.bg) >= 3.0, colour
    assert colorcheck.contrast(t.text, t.bg) >= 4.5 and colorcheck.contrast(t.muted, t.bg) >= 4.5


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("group", ["signals", "models_with_soc"])
def test_colours_shown_together_stay_apart_for_every_vision(name, group):
    t = style.THEMES[name]
    colours = (
        list(t.signal.values()) if group == "signals" else [t.signal["soc"], *t.model.values()]
    )
    for a, b in itertools.combinations(colours, 2):
        assert colorcheck.delta_e(a, b) >= 15, (a, b)
        assert min(colorcheck.delta_e(a, b, "protan"), colorcheck.delta_e(a, b, "deutan")) >= 8, (
            a,
            b,
        )


def _figure(theme):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1], color=theme.signal["voltage"])
    ax.set_xlabel("Time (s)")
    return fig


def test_save_figure_writes_both_themes_and_is_reproducible(tmp_path):
    layout = Layout(tmp_path)
    paths = style.save_figure(_figure, "demo", layout)
    assert sorted(p.relative_to(layout.figures).as_posix() for p in paths) == [
        f"{t}/demo.{ext}" for t in ("dark", "light") for ext in ("pdf", "png", "svg")
    ]
    first = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    style.save_figure(_figure, "demo", layout)
    assert first == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for name in THEMES:
        img = plt.imread(layout.figures / name / "demo.png")
        corner = np.round(img[2, 2, :3] * 255).astype(int).tolist()
        expected = [int(style.THEMES[name].bg[i : i + 2], 16) for i in (1, 3, 5)]
        assert corner == expected, name


def test_freeze_layout_pins_rounded_positions():
    """Saved files must not carry the layout solver's last-bit noise (it varies between runs)."""
    fig = plt.figure(figsize=(4, 3), layout="constrained")
    parts = fig.subfigures(2, 1)
    assert isinstance(parts, np.ndarray)
    top, bottom = parts[0], parts[1]
    top.subplots().set_title("top")
    for ax in bottom.subplots(1, 2):
        ax.set_ylabel("value")
    style.freeze_layout(fig)
    engine = type(fig.get_layout_engine()).__name__
    assert not engine.startswith("Constrained"), engine
    for ax in fig.axes:
        assert np.allclose(np.round(ax.get_position().bounds, 4), ax.get_position().bounds, atol=0)
    for sub in (top, bottom):
        points = sub.bbox_relative.get_points()
        assert np.allclose(np.round(points, 4), points, atol=0)
    before = [ax.get_position().bounds for ax in fig.axes]
    fig.canvas.draw()
    assert [ax.get_position().bounds for ax in fig.axes] == before
    plt.close(fig)


def _hex(rgba) -> str:
    return "#" + "".join(f"{round(255 * c):02X}" for c in rgba[:3])


@pytest.mark.parametrize("name", THEMES)
def test_a_faint_mark_fades_toward_the_background_but_stays_a_data_mark(name):
    """Context lines (one per fold beside their mean) as faint as RAMP_FAINT_CONTRAST allows."""
    t = style.THEMES[name]
    for colour in t.model.values():
        own = colorcheck.contrast(colour, t.bg)
        ratio = colorcheck.contrast(style.faint_mark(t, colour), t.bg)
        assert min(own, style.RAMP_FAINT_CONTRAST) <= ratio <= own, colour
        if own >= style.RAMP_FAINT_CONTRAST + 0.2:
            assert ratio < style.RAMP_FAINT_CONTRAST + 0.2, colour  # as faint as the rule allows


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("signal", ["voltage", "current", "temperature", "soc"])
def test_cycle_ramp_keeps_every_step_a_visible_mark(name, signal):
    """Faint (early cycles) to strong (late) in even steps around the signal colour, all >= 3:1."""
    t = style.THEMES[name]
    cmap = style.ramp(t, signal)
    ratios = [colorcheck.contrast(_hex(cmap(s)), t.bg) for s in np.linspace(0, 1, 21)]
    assert min(ratios) >= 3.0
    assert all(b >= a - 0.05 for a, b in itertools.pairwise(ratios))  # never turns back
    assert ratios[-1] - ratios[0] >= 2.0  # wide enough to tell early from late
    assert ratios[0] <= colorcheck.contrast(t.signal[signal], t.bg) <= ratios[-1]
    ends = (0.0, 0.5, 1.0)  # floats: a colour map reads integers as table indices
    lightness = [colorcheck.oklab(colorcheck.linear_rgb(_hex(cmap(s))))[0] for s in ends]
    half = (lightness[0] + lightness[2]) / 2
    assert abs(lightness[1] - half) <= 0.25 * abs(lightness[2] - lightness[0])  # even steps
    # five lines (data_cycles_across_life) need >= 0.06 OKLab L between neighbours (validator)
    assert abs(lightness[2] - lightness[0]) >= 4 * 0.06


@pytest.mark.parametrize("name", THEMES)
def test_hatch_lines_stand_out_from_their_fill(name):
    t = style.THEMES[name]
    for role in t.hatch:
        assert colorcheck.contrast(t.hatch_colour(role), t.role[role]) >= 3.0, role


@pytest.mark.parametrize("name", THEMES)
def test_model_colours_do_not_look_like_a_signal(name):
    t = style.THEMES[name]
    for model, m in t.model.items():
        for signal in ("voltage", "current", "temperature"):
            assert colorcheck.delta_e(m, t.signal[signal]) >= 12, (model, signal)


@pytest.mark.parametrize("name", THEMES)
def test_the_reference_line_stays_apart_from_soc_and_every_model(name):
    t = style.THEMES[name]
    ref = style.reference_style(t)["color"]
    assert colorcheck.contrast(ref, t.bg) >= 4.5
    for colour in [t.signal["soc"], *t.model.values()]:
        assert colorcheck.delta_e(ref, colour) >= 15, colour
        assert min(colorcheck.delta_e(ref, colour, k) for k in ("protan", "deutan")) >= 8, colour


@pytest.mark.parametrize("name", THEMES)
def test_feature_sets_differ_by_marker_not_by_hue(name):
    t = style.THEMES[name]
    marks = {fs: style.feature_marker(t, "ANN", fs) for fs in style.FEATURE_SETS}
    assert {m["markeredgecolor"] for m in marks.values()} == {t.model["ANN"]}
    assert marks["inst"]["markerfacecolor"] == t.bg  # hollow
    assert marks["hist"]["markerfacecolor"] == t.model["ANN"]  # filled
    assert marks["hist+q"]["marker"] != marks["hist"]["marker"]


def test_feature_set_labels_name_the_chosen_window():
    assert style.feature_set_text("hist", 600.0) == "V, T + 10 min history"
    assert style.feature_set_text("hist", 300.0) == "V, T + 5 min history"
    assert style.feature_set_text("hist", 75.0) == "V, T + 1.25 min history"
    assert style.feature_set_text("inst", 600.0) == "V, T now"
    assert style.feature_set_text("hist+q", 600.0) == "+ charge since load-on"
