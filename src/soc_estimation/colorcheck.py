"""Colour checks that guard the palette in tests (decision D24).

- WCAG 2.x relative luminance and contrast ratio.
- OKLab colour difference x100 (B. Ottosson, "A perceptual color space for image processing",
  2020).
- Colour-vision deficiency by the Machado, Oliveira and Fernandes (2009) matrices at severity
  1.0, applied in linear RGB.

These are the formulas of the dataviz skill's validate_palette.py, whose gates the palette
must pass: normal-vision difference >= 15 and protan/deutan difference >= 8 for colours shown
together, and >= 3:1 contrast for data marks.
"""

from __future__ import annotations

import math

MACHADO = {
    "protan": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deutan": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
}

Rgb = tuple[float, float, float]


def _srgb(hex_colour: str) -> Rgb:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return r, g, b


def _to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_rgb(hex_colour: str) -> Rgb:
    r, g, b = (_to_linear(c) for c in _srgb(hex_colour))
    return r, g, b


def relative_luminance(hex_colour: str) -> float:
    r, g, b = linear_rgb(hex_colour)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two colours (1 to 21)."""
    hi, lo = sorted((relative_luminance(a), relative_luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def oklab(rgb: Rgb) -> Rgb:
    r, g, b = rgb
    lms = (
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
    )
    l_, m_, s_ = (math.copysign(abs(v) ** (1 / 3), v) for v in lms)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def simulate(hex_colour: str, kind: str) -> Rgb:
    """Linear RGB as seen with protanopia or deuteranopia (severity 1.0)."""
    rgb = linear_rgb(hex_colour)
    r, g, b = (
        min(1.0, max(0.0, sum(m * c for m, c in zip(row, rgb, strict=True))))
        for row in MACHADO[kind]
    )
    return r, g, b


def delta_e(a: str, b: str, kind: str | None = None) -> float:
    """OKLab distance x100, for normal vision (kind None) or a simulated deficiency."""
    pa = oklab(simulate(a, kind) if kind else linear_rgb(a))
    pb = oklab(simulate(b, kind) if kind else linear_rgb(b))
    return 100 * math.dist(pa, pb)
