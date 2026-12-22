"""The small figures of the report, drawn with Pillow (no plotting library is a dependency).

Two kinds: maps (expected, simulated, difference) for the scene cases, and bars per wavelength
for the consistency checks. The difference always has a scale of its own, centred on zero.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from validation.l1.geometry import FloatArray

_PANEL = 176
_GAP = 24
_INK, _MUTED, _SURFACE = (20, 20, 20), (110, 110, 110), (255, 255, 255)
_MASKED = (190, 190, 190)
_EXPECTED, _SIMULATED = (90, 90, 90), (43, 108, 196)
# sequential: dark to light; diverging: blue (too low), white, red (too high)
_SEQUENTIAL = ((20, 24, 60), (46, 82, 143), (58, 148, 160), (150, 203, 128), (250, 236, 120))
_DIVERGING = ((33, 85, 165), (140, 178, 226), (247, 247, 247), (240, 150, 130), (178, 30, 40))


def _colours(
    values: FloatArray, low: float, high: float, stops: tuple[tuple[int, int, int], ...]
) -> np.ndarray:
    """``(..., 3)`` colours; values outside the range are clipped, NaN is grey."""
    span = high - low
    t = np.full(values.shape, 0.5) if span <= 0 else (values - low) / span
    bad = ~np.isfinite(values)
    t = np.clip(np.where(bad, 0.0, t), 0.0, 1.0)
    at = np.linspace(0.0, 1.0, len(stops))
    rgb = np.stack([np.interp(t, at, [s[i] for s in stops]) for i in range(3)], axis=-1)
    rgb[bad] = _MASKED
    return np.round(rgb).astype(np.uint8)


def _font(size: int = 11) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def maps(
    path: Path,
    title: str,
    expected: FloatArray,
    simulated: FloatArray,
    mask: np.ndarray,
) -> None:
    """Expected, simulated and difference of one image ``(rows, columns)``.

    ``title`` names the quantity, wavelength and unit. Pixels outside ``mask`` (where nothing
    is expected) are grey.
    """
    expected = np.where(mask, expected, np.nan)
    simulated = np.where(mask, simulated, np.nan)
    difference = simulated - expected
    both = np.concatenate([expected[mask], simulated[mask]])
    low, high = float(both.min()), float(both.max())
    # a flat image must look flat: its noise belongs in the difference panel only
    least = 0.02 * max(abs(high), abs(low), 1e-3)
    if high - low < least:
        middle = (low + high) / 2
        low, high = middle - least / 2, middle + least / 2
    largest = float(np.abs(difference[mask]).max())
    bound = largest if largest > 0 else 1.0
    panels = (
        ("expected", expected, low, high, _SEQUENTIAL),
        ("simulated (mean of renders)", simulated, low, high, _SEQUENTIAL),
        ("simulated - expected", difference, -bound, bound, _DIVERGING),
    )
    rows, cols = expected.shape
    scale = max(1, _PANEL // max(rows, cols))
    width, height = cols * scale, rows * scale
    canvas = Image.new("RGB", (3 * _PANEL + 4 * _GAP, height + 84), _SURFACE)
    draw = ImageDraw.Draw(canvas)
    draw.text((_GAP, 6), title, fill=_INK, font=_font(12))
    for i, (name, values, a, b, stops) in enumerate(panels):
        x = _GAP + i * (_PANEL + _GAP)
        draw.text((x, 24), name, fill=_INK, font=_font())
        image = Image.fromarray(_colours(values, a, b, stops))
        canvas.paste(image.resize((width, height), Image.Resampling.NEAREST), (x, 40))
        bar = np.broadcast_to(np.linspace(a, b, _PANEL), (8, _PANEL))
        canvas.paste(Image.fromarray(_colours(bar, a, b, stops)), (x, height + 48))
        draw.rectangle((x, height + 48, x + _PANEL - 1, height + 55), outline=_MUTED)
        left, right = f"{a:.4g}", f"{b:.4g}"
        draw.text((x, height + 60), left, fill=_MUTED, font=_font())
        end = x + _PANEL - draw.textlength(right, font=_font())
        draw.text((end, height + 60), right, fill=_MUTED, font=_font())
    canvas.save(path, "PNG", optimize=True)


def bars(
    path: Path,
    title: str,
    labels: list[str],
    names: tuple[str, str],
    expected: FloatArray,
    simulated: FloatArray,
    standard_error: FloatArray,
    allowed: float,
) -> None:
    """Both sides of a consistency check per wavelength, and their difference.

    The right panel has its own scale; the whiskers are five standard errors. ``allowed`` is
    the difference the check accepts before noise; it is written out when it matters.
    """
    canvas = Image.new("RGB", (640, 232), _SURFACE)
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 6), title, fill=_INK, font=_font(12))
    draw.rectangle((16, 26, 24, 34), fill=_EXPECTED)
    draw.text((28, 24), names[0], fill=_INK, font=_font())
    draw.rectangle((16, 40, 24, 48), fill=_SIMULATED)
    draw.text((28, 38), names[1], fill=_INK, font=_font())
    top, base = 62, 196
    highest = float(max(np.abs(expected).max(), np.abs(simulated).max())) or 1.0
    for i, label in enumerate(labels):
        x = 30 + i * 90
        for k, (value, colour) in enumerate(((expected[i], _EXPECTED), (simulated[i], _SIMULATED))):
            y = base - (base - top) * max(float(value), 0.0) / highest
            draw.rectangle((x + 30 * k, y, x + 30 * k + 27, base), fill=colour)
        draw.text((x + 12, base + 6), label, fill=_INK, font=_font())
    draw.line((24, base, 300, base), fill=_MUTED)
    draw.text((24, top - 12), f"{highest:.4g}", fill=_MUTED, font=_font())
    difference = simulated - expected
    bound = float((np.abs(difference) + 5 * standard_error).max()) or 1.0
    middle = (top + base) / 2
    draw.text((360, 24), f"{names[1]} - {names[0]}", fill=_INK, font=_font())
    draw.text((360, 38), "own scale; whiskers: 5 standard errors", fill=_MUTED, font=_font())
    draw.line((360, middle, 620, middle), fill=_MUTED)
    if allowed > 1e-4 * highest:
        note = f"allowed before noise: +/-{allowed:.3g}"
        draw.text((360, 214), note, fill=_INK, font=_font())
    for value, y in ((bound, top), (0.0, middle), (-bound, base)):
        draw.text((360, y - 12), f"{value:+.3g}" if value else "0", fill=_MUTED, font=_font())

    def at(value: float) -> float:
        return middle - (middle - top) * value / bound

    for i, label in enumerate(labels):
        x = 440 + i * 70
        d, e = float(difference[i]), 5 * float(standard_error[i])
        draw.line((x, at(d - e), x, at(d + e)), fill=_INK)
        for end in (d - e, d + e):
            draw.line((x - 5, at(end), x + 5, at(end)), fill=_INK)
        draw.ellipse((x - 4, at(d) - 4, x + 4, at(d) + 4), fill=_SIMULATED)
        draw.text((x - 20, base + 6), label, fill=_INK, font=_font())
    canvas.save(path, "PNG", optimize=True)
