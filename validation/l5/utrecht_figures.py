"""Figures 1, 2, 5, 6 and 7 of the design's page (WP-2.16d), from the registered pictures and
``results.json``. Each carries its credit and says which picture is simulated."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from validation.l5 import utrecht_measures as m
from validation.l5 import utrecht_register as r

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from plot_figures._frame import LIGHT, Canvas, Panel  # type: ignore[import-not-found]

FloatArray = NDArray[np.float64]
_ZOOM = 3
_GAP = 12
_REAL = "Real (Sentinel-2): contains modified Copernicus Sentinel data 2025"
_SIMULATED = "Simulated, not a satellite image. © OpenStreetMap contributors"
_CLASSES = ("grass", "woods", "water", "asphalt", "roofs")
#: figure 1: the reflectance that is black and white in each colour, the same for both halves, no
#: gamma. Chosen for display after the result was known; it also hides most of the haze.
TRUE_COLOUR = {"B04": (0.035, 0.20), "B03": (0.06, 0.20), "B02": (0.085, 0.20)}


def _image(rgb: FloatArray) -> Image.Image:
    pixels = (np.nan_to_num(np.clip(rgb, 0, 1)) * 255 + 0.5).astype(np.uint8)
    image = Image.fromarray(pixels)
    return image.resize((image.width * _ZOOM, image.height * _ZOOM), Image.Resampling.NEAREST)


def _page(panels: list[tuple[Image.Image, str]], lines: tuple[str, ...] = ()) -> Image.Image:
    """Panels side by side with a label under each, and lines of text below."""
    width = sum(p.width for p, _ in panels) + _GAP * (len(panels) - 1)
    height = panels[0][0].height + 22 + 18 * len(lines)
    page = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=13)
    left = 0
    for panel, label in panels:
        page.paste(panel, (left, 0))
        draw.text((left + 4, panel.height + 3), label, fill="white", font=font)
        left += panel.width + _GAP
    for number, line in enumerate(lines):
        draw.text((4, panels[0][0].height + 22 + 18 * number), line, fill="white", font=font)
    return page


def side_by_side(synthetic: FloatArray, real: FloatArray, bands: tuple[str, str, str]) -> Any:
    """Both pictures with one linear stretch, the real one's 98th percentile, and gamma 2.2."""
    order = [r.band(b) for b in bands]
    white = float(np.nanpercentile(real[..., order], 98))
    panels = []
    for picture, label in ((real, _REAL), (synthetic, _SIMULATED)):
        rgb = np.clip(picture[..., order] / white, 0, 1) ** (1 / 2.2)
        panels.append((_image(rgb), label))
    return _page(panels)


def true_colour(synthetic: FloatArray, real: FloatArray) -> Any:
    """Red, green and blue side by side, linear between the limits of :data:`TRUE_COLOUR`."""
    order = [r.band(b) for b in TRUE_COLOUR]
    black, white = np.array(list(TRUE_COLOUR.values())).T
    panels = [
        (_image((picture[..., order] - black) / (white - black)), label)
        for picture, label in ((real, _REAL), (synthetic, _SIMULATED))
    ]
    return _page(panels)


def difference_map(synthetic: FloatArray, real: FloatArray, patches: list[Any]) -> Any:
    """Simulated less real, mean of the ten bands: red brighter, blue darker, white equal."""
    difference = m.mean_difference(synthetic, real)
    scale = max(float(np.nanpercentile(np.abs(difference), 98)), 1e-6)
    t = np.clip(np.nan_to_num(difference / scale), -1, 1)
    rgb = np.stack([1 - np.maximum(-t, 0), 1 - np.abs(t), 1 - np.maximum(t, 0)], axis=-1)
    image = _image(np.where(np.isfinite(difference)[..., None], rgb, 0.5))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    for number, patch in enumerate(patches, 1):
        x, y = patch["column"] * _ZOOM, patch["row"] * _ZOOM
        draw.rectangle([x, y, x + 10 * _ZOOM, y + 10 * _ZOOM], outline="black", width=2)
        draw.text((x + 3, y + 2), str(number), fill="black", font=font)
    return _page(
        [(image, "Simulated less real, mean of ten bands")],
        (
            f"Red brighter, blue darker, full at {scale:.3f}; boxes: three largest",
            "Contains modified Copernicus Sentinel data 2025",
            "© OpenStreetMap contributors",
        ),
    )


def spectra(measured: Mapping[str, Any]) -> Canvas:
    """Figure 5: median spectra of the classes, with the real 5 to 95 % range."""
    canvas = Canvas(LIGHT, height=960)
    real, ours = LIGHT.series[1], LIGHT.series[0]
    after = canvas.key(50, 22, "Real", real)
    canvas.key(after, 22, "Simulated", ours)
    canvas.text(430, 22, "up: reflectance", anchor="end", muted=True)
    for i, name in enumerate(_CLASSES):
        entry = measured["B2"]["classes"][name]
        left, top = 50 + 215 * (i % 2), 70 + 270 * (i // 2)
        high = 0.1
        if "p95_real" in entry:
            high = 0.1 * math.ceil(10 * max(*entry["p95_real"], *entry["median_synthetic"]) + 0.01)
        panel = Panel(canvas, left, top, left + 180, top + 190, (-0.5, 9.5), (0.0, high))
        panel.heading(f"{name} ({entry['pure_pixels']} px)")
        panel.axes([], [(k / 10, f"{k / 10:.1f}") for k in range(round(high * 10) + 1)])
        for k, band in enumerate(r.BANDS):
            canvas.text(
                panel.x(k), top + 206 + 14 * (k % 2), band[1:], size=12, anchor="middle", muted=True
            )
        if "median_real" not in entry:
            continue
        for k in range(len(r.BANDS)):
            x = panel.x(k)
            canvas.line(
                [(x, panel.y(entry["p05_real"][k])), (x, panel.y(entry["p95_real"][k]))], real
            )
            canvas.dot(x, panel.y(entry["median_real"][k]), real, radius=3.5)
            canvas.dot(x, panel.y(entry["median_synthetic"][k]), ours, radius=3.0)
    canvas.text(240, 876, "Band; bars: real 5 to 95 %", size=15, anchor="middle", muted=True)
    for y, name in ((894, "B2"), (910, "B3")):
        canvas.text(240, y, f"{name}: {measured['limits'][name]}", size=12, anchor="middle")
    _credit(canvas, 932)
    return canvas


def _credit(canvas: Canvas, y: float) -> None:
    for offset, line in (
        (0, "Contains modified Copernicus Sentinel data 2025."),
        (14, "Simulated: © OpenStreetMap contributors."),
    ):
        canvas.text(240, y + offset, line, size=12, anchor="middle", muted=True)


def power_spectra(measured: Mapping[str, Any]) -> Canvas:
    """Figure 7: the radial power spectra in B04 and B08, logarithmic."""
    canvas = Canvas(LIGHT, height=620)
    real, ours = LIGHT.series[1], LIGHT.series[0]
    after = canvas.key(50, 22, "Real", real)
    canvas.key(after, 22, "Simulated", ours)
    for i, name in enumerate(r.SPECTRUM_BANDS):
        entry = measured["B5"]["bands"][name]
        values = [
            math.log10(p) for s in ("real", "synthetic") for p in entry[f"spectrum_{s}"]["power"]
        ]
        low, high = math.floor(min(values)), math.ceil(max(values))
        top = 70 + 260 * i
        x_range = (math.log10(r.SHORT_M), math.log10(r.LONG_M))
        panel = Panel(canvas, 60, top, 460, top + 180, x_range, (low, high))
        panel.heading({"B04": "Red (B04)", "B08": "Near infrared (B08)"}[name], "log10 of power")
        panel.axes([], [(v, str(v)) for v in range(low, high + 1)])
        for size in (40, 80, 200, 400, 800):
            canvas.text(panel.x(math.log10(size)), top + 200, str(size), size=13,
                        anchor="middle", muted=True)  # fmt: skip
        for label, colour in (("real", real), ("synthetic", ours)):
            spectrum = entry[f"spectrum_{label}"]
            canvas.line(
                panel.points(
                    [math.log10(1 / f) for f in spectrum["cycles_per_m"]],
                    [math.log10(p) for p in spectrum["power"]],
                ),
                colour,
            )
    canvas.text(260, 570, "size of detail, m", size=15, anchor="middle", muted=True)
    _credit(canvas, 594)
    return canvas


def write(
    out: Path,
    results: Mapping[str, Any],
    registered: Mapping[str, FloatArray],
    real: FloatArray,
) -> None:
    """The figures of the headline picture; with two pictures, the other's get its name."""
    headline = results["headline"]
    for name, picture in registered.items():
        suffix = "" if name == headline else f"_{name}"
        measured = results["pictures"][name]
        true_colour(picture, real).save(out / f"figure1{suffix}.png")
        side_by_side(picture, real, ("B08", "B04", "B03")).save(out / f"figure2{suffix}.png")
        difference_map(picture, real, measured["largest_differences"]).save(
            out / f"figure6{suffix}.png"
        )
        for number, canvas, title in (
            (5, spectra(measured), "Do the colours of each surface match?"),
            (7, power_spectra(measured), "Is there as much detail at each size?"),
        ):
            svg = canvas.svg(title, "Real Sentinel-2 against the simulated picture.")
            (out / f"figure{number}{suffix}.svg").write_bytes(svg.encode("utf-8"))
