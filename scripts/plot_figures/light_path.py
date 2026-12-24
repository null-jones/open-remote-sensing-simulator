"""The way of the light from the sun to a number, with the numbers of one band."""

from __future__ import annotations

import math
from typing import Any

from plot_figures._frame import SMALL, Canvas, Figure, Theme, rounded, text_width

PRESET = "wyvern_dragonette_004"
BAND = "b669"
HOUR, MINUTE = 10, 30


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.core import SpectralGrid
    from orss.instrument import (
        band_set_from_spec,
        detector_parameters_from_spec,
        signal_electrons,
    )
    from orss.services.specs.presets import load_preset
    from plot_figures import _light

    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    spec = load_preset("sensor", PRESET)
    ids = [band.id for band in spec.band_table()]
    index = ids.index(BAND)
    bands = band_set_from_spec(spec, grid)
    weights = bands.weights[index]

    def mean(values: Any) -> float:
        return float(np.sum(weights * values) / np.sum(weights))

    t, sun = _light.tables(grid, HOUR, MINUTE)
    grass = _light.grass(grid)
    ground, leaving, at_sensor = _light.over_flat_ground(t, grass)
    path = t.path_radiance_w_m2_sr_nm
    params = detector_parameters_from_spec(spec)
    electrons = float(signal_electrons(at_sensor, grid, bands, params)[index])
    number = int(
        min(max(round(electrons / params.gain_electrons_per_dn + params.bias_dn), 0), params.max_dn)
    )
    values = {
        "sun": mean(t.solar_irradiance_toa_w_m2_nm),
        "ground": mean(ground),
        "leaving": mean(leaving),
        "surviving": mean(at_sensor - path),
        "air_light": mean(path),
        "at_sensor": mean(at_sensor),
        "electrons": electrons,
    }
    return {
        **rounded(values),
        "number": number,
        "bits": params.bit_depth,
        "gain_electrons_per_dn": rounded(params.gain_electrons_per_dn),
        "bias_dn": rounded(params.bias_dn),
        "band_centre_nm": float(spec.band_table()[index].center_nm),
        "solar_zenith_deg": rounded(float(sun.solar_zenith_deg)),
        "earth_sun_distance_au": rounded(float(sun.earth_sun_distance_au), 5),
    }


def _sun(canvas: Canvas, x: float, y: float) -> None:
    orange = canvas.theme.series[0]
    for i in range(12):
        a = math.tau * i / 12
        canvas.line(
            [(x + 25 * math.cos(a), y + 25 * math.sin(a)),
             (x + 34 * math.cos(a), y + 34 * math.sin(a))],
            orange, width=3,
        )  # fmt: skip
    canvas.dot(x, y, orange, radius=19)


def _air(canvas: Canvas, y: float, text: str) -> None:
    blue = canvas.theme.series[1]
    canvas.area([(12, y), (468, y), (468, y + 42), (12, y + 42)], blue, opacity=0.14)
    canvas.text(140, y + 26, text, size=SMALL)


def _grass(canvas: Canvas, x: float, y: float) -> None:
    green = canvas.theme.accent
    canvas.area([(x - 46, y), (x + 46, y), (x + 38, y + 12), (x - 38, y + 12)], green, opacity=0.35)
    for i in range(11):
        at = x - 40 + 8 * i
        high = 16 + 9 * ((i * 7) % 3)
        lean = 5 if i % 2 else -4
        canvas.line([(at, y), (at + lean / 2, y - high * 0.6), (at + lean, y - high)], green)


def _satellite(canvas: Canvas, x: float, y: float) -> None:
    ink, blue = canvas.theme.ink, canvas.theme.series[1]
    for left in (x - 46, x + 16):
        canvas.rect(left, y - 9, 30, 18, blue)
        canvas.line([(left + 10, y - 9), (left + 10, y + 9)], canvas.theme.background, width=1.5)
        canvas.line([(left + 20, y - 9), (left + 20, y + 9)], canvas.theme.background, width=1.5)
    canvas.line([(x - 17, y), (x + 17, y)], ink)
    canvas.rect(x - 11, y - 13, 22, 26, ink)
    canvas.area([(x - 7, y + 13), (x + 7, y + 13), (x + 11, y + 23), (x - 11, y + 23)], ink,
                opacity=1)  # fmt: skip


def _arrow(canvas: Canvas, x: float, top: float, bottom: float) -> None:
    colour = canvas.theme.muted
    canvas.line([(x, top), (x, bottom)], colour, width=2.5)
    up = 8 if bottom > top else -8
    canvas.line([(x - 7, bottom - up), (x, bottom), (x + 7, bottom - up)], colour, width=2.5)


def _value(canvas: Canvas, y: float, name: str, value: str, unit: str) -> None:
    canvas.text(140, y, name)
    canvas.text(140, y + 31, value, size=26, bold=True)
    canvas.text(140 + text_width(value, 26) + 10, y + 31, unit, size=SMALL, muted=True)


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=652)
    x = 70.0
    light = "W per m² per nm"
    towards = "W per m² per sr per nm"
    _sun(canvas, x, 48)
    _value(canvas, 34, "1  Sunlight above the air", f"{data['sun']:.2f}", light)
    _air(canvas, 86, "the air scatters and absorbs some")
    _arrow(canvas, x, 88, 154)
    _value(canvas, 152, "2  Reaches flat ground", f"{data['ground']:.2f}", light)
    _grass(canvas, x, 204)
    share = 100 * math.pi * data["leaving"] / data["ground"]
    _value(canvas, 232, f"3  Grass reflects {share:.1f}% of it", f"{data['leaving']:.4f}", towards)
    _arrow(canvas, x, 216, 404)
    _air(canvas, 298, "on the way out, the air takes some")
    canvas.area([(12, 340), (468, 340), (468, 366), (12, 366)], theme.series[1], opacity=0.14)
    canvas.text(140, 358, f"and adds light of its own: {data['air_light']:.4f}", size=SMALL)
    _satellite(canvas, x, 424)
    _value(canvas, 396, "4  Arrives at the satellite", f"{data['at_sensor']:.4f}", towards)
    canvas.line([(16, 450), (464, 450)], theme.line, width=1)
    canvas.text(140, 472, "Inside the camera", bold=True, muted=True)
    canvas.line([(x - 26, 478), (x + 26, 478)], theme.ink, width=3)
    canvas.line([(x - 26, 478), (x - 9, 506), (x + 9, 506), (x + 26, 478)], theme.ink)
    for dx, dy in ((-9, 516), (6, 520), (-1, 532), (13, 534), (-14, 535)):
        canvas.dot(x + dx, dy, theme.series[2], radius=5)
    _value(canvas, 498, "5  Light frees electrons", f"{data['electrons']:,.0f}", "electrons")
    _arrow(canvas, x, 546, 572)
    canvas.rect(x - 34, 578, 68, 46, theme.ink, outline=True)
    canvas.text(x, 608, f"{data['number']}", size=22, anchor="middle", bold=True)
    largest = 2 ** data["bits"] - 1
    _value(
        canvas, 578, "6  The digital number in the file", f"{data['number']}",
        f"on a scale from 0 to {largest}",
    )  # fmt: skip
    return canvas


FIGURE = Figure(
    name="light-path",
    page="learn/sunlight-to-number.md",
    question="Where does the number in a pixel come from?",
    alt=(
        "A drawing from top to bottom, for one red band over grass, with a number at each step. "
        "The sun gives about 1.5 watts per square metre per nanometre above the air; less "
        "reaches the ground. The grass reflects a few percent of it. On the way up the air "
        "takes some and adds light of its own. A camera on a satellite turns what arrives "
        "into electrons, and the electrons into a whole number from 0 to 1023."
    ),
    credit=(
        "Grass spectrum: USGS Spectral Library 7, public domain. Sun: TSIS-1 "
        "HSRS (LASP), CC BY 4.0. Camera: the Dragonette-004 preset, whose aperture and "
        "exposure time are assumed."
    ),
    compute=compute,
    draw=draw,
)
