"""One car and one tree with the sun at three heights, and the light on the ground over a day."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from plot_figures import _render
from plot_figures._frame import Canvas, Figure, Panel, Theme, rounded

HOURS = ("07:00", "09:00", "12:00")
"""UTC, on 21 June in London."""
CURVE = ("05:30", "06:00", "07:00", "08:00", "09:00", "10:00", "11:00", "12:00",
         "13:00", "14:00", "15:00", "16:00", "17:00", "18:00", "18:30")  # fmt: skip
RECIPE = {"bays": 8, "occupancy": 1.0, "condition": 0.3, "seed": 5}
PLACES = {"car_007": (2.2, -1.0), "tree_2": (-2.0, 1.0)}
PIXEL_M, PIXELS = 0.05, 240
SAMPLES = 48


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.atmosphere import solar_position
    from orss.core import SpectralGrid
    from plot_figures import _light

    pictures, heights = [], []
    with _render.car_park(RECIPE, tuple(PLACES)) as folder:
        _render.move(folder, PLACES)
        camera = _render.sensor(PIXEL_M, PIXELS, PIXELS)
        white = None
        for hour in reversed(HOURS):
            run = _render.run_text("[radiance]", hour=hour, samples=SAMPLES)
            layers, _ = _render.render(folder, camera, run, ("radiance",))
            if white is None:  # one stretch for all three, set at midday
                white = float(np.percentile(layers["radiance"], 99.0))
            pictures.insert(0, _render.photo(layers["radiance"], white))
    grid = SpectralGrid.regular(375.0, 2500.0, 5.0)
    nm = grid.wavelength_nm
    hours, total, zenith = [], [], []
    for text in CURVE:
        hour, minute = (int(x) for x in text.split(":"))
        when = datetime(2024, 6, 21, hour, minute, tzinfo=UTC)
        position = solar_position(when, _light.LATITUDE_DEG, _light.LONGITUDE_DEG)
        if position.solar_zenith_deg > 70.0:
            continue
        tables, _ = _light.tables(grid, hour, minute)
        hours.append(hour + minute / 60)
        zenith.append(position.solar_zenith_deg)
        total.append(np.trapezoid(tables.global_horizontal_irradiance_w_m2_nm(), nm))
    for text in HOURS:
        hour, minute = (int(x) for x in text.split(":"))
        when = datetime(2024, 6, 21, hour, minute, tzinfo=UTC)
        position = solar_position(when, _light.LATITUDE_DEG, _light.LONGITUDE_DEG)
        heights.append(90.0 - position.solar_zenith_deg)
    return rounded(
        {
            "images": pictures,
            "heights_deg": heights,
            "hour_utc": hours,
            "zenith_deg": zenith,
            "light_w_m2": total,
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    side, gap = 144.0, 8.0
    canvas = Canvas(theme, height=side + 68 + 300)
    for i, (hour, height, png) in enumerate(
        zip(HOURS, data["heights_deg"], data["images"], strict=True)
    ):
        x = 16 + i * (side + gap)
        canvas.text(x, 22, f"{hour} UTC", bold=True)
        canvas.image(x, 32, side, side, png)
        canvas.text(x, 32 + side + 22, f"sun {height:.0f}° up", muted=True)
    top = side + 68 + 62
    canvas.text(20, top - 28, "Light on flat ground, watts per square metre", bold=True)
    panel = Panel(canvas, 56, top, 450, top + 190, (4, 20), (0.0, 1000.0))
    panel.axes(
        (4, 8, 12, 16, 20),
        [(v, f"{v:.0f}") for v in (0, 250, 500, 750, 1000)],
        x_title="hour of 21 June in London, UTC",
    )
    canvas.line(panel.points(data["hour_utc"], data["light_w_m2"]), theme.ink, width=3)
    for hour, colour in zip(HOURS, theme.series, strict=True):
        at = int(hour[:2])
        value = data["light_w_m2"][data["hour_utc"].index(at)]
        canvas.dot(panel.x(at), panel.y(value), colour, radius=6)
    return canvas


FIGURE = Figure(
    name="sun-height",
    page="learn/sun-and-shadow.md",
    question="What does the time of day do to a picture?",
    alt=(
        "The same simulated car and tree seen from above three times, on 21 June in London. At "
        "07:00 the sun is low, the picture is darker and the shadows are long. At 09:00 the "
        "shadows are shorter. At 12:00 the picture is brightest and the shadows are small. Below, "
        "the light on flat ground rises from the morning to a peak at noon and falls again."
    ),
    compute=compute,
    draw=draw,
    credit=(
        "3D models: Daniel Zhabotinsky (car), CC BY 4.0, changed; Rob Tuytel and Rico Cilliers "
        "(tree), CC0. Sun: TSIS-1 HSRS (LASP), CC BY 4.0."
    ),
)
