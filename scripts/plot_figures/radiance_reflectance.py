"""The same grass in the morning and in the evening."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import DASHED, SMALL, Canvas, Figure, Panel, Theme, rounded

TIMES = (("morning", 10, 30), ("evening", 17, 0))


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.core import SpectralGrid
    from plot_figures import _light

    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    grass = _light.grass(grid)
    out: dict[str, Any] = {"wavelength_nm": grid.wavelength_nm, "reflectance": grass}
    for name, hour, minute in TIMES:
        t, sun = _light.tables(grid, hour, minute)
        _, _, at_sensor = _light.over_flat_ground(t, grass)
        out[name] = {
            "solar_zenith_deg": float(sun.solar_zenith_deg),
            "radiance": np.asarray(at_sensor),
        }
    return rounded(out)


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=560)
    after = canvas.key(48, 26, "10:30 (UTC)", theme.series[1])
    canvas.key(after, 26, "17:00 (UTC)", theme.series[0], dash=DASHED)
    nm = data["wavelength_nm"]
    ticks = (400, 1000, 1500, 2000, 2500)
    canvas.text(56, 62, "Light reaching the satellite", bold=True)
    canvas.text(56, 84, "W per m² per sr per nm", size=SMALL, muted=True)
    top = Panel(canvas, 56, 98, 450, 288, (400, 2500), (0.0, 0.25))
    top.axes(ticks, [(v, f"{v:g}") for v in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)], x_labels=False)
    for name, colour, dash in (
        ("morning", theme.series[1], None),
        ("evening", theme.series[0], DASHED),
    ):
        canvas.line(top.points(nm, data[name]["radiance"]), colour, dash=dash)
    below = Panel(canvas, 56, 336, 450, 500, (400, 2500), (0.0, 0.8))
    below.heading("What the grass reflects")
    below.axes(
        ticks,
        [(v / 5, f"{20 * v}%") for v in range(5)],
        x_title="wavelength, nanometres",
    )
    canvas.line(below.points(nm, data["reflectance"]), theme.ink)
    canvas.text(below.x(1500), below.y(0.6), "the same at both times", size=SMALL, muted=True)
    return canvas


FIGURE = Figure(
    name="radiance-reflectance",
    page="learn/sunlight-to-number.md",
    question="Why is there reflectance as well as radiance?",
    alt=(
        "Two charts from 400 to 2500 nanometres for the same grass. Above, the light reaching a "
        "satellite at 10:30 and at 17:00: the same shape, with the evening curve much lower. "
        "Below, the share of light the grass reflects: one curve, because it does not change "
        "with the time of day."
    ),
    credit=(
        "Grass spectrum: USGS Spectral Library 7, public domain. Sun: TSIS-1 "
        "HSRS (LASP), CC BY 4.0. Gases: calculated by ORSS from HITRAN."
    ),
    compute=compute,
    draw=draw,
)
