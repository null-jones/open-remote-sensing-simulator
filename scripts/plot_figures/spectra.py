"""Four surfaces, by the share of light each gives back."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import DASHED, DOTTED, SMALL, Canvas, Figure, Panel, Theme, rounded

USGS = "usgs_splib07:splib07a_"
ASPHALT = USGS + "Asphalt_GDS376_Blck_Road_old_ASDFRa_AREF"
SHEET = USGS + "Plastic_Tarp_GDS339_Green_ASDFRa_AREF"
SAND = USGS + "Quartz_GDS74_Sand_Ottawa_BECKc_AREF"
WATER_DEPTH_M = 1.0
SUN_ZENITH_DEG = 30.0


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.core import SpectralGrid
    from orss.render.water_column import SUN, absorbing_column, depth_weights, pure_water
    from orss.services.find_data import use_data
    from orss.services.run.plan import open_materials
    from plot_figures import _light

    use_data()
    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    nm = grid.wavelength_nm
    pack = open_materials(None)
    if pack is None:
        raise SystemExit("spectra: the measured spectra are needed (orss data get)")

    def of_pack(spectrum: str) -> Any:
        return np.interp(nm, pack.grid.wavelength_nm, pack.get(spectrum).values)

    sheet = _light.release(SHEET, nm)

    sand = of_pack(SAND)
    column = absorbing_column(pure_water(None), nm, SUN_ZENITH_DEG)
    node, weight = depth_weights(WATER_DEPTH_M)
    down_and_up = np.einsum("k,kw->w", weight[0], column.b_z[SUN, node[0], 0])
    back = np.einsum("k,kw->w", weight[0], column.s[node[0]])
    cos_sun = np.cos(np.radians(SUN_ZENITH_DEG))
    water = np.pi * column.transmission_nadir * down_and_up * sand / (1 - back * sand) / cos_sun

    return rounded(
        {
            "wavelength_nm": nm,
            "grass": _light.grass(grid),
            "asphalt": of_pack(ASPHALT),
            "green_sheet": sheet,
            "water": np.maximum(water, 0.0),
            "sand": sand,
            "water_depth_m": WATER_DEPTH_M,
            "sun_zenith_deg": SUN_ZENITH_DEG,
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=470)
    orange, blue, purple = theme.series
    after = canvas.key(20, 24, "grass", theme.ink)
    canvas.key(after + 20, 24, "green plastic sheet", purple, dash=DOTTED)
    after = canvas.key(20, 50, "old asphalt", orange, dash=DASHED)
    canvas.key(after + 20, 50, "1 m of clear water over sand", blue)
    nm = data["wavelength_nm"]
    panel = Panel(canvas, 48, 118, 450, 410, (400, 2500), (0.0, 0.7))
    canvas.text(20, 88, "Share of light given back", bold=True)
    canvas.area(
        [(panel.x(400), 118), (panel.x(700), 118), (panel.x(700), 410), (panel.x(400), 410)],
        theme.muted, opacity=0.14,
    )  # fmt: skip
    canvas.text(panel.x(550), 111, "visible", size=SMALL, anchor="middle", muted=True)
    panel.axes(
        (400, 700, 1000, 1500, 2000, 2500),
        [(v / 5, f"{20 * v}%") for v in range(4)],
        x_title="wavelength, nanometres",
    )
    canvas.line(panel.points(nm, data["asphalt"]), orange, dash=DASHED, width=2.5)
    canvas.line(panel.points(nm, data["green_sheet"]), purple, dash=DOTTED, width=3)
    canvas.line(panel.points(nm, data["grass"]), theme.ink, width=2)
    canvas.line(panel.points(nm, data["water"]), blue, width=3.5)
    return canvas


FIGURE = Figure(
    name="spectra",
    page="learn/reflectance.md",
    question="How can a sensor tell grass from something green?",
    alt=(
        "The share of light given back from 400 to 2500 nanometres by grass, old asphalt, a "
        "green plastic sheet and clear water 1 metre deep over sand. In visible light grass "
        "and the green sheet both have a small bump near 550 nanometres. Past 700 nanometres "
        "they differ: grass rises to a high shelf and dips near 1450 and 1900, the sheet has "
        "sharp dips of its own. Asphalt is low and smooth. Water over sand is bright in blue "
        "and green and falls to almost nothing past 800 nanometres."
    ),
    credit=(
        "Grass, asphalt, sheet and sand: USGS Spectral Library 7, public domain. Water "
        "computed by ORSS; "
        "below 700 nm its absorption is a rough stand-in, not a measurement."
    ),
    compute=compute,
    draw=draw,
)
