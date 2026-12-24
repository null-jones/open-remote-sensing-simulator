"""Sand under more and more water, and under other waters."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import DASHED, DOTTED, SMALL, Canvas, Figure, Panel, Theme, rounded
from plot_figures._render import png

SAND = "usgs_splib07:splib07a_Quartz_GDS74_Sand_Ottawa_BECKc_AREF"
SUN_ZENITH_DEG = 30.0
DEPTHS_M = (1.0, 3.0, 10.0)
OTHERS = (
    ("clear_sea", "clear sea"),
    ("green_lake", "green lake"),
    ("bog_lake", "bog lake"),
    ("river_mouth", "river mouth"),
)
OTHER_DEPTH_M = 3.0
BRIGHTER = 1.6
"""The patches are shown this much brighter, so that the dark ones can be told apart."""


def _colour(wavelength_nm: Any, share: Any) -> Any:
    """The sRGB colour, 0 to 1, of a surface that gives back ``share`` of the light."""
    import numpy as np

    from orss.services.scene3d.colour import linear_to_srgb, reflectance_to_linear_rgb

    rgb = reflectance_to_linear_rgb(wavelength_nm, share)
    assert rgb is not None  # noqa: S101 - the grid covers the visible
    return linear_to_srgb(np.clip(rgb * BRIGHTER, 0, 1))


def compute() -> dict[str, Any]:
    """The share of sunlight that comes straight up, with the sun 30 degrees from the zenith;
    no light mirrored by the surface."""
    import numpy as np

    from orss.core import SpectralGrid
    from orss.render.water_column import SUN, pure_water
    from orss.render.water_document import document_optics
    from orss.render.water_solver import water_column
    from orss.scene.spec.water import WaterBody
    from orss.services.find_data import use_data
    from plot_figures import _light

    use_data()
    nm = SpectralGrid.regular(400.0, 800.0, 5.0).wavelength_nm
    sand = _light.release(SAND, nm)
    cos_sun = np.cos(np.radians(SUN_ZENITH_DEG))

    def seen(optics: Any, depth_m: float) -> Any:
        column = water_column(optics, nm, SUN_ZENITH_DEG)
        upward = column.below(SUN, depth_m, 0.0, 0.0, sand)[0]
        return np.pi * column.transmission_nadir * upward / cos_sun

    clear = pure_water("fresh")
    spectra = [sand] + [seen(clear, d) for d in DEPTHS_M]
    others = [
        seen(document_optics(WaterBody(preset=p, bottom={"depth": OTHER_DEPTH_M})), OTHER_DEPTH_M)
        for p, _ in OTHERS
    ]
    return rounded(
        {
            "wavelength_nm": nm,
            "depth_m": [0.0, *DEPTHS_M],
            "clear": spectra,
            "clear_colour": [_colour(nm, s) for s in spectra],
            "other_name": [name for _, name in OTHERS],
            "other": others,
            "other_colour": [_colour(nm, s) for s in others],
            "other_depth_m": OTHER_DEPTH_M,
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=640)
    orange, blue, purple = theme.series
    names = ("dry sand", "1 m", "3 m", "10 m")
    styles = ((theme.ink, None), (orange, DASHED), (blue, None), (purple, DOTTED))
    after = 20.0
    for name, (colour, dash) in zip(names, styles, strict=True):
        after = canvas.key(after, 58, name, colour, dash=dash)
    canvas.text(20, 26, "Deeper water gives less of the sand back", bold=True)
    panel = Panel(canvas, 48, 82, 450, 300, (400, 800), (0.0, 0.7))
    panel.axes(
        (400, 500, 600, 700, 800),
        [(v / 5, f"{20 * v}%") for v in range(4)],
        x_title="wavelength, nanometres",
    )
    for spectrum, (colour, dash) in zip(data["clear"], styles, strict=True):
        canvas.line(panel.points(data["wavelength_nm"], spectrum), colour, dash=dash, width=2.5)

    def patches(y: float, title: str, labels: list[str], colours: list[Any]) -> None:
        canvas.text(20, y, title, bold=True)
        for i, (label, colour) in enumerate(zip(labels, colours, strict=True)):
            x = 20 + i * 112
            canvas.image(x, y + 14, 104, 72, png([[colour]]))
            canvas.rect(x, y + 14, 104, 72, theme.line, outline=True, stroke=1)
            canvas.text(x + 52, y + 108, label, size=SMALL, anchor="middle")

    patches(384, "The colour in clear water", list(names), data["clear_colour"])
    patches(522, "The same sand, 3 m down", data["other_name"], data["other_colour"])
    return canvas


FIGURE = Figure(
    name="water-depth",
    page="learn/water-colour.md",
    question="Why does deep water look dark?",
    alt=(
        "Above, the share of light given back from 400 to 800 nanometres by dry sand and by "
        "the same sand under 1, 3 and 10 metres of clear water. The deeper it is, the lower "
        "the curve, and the red end goes first. Below, the colours: sandy, pale greenish, "
        "turquoise and deep blue as the water gets deeper. Then the same sand 3 metres down "
        "in a clear sea, a green lake, a bog lake and a river mouth: turquoise, green, nearly "
        "black and brown."
    ),
    credit=(
        "Sand: USGS Spectral Library 7, public domain. Water computed by ORSS; below 700 nm "
        "the absorption of clear water is a rough stand-in, not a measurement."
    ),
    compute=compute,
    draw=draw,
)
