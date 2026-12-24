"""What three satellites see of the same grass."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import Canvas, Figure, Panel, Theme, rounded

SENSORS = (
    ("sentinel2a_msi", "Sentinel-2A", ()),
    ("worldview_legion", "WorldView Legion", ("pan",)),
    ("wyvern_dragonette_004", "Dragonette-004", ()),
)
"""Preset, name, and bands left out (the panchromatic band would cover all the others)."""
SPECTRUM = "ecosis:5b9931c0a78fc802388fd41b"
START_NM, STOP_NM = 400.0, 1000.0


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.core import SpectralGrid
    from orss.instrument import band_set_from_spec
    from orss.services.find_data import use_data
    from orss.services.run.plan import open_materials
    from orss.services.specs.presets import load_preset

    use_data()
    pack = open_materials(None)
    if pack is None:
        raise SystemExit("bands: the measured spectra are needed (orss data get)")
    lawn = pack.get(SPECTRUM)
    grid = SpectralGrid.regular(350.0, 2500.0, 1.0)
    values = np.interp(grid.wavelength_nm, pack.grid.wavelength_nm, lawn.values)
    shown = np.arange(START_NM, STOP_NM + 1.0, 5.0)
    curves = {}
    for preset, name, left_out in SENSORS:
        spec = load_preset("sensor", preset)
        bands = band_set_from_spec(spec, grid)
        rows = []
        for band, response in zip(spec.band_table(), bands.weights, strict=True):
            if band.id in left_out or not START_NM < band.center_nm < STOP_NM:
                continue
            inside = np.flatnonzero(response > 0.01 * response.max())
            nm = grid.wavelength_nm[inside]
            # about 25 points are enough to draw a band
            keep = np.unique(np.linspace(0, inside.size - 1, min(inside.size, 25)).astype(int))
            rows.append(
                {
                    "centre_nm": float(band.center_nm),
                    "wavelength_nm": nm[keep],
                    "response": (response / response.max())[inside][keep],
                    "reflectance": float(
                        np.sum(response * np.nan_to_num(values)) / np.sum(response)
                    ),
                }
            )
        curves[preset] = {"name": name, "bands": rows}
    return rounded(
        {
            "grass": {
                "spectrum": SPECTRUM,
                "wavelength_nm": shown,
                "reflectance": np.interp(shown, grid.wavelength_nm, values),
            },
            "sensors": curves,
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=560)
    canvas.key(48, 26, "the grass", theme.ink)
    canvas.swatch(168, 26, "a band", theme.accent)
    canvas.dot(283, 21, theme.accent)
    canvas.text(295, 26, "what the band records")
    grass = data["grass"]
    for row, sensor in enumerate(data["sensors"].values()):
        top = 78 + row * 156
        panel = Panel(canvas, 48, top, 450, top + 108, (START_NM, STOP_NM), (0.0, 0.5))
        panel.heading(sensor["name"], f"{len(sensor['bands'])} bands in this range")
        last = row == len(data["sensors"]) - 1
        for band in sensor["bands"]:
            nm = band["wavelength_nm"]
            shape = panel.points(nm, [0.47 * r for r in band["response"]])
            foot = panel.y(0)
            canvas.area([(shape[0][0], foot), *shape, (shape[-1][0], foot)], theme.accent)
        panel.axes(
            (400, 500, 600, 700, 800, 900, 1000),
            ((0.0, "0%"), (0.25, "25%"), (0.5, "50%")),
            x_labels=last,
            x_title="wavelength, nanometres" if last else "",
        )
        canvas.line(panel.points(grass["wavelength_nm"], grass["reflectance"]), theme.ink)
        for band in sensor["bands"]:
            canvas.dot(panel.x(band["centre_nm"]), panel.y(band["reflectance"]), theme.accent)
    return canvas


FIGURE = Figure(
    name="bands",
    page="learn/spectral-bands.md",
    question="Why do two satellites give different numbers for the same grass?",
    alt=(
        "The measured reflectance of a lawn from 400 to 1000 nanometres, three times, under the "
        "bands of Sentinel-2A, WorldView Legion and Dragonette-004. The grass is dark in "
        "visible light and rises steeply near 700 nanometres. Sentinel-2A and Legion have a few "
        "bands, some wide; Dragonette has many narrow ones, which follow the steep rise. Each "
        "dot is the mean of the grass over one band."
    ),
    credit="Grass spectrum: P. E. Dennison and M. E. Gardner (EcoSIS), ODC-By 1.0.",
    compute=compute,
    draw=draw,
)
