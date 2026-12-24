"""Where a camera's noise comes from, at each brightness, for a made-up camera."""

from __future__ import annotations

from typing import Any

from plot_figures import _light
from plot_figures._frame import DASHES, SMALL, Canvas, Figure, Panel, Theme, rounded

LOW, HIGH, COUNT = 0.0005, 0.25, 40
"""Radiance in W m-2 sr-1 nm-1: from deep shadow to a bright roof."""


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.core import SpectralGrid
    from orss.instrument import (
        analytic_snr,
        band_set_from_spec,
        detector_parameters_from_spec,
        signal_electrons,
    )

    spec = _light.example_camera()
    grid = SpectralGrid.regular(550.0, 780.0, 1.0)
    bands = band_set_from_spec(spec, grid)
    detector = detector_parameters_from_spec(spec)
    radiance = np.geomspace(LOW, HIGH, COUNT)
    flat = np.ones_like(grid.wavelength_nm)
    electrons = np.array(
        [signal_electrons(level * flat, grid, bands, detector)[0] for level in radiance]
    )
    budget = analytic_snr(electrons, detector)

    def percent(variance: Any) -> Any:
        return 100 * np.sqrt(variance) / electrons

    return rounded(
        {
            "radiance": radiance,
            "electrons": electrons,
            "light": percent(budget.shot_variance_e2),
            "reading": percent(budget.read_variance_e2 + budget.dark_variance_e2),
            "rounding": percent(budget.quantisation_variance_e2 + 0 * electrons),
            "total": percent(budget.total_variance_e2),
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    import math

    orange, blue, purple = theme.series
    canvas = Canvas(theme, height=448)
    after = canvas.key(20, 24, "all noise", theme.ink)
    canvas.key(after + 20, 24, "from the light itself", orange, dash=DASHES[1])
    after = canvas.key(20, 50, "from reading", blue, dash=DASHES[2])
    canvas.key(after + 20, 50, "from rounding", purple)
    canvas.text(20, 88, "Noise, as a share of the signal", bold=True)
    low, high = math.log10(data["radiance"][0]), math.log10(data["radiance"][-1])
    panel = Panel(canvas, 64, 108, 450, 388, (low, high), (-1.0, 2.0))
    panel.axes(
        tuple(math.log10(v) for v in (0.001, 0.01, 0.1)),
        [(v, f"{10**v:g}%") for v in (-1, 0, 1, 2)],
        x_title="brightness (radiance), W per m² sr nm",
        x_labels=False,
    )
    for value in (0.001, 0.01, 0.1):
        canvas.text(
            panel.x(math.log10(value)), 409, f"{value:g}", size=SMALL, anchor="middle", muted=True
        )
    xs = [math.log10(v) for v in data["radiance"]]
    for key, colour, dash, width in (
        ("light", orange, DASHES[1], 2.5),
        ("reading", blue, DASHES[2], 3.0),
        ("rounding", purple, None, 2.0),
        ("total", theme.ink, None, 3.0),
    ):
        ys = [math.log10(v) if v > 0 else float("nan") for v in data[key]]
        ys = [y if -1.0 <= y <= 2.0 else float("nan") for y in ys]
        canvas.line(panel.points(xs, ys), colour, dash=dash, width=width)
    return canvas


FIGURE = Figure(
    name="sensor-noise",
    page="learn/noise.md",
    question="Where does a camera's noise come from?",
    alt=(
        "The noise of a made-up camera as a share of its signal, against brightness. All noise "
        "falls as the scene gets brighter. In the dark the noise of reading the detector is the "
        "largest part. In bright light the noise of the light itself is the largest. Rounding to "
        "whole numbers is always smaller than the noise of reading."
    ),
    compute=compute,
    draw=draw,
    credit="The camera is made up: the one of the first page, with 20 electrons of read noise.",
)
