"""A shadow's edge with more and more samples, and the noise measured in the shadow."""

from __future__ import annotations

from typing import Any

from plot_figures import _render
from plot_figures._frame import SMALL, Canvas, Figure, Panel, Theme, rounded
from plot_figures.sun_height import RECIPE

COUNTS = (8, 32, 128, 512)
CROP = slice(22, 70), slice(12, 60)
"""Rows and columns shown: the edge of the shadow, enlarged so that the grain can be seen."""
PLACES = {"car_007": (1.2, 0.0)}
PIXEL_M, PIXELS = 0.05, 96
SEEDS = (101, 202)
"""Two renders of each count; their difference is noise, since the scene is the same."""


def compute() -> dict[str, Any]:
    import numpy as np

    pictures, noise = [], []
    with _render.car_park(RECIPE, tuple(PLACES)) as folder:
        _render.move(folder, PLACES)
        camera = _render.sensor(PIXEL_M, PIXELS, PIXELS)
        shadow, white = None, 0.0
        for count in reversed(COUNTS):
            pair = []
            for seed in SEEDS:
                run = _render.run_text(
                    "[radiance, shadow_fraction, instance_mask]",
                    hour="09:00",
                    samples=count,
                    seed=seed + count,
                )
                layers, _ = _render.render(
                    folder, camera, run, ("radiance", "shadow_fraction", "instance_mask")
                )
                pair.append(layers["radiance"][..., 1])
                if shadow is None:
                    shadow = (layers["shadow_fraction"] > 0.99) & (layers["instance_mask"] == 0)
                    lit = layers["radiance"][layers["shadow_fraction"] < 0.01]
                    white = float(np.percentile(lit, 99.0))
                if seed == SEEDS[0]:
                    shown = layers["radiance"][CROP]
            a, b = pair[0][shadow], pair[1][shadow]
            noise.insert(0, float(np.std(a - b) / np.sqrt(2) / np.mean((a + b) / 2)))
            # brighter than true, so that the grain in the shadow can be seen
            pictures.insert(0, _render.photo(shown, 0.45 * white))
    return rounded({"images": pictures, "samples": list(COUNTS), "noise": noise})


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    import math

    side, gap = 216.0, 16.0
    canvas = Canvas(theme, height=2 * (side + 34) + 300)
    for i, (count, png) in enumerate(zip(data["samples"], data["images"], strict=True)):
        x = 16 + (i % 2) * (side + gap)
        y = 34 + (i // 2) * (side + 34)
        canvas.text(x, y - 9, f"{count} samples per pixel", bold=True)
        canvas.image(x, y, side, side, png)
    top = 2 * (side + 34) + 62
    canvas.text(20, top - 28, "Noise in the shadow, share of its brightness", bold=True)
    percent = [100 * n for n in data["noise"]]
    high = float(2 * math.ceil(1.1 * percent[0] / 2))
    panel = Panel(canvas, 56, top, 420, top + 180, (0, len(percent) - 1), (0.0, high))
    panel.axes(
        tuple(range(len(percent))),
        [(v, f"{v:.0f}%") for v in (0, high / 2, high)],
        x_title="samples per pixel",
        x_labels=False,
    )
    for i, count in enumerate(data["samples"]):
        canvas.text(panel.x(i), top + 201, str(count), size=SMALL, anchor="middle", muted=True)
    points = panel.points(list(range(len(percent))), percent)
    canvas.line(points, theme.series[0], width=3)
    for x, y in points:
        canvas.dot(x, y, theme.series[0], radius=6)
    for i, value in enumerate(percent):
        canvas.text(points[i][0] + 8, points[i][1] - 10, f"{value:.1f}%")
    return canvas


FIGURE = Figure(
    name="samples",
    page="learn/noise.md",
    question="Why is my picture grainy, and what helps?",
    alt=(
        "The edge of a car's shadow on a car park, four times, with 8, 32, 128 and 512 samples "
        "per pixel. With 8 samples the shadow is grainy; with 512 it is smooth. A line below "
        "shows the noise in the shadow falling by more than half each time the samples are "
        "multiplied by four."
    ),
    compute=compute,
    draw=draw,
    credit="3D model: Daniel Zhabotinsky, CC BY 4.0, changed.",
)
