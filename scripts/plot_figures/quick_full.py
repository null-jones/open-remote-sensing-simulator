"""The same corner of a car park at Quick and at Full, and how long each took."""

from __future__ import annotations

import time
from typing import Any

from plot_figures import _render
from plot_figures._frame import Canvas, Figure, Theme, rounded

RECIPE = {"bays": 24, "occupancy": 0.75, "condition": 0.4, "seed": 5}
PIXEL_M, PIXELS = 0.05, 640
"""A Full picture of 640 pixels a side, 32 m; Quick is 320."""
CROP = 0.18
"""The share of each side of the picture that is shown."""


def compute() -> dict[str, Any]:
    import numpy as np

    pictures, seconds, columns = [], [], []
    with _render.car_park(RECIPE) as folder:
        camera = _render.sensor(PIXEL_M, PIXELS, PIXELS)
        run = _render.run_text("[radiance]", samples=64)
        _render.render(folder, camera, run, ("radiance",), preview=True)  # loads the data
        white = None
        for preview in (False, True):
            start = time.monotonic()
            layers, _ = _render.render(folder, camera, run, ("radiance",), preview=preview)
            seconds.insert(0, time.monotonic() - start)
            radiance = layers["radiance"]
            rows, cols = radiance.shape[:2]
            columns.insert(0, cols)
            if white is None:
                white = float(np.percentile(radiance, 99.7))
            high, wide = round(rows * CROP), round(cols * CROP)
            top, left = (rows - high) // 2, (cols - wide) // 2
            pictures.insert(0, _render.photo(radiance[top : top + high, left : left + wide], white))
    return rounded({"images": pictures, "seconds": seconds, "columns": columns})


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    side, gap = 216.0, 16.0
    canvas = Canvas(theme, height=side + 96)
    for i, (name, png, seconds, columns) in enumerate(
        zip(("Quick", "Full"), data["images"], data["seconds"], data["columns"], strict=True)
    ):
        x = 16 + i * (side + gap)
        canvas.text(x, 24, name, bold=True)
        canvas.image(x, 34, side, side, png)
        canvas.text(x, 34 + side + 24, f"{seconds:.0f} s")
        canvas.text(x, 34 + side + 48, f"{columns} pixels a side", muted=True)
    return canvas


FIGURE = Figure(
    name="quick-full",
    page="guides/choose.md",
    question="What do I give up with a Quick picture?",
    alt=(
        "The same part of a simulated car park twice. The Quick picture is coarser and "
        "grainier. The Full picture is sharper and smoother. Under each is the time it took."
    ),
    compute=compute,
    draw=draw,
    credit=(
        "3D models: Comrade1280, Daniel Zhabotinsky and Sebastian ramirez muñoz, CC BY 4.0, "
        "changed; others CC0."
    ),
)
