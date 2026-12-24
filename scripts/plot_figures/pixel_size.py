"""The same car park in pixels of four sizes, and what one 10 m pixel holds."""

from __future__ import annotations

import base64
import io
import os
import tempfile
from pathlib import Path
from typing import Any

from plot_figures._frame import Canvas, Figure, Theme, rounded, text_width

FINE_M = 0.25
COLUMNS = 160
SIZES = (
    (0.25, "0.25 m", "a low aircraft"),
    (1.25, "1.25 m", "WorldView Legion"),
    (5.0, "5 m", "Dragonette"),
    (10.0, "10 m", "Sentinel-2"),
)
"""Pixel size, how it is written, and who has about that size at best."""
RECIPE = {"bays": 48, "occupancy": 0.75, "condition": 0.4, "seed": 5}

_SENSOR = f"""
kind: sensor
schema_version: 0
metadata: {{name: Quarter-metre camera}}
bands:
  type: list
  items:
    - {{id: blue, name: Blue, center_nm: 490, fwhm_nm: 60}}
    - {{id: green, name: Green, center_nm: 560, fwhm_nm: 40}}
    - {{id: red, name: Red, center_nm: 665, fwhm_nm: 40}}
camera: {{type: framing, focal_length_mm: 10, pixel_pitch_um: 5, columns: {COLUMNS}, rows: {COLUMNS}}}
platform: {{altitude_m: {FINE_M * 10 / 0.005:g}}}
"""  # noqa: E501
_RUN = """
kind: run
schema_version: 0
metadata: {name: Pixel size}
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
acquisition:
  time_utc: "2024-06-21T10:30:00Z"
  place: {latitude_deg: 51.5, longitude_deg: -0.1}
seed: 11
outputs: [toa_reflectance, abundance, class_mask]
"""


def _means(values: Any, block: int) -> Any:
    """The mean of each ``block`` by ``block`` pixels: what a pixel that much larger receives."""
    rows, columns = values.shape[0] // block, values.shape[1] // block
    return values.reshape(rows, block, columns, block, -1).mean(axis=(1, 3))


def _png(colour: Any, white: float) -> str:
    import numpy as np
    from PIL import Image

    shown = np.clip(colour / white, 0.0, 1.0) ** (1 / 2.2)
    buffer = io.BytesIO()
    Image.fromarray((shown * 255).round().astype(np.uint8)).save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def compute() -> dict[str, Any]:
    import json

    import numpy as np

    from orss.io import read_zarr
    from orss.scene.recipes.assets import install_assets
    from orss.services.find_data import use_data
    from orss.services.recipes import asset_library, recipe_document
    from orss.services.run import run_file

    use_data()
    library = asset_library()
    if library is None:
        raise SystemExit("pixel-size: the 3D models are needed (orss data get models)")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
        here = Path(folder)
        scene = recipe_document("car_park", RECIPE, library)
        install_assets(scene.document, library, here)
        (here / "scene.yaml").write_text(scene.text, "utf-8")
        (here / "sensor.yaml").write_text(_SENSOR, "utf-8")
        (here / "pixels.run.yaml").write_text(_RUN, "utf-8")
        run_file(here / "pixels.run.yaml", here / "out")
        labels = json.loads((here / "out" / "summary.json").read_text("utf-8"))["labels"]
        with read_zarr(here / "out" / "product.zarr") as product:
            colour = np.asarray(product["toa_reflectance"][:, :], float)[..., ::-1]
            abundance = np.asarray(product["abundance"][:, :], float)
            classes = np.asarray(product["class_mask"][:, :])
    vehicle = next(int(i) for i, name in labels["class_mask"].items() if name == "vehicle")
    return result(colour, abundance, labels["abundance"], classes == vehicle)


def _kind(material: str) -> str:
    if "line_paint" in material or "yellow_paint" in material:
        return "white lines"
    planted = ("grass", "soil", "thatch", "plant", "dirt", "weeds", "bark")
    return "plants and soil" if any(p in material for p in planted) else "paving"


def result(colour: Any, abundance: Any, materials: list[str], cars: Any) -> dict[str, Any]:
    import numpy as np

    kinds = ("paving", "cars", "white lines", "plants and soil")
    shares = np.zeros((*cars.shape, len(kinds)))
    for i, material in enumerate(materials):
        shares[..., kinds.index(_kind(material))] += np.where(cars, 0.0, abundance[..., i])
    shares[..., 1] = cars
    coarse = _means(shares, round(10 / FINE_M))
    # the 10 m pixel with the most even mixture is the one to look at
    evenness = -np.sum(coarse * np.log(np.maximum(coarse, 1e-9)), axis=-1)
    row, column = np.unravel_index(np.argmax(evenness), evenness.shape)
    held = coarse[row, column]
    white = float(np.percentile(colour, 99.0))
    return rounded(
        {
            "images": [_png(_means(colour, round(m / FINE_M)), white) for m, _, _ in SIZES],
            "marked": [int(row), int(column)],
            "shares": dict(zip(kinds, held / held.sum(), strict=True)),
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    side, gap = 212.0, 16.0
    canvas = Canvas(theme, height=2 * (side + 34) + 152)
    row, column = data["marked"]
    for i, ((_, size, who), png) in enumerate(zip(SIZES, data["images"], strict=True)):
        x = 20 + (i % 2) * (side + gap)
        y = 34 + (i // 2) * (side + 34)
        canvas.text(x, y - 9, size, bold=True)
        canvas.text(x + text_width(size, 16) + 12, y - 9, who, size=15, muted=True)
        canvas.image(x, y, side, side, png)
        cell = side / 4
        at = (x + column * cell + 3, y + row * cell + 3, cell - 6, cell - 6)
        canvas.rect(*at, "#000000", outline=True, stroke=5)
        canvas.rect(*at, "#ffffff", outline=True, stroke=2.5)
    top = 2 * (side + 34) + 34
    canvas.text(20, top, "What is in the marked 10 m pixel", bold=True)
    colours = (theme.muted, *theme.series)
    x, left, line = 20.0, 20.0, top + 66
    shares = [s for s in data["shares"].items() if s[1] >= 0.005]
    for (kind, share), colour in zip(shares, colours, strict=False):
        wide = share * (2 * side + gap)
        canvas.rect(x, top + 14, max(wide - 2, 1), 26, colour)
        x += wide
        label = f"{kind} {100 * share:.0f}%"
        if left + 22 + text_width(label, 16) > 464:
            left, line = 20.0, line + 26
        canvas.rect(left, line - 12, 14, 14, colour)
        canvas.text(left + 21, line, label)
        left += 21 + text_width(label, 16) + 18
    return canvas


FIGURE = Figure(
    name="pixel-size",
    page="learn/pixels.md",
    question="What can I still see when the pixels get larger?",
    alt=(
        "The same simulated car park, 40 metres wide, four times. With 0.25 metre pixels each car "
        "is clear. With 1.25 metre pixels cars are short bright and dark dashes. With 5 and 10 "
        "metre pixels only grey squares are left. A bar shows what one 10 metre pixel holds: "
        "about half paving, a quarter cars, a quarter plants and soil, and a few white lines."
    ),
    compute=compute,
    draw=draw,
    credit=(
        "3D models: Comrade1280, Daniel Zhabotinsky and Sebastian ramirez muñoz, CC BY 4.0, "
        "changed; others CC0."
    ),
)
