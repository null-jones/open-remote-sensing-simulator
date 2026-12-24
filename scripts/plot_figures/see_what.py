"""The pixel size of every shipped sensor beside the size of everyday things."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import SMALL, Canvas, Figure, Theme, rounded, text_width

SENSORS = (
    ("worldview_legion", "WorldView Legion"),
    ("safran_seeing230_ident", "SEEING 230"),
    ("wyvern_dragonette_004", "Dragonette"),
    ("sentinel2a_msi", "Sentinel-2"),
    ("landsat8_oli", "Landsat 8"),
)
MODELS = (
    ("estate_midsize", "a car"),
    ("truck_box_cabover", "a lorry"),
    ("rural_two_storey_house", "a house"),
)
FIELD_M = 50.0
"""A small field, one side."""


def compute() -> dict[str, Any]:
    from orss.scene.recipes._parking import LINE_M
    from orss.services.find_data import use_data
    from orss.services.recipes import asset_library
    from orss.services.specs.presets import load_preset

    use_data()
    library = asset_library()
    if library is None:
        raise SystemExit("see-what: the 3D models are needed (orss data get models)")
    things = [["a painted line", LINE_M]]
    for asset_id, name in MODELS:
        asset = library.assets.get(asset_id)
        if asset is None:
            raise SystemExit(f"see-what: the library has no {asset_id}")
        things.append([name, max(asset.length_m, asset.width_m)])
    things.append(["a small field", FIELD_M])
    sensors = []
    for preset, name in SENSORS:
        spec = load_preset("sensor", preset)
        sizes = [b.native_gsd_m or spec.camera.gsd_m for b in spec.band_table()]
        sensors.append([name, float(min(sizes)), float(max(sizes))])
    return rounded({"things": things, "sensors": sensors})


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    import math

    things, sensors = data["things"], data["sensors"]
    canvas = Canvas(theme, height=112 + 34 * len(things) + 34 * len(sensors) + 74)
    left, right = 176.0, 452.0

    def x(metres: float) -> float:
        return left + (math.log10(metres) - math.log10(0.05)) / math.log10(100 / 0.05) * (
            right - left
        )

    y = 30.0
    canvas.text(16, y, "Things: how long they are", bold=True)
    for name, size in things:
        y += 34
        canvas.text(16, y, name)
        canvas.line([(left, y - 5), (x(size), y - 5)], theme.series[0], width=10)
        label = f"{size:g} m" if size < 1 else f"{size:.0f} m"
        after = x(size) + 10
        if after + text_width(label, 16) > 476:
            after = x(size) - 8 - text_width(label, 16)
        canvas.text(after, y, label) if after > x(size) else canvas.text(
            x(size), y - 16, label, anchor="end", size=SMALL, muted=True
        )
    y += 52
    canvas.text(16, y, "Sensors: the side of one pixel", bold=True)
    for name, finest, coarse in sensors:
        y += 34
        canvas.text(16, y, name)
        canvas.line([(x(finest), y - 5), (x(coarse), y - 5)], theme.series[1], width=4)
        canvas.dot(x(finest), y - 5, theme.series[1], radius=6)
        canvas.dot(x(coarse), y - 5, theme.series[1], radius=6)
    bottom = y + 16
    for metres in (0.1, 1, 10, 100):
        canvas.line([(x(metres), bottom), (x(metres), bottom + 5)], theme.muted, width=1)
        canvas.text(x(metres), bottom + 21, f"{metres:g}", size=SMALL, anchor="middle", muted=True)
    canvas.text(
        (left + right) / 2, bottom + 43, "metres (each step is ten times)", size=SMALL,
        anchor="middle", muted=True,
    )  # fmt: skip
    return canvas


FIGURE = Figure(
    name="see-what",
    page="guides/choose.md",
    question="What can each sensor make out?",
    alt=(
        "Bars show how long a painted line, a car, a lorry, a house and a small field are. "
        "Below them dots show the pixel size of five sensors on the same scale: from about a "
        "third of a metre for WorldView Legion's sharpest band to 60 metres for "
        "Sentinel-2's coarsest bands. A "
        "car is longer than the finest pixels and shorter than those of Sentinel-2."
    ),
    compute=compute,
    draw=draw,
    credit="Model sizes are those of the library's models. The field is a round 50 m.",
)
