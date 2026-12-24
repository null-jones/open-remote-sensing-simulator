"""The contrast a dark patch loses to the sideways spread of light: the reference tracer's table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from plot_figures._frame import (
    DASHES,
    SMALL,
    Canvas,
    Figure,
    Panel,
    Theme,
    rounded,
)

_TABLE = Path(__file__).resolve().parents[2] / "validation" / "reference_water_spread.json"
SHOWN = (
    ("coastal_5m", "turbid coastal water, 5 m"),
    ("clear_10m", "clear water, 10 m"),
    ("pure_5m", "pure water, 5 m"),
)


def compute() -> dict[str, Any]:
    """The nadir view, sun at 30 degrees, the patch seen at its centre; from the stored table."""
    table = json.loads(_TABLE.read_text("utf-8"))
    entries = {e["case"]: e for e in table["entries"] if e["view_zenith_deg"] == 0}
    seen = [entries[case]["sources"]["sun_30"]["centre"] for case, _ in SHOWN]
    contrast = [patch["contrast"]["value"] for patch in seen]
    return rounded({"sides": table["sides_in_depths"], "contrast": contrast})


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=392)
    canvas.text(20, 26, "Contrast that is left of a dark patch", bold=True)
    canvas.text(20, 48, "Dark patch in bright sand, seen from above", size=SMALL, muted=True)
    panel = Panel(canvas, 64, 70, 456, 270, (0.0, len(data["sides"]) - 1.0), (0.4, 1.0))
    ticks = [(value / 100, f"{value} %") for value in (40, 60, 80, 100)]
    panel.axes([], ticks, x_labels=False)
    for i, side in enumerate(data["sides"]):
        canvas.text(panel.x(i), 290, f"{side:g}", size=SMALL, anchor="middle", muted=True)
    canvas.text(256, 310, "side of the patch, in water depths", size=SMALL, anchor="middle",
                muted=True)  # fmt: skip
    for k, ((_, name), row) in enumerate(zip(SHOWN, data["contrast"], strict=True)):
        colour = theme.series[k]
        canvas.line(panel.points(range(len(row)), row), colour, width=3, dash=DASHES[k])
        for i, value in enumerate(row):
            canvas.dot(panel.x(i), panel.y(value), colour)
        canvas.key(56, 340 + 22 * k, name, colour, dash=DASHES[k])
    return canvas


FIGURE = Figure(
    name="water-spread",
    page="science/physics/water-reference.md",
    question="How small a patch of bottom can a level water column still get right?",
    alt=(
        "The share of its contrast that a dark square patch in bright sand keeps, against the "
        "side of the patch in water depths, for three waters. In turbid coastal water 5 metres "
        "deep a patch half a depth wide keeps half of it and one of four depths nearly all. "
        "Clear water 10 metres deep takes a fifth from the smallest patch. Pure water takes "
        "almost nothing."
    ),
    compute=compute,
    draw=draw,
)
