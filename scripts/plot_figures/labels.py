"""One picture of a car park and three of the labels that come with it."""

from __future__ import annotations

from typing import Any

from plot_figures import _render
from plot_figures._frame import Canvas, Figure, Theme, rounded, text_width

RECIPE = {"bays": 8, "occupancy": 0.75, "condition": 0.4, "seed": 5}
PIXEL_M, PIXELS = 0.1, 192
CLASSES = (
    ("vehicle", "car", (230, 159, 0)),
    ("tree", "tree or shrub", (0, 158, 115)),
    ("shrub", "tree or shrub", (0, 158, 115)),
    ("vegetation", "grass and plants", (240, 228, 66)),
    ("ground", "paving", (86, 180, 233)),
    ("kerb", "kerb and island", (204, 121, 167)),
    ("island", "kerb and island", (204, 121, 167)),
    ("building", "building", (213, 94, 0)),
    ("pole", "lamp post", (0, 114, 178)),
)
"""Class in the run's mask, the name in the figure, and its colour (Okabe and Ito)."""
OTHER = ("other", (128, 128, 128))


def compute() -> dict[str, Any]:
    import numpy as np

    with _render.car_park(RECIPE) as folder:
        run = _render.run_text(
            "[radiance, class_mask, abundance, shadow_fraction]", hour="09:00", samples=48
        )
        layers, summary = _render.render(
            folder,
            _render.sensor(PIXEL_M, PIXELS, PIXELS),
            run,
            ("radiance", "class_mask", "abundance", "shadow_fraction"),
        )
    names = summary["labels"]
    mask = layers["class_mask"]
    shown = {name: (label, colour) for name, label, colour in CLASSES}
    picture = np.zeros((*mask.shape, 3))
    keys: dict[str, tuple[int, int, int]] = {}
    car = np.zeros(mask.shape, bool)
    for value, name in names["class_mask"].items():
        here = mask == int(value)
        if not here.any():
            continue
        label, colour = shown.get(name, OTHER)
        picture[here] = np.array(colour) / 255
        keys[label] = colour
        car |= here & (name == "vehicle")
    asphalt = sum(
        layers["abundance"][..., i]
        for i, material in enumerate(names["abundance"])
        if "asphalt" in material or material == "pavement"
    )
    asphalt = np.where(car, 0.0, asphalt)
    shadow = layers["shadow_fraction"]
    white = float(np.percentile(layers["radiance"], 99.0))
    return rounded(
        {
            "images": [
                _render.photo(layers["radiance"], white),
                _render.png(picture),
                _render.png(asphalt),
                _render.png(shadow),
            ],
            "classes": [
                [label, _render.png(np.array([[colour]]) / 255)] for label, colour in keys.items()
            ],
            "car_share": float(car.mean()),
            "shadow_share": float(shadow.mean()),
            "asphalt_share": float(np.mean(asphalt)),
            "ground_m": PIXEL_M * PIXELS,
        }
    )


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    side, gap = 216.0, 16.0
    canvas = Canvas(theme, height=2 * (side + 34) + 96)
    titles = ("The picture", "Class of each pixel", "Share of asphalt", "Share in shadow")
    for i, (title, png) in enumerate(zip(titles, data["images"], strict=True)):
        x = 16 + (i % 2) * (side + gap)
        y = 34 + (i // 2) * (side + 34)
        canvas.text(x, y - 9, title, bold=True)
        canvas.image(x, y, side, side, png)
    x, y = 16.0, 2 * (side + 34) + 26
    for label, swatch in data["classes"]:
        wide = 21 + text_width(label, 16) + 18
        if x + wide > 472:
            x, y = 16.0, y + 26
        canvas.image(x, y - 12, 14, 14, swatch)
        canvas.text(x + 21, y, label)
        x += wide
    canvas.text(16, y + 30, "Grey pictures: black is none, white is all.", muted=True)
    return canvas


FIGURE = Figure(
    name="labels",
    page="learn/labels.md",
    question="What comes with a picture, to say what is in it?",
    alt=(
        "A simulated car park seen from above, four times. First the picture as a camera sees "
        "it. Then the same picture with one flat colour for each class: cars, paving, plants, "
        "kerbs. Then a grey picture that is white where the pixel is asphalt. Then one that is "
        "white where the pixel lies in shadow."
    ),
    compute=compute,
    draw=draw,
    credit=(
        "3D models: Comrade1280, Daniel Zhabotinsky and Sebastian ramirez muñoz, CC BY 4.0, "
        "changed; others CC0."
    ),
)
