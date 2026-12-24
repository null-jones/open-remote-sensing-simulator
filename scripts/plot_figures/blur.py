"""A white line one pixel wide: without blur, as Sentinel-2A sees it, and softer."""

from __future__ import annotations

import base64
import io
from typing import Any

from plot_figures._frame import SMALL, Canvas, Figure, Theme, rounded

PRESET, BAND = "sentinel2a_msi", "b04"
"""Its MTF at Nyquist was measured in flight (ESA Sentinel-2 L1C Data Quality Report, Table 9)."""
SOFTER_MTF = 0.1
"""Of the made-up camera: a round system MTF at Nyquist."""
SHOWN = 9
"""Pixels drawn, the line in the middle."""


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.instrument import apply_blur
    from orss.instrument.sensor_blur import blur_from_sensor
    from orss.instrument.spec.models import SensorSpec
    from orss.services.specs.presets import load_preset

    margin = 16
    line = np.zeros((1 + 2 * margin, SHOWN + 2 * margin))
    line[:, margin + SHOWN // 2] = 1.0
    rows = [{"name": "No blur", "share": line[0, margin : margin + SHOWN]}]
    real = load_preset("sensor", PRESET)
    softer = real.model_dump(mode="json", exclude_none=True)
    softer["optics"]["blur"] = {
        "type": "mtf_at_nyquist",
        "across_track": SOFTER_MTF,
        "along_track": SOFTER_MTF,
    }
    for name, spec in (
        ("Sentinel-2A, as measured", real),
        ("A softer camera (made up)", SensorSpec.model_validate(softer)),
    ):
        gsd = spec.camera.gsd_m
        blur = blur_from_sensor(
            spec, image_gsd_m=gsd, full_gsd_m=gsd, altitude_m=spec.platform.altitude_m
        )
        kernel = blur.kernels[[b.id for b in spec.band_table()].index(BAND)]
        half = kernel.shape[0] // 2
        cut = line[margin - half : margin + half + 1, margin - half : margin + SHOWN + half]
        out = apply_blur(cut[:, :, None], kernel[None])[0, :, 0]
        rows.append({"name": name, "share": out})
    return rounded({"rows": rows, "softer_mtf": SOFTER_MTF})


def _squares(shares: list[float]) -> str:
    """The pixels as greys: dark asphalt, and the line's light on it (sRGB, gamma 2.2)."""
    import numpy as np
    from PIL import Image

    linear = 0.06 + 0.82 * np.clip(np.array(shares), 0.0, 1.0)
    grey = (linear ** (1 / 2.2) * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(grey[None, :]).save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=392)
    side = 48.0
    left = (480 - SHOWN * side) / 2
    canvas.text(left, 26, "A white line, one pixel wide, on asphalt", bold=True)
    canvas.text(left, 48, "The numbers: percent of the line's light in each pixel", size=SMALL,
                muted=True)  # fmt: skip
    for i, row in enumerate(data["rows"]):
        top = 92 + i * 104
        canvas.text(left, top - 10, row["name"], bold=True)
        canvas.image(left, top, SHOWN * side, side, _squares(row["share"]))
        canvas.rect(left, top, SHOWN * side, side, theme.line, outline=True, stroke=1)
        for k, share in enumerate(row["share"]):
            percent = round(100 * share)
            if percent:
                canvas.text(left + (k + 0.5) * side, top + side + 20, f"{percent}", size=SMALL,
                            anchor="middle")  # fmt: skip
    return canvas


FIGURE = Figure(
    name="blur",
    page="learn/pixels.md",
    question="Why are edges soft in a sharp image?",
    alt=(
        "A row of nine pixels across a white line one pixel wide, three times. Without blur only "
        "the middle pixel is white and holds all of the line's light. With the blur of "
        "Sentinel-2A and of a softer made-up camera the middle pixel is grey and its neighbours "
        "are lighter than the asphalt: the light of the line is spread over several pixels."
    ),
    credit=(
        "Sentinel-2A: MTF at Nyquist of band 4, 0.32 across the line, measured in flight (ESA "
        "Sentinel-2 L1C Data Quality Report, issue 128.0, Table 9). The softer camera is made "
        "up: MTF 0.1."
    ),
    compute=compute,
    draw=draw,
)
