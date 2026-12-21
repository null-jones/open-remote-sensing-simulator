"""Draw every starter class (spectra, median, sources) on one sheet, for a person to check.

    mise exec -- uv run python scripts/starter_contact_sheet.py OPENSPECLIB_DIR OUTPUT.png

Thin lines are single reflectance spectra coloured by collection, black their median; for leaf
classes the teal lines are the transmittance of the same leaves (dark teal: median). Shaded bands
are the water-vapour ranges, which are not required to be measured; gaps in a line are
unmeasured. The image shows third-party
spectra: keep it local unless their attributions travel with it (``pack.attributions``).
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from orss.materials import (
    OPAQUE_WATER_VAPOUR_NM,
    MaterialPack,
    load_starter_definition,
    starter_pack,
    starter_transmittance_pack,
)

TRANSMITTANCE = (0, 150, 150)
COLOURS = {
    "ecosis": (31, 119, 180),
    "ecostress": (214, 39, 40),
    "madlib": (44, 160, 44),
    "slum": (255, 127, 14),
    "usgs_splib07": (148, 103, 189),
    "orss_synthetic": (90, 90, 90),
}
WIDTH, HEIGHT, COLUMNS = 480, 300, 4
LEFT, RIGHT, TOP, BOTTOM = 40, 12, 46, 24


def _lines(
    pen: ImageDraw.ImageDraw,
    point: Callable[[float, float], tuple[float, float]],
    wavelength_nm: NDArray[np.float64],
    values: NDArray[np.float64],
    colour: tuple[int, int, int],
    width: int,
) -> None:
    """Draw one spectrum as separate segments, so that unmeasured ranges stay blank."""
    path: list[tuple[float, float]] = []
    for wl, value in zip(wavelength_nm, values, strict=True):
        if value == value:
            path.append(point(float(wl), float(value)))
            continue
        if len(path) > 1:
            pen.line(path, fill=colour, width=width)
        path = []
    if len(path) > 1:
        pen.line(path, fill=colour, width=width)


def draw(pack: MaterialPack, transmittance: MaterialPack | None = None) -> Image.Image:
    """The sheet of ``pack``'s starter classes, in the order of the definition."""
    definition = load_starter_definition()
    names = list(definition.classes)
    rows = (len(names) + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (COLUMNS * WIDTH, rows * HEIGHT + 24), "white")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=11)
    x = 8
    for collection, colour in COLOURS.items():
        pen.rectangle([x, 8, x + 12, 16], fill=colour)
        pen.text((x + 16, 5), collection, fill="black", font=small)
        x += 140
    w = pack.grid.wavelength_nm
    for index, name in enumerate(names):
        ox, oy = (index % COLUMNS) * WIDTH, (index // COLUMNS) * HEIGHT + 24
        entry = definition.classes[name]
        spectra = [pack.get(i) for i in entry.ids]
        values = np.array([s.values for s in spectra], dtype=np.float64)
        top = max(0.2, float(np.ceil(np.nanmax(values) * 5.0) / 5.0))
        x0, x1, y0, y1 = ox + LEFT, ox + WIDTH - RIGHT, oy + TOP, oy + HEIGHT - BOTTOM

        def point(
            wl: float,
            v: float,
            x0: int = x0,
            x1: int = x1,
            y0: int = y0,
            y1: int = y1,
            top: float = top,
        ) -> tuple[float, float]:
            return (
                x0 + (wl - w[0]) / (w[-1] - w[0]) * (x1 - x0),
                y1 - v / top * (y1 - y0),
            )

        for low, high in OPAQUE_WATER_VAPOUR_NM:
            pen.rectangle([point(low, top), point(high, 0.0)], fill=(232, 232, 232))
        pen.rectangle([x0, y0, x1, y1], outline=(120, 120, 120))
        for wl in (500, 1000, 1500, 2000, 2500):
            px = point(wl, 0.0)[0]
            pen.line([px, y1, px, y1 + 4], fill="black")
            pen.text((px - 14, y1 + 6), str(wl), fill="black", font=small)
        for v in (0.0, top / 2, top):
            pen.text((ox + 6, point(w[0], v)[1] - 6), f"{v:.1f}", fill="black", font=small)
        for spectrum, row in zip(spectra, values, strict=True):
            colour = COLOURS.get(spectrum.record.collection_id, (0, 0, 0))
            _lines(pen, point, w, row, colour, 1)
        _lines(pen, point, w, np.median(values, axis=0), (0, 0, 0), 2)
        if transmittance is not None and entry.pairs:
            through = np.array([transmittance.get(t).values for _, t in entry.pairs], np.float64)
            for row in through:
                _lines(pen, point, w, row, TRANSMITTANCE, 1)
            _lines(pen, point, w, np.median(through, axis=0), (0, 70, 70), 2)
        counts = Counter(s.record.collection_id for s in spectra)
        pen.text((ox + LEFT, oy + 6), f"{name}  (n={len(spectra)})", fill="black", font=font)
        sources = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        pen.text((ox + LEFT, oy + 24), f"{entry.test}; {sources}", fill="black", font=small)
    return sheet


def main(arguments: list[str]) -> int:
    """Build the starter pack from ``arguments[0]`` and write the sheet to ``arguments[1]``."""
    if len(arguments) != 2:
        sys.stderr.write("usage: starter_contact_sheet.py OPENSPECLIB_DIR OUTPUT.png\n")
        return 2
    pack = starter_pack(arguments[0])
    pairs = load_starter_definition().leaf_pairs()
    transmittance = starter_transmittance_pack(arguments[0]) if pairs else None
    draw(pack, transmittance).save(arguments[1], optimize=True)
    sys.stdout.write(f"wrote {arguments[1]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
