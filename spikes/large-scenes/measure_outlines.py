"""Outlines (buildings, ground areas) as a CSV with a WKT column, which GIS programs open.

    python measure_outlines.py COUNT SCRATCH_DIRECTORY

A deliberately small reader: digits, signs, points, spaces, commas and brackets only.
"""

import re
import sys
from pathlib import Path

import common
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

WKT = re.compile(r"POLYGON \(\([-0-9., ]+\)(?:, \([-0-9., ]+\))*\)")
CORNERS = 9  # an L with a bay: what a mapped house has, more or less


def rings(text: str) -> list[np.ndarray]:
    if not WKT.fullmatch(text):
        raise SystemExit(f"not a polygon: {text[:60]!r}")
    out = []
    for ring in text[10:-2].split("), ("):
        numbers = np.array(ring.replace(",", " ").split(), dtype=np.float64)
        if len(numbers) % 2 or len(numbers) < 6 or not np.isfinite(numbers).all():
            raise SystemExit("a ring needs at least three corners of two numbers")
        out.append(numbers.reshape(-1, 2))
    return out


def main() -> None:
    count, folder = int(sys.argv[1]), Path(sys.argv[2])
    from orss.scene.polygon import make_polygon

    angle = np.arange(CORNERS) * 2 * np.pi / CORNERS
    shape = np.stack([6 * np.cos(angle), 5 * np.sin(angle)], axis=1)
    lines = ["id,choice,outline,top_m"]
    for k, xy in enumerate(common.places(count, 18.0)):
        ring = ", ".join(f"{x:.2f} {y:.2f}" for x, y in shape + xy)
        lines.append(f'w{100000 + k},brick,"POLYGON (({ring}))",6.0')
    path = folder / f"outlines{count}.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    watch = common.Watch(scene="outlines", count=count, corners=count * CORNERS)
    watch.record["csv_mb"] = round(path.stat().st_size / 2**20, 2)
    types = {
        "id": pa.string(),
        "choice": pa.string(),
        "outline": pa.string(),
        "top_m": pa.float64(),
    }
    with watch.step("read_csv"):
        found = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(column_types=types))
    with watch.step("parse_outlines"):
        shapes = [rings(text) for text in found["outline"].to_pylist()]
    with watch.step("check_outlines"):  # what validation does for every extruded polygon today
        for found_rings in shapes:
            outer, *holes = (tuple(map(tuple, r.tolist())) for r in found_rings)
            make_polygon(outer, tuple(holes))
    watch.show()


if __name__ == "__main__":
    main()
