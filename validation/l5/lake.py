"""Step A's side check: a lake at Utrecht (Sentinel-2A) beside ORSS's floor for a black one.

    mise exec -- uv run python -m validation.l5.lake --data data/sentinel2

Opens the lake's window of the Utrecht picture, and nothing else of it, only once ORSS's
prediction (``stored/dark_water_predicted.json``) is committed. Of the window, only the pixels
that lie wholly inside the water of the Maarsseveense Plassen (OpenStreetMap, as of the image's
time, not committed: ODbL) are used, with half a pixel more round each as a shore margin. The
result, ``stored/dark_water_results.json``, is reported, not judged.

The predicted range is a **floor**, not a prediction of a real lake: it is for a black lake with
no reflection at its surface, so a real one (water-leaving light, glint) should lie above it.

It shows how much the sky and the surroundings contribute.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.geo.frames import LocalFrame, from_utm
from orss.osm import Polygon, features_from_extract, read_osm
from validation.l5 import crops, jp2
from validation.l5.desert import BANDS, DATA, read

PREDICTION = DATA / "dark_water_predicted.json"
FRAME = LocalFrame(52.1440, 5.0840)
#: a lake of the Plassen is at least this large, m2 (the ditches and ponds round them are not)
MINIMUM_AREA_M2 = 100_000.0
BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


def inside_ring(x: FloatArray, y: FloatArray, ring: Sequence[tuple[float, float]]) -> BoolArray:
    """Whether each point is inside a ring (even-odd rule)."""
    result = np.zeros(x.shape, dtype=bool)
    xs, ys = np.array([p[0] for p in ring]), np.array([p[1] for p in ring])
    for x0, y0, x1, y1 in zip(xs, ys, np.roll(xs, -1), np.roll(ys, -1), strict=True):
        crosses = (y0 > y) != (y1 > y)
        if not crosses.any():
            continue
        at = x0 + (y - y0) / (y1 - y0 if y1 != y0 else 1.0) * (x1 - x0)
        result ^= crosses & (x < at)
    return result


def inside_water(x: FloatArray, y: FloatArray, polygons: Sequence[Polygon]) -> BoolArray:
    """Whether each point is in the water: in an outer ring and in none of its holes."""
    result = np.zeros(x.shape, dtype=bool)
    for polygon in polygons:
        part = inside_ring(x, y, polygon.outer)
        for hole in polygon.holes:
            part &= ~inside_ring(x, y, hole)
        result |= part
    return result


def water_polygons(osm: Path) -> list[Polygon]:
    """The large water of the extract."""
    features = features_from_extract(read_osm(osm), FRAME)
    found = [p for w in features.water_areas for p in w.polygons if p.area_m2 >= MINIMUM_AREA_M2]
    if not found:
        raise ValueError("the extract holds no lake")
    return found


def water_pixels(
    window: crops.Window, epsg: int, resolution_m: int, polygons: Sequence[Polygon]
) -> BoolArray:
    """The pixels of ``resolution_m`` of the window whose area, grown by half a pixel on every
    side, is water at all of nine points."""
    step = 60 // resolution_m
    rows, cols = window.rows * step, window.cols * step
    offsets = np.array([-0.5, 0.5, 1.5]) * resolution_m  # from the pixel's upper left corner
    east = window.west_m + np.arange(cols)[:, None] * resolution_m + offsets[None, :]
    north = window.north_m - np.arange(rows)[:, None] * resolution_m - offsets[None, :]
    result = np.ones((rows, cols), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            e, n = np.meshgrid(east[:, dx], north[:, dy])
            lat, lon = from_utm(e, n, zone=epsg - 32600, south=False)
            x, y = FRAME.to_local(lat, lon)
            result &= inside_water(x, y, polygons)
    return result


def statistics(
    crop: dict[str, Any], scene: dict[str, Any], polygons: Sequence[Polygon]
) -> dict[str, dict[str, float]]:
    """Median and 5 to 95 % range of the water's reflectance in each band."""
    w = crop["window"]
    window = crops.Window(w["west_m"], w["north_m"], w["rows_60m"], w["cols_60m"])
    masks: dict[int, BoolArray] = {}
    out = {}
    for band in BANDS:
        entry = crop["bands"][band]
        res = entry["resolution_m"]
        if res not in masks:
            masks[res] = water_pixels(window, crop["epsg"], res, polygons)
        # only the lake's digital numbers go on; the rest of the window is not touched
        lake = entry["values"][masks[res]]
        rho = jp2.to_reflectance(
            lake, offset=scene["offsets"][band], quantification=scene["quantification"]
        )
        rho = rho[np.isfinite(rho)]
        if not rho.size:
            raise ValueError(f"{band}: no pixel is wholly water")
        low, mid, high = np.percentile(rho, [5.0, 50.0, 95.0])
        out[band] = {"pixels": int(rho.size), "p05": float(low), "median": float(mid),
                     "p95": float(high)}  # fmt: skip
    return out


def results(data: Path) -> dict[str, Any]:
    """The committed result, from the sealed window in ``data``."""
    crop, commit = crops.read_lake_crop(data / "crops" / "utrecht_water.json", PREDICTION)
    scene = read("utrecht_scene.json")
    seen = statistics(crop, scene, water_polygons(data / "osm" / "maarsseveen_water_20250612.osm"))
    predicted = json.loads(PREDICTION.read_text("utf-8"))["bands"]
    bands = {}
    for band in BANDS:
        low, high = sorted(predicted[band].values())
        bands[band] = seen[band] | {
            "black_around": predicted[band]["black_around"],
            "grass_around": predicted[band]["grass_around"],
            "median_inside_range": low <= seen[band]["median"] <= high,
        }
    return {
        "prediction_commit": commit,
        "water_source": "OpenStreetMap contributors, ODbL",
        "satellite": scene["spacecraft"],
        "range_is": "a floor: a black lake with no reflection at its surface, not a real lake",
        "bands": bands,
    }


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="The real lake beside the predicted range.")
    parser.add_argument("--data", type=Path, required=True, help="the folder that fetch wrote")
    result = results(parser.parse_args(arguments).data)
    text = json.dumps(result, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n"
    (DATA / "dark_water_results.json").write_bytes(text.encode("utf-8"))
    for band, v in result["bands"].items():
        sys.stdout.write(
            f"{band}: lake {v['median']:.4f} ({v['p05']:.4f} to {v['p95']:.4f}, "
            f"{v['pixels']} pixels); black around {v['black_around']:.4f}, grass around "
            f"{v['grass_around']:.4f}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
