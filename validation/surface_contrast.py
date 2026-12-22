"""One way to compare the contrast of car-park asphalt in aerial photographs and in renders.

Usage (writes the table to stdout and, with ``--sheet``, a picture that shows photograph crops,
so it must never be committed)::

    python validation/surface_contrast.py PHOTO_DIR WORK_DIR [--sheet sheet.png]

**Area.** Open asphalt only, in square windows of 4 m (50 pixels of 8 cm). Excluded: markings,
arrows, concrete and kerbs, vehicles and other objects, their shadows, manholes and vegetation.
Cracks, sealing, repairs, stains, dirt and tonal variation are asphalt and stay in.
In the photographs the windows were chosen by eye on four car parks (``PHOTO_WINDOWS``; the
fifth ``asphalt`` image is a road under bare trees and is left out). In a render the same rule
is applied by computing: a window qualifies when the document puts no excluded material in it
and no object or its shadow touches it (no cars are parked in the render); windows are taken from
a fixed grid without overlap.

**Scales.** 8 cm (the pixel), 32 cm and 96 cm (block means of 1, 4 and 12 pixels).

**Statistic.** In each window, standard deviation over mean of the green reflectance of the
blocks; the table gives the median over the windows. Photographs: the green channel of the
display image, decoded as sRGB (the real tone curve is not known). Renders: radiance at
560 nm with no atmosphere, which on flat ground is proportional to reflectance; two seeds are
rendered and the sampling noise is removed, ``var = var((a + b) / 2) - var(a - b) / 4``.
The photographs' own noise cannot be removed.

**Limits.** JPEG display images, not reflectance; compression and the camera's blur act most on
the finest scale; haze lowers contrast; few sites, one region, one season; 4 m windows do not
see variation wider than 4 m; the render's windows lie where a car park has no markings,
mostly its aisles.

Photographs: "Luchtfoto: Beeldmateriaal Nederland / PDOK, CC BY 4.0".
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml
from PIL import Image, ImageDraw

from orss.io import read_zarr
from orss.scene.layered import compile_scene
from orss.scene.recipes.car_park import car_park
from orss.scene.scatter import expand_scatter
from orss.services.run import run_file
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml

Array = npt.NDArray[np.float64]

GSD_M = 0.08
SIDE = 50
"""Pixels of a window: 4 m."""
FACTORS = {"8 cm": 1, "32 cm": 4, "96 cm": 12}
PHOTO_WINDOWS = {
    # centres in pixels of asphalt_<n>_rgb.jpg
    1: ((785, 390), (745, 330), (1010, 760), (700, 265), (60, 370), (770, 370)),
    2: ((1180, 450), (1200, 520), (750, 300), (880, 720)),
    4: ((775, 755), (835, 800), (915, 860), (735, 725)),
    5: ((230, 680), (215, 640), (190, 665)),
}
CONDITIONS = (0.1, 0.5, 0.9)
SEEDS = (1, 2)
SWATH_M = 40.0
EXCLUDED = ("paint", "concrete", "grass", "soil", "thatch", "leaves")


def blocks(values: Array, k: int) -> Array:
    rows, columns = values.shape[0] // k * k, values.shape[1] // k * k
    cut = values[:rows, :columns]
    return np.asarray(cut.reshape(rows // k, k, columns // k, k).mean((1, 3)))


def photo_windows(directory: Path) -> list[Array]:
    out = []
    for site, centres in PHOTO_WINDOWS.items():
        image = np.asarray(Image.open(directory / f"asphalt_{site}_rgb.jpg").convert("RGB"))
        green = image[..., 1] / 255.0
        linear = np.where(green <= 0.04045, green / 12.92, ((green + 0.055) / 1.055) ** 2.4)
        h = SIDE // 2
        out += [linear[y - h : y + h, x - h : x + h] for x, y in centres]
    return out


def photo_table(windows: list[Array]) -> dict[str, float]:
    return {
        name: float(np.median([blocks(w, k).std() / blocks(w, k).mean() for w in windows]))
        for name, k in FACTORS.items()
    }


def render(document: dict[str, Any], work: Path, seed: int) -> Array:
    """The 560 nm radiance of a nadir view, north up, centred on the scene."""
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"out{seed}"
    if not (out / "product.zarr").exists():
        sensor = {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {"type": "list", "items": [{"id": "g", "center_nm": 560, "fwhm_nm": 20}]},
            "camera": {"type": "gsd", "gsd_m": GSD_M, "swath_m": SWATH_M},
            "platform": {"altitude_m": 500},
            "detector": {"integration_time_s": 0.001},
            "optics": {"aperture_diameter_mm": 25.0},
        }
        air = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}}
        run = {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scene.yaml"},
            "sensor": {"path": "sensor.yaml"},
            "atmosphere": {"path": "atmosphere.yaml"},
            "seed": seed,
            "samples_per_pixel": 32,
            "noise_estimate": False,
        }
        (work / "scene.yaml").write_text(dump_yaml(document))
        (work / "sensor.yaml").write_text(yaml.safe_dump(sensor))
        (work / "atmosphere.yaml").write_text(yaml.safe_dump(air))
        (work / f"run{seed}.yaml").write_text(yaml.safe_dump(run))
        run_file(work / f"run{seed}.yaml", out, overwrite=True)
    layer = read_zarr(out / "product.zarr")["radiance"]
    return np.asarray(layer.load().data[..., 0], dtype=np.float64)


def pixel_centres(side: int) -> tuple[Array, Array]:
    offsets = (np.arange(side) + 0.5) * GSD_M - side * GSD_M / 2
    return np.meshgrid(offsets, -offsets)


def ground_reflectance(document: dict[str, Any], side: int) -> tuple[Array, npt.NDArray[np.bool_]]:
    """The ground's 560 nm reflectance field from the document, and where it is open asphalt."""
    spec = check_text(dump_yaml(document), kind="scene").spec
    if spec is None:
        raise ValueError("the recipe's document is not a valid scene")
    scene = expand_scatter(spec)
    compiled = compile_scene(scene)
    surface = compiled.surface(0)
    names = [compiled.materials[i].material_id for i in surface.indices]
    values = []
    for i in surface.indices:
        material = compiled.materials[i]
        table = document["materials"][material.material_id]["reflectance"]
        rho = np.interp(560.0, table["wavelength_nm"], table["values"])
        values.append(float(rho) * material.factor)
    x, y = pixel_centres(side)
    field, excluded = np.zeros((side, side)), np.zeros((side, side))
    for dx, dy in ((-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)):
        points = np.column_stack([(x + dx * GSD_M).ravel(), (y + dy * GSD_M).ravel()])
        weights = surface.weights(points)
        field += (np.asarray(values) @ weights).reshape(side, side) / 4
        bad = [i for i, n in enumerate(names) if any(word in n for word in EXCLUDED)]
        excluded += weights[bad].sum(0).reshape(side, side) / 4
    clean = excluded < 0.01
    slope = math.tan(math.radians(document["sun"]["solar_zenith_deg"]))
    for entry in document["objects"].values():
        geometry, (cx, cy, cz) = entry["geometry"], entry["transform"]["translation_m"]
        if geometry["type"] == "box":
            half = math.hypot(*geometry["size_m"][:2]) / 2
            top = cz + geometry["size_m"][2] / 2
            turn = math.radians(entry["transform"].get("rotation_deg", [0, 0, 0])[2])
            c, s = abs(math.cos(turn)), abs(math.sin(turn))
            a, b = geometry["size_m"][0] / 2, geometry["size_m"][1] / 2
            half_x, half_y = a * c + b * s, a * s + b * c
        else:
            half = geometry["radius_m"]
            top = cz + geometry.get("height_m", 2 * half) / 2
            half_x = half_y = half
        # the footprint, swept away from the sun by the length of its shadow
        length, azimuth = top * slope, math.radians(document["sun"]["solar_azimuth_deg"])
        for part in np.linspace(0.0, 1.0, 2 + int(length / (2 * min(half_x, half_y)) * 2)):
            at_x = cx - part * length * math.sin(azimuth)
            at_y = cy - part * length * math.cos(azimuth)
            clean &= ~((np.abs(x - at_x) < half_x + 0.1) & (np.abs(y - at_y) < half_y + 0.1))
    return field, clean


def clean_windows(clean: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Top-left corners of the windows without anything excluded, not overlapping."""
    found: list[tuple[int, int]] = []
    for row in range(0, clean.shape[0] - SIDE + 1, 5):
        for column in range(0, clean.shape[1] - SIDE + 1, 5):
            if clean[row : row + SIDE, column : column + SIDE].all() and all(
                abs(row - r) >= SIDE or abs(column - c) >= SIDE for r, c in found
            ):
                found.append((row, column))
    return found


def render_table(a: Array, b: Array, corners: list[tuple[int, int]]) -> dict[str, float]:
    out = {}
    for name, k in FACTORS.items():
        values = []
        for row, column in corners:
            x = blocks(a[row : row + SIDE, column : column + SIDE], k)
            y = blocks(b[row : row + SIDE, column : column + SIDE], k)
            mean = (x + y) / 2
            variance = max(mean.var() - np.mean((x - y) ** 2) / 4, 0.0)
            values.append(math.sqrt(variance) / mean.mean())
        out[name] = float(np.median(values))
    return out


def cv(field: Array, keep: npt.NDArray[np.bool_], k: int) -> float:
    """Over a whole area: blocks that are mostly kept, each the mean of its kept pixels."""
    total = blocks(np.where(keep, field, 0.0), k)
    share = blocks(keep.astype(np.float64), k)
    values = total[share > 0.6] / share[share > 0.6]
    return float(values.std() / values.mean())


def grey(values: Array, scale: float) -> Image.Image:
    encoded = np.clip(values / scale, 0, 1) ** (1 / 2.2)
    return Image.fromarray((encoded * 255).astype(np.uint8)).resize((200, 200), Image.NEAREST)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    photos = photo_windows(args.photos)
    rows = {f"photographs ({len(photos)} windows)": photo_table(photos)}
    shown = [("photograph", photos[::3][:6])]
    for condition in CONDITIONS:
        # no cars: they are excluded anyway, and the aisles' ground does not depend on them
        document = car_park(
            bays=60, condition=condition, seed=1, occupancy=0.0, spectra="illustrative"
        )
        work = args.work / f"c{int(condition * 10)}"
        a, b = (render(document, work, seed) for seed in SEEDS)
        field, clean = ground_reflectance(document, a.shape[0])
        corners = clean_windows(clean)
        rows[f"render, condition {condition} ({len(corners)} windows)"] = render_table(
            a, b, corners
        )
        match = np.corrcoef(a[clean], field[clean])[0, 1]
        sys.stdout.write(
            f"condition {condition}: render against the document's field, r = {match:.2f}\n"
        )
        picks = corners[:: max(1, len(corners) // 6)][:6]
        shown.append(
            (f"render {condition}", [(a + b)[r : r + SIDE, c : c + SIDE] for r, c in picks])
        )
    sys.stdout.write("| area | " + " | ".join(FACTORS) + " |\n|---|" + "---|" * len(FACTORS) + "\n")
    for name, values in rows.items():
        sys.stdout.write(f"| {name} | " + " | ".join(f"{values[k]:.3f}" for k in FACTORS) + " |\n")
    if args.sheet:
        sheet = Image.new("L", (6 * 204, len(shown) * 218), 255)
        draw = ImageDraw.Draw(sheet)
        for line, (name, windows) in enumerate(shown):
            draw.text((2, line * 218 + 2), name + " (4 m windows, each at its own mean)", fill=0)
            for i, window in enumerate(windows):
                sheet.paste(grey(window, 2 * window.mean()), (i * 204, line * 218 + 16))
        sheet.save(args.sheet)


if __name__ == "__main__":
    main()
