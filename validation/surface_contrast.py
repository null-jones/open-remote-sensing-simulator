"""One way to compare the contrast of car-park asphalt in aerial photographs and in renders.

Usage (writes the table to stdout and, with ``--sheet``, a picture that shows photograph crops,
so it must never be committed)::

    python validation/surface_contrast.py PHOTO_DIR WORK_DIR [--sheet sheet.png] [--render]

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
display image, decoded as sRGB (the real tone curve is not known).

**Ground.** By default the reflectance at 560 nm is taken from the document's own weight
fields (16 samples a pixel, no noise), which on flat ground without atmosphere is what the
renderer draws; ``--render`` renders instead (one layout, two seeds, sampling noise removed,
``var = var((a + b) / 2) - var(a - b) / 4``) to check that.

**Camera.** A render is also measured as the photographs saw the ground: a Gaussian blur of
``BLUR_CM`` in linear light, scaled to the photographs' mean level, encoded as sRGB, and a JPEG
round trip at quality 75 with 4:2:0 colour, the settings of the photograph files. ``BLUR_CM`` was
fitted on 43 sharp straight edges of the four photographs (median 5.0 cm, quartiles 3.8 and
5.8), as a step blurred by a Gaussian and integrated over the pixel; the same fit recovers 3, 5
and 8 cm from synthetic edges put through the same JPEG to 0.3 cm. Looser criteria, which let
in soft shadow and worn paint edges, give 7 cm: 5 cm is an upper estimate of the camera alone.

**Tuning and hold-out.** Recipes are tuned on sites 1 and 2 only; sites 4 and 5 are reported
apart and never tuned to.

**Limits.** JPEG display images, not reflectance; compression and the camera's blur act most on
the finest scale; haze lowers contrast; few sites, one region, one season; 4 m windows do not
see variation wider than 4 m; the render's windows lie where a car park has no markings,
mostly its aisles.

Photographs: "Luchtfoto: Beeldmateriaal Nederland / PDOK, CC BY 4.0".
"""

import argparse
import io
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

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
CONDITIONS = (0.1, 0.3, 0.5, 0.9)
SEEDS = (1, 2)
SWATH_M = 40.0
SIDE_PIXELS = round(SWATH_M / GSD_M)
LAYOUT_SEEDS = (1, 2, 3)
BLUR_CM = 5.0
JPEG = {"quality": 75, "subsampling": 2}
TUNE_SITES, HELD_SITES = (1, 2), (4, 5)
SAMPLES = 4
"""Samples along each side of a pixel of the document's field."""
EXCLUDED = ("paint", "concrete", "grass", "soil", "thatch", "leaves")


def blocks(values: Array, k: int) -> Array:
    rows, columns = values.shape[0] // k * k, values.shape[1] // k * k
    cut = values[:rows, :columns]
    return np.asarray(cut.reshape(rows // k, k, columns // k, k).mean((1, 3)))


def linear(encoded: Array) -> Array:
    return np.asarray(
        np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
    )


def photo_windows(directory: Path) -> dict[int, list[Array]]:
    out = {}
    for site, centres in PHOTO_WINDOWS.items():
        image = np.asarray(Image.open(directory / f"asphalt_{site}_rgb.jpg").convert("RGB"))
        green = linear(image[..., 1] / 255.0)
        h = SIDE // 2
        out[site] = [green[y - h : y + h, x - h : x + h] for x, y in centres]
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
    bad = [i for i, n in enumerate(names) if any(word in n for word in EXCLUDED)]
    offsets = (np.arange(SAMPLES) + 0.5) / SAMPLES - 0.5
    for first in range(0, side, 50):
        rows = slice(first, first + 50)
        for dx in offsets:
            for dy in offsets:
                points = np.column_stack(
                    [(x[rows] + dx * GSD_M).ravel(), (y[rows] + dy * GSD_M).ravel()]
                )
                weights = surface.weights(points)
                shape = x[rows].shape
                field[rows] += (np.asarray(values) @ weights).reshape(shape) / SAMPLES**2
                excluded[rows] += weights[bad].sum(0).reshape(shape) / SAMPLES**2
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


def camera(image: Array, level: float) -> Array:
    """The image as the photographs' camera would have stored it, in linear light: blurred,
    scaled by ``level``, encoded, through JPEG and decoded."""
    pad = 16
    padded = np.pad(image, pad, mode="reflect")
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.fftfreq(padded.shape[1])[None, :]
    sigma = BLUR_CM / 100.0 / GSD_M
    blurred = np.real(
        np.fft.ifft2(np.fft.fft2(padded) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2)))
    )[pad:-pad, pad:-pad]
    scaled = np.clip(blurred * level, 0.0, 1.0)
    encoded = np.where(scaled <= 0.0031308, scaled * 12.92, 1.055 * scaled ** (1 / 2.4) - 0.055)
    grey = np.round(np.clip(encoded, 0, 1) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(np.dstack([grey] * 3)).save(buffer, "JPEG", **JPEG)
    return linear(np.asarray(Image.open(buffer))[..., 1] / 255.0)


def window_cvs(a: Array, b: Array, corners: list[tuple[int, int]]) -> dict[str, list[float]]:
    """Each window's statistic; ``a`` and ``b`` are two noisy views of one ground (or the same)."""
    out: dict[str, list[float]] = {name: [] for name in FACTORS}
    for name, k in FACTORS.items():
        for row, column in corners:
            x = blocks(a[row : row + SIDE, column : column + SIDE], k)
            y = blocks(b[row : row + SIDE, column : column + SIDE], k)
            mean = (x + y) / 2
            variance = max(mean.var() - np.mean((x - y) ** 2) / 4, 0.0)
            out[name].append(math.sqrt(variance) / mean.mean())
    return out


LAGS = {"0.1 m": 1, "0.2 m": 2, "0.5 m": 6, "1 m": 12, "2 m": 25}
"""Distances of ``difference_row``, in pixels."""


def difference_row(windows: list[Array]) -> str:
    """By distance: the root mean square difference of pixels a lag apart, along both axes,
    over the window's mean; the median of the windows."""
    every = [
        [
            math.sqrt((np.mean((w[k:] - w[:-k]) ** 2) + np.mean((w[:, k:] - w[:, :-k]) ** 2)) / 2)
            / w.mean()
            for k in LAGS.values()
        ]
        for w in windows
    ]
    return " | ".join(f"{v:.3f}" for v in np.median(every, axis=0))


def directional(window: Array, size_m: float) -> tuple[float, float]:
    """Contrast along and across a window's banding at one size.

    The window is averaged over ``size_m`` and compared with itself ``size_m`` away: the RMS
    difference, over the mean and sqrt(2). "Along" is the direction with the least difference,
    "across" is at right angles to it. The direction is read from the window itself because
    the photographs' lanes run at unrecorded angles; photographs and renders get the same
    estimator, so the bias of choosing the direction affects both alike.
    """
    k = round(size_m / GSD_M)
    smooth = ndimage.uniform_filter(window, k, mode="reflect")
    inner = np.mgrid[0:SIDE, 0:SIDE].astype(np.float64)

    def difference(angle_deg: int) -> float:
        step = k * np.array(
            [math.sin(math.radians(angle_deg)), math.cos(math.radians(angle_deg))]
        ).reshape(2, 1, 1)
        there = inner + step
        inside = np.all((there >= 0) & (there <= SIDE - 1), axis=0)
        moved = ndimage.map_coordinates(smooth, there, order=1)
        return float(np.sqrt(np.mean((moved - smooth)[inside] ** 2) / 2) / smooth.mean())

    values = {angle: difference(angle) for angle in range(0, 360, 10)}
    both = {a: math.hypot(values[a], values[a + 180]) / math.sqrt(2) for a in range(0, 180, 10)}
    along = min(both, key=both.__getitem__)
    return both[along], both[(along + 90) % 180]


def direction_row(windows: list[Array]) -> str:
    """The median along, across and across/along at 32 and 96 cm, as table cells."""
    cells = []
    for size_m in (0.32, 0.96):
        along, across = np.median([directional(w, size_m) for w in windows], axis=0)
        cells.append(f"{along:.3f} | {across:.3f} | {across / along:.2f}")
    return " | ".join(cells)


def cv(field: Array, keep: npt.NDArray[np.bool_], k: int) -> float:
    """Over a whole area: blocks that are mostly kept, each the mean of its kept pixels."""
    total = blocks(np.where(keep, field, 0.0), k)
    share = blocks(keep.astype(np.float64), k)
    values = total[share > 0.6] / share[share > 0.6]
    return float(values.std() / values.mean())


def grey(values: Array, scale: float) -> Image.Image:
    encoded = np.clip(values / scale, 0, 1) ** (1 / 2.2)
    return Image.fromarray((encoded * 255).astype(np.uint8)).resize((200, 200), Image.NEAREST)


def write_table(rows: dict[str, dict[str, float]]) -> None:
    sys.stdout.write("| area | " + " | ".join(FACTORS) + " |\n|---|" + "---|" * len(FACTORS) + "\n")
    for name, values in rows.items():
        sys.stdout.write(f"| {name} | " + " | ".join(f"{values[k]:.3f}" for k in FACTORS) + " |\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--conditions", type=float, nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    photos = photo_windows(args.photos)
    every = [w for windows in photos.values() for w in windows]
    level_of_photos = float(np.median([w.mean() for w in every]))
    rows = {f"photographs, all ({len(every)} windows)": photo_table(every)}
    for label, sites in (("tuning sites", TUNE_SITES), ("held-out sites", HELD_SITES)):
        rows[f"photographs, {label}"] = photo_table([w for n in sites for w in photos[n]])
    medians = [photo_table(windows) for windows in photos.values()]
    for label, pick in (("lowest site", min), ("highest site", max)):
        rows[f"photographs, {label}"] = {k: pick(m[k] for m in medians) for k in FACTORS}
    shown = [("photograph", every[::3][:6])]
    banding = {
        "photographs, tuning sites": [w for n in TUNE_SITES for w in photos[n]],
        "photographs, held-out sites": [w for n in HELD_SITES for w in photos[n]],
    }
    for condition in args.conditions:
        found: dict[str, dict[str, list[float]]] = {}
        for layout_seed in (1,) if args.render else LAYOUT_SEEDS:
            # no cars: they are excluded anyway, and the aisles' ground does not depend on them
            document = car_park(
                bays=60, condition=condition, seed=layout_seed, occupancy=0.0,
                spectra="illustrative",
            )  # fmt: skip
            field, clean = ground_reflectance(document, SIDE_PIXELS)
            corners = clean_windows(clean)
            if args.render:
                work = args.work / f"c{int(condition * 10)}"
                a, b = (render(document, work, seed) for seed in SEEDS)
            else:
                a = b = field
            level = level_of_photos / float(np.median(
                [a[r : r + SIDE, c : c + SIDE].mean() for r, c in corners]
            ))  # fmt: skip
            seen_a, seen_b = camera(a, level), camera(b, level)
            for label, x, y in (("as is", a, b), ("through the camera", seen_a, seen_b)):
                if label == "through the camera":
                    banding.setdefault(f"recipe {condition}, through the camera", []).extend(
                        (x + y)[r : r + SIDE, c : c + SIDE] / 2 for r, c in corners
                    )
                into = found.setdefault(label, {name: [] for name in FACTORS})
                for name, values in window_cvs(x, y, corners).items():
                    into[name] += values
            if layout_seed == 1:
                picks = corners[:: max(1, len(corners) // 6)][:6]
                views = [(seen_a + seen_b)[r : r + SIDE, c : c + SIDE] for r, c in picks]
                shown.append((f"recipe {condition}, through the camera", views))
        for label, values in found.items():
            count = len(values["8 cm"])
            rows[f"recipe {condition}, {label} ({count} windows)"] = {
                name: float(np.median(v)) for name, v in values.items()
            }
    write_table(rows)
    sys.stdout.write(
        "\n| area | along 32 cm | across 32 cm | ratio | along 96 cm | across 96 cm | ratio |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    for name, windows in banding.items():
        sys.stdout.write(f"| {name} | {direction_row(windows)} |\n")
    sys.stdout.write(f"\n| by distance | {' | '.join(LAGS)} |\n|---|" + "---|" * len(LAGS) + "\n")
    for name, windows in banding.items():
        sys.stdout.write(f"| {name} | {difference_row(windows)} |\n")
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
