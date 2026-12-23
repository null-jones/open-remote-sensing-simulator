"""Compare the turf of the lawn recipe with aerial photographs of grass.

    uv run python validation/turf_contrast.py <photo directory> --sheet sheet.png

Windows are 16 m square at 8 cm pixels, so that patches of several metres are inside them.
Two quantities are read from each window averaged to 8, 32, 96 and 288 cm: the contrast (standard
deviation over mean) of linear luminance, and that of red over green, in which dry and worn
places show more than in brightness. The recipes are computed from the document's layer weights
at 450, 550 and 650 nm on flat ground, without trees, and pass through the same blur and JPEG
as ``surface_contrast``. Three sites, three uses: ``pitch_1`` kept and mown, ``lawn_1`` a used
sports field (its painted lines filled in with a median filter), ``lawn_2`` a thin dry meadow.
The photographs are display images of one spring, not reflectance, and are not in the
repository: "Luchtfoto: Beeldmateriaal Nederland / PDOK, CC BY 4.0".
"""

import argparse
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw
from scipy import ndimage
from surface_contrast import BLUR_CM, GSD_M, JPEG, blocks, linear

from orss.render.scene import draw_spectrum
from orss.scene.layered import compile_scene
from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import lawn
from orss.scene.scatter import expand_scatter
from orss.services.pack_cache import cached_starter_pack
from orss.services.run.materials import RunSpectra
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml

Array = npt.NDArray[np.float64]

SIDE = 200
FACTORS = {"8 cm": 1, "32 cm": 4, "96 cm": 12, "2.9 m": 36}
RGB_NM = (650.0, 550.0, 450.0)
SITES = {
    "pitch_1": ((650, 200), (850, 300), (900, 550), (700, 650), (800, 870), (1000, 400)),
    "lawn_1": ((180, 620), (300, 760), (230, 920), (430, 860), (60, 880)),
    "lawn_2": ((200, 720), (330, 560), (480, 450), (200, 880), (450, 600)),
}
CONDITIONS = (0.1, 0.3, 0.5, 0.9)
SPECTRA = "natural"
"""The recipes' default."""
LAGS = {"0.1 m": 1, "0.2 m": 2, "0.5 m": 6, "1 m": 12, "2 m": 25, "5 m": 62, "10 m": 125}
"""Distances of ``differences``, in 8 cm pixels."""
CENTRES_M = ((-10.0, 1.5), (7.0, 1.5))
"""Middles of the two windows of a 40 by 30 m lawn, clear of its footways."""


def photo_windows(directory: Path) -> dict[str, list[Array]]:
    """Each site's windows as linear RGB."""
    out = {}
    for site, corners in SITES.items():
        image = np.asarray(Image.open(directory / f"{site}_rgb.jpg"), dtype=np.float64) / 255.0
        rgb = linear(image[..., :3])
        if site == "lawn_1":
            smooth = ndimage.median_filter(rgb, size=(11, 11, 1))
            painted = rgb.sum(axis=2) > 1.15 * smooth.sum(axis=2)
            painted = ndimage.binary_dilation(painted, iterations=1)
            rgb = np.where(painted[..., None], smooth, rgb)
        out[site] = [rgb[y : y + SIDE, x : x + SIDE] for x, y in corners]
    return out


def statistics(window: Array) -> dict[str, tuple[float, float]]:
    """(luminance contrast, red-over-green contrast) of a linear RGB window at each size."""
    out = {}
    for name, k in FACTORS.items():
        red, green, blue = (blocks(window[..., i], k) for i in range(3))
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ratio = red / green
        out[name] = (
            float(luminance.std() / luminance.mean()),
            float(ratio.std() / ratio.mean()),
        )
    return out


def differences(window: Array) -> list[float]:
    """Contrast of the green band by distance: the root mean square difference of pixels a lag
    apart, along both axes, over the mean."""
    green = window[..., 1]
    out = []
    for k in LAGS.values():
        down = np.mean((green[k:] - green[:-k]) ** 2)
        across = np.mean((green[:, k:] - green[:, :-k]) ** 2)
        out.append(float(np.sqrt((down + across) / 2.0) / green.mean()))
    return out


def recipe_windows(condition: float, seed: int) -> list[Array]:
    """The ground of a lawn without trees as linear RGB reflectance, and without the worn lines
    people walk, which the photographed lawns do not have."""
    document = lawn(condition=condition, seed=seed, trees=0, desire_cover=0.0, spectra=SPECTRA)
    return _windows(document, CENTRES_M, seed)


def verge_windows(condition: float, seed: int) -> list[Array]:
    """The grass far outside a car park, which has the surroundings' layers and no kerb."""
    document = car_park(condition=condition, seed=seed, ball_trees=False, spectra=SPECTRA)
    return _windows(document, ((150.0, 0.0), (-150.0, 60.0)), seed)


def _windows(document: Any, centres_m: tuple[tuple[float, float], ...], seed: int) -> list[Array]:
    spec = check_text(dump_yaml(document), kind="scene").spec
    if spec is None:
        raise ValueError("the recipe's document is not a valid scene")
    compiled = compile_scene(expand_scatter(spec))
    surface = compiled.surface(0)
    # measured classes are drawn as a run with this seed draws them (needs the starter pack)
    grid = np.arange(400.0, 2501.0, 5.0)
    spectra = RunSpectra(grid, cached_starter_pack(), [(405.0, 700.0)], lambda: None)
    values = []
    for i in surface.indices:
        material = compiled.materials[i]
        curve = draw_spectrum(material.material_id, material.spectrum, seed=seed, resolver=spectra)
        values.append(np.interp(RGB_NM, curve.wavelength_nm, curve.values) * material.factor)
    matrix = np.asarray(values).T  # (3, materials)
    offsets = (np.arange(SIDE) + 0.5) * GSD_M - SIDE * GSD_M / 2
    out = []
    for cx, cy in centres_m:
        window = np.zeros((SIDE, SIDE, 3))
        for dx in (-GSD_M / 4, GSD_M / 4):
            for dy in (-GSD_M / 4, GSD_M / 4):
                x, y = np.meshgrid(cx + offsets + dx, cy - offsets + dy)
                weights = surface.weights(np.column_stack([x.ravel(), y.ravel()]))
                window += (matrix @ weights).T.reshape(SIDE, SIDE, 3) / 4
        out.append(window)
    return out


def camera(window: Array, level: float) -> Array:
    """Blurred, scaled to the photographs' level, through 8-bit sRGB JPEG, back to linear."""
    sigma = BLUR_CM / 100.0 / GSD_M
    scaled = np.clip(ndimage.gaussian_filter(window, (sigma, sigma, 0)) * level, 0.0, 1.0)
    encoded = np.where(scaled <= 0.0031308, scaled * 12.92, 1.055 * scaled ** (1 / 2.4) - 0.055)
    buffer = io.BytesIO()
    Image.fromarray(np.round(np.clip(encoded, 0, 1) * 255).astype(np.uint8)).save(
        buffer, "JPEG", **JPEG
    )
    return linear(np.asarray(Image.open(buffer), dtype=np.float64) / 255.0)


def row(name: str, windows: list[Array]) -> str:
    every = [statistics(w) for w in windows]
    cells = [
        " | ".join(f"{np.median([s[size][i] for s in every]):.3f}" for size in FACTORS)
        for i in (0, 1)
    ]
    return f"| {name} | {cells[0]} | {cells[1]} |\n"


def difference_row(name: str, windows: list[Array]) -> str:
    values = np.median([differences(w) for w in windows], axis=0)
    return f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |\n"


def display(window: Array) -> Image.Image:
    encoded = np.clip(window, 0, 1) ** (1 / 2.2)
    return Image.fromarray((encoded * 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", type=Path)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--conditions", type=float, nargs="+", default=CONDITIONS)
    args = parser.parse_args()
    photos = photo_windows(args.photos)
    level = float(np.median([w[..., 1].mean() for ws in photos.values() for w in ws]))
    sizes = " | ".join(FACTORS)
    sys.stdout.write(f"| area | luminance {sizes} | red/green {sizes} |\n|---|" + "---|" * 8 + "\n")
    shown = []
    for site, windows in photos.items():
        sys.stdout.write(row(f"photograph {site}", windows))
        shown.append((f"photograph {site}", windows[:3]))
    for condition in args.conditions:
        built = [w for seed in (1, 2, 3) for w in recipe_windows(condition, seed)]
        gain = level / float(np.median([w[..., 1].mean() for w in built]))
        seen = [camera(w, gain) for w in built]
        sys.stdout.write(row(f"recipe {condition}", seen))
        shown.append((f"recipe {condition}", [seen[0], seen[2], seen[4]]))
        sys.stdout.flush()
    by_lag = " | ".join(LAGS)
    sys.stdout.write(f"\n| green, by distance | {by_lag} |\n|---|" + "---|" * len(LAGS) + "\n")
    for site, windows in photos.items():
        sys.stdout.write(difference_row(f"photograph {site}", windows))
    for name, build in (("lawn", recipe_windows), ("verge", verge_windows)):
        for condition in (0.3, 0.5, 0.9):
            built = [w for seed in (1, 2, 3) for w in build(condition, seed)]
            gain = level / float(np.median([w[..., 1].mean() for w in built]))
            seen = [camera(w, gain) for w in built]
            sys.stdout.write(difference_row(f"{name} {condition}", seen))
            sys.stdout.flush()
    if args.sheet:
        sheet = Image.new("RGB", (3 * (SIDE + 4), len(shown) * (SIDE + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for line, (name, windows) in enumerate(shown):
            top = line * (SIDE + 16)
            draw.text((2, top + 2), name + " (16 m, 8 cm pixels)", fill="black")
            for i, window in enumerate(windows):
                sheet.paste(display(window), (i * (SIDE + 4), top + 14))
        sheet.save(args.sheet)


if __name__ == "__main__":
    main()
