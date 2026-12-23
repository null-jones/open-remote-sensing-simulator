"""Top-down pictures of layered surfaces in flat, illustrative colours, for looking at fields.

``python -m orss.scene.surface.preview OUTPUT_DIR`` draws two demonstration scenes, a car park
and a lawn. The colours are chosen by eye and are not measured; the demonstration amounts are
the author's choice. Scene recipes proper are a later work package.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from orss.scene.surface._common import CoverageField, FloatArray, require, require_positive
from orss.scene.surface.fields import (
    BlockCracks,
    Cracks,
    NoiseCover,
    Patches,
    Paths,
    Spots,
    Stripes,
)
from orss.scene.surface.markings import (
    Arrow,
    Crossing,
    Markings,
    Polyline,
    RectangleOutline,
    Segment,
    Stroke,
)
from orss.scene.surface.masks import NearEdge, NearPolyline, Product, Scale
from orss.scene.surface.noise import Warp, lattice_hash, uniform_from_hash
from orss.scene.surface.weights import blend_weights, layer_weights

Colour = tuple[int, int, int]


@dataclass(frozen=True)
class PreviewLayer:
    """A colour (sRGB) and where it is."""

    colour: Colour
    field: CoverageField


@dataclass(frozen=True)
class PreviewBase:
    """The base: one colour, or several blended by :func:`blend_weights`."""

    colours: tuple[Colour, ...]
    seed: int = 0
    scales_m: tuple[float, ...] = (12.0, 4.0, 1.2)
    sharpness: float = 1.5


def _linear(colour: npt.ArrayLike) -> FloatArray:
    return np.asarray((np.asarray(colour, dtype=np.float64) / 255.0) ** 2.2, dtype=np.float64)


def render(
    base: PreviewBase,
    layers: Sequence[PreviewLayer],
    extent_m: tuple[float, float],
    pixel_m: float = 0.04,
    samples: int = 2,
    origin_m: tuple[float, float] = (0.0, 0.0),
) -> npt.NDArray[np.uint8]:
    """An ``(rows, columns, 3)`` picture, north up, of ``extent_m`` from ``origin_m``.

    Each pixel is the mean of ``samples**2`` jittered samples, mixed in linear light.
    """
    require_positive(pixel_m, "pixel_m")
    require(samples >= 1, "samples", "must be 1 or more")
    require_positive(extent_m[0], "extent_m")
    require_positive(extent_m[1], "extent_m")
    columns, rows = (round(e / pixel_m) for e in extent_m)
    image = np.zeros((rows, columns, 3))
    band = 128
    for first in range(0, rows, band):
        height = min(band, rows - first)
        col, row = np.meshgrid(np.arange(columns), np.arange(first, first + height))
        total = np.zeros((col.size, 3))
        for sy in range(samples):
            for sx in range(samples):
                h = lattice_hash(col.ravel(), row.ravel(), 1000 + sy * samples + sx)
                x = col.ravel() + (sx + uniform_from_hash(h, 1)) / samples
                y = row.ravel() + (sy + uniform_from_hash(h, 2)) / samples
                points = np.stack(
                    [origin_m[0] + x * pixel_m, origin_m[1] + (rows - y) * pixel_m], axis=1
                )
                total += _shade(base, layers, points)
        image[first : first + height] = (total / samples**2).reshape(height, columns, 3)
    return np.asarray(np.round(255.0 * image ** (1.0 / 2.2)), dtype=np.uint8)


def _shade(base: PreviewBase, layers: Sequence[PreviewLayer], points: FloatArray) -> FloatArray:
    colours = _linear(base.colours)
    if len(base.colours) == 1:
        under = np.broadcast_to(colours[0], (len(points), 3))
    else:
        under = (
            blend_weights(
                points,
                len(base.colours),
                base.seed,
                scales_m=base.scales_m,
                sharpness=base.sharpness,
            )
            @ colours
        )
    if not layers:
        return np.asarray(under, dtype=np.float64)
    weights = layer_weights(np.stack([layer.field.evaluate(points) for layer in layers]))
    out = weights[0][:, None] * under
    for weight, layer in zip(weights[1:], layers, strict=True):
        out += weight[:, None] * _linear(layer.colour)
    return np.asarray(out, dtype=np.float64)


def save_png(image: npt.NDArray[np.uint8], path: Path) -> None:
    """Write a picture from :func:`render`."""
    Image.fromarray(image).save(path, format="PNG")


def car_park_demo() -> tuple[PreviewBase, list[PreviewLayer], tuple[float, float]]:
    """A 40 m by 31.6 m car park: a row of bays, an aisle, a double row, an aisle, a row.

    UK sizes (docs/science/research/surface-variation.md): bays 2.4 m by 4.8 m, aisles 6 m, lines
    0.1 m.
    """
    width, depth = 40.0, 31.6
    bay_w, bay_l = 2.4, 4.8
    first_x, bays = 3.2, 14
    lower_aisle, upper_aisle = 8.0, 23.6
    strokes: list[Stroke] = []
    bay_centres: list[tuple[float, float, float]] = []
    # (line at one end of the bays, direction in which the bays extend from it)
    for y, sign in ((0.2, 1.0), (11.0, 1.0), (15.8, 1.0), (31.4, -1.0)):
        for n in range(bays + 1):
            x = first_x + n * bay_w
            strokes.append(Segment((x, y), (x, y + sign * bay_l), 0.1))
        for n in range(bays):
            bay_centres.append((first_x + (n + 0.5) * bay_w, y + sign * bay_l / 2, sign))
    strokes.append(Segment((first_x, 15.8), (first_x + bays * bay_w, 15.8), 0.1))
    strokes += [
        Arrow((11.0, lower_aisle), 0.0, 2.4),
        Arrow((27.0, lower_aisle), 0.0, 2.4),
        Arrow((29.0, upper_aisle), 180.0, 2.4),
        Arrow((13.0, upper_aisle), 180.0, 2.4),
        Crossing((38.5, lower_aisle), 90.0, span_m=6.0, length_m=2.2),
        RectangleOutline((1.6, upper_aisle), 2.2, 4.0, 0.0, 0.1),
        Polyline(((0.3, 5.4), (0.3, 10.6)), 0.12),
    ]
    aisles = (
        ((-2.0, lower_aisle), (42.0, lower_aisle)),
        ((-2.0, upper_aisle), (42.0, upper_aisle)),
    )
    turning = (
        ((-2.0, 8.0), (14.0, 8.2), (17.5, 7.3), (19.0, 5.0), (19.2, 2.2)),
        ((42.0, 23.6), (26.0, 23.4), (23.0, 22.4), (21.8, 20.0), (21.6, 17.4)),
    )
    tyres = Paths(
        11, aisles, width_m=0.55, softness_m=0.7, strength=0.9, gauge_m=1.6, patchiness=0.35
    )
    turns = Paths(
        12, turning, width_m=0.35, softness_m=0.5, strength=0.4, gauge_m=1.55, patchiness=0.6
    )
    # Cars stand where their engines drip: near one end of the bay, not exactly the middle.
    stains, drips = [], []
    for number, (x, y, sign) in enumerate(bay_centres):
        h = lattice_hash(np.array([number]), np.array([0]), 77)
        use = float(uniform_from_hash(h, 1)[0])
        front = -1.0 if uniform_from_hash(h, 2)[0] < 0.7 else 1.0
        at = (
            float(x + 0.5 * (uniform_from_hash(h, 3)[0] - 0.5)),
            float(y + front * sign * (bay_l / 2 - 1.0) + 0.6 * (uniform_from_hash(h, 4)[0] - 0.5)),
        )
        if use < 0.45:
            stains.append(at)
        if use < 0.85:
            drips.append(at)
    outline = ((0.0, 0.0), (width, 0.0), (width, depth), (0.0, depth))
    old_repairs = Patches(
        4, density_per_m2=0.006, size_m=(0.8, 5.0), aspect_min=0.25, ragged_m=0.05
    )
    new_repairs = Patches(
        16, density_per_m2=0.004, size_m=(0.5, 3.0), aspect_min=0.3, ragged_m=0.06
    )
    paint = Markings(
        tuple(strokes),
        wear=0.38,
        seed=5,
        extra_wear=Scale(Paths(13, aisles, 0.6, 0.8, 1.0, 1.6), 0.6),
    )
    layers = [
        # Mottled wear and ageing: faint, large and soft.
        PreviewLayer(
            (134, 132, 126),
            Scale(NoiseCover(0.3, 3, (9.0, 3.5, 1.2, 0.4), softness=1.0), 0.35),
        ),
        PreviewLayer(
            (76, 75, 76),
            Scale(NoiseCover(0.25, 19, (6.0, 2.0, 0.7, 0.25), softness=1.0), 0.3),
        ),
        # Traffic lanes: polished wheel tracks, and drips along the middle.
        PreviewLayer((133, 131, 125), Scale(tyres, 0.55)),
        PreviewLayer(
            (62, 60, 57),
            Scale(
                Paths(22, aisles, width_m=0.3, softness_m=0.9, strength=0.8, patchiness=0.8), 0.4
            ),
        ),
        PreviewLayer((66, 64, 62), Scale(turns, 0.4)),
        # Repairs: an old, greyed set and a newer black set, each with its sealed seam.
        PreviewLayer((83, 83, 84), Scale(old_repairs, 0.8)),
        PreviewLayer((54, 53, 54), Scale(replace(old_repairs, seam_m=0.05), 0.75)),
        PreviewLayer((65, 65, 68), Scale(new_repairs, 0.9)),
        PreviewLayer((46, 46, 48), Scale(replace(new_repairs, seam_m=0.045), 0.9)),
        # Aggregate: fine light and dark stones, over old surface and repairs alike.
        PreviewLayer((158, 154, 146), NoiseCover(0.07, 1, (0.09, 0.035), softness=0.4)),
        PreviewLayer((52, 52, 53), NoiseCover(0.07, 2, (0.14, 0.05), softness=0.4)),
        PreviewLayer(
            (48, 47, 46),
            Scale(Cracks(6, spacing_m=4.5, width_m=0.018, broken=0.25, random_fraction=0.25), 0.9),
        ),
        PreviewLayer(
            (58, 56, 53), Scale(BlockCracks(8, cell_m=0.35, width_m=0.018, area=0.05), 0.85)
        ),
        # Sealed with tar: few, wide, black.
        PreviewLayer(
            (38, 38, 40),
            Cracks(9, spacing_m=14.0, width_m=0.06, broken=0.15, jagged_m=0.05, branching=0.3),
        ),
        # Drips spread around where engines stand, then the heavy stains.
        PreviewLayer(
            (52, 49, 46),
            Spots(
                14,
                centres=tuple(drips),
                diameter_m=(0.5, 1.5),
                strength=(0.25, 0.6),
                softness=1.0,
                core=0.6,
                droplets=25,
                scatter_m=0.25,
            ),
        ),
        PreviewLayer(
            (34, 31, 29),
            Spots(
                10,
                centres=tuple(stains),
                diameter_m=(0.2, 1.4),
                strength=(0.5, 0.97),
                softness=0.7,
                droplets=14,
                scatter_m=0.1,
            ),
        ),
        PreviewLayer(
            (50, 47, 43),
            Spots(
                15, density_per_m2=0.12, diameter_m=(0.04, 0.35), strength=(0.2, 0.7), droplets=3
            ),
        ),
        PreviewLayer((212, 210, 200), paint),
        # Grit, soil and weeds along the edges and kerbs: heaped in places, swept in others.
        PreviewLayer(
            (128, 120, 104),
            Scale(
                NoiseCover(
                    0.85,
                    17,
                    (4.0, 1.3, 0.4, 0.12, 0.04),
                    softness=1.0,
                    amount=Product(
                        (NearEdge(outline, 0.7), NoiseCover(0.6, 20, (5.0, 1.5), softness=0.8))
                    ),
                ),
                0.85,
            ),
        ),
        PreviewLayer(
            (122, 113, 96),
            NoiseCover(
                0.6,
                23,
                (0.8, 0.25, 0.08, 0.03),
                softness=0.8,
                amount=Product(
                    (NearEdge(outline, 2.4), NoiseCover(0.25, 24, (6.0, 2.0), softness=0.3))
                ),
            ),
        ),
        PreviewLayer(
            (86, 92, 52),
            Product(
                (
                    NoiseCover(0.2, 18, (1.2, 0.3, 0.08), softness=0.3),
                    NearPolyline(((*outline, outline[0]),), 0.55),
                )
            ),
        ),
    ]
    base = PreviewBase(
        ((99, 98, 95), (109, 107, 102), (91, 91, 90)),
        seed=21,
        scales_m=(14.0, 5.0, 1.8, 0.5),
        sharpness=0.9,
    )
    return base, layers, (width, depth)


def lawn_demo() -> tuple[PreviewBase, list[PreviewLayer], tuple[float, float]]:
    """A 40 m by 40 m lawn with mowing stripes, dry and thin areas, weeds and a desire path."""
    desire = (
        ((-1.0, 4.0), (6.0, 8.5), (11.0, 13.8), (17.5, 18.0), (23.0, 24.5), (30.0, 29.0),
         (34.0, 34.5), (41.0, 39.0)),
    )  # fmt: skip
    branch = (((17.5, 18.0), (22.0, 17.2), (29.0, 14.0), (41.0, 12.5)),)
    near_path = NearPolyline(desire, 2.2)
    track = Paths(41, desire, width_m=0.8, softness_m=0.5, strength=0.97, ragged_m=0.2)
    # Grass yellows clump by clump, so broad dry areas are grainy.
    grain = Scale(NoiseCover(0.5, 45, (0.6, 0.22, 0.09), softness=1.0), 0.9, offset=0.55)
    layers = [
        # Blade-scale texture.
        PreviewLayer((118, 136, 68), NoiseCover(0.25, 31, (0.16, 0.06), softness=0.7)),
        PreviewLayer((80, 100, 44), NoiseCover(0.22, 32, (0.2, 0.07), softness=0.7)),
        # Lush, darker areas and clover.
        PreviewLayer(
            (76, 103, 43),
            Scale(NoiseCover(0.25, 33, (7.0, 2.5, 0.8, 0.2), softness=1.0), 0.55),
        ),
        PreviewLayer(
            (78, 108, 52),
            Spots(34, density_per_m2=0.06, diameter_m=(0.15, 1.3), strength=(0.35, 0.75)),
        ),
        # Dry, yellowing grass: broad areas, strongest in their middles.
        PreviewLayer(
            (141, 138, 78),
            Product(
                (
                    Scale(
                        NoiseCover(
                            0.32,
                            35,
                            (14.0, 5.0, 1.8, 0.6, 0.2),
                            softness=1.0,
                            warps=(Warp(0.3, 4.0),),
                        ),
                        0.8,
                    ),
                    grain,
                )
            ),
        ),
        PreviewLayer(
            (166, 150, 98),
            Product(
                (
                    Scale(
                        NoiseCover(
                            0.14, 36, (6.0, 2.0, 0.6, 0.15), softness=1.0, warps=(Warp(0.2, 1.5),)
                        ),
                        0.65,
                    ),
                    grain,
                )
            ),
        ),
        # Mowing: every other pass lays the blades the other way and looks paler.
        PreviewLayer(
            (146, 164, 94), Stripes(30, 1.4, 62.0, strength=0.14, wander_m=0.22, softness_m=0.5)
        ),
        # Thin turf: soil showing through in small pieces.
        PreviewLayer(
            (128, 108, 78),
            Product(
                (
                    NoiseCover(0.14, 37, (5.0, 1.5), softness=1.0),
                    NoiseCover(0.45, 38, (0.3, 0.11, 0.045), softness=0.5),
                )
            ),
        ),
        PreviewLayer(
            (130, 108, 78),
            NoiseCover(0.006, 39, (1.6, 0.6, 0.2), softness=0.5, warps=(Warp(0.1, 0.6),)),
        ),
        # Trampled margin of the path, then the bare track.
        PreviewLayer(
            (152, 138, 88),
            Product((near_path, NoiseCover(0.65, 40, (1.5, 0.4, 0.1), softness=0.8))),
        ),
        PreviewLayer((160, 138, 106), track),
        PreviewLayer(
            (150, 134, 94),
            Paths(42, branch, width_m=0.45, softness_m=0.6, strength=0.75, patchiness=0.6),
        ),
        # Grit and darker compacted soil in the track.
        PreviewLayer(
            (130, 110, 85),
            Product((track, NoiseCover(0.4, 43, (0.7, 0.2, 0.06), softness=0.6))),
        ),
        # Daisies, litter and stones.
        PreviewLayer(
            (196, 192, 168),
            Spots(44, density_per_m2=0.12, diameter_m=(0.03, 0.1), strength=(0.5, 0.9)),
        ),
    ]
    base = PreviewBase(
        ((96, 117, 50), (108, 123, 56), (86, 108, 46)),
        seed=50,
        scales_m=(11.0, 4.0, 1.2, 0.35),
        sharpness=1.0,
    )
    return base, layers, (40.0, 40.0)


def main(argv: Sequence[str] | None = None) -> None:
    """Draw both demonstrations into the directory given."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    require(len(arguments) in (1, 2), "arguments", "OUTPUT_DIR [PIXEL_M]")
    out = Path(arguments[0])
    out.mkdir(parents=True, exist_ok=True)
    pixel = float(arguments[1]) if len(arguments) > 1 else 0.04
    for name, demo in (("car_park", car_park_demo), ("lawn", lawn_demo)):
        base, layers, extent = demo()
        save_png(render(base, layers, extent, pixel_m=pixel), out / f"{name}.png")


if __name__ == "__main__":  # pragma: no cover
    main()
