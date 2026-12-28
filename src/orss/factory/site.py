"""Chips of one saved scene: what a site's ground is, where a chip may look and how the ground
is shared between the splits.

**The rule that keeps splits apart.** The site's ground is cut into equal blocks and every block
belongs to one split. A chip of a split is placed so that all the ground it sees lies inside one
block of its split, at least :data:`GAP_M` from its edges. Chips of different splits therefore
cannot share ground, whatever their number or the order they are made in. Where a block borders
one of another split (also at a corner) each of the two is drawn back by half of ``buffer_m``,
so the ground two splits see is at least that far apart.

**The ground a chip sees** (:func:`seen_offsets`) is the convex hull of where the rays through
the corners of the picture, ``margin_px`` pixels beyond its sides (the reach of the blur's
kernel and :data:`MARGIN_PX`), meet the ground ``z = 0`` and the height of the scene's tallest
object. Every point between them that a pixel can show is inside that hull, also behind a tall
object in a tilted view.
Flat ground only.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from orss.errors import SpecValidationError
from orss.factory.spec import SPLITS, DatasetSpec
from orss.render.camera import Camera
from orss.scene.scatter import MeshBounds, Tables, expand_scatter
from orss.scene.spec.models import SceneSpec, TableLayout
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = [
    "GAP_M",
    "MARGIN_PX",
    "Block",
    "Rect",
    "SiteFacts",
    "SiteModel",
    "chip_radius_m",
    "hull",
    "lay_blocks",
    "overlaps",
    "seen_offsets",
]

GAP_M = 0.01
"""Kept between what a chip sees and the edge of its block: above the rounding of the centre."""
MARGIN_PX = 1.0
"""Pixels beyond the reach of the blur's kernel that count as seen."""
_TOP_SHARE = 0.9
"""The tallest object must be below this share of the camera's height."""
_HEADINGS = 360
_BLOCK_STEPS = (2.0, 1.75, 1.5, 1.25, 1.0)
"""Block sides tried, in chips: the largest that gives enough blocks leaves the most places."""
_BLOCKS_KEY = 2  # spawn_key of the blocks' shuffle; 0 and 1 are the scenes' and the splits'

Rect = tuple[float, float, float, float]
"""West, south, east and north in metres."""
Block = tuple[str, Rect]
"""The split a block of ground belongs to, and the block."""


def hull(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """The convex hull of points ``(n, 2)``, counter-clockwise (monotone chain)."""
    ordered = sorted(map(tuple, points.tolist()))

    def half(run: list[tuple[float, float]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for x, y in run:
            while len(out) > 1 and (
                (out[-1][0] - out[-2][0]) * (y - out[-2][1])
                - (out[-1][1] - out[-2][1]) * (x - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append((x, y))
        return out[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def seen_offsets(
    size_px: int,
    gsd_m: float,
    altitude_m: float,
    off_nadir_deg: float,
    view_azimuth_deg: float,
    image_top_azimuth_deg: float,
    top_m: float,
    margin_px: float,
) -> NDArray[np.float64]:
    """The ground a chip sees, as the corners ``(n, 2)`` (east, north, metres) of a convex
    polygon about the point the camera looks at.

    Args:
        size_px: rows and columns of the chip.
        gsd_m: ground pixel at nadir, metres.
        altitude_m: camera height above the ground, metres.
        off_nadir_deg, view_azimuth_deg, image_top_azimuth_deg: the view, degrees.
        top_m: height of the tallest object, metres; below ``altitude_m``.
        margin_px: pixels beyond each side that count as seen.
    """
    camera = Camera(
        size_px,
        size_px,
        gsd_m,
        altitude_m,
        off_nadir_deg,
        view_azimuth_deg,
        heading_deg=image_top_azimuth_deg,
    )
    low, high = -margin_px, size_px + margin_px
    u = np.array([low, high, high, low])
    v = np.array([low, low, high, high])
    origin, direction = camera.rays(u, v)
    points = [
        (origin + direction * ((height - origin[:, 2]) / direction[:, 2])[:, None])[:, :2]
        for height in (0.0, top_m)
    ]
    return hull(np.concatenate(points))


def chip_radius_m(
    spec: DatasetSpec,
    top_m: float,
    margin_px: float,
    *,
    chip_px: int | None = None,
    gsd_m: float | None = None,
) -> float:
    """The radius about the point looked at that holds the ground any chip of ``spec`` sees:
    the largest over the turns of the picture, at the largest ground pixel and both ends of the
    off-nadir range. ``chip_px`` and ``gsd_m`` stand in for the document's."""
    sensor, view = spec.sensor, spec.view
    radius = 0.0
    for off_nadir in (view.off_nadir_deg.min, view.off_nadir_deg.max):
        for k in range(_HEADINGS):
            seen = seen_offsets(
                sensor.chip_px if chip_px is None else chip_px,
                spec.gsd_range().max if gsd_m is None else gsd_m,
                spec.altitude_m(),
                off_nadir,
                0.0,
                k * 360.0 / _HEADINGS,
                top_m,
                margin_px,
            )
            radius = max(radius, float(np.hypot(seen[:, 0], seen[:, 1]).max()))
    return radius * 1.001  # for the turns between those looked at


def _shares(counts: Sequence[int], blocks: int) -> list[int]:
    """``blocks`` shared in proportion to ``counts``, at least one for each count above 0."""
    total = sum(counts)
    exact = [blocks * c / total for c in counts]
    out = [max(1, int(e)) if c else 0 for e, c in zip(exact, counts, strict=True)]
    while sum(out) < blocks:
        i = max(range(len(counts)), key=lambda i: (exact[i] - out[i], -i))
        out[i] += 1
    while sum(out) > blocks:
        i = min((i for i in range(len(counts)) if out[i] > 1), key=lambda i: (exact[i] - out[i], i))
        out[i] -= 1
    return out


def _too_small(message: str) -> SpecValidationError:
    return SpecValidationError([Issue("dataset", "/site/area_m", IssueCode.OUT_OF_RANGE, message)])


def _grid(spec: DatasetSpec, width: float, depth: float, side: float) -> tuple[int, int] | None:
    """Columns and rows of blocks of at least ``side``; None if too few for the splits."""
    if width < side or depth < side:
        return None
    counts = spec.splits.counts()
    wanted = math.ceil(sum(counts) / min(c for c in counts if c))
    for step in _BLOCK_STEPS:
        columns, rows = max(1, int(width // (step * side))), max(1, int(depth // (step * side)))
        if columns * rows >= wanted:
            break
    return (columns, rows) if columns * rows >= sum(c > 0 for c in counts) else None


def _side(spec: DatasetSpec, radius_m: float) -> float:
    assert spec.site is not None  # noqa: S101 - a site dataset
    buffer_m = spec.site.buffer_m if sum(c > 0 for c in spec.splits.counts()) > 1 else 0.0
    return 2.0 * (radius_m + GAP_M) + buffer_m


def _what_fits(
    spec: DatasetSpec, width: float, depth: float, top_m: float, margin_px: float
) -> str:
    """The largest ``chip_px`` (in steps of 4), else the largest ground pixel, that fits."""

    def fits(chip_px: int | None = None, gsd_m: float | None = None) -> bool:
        radius = chip_radius_m(spec, top_m, margin_px, chip_px=chip_px, gsd_m=gsd_m)
        return _grid(spec, width, depth, _side(spec, radius)) is not None

    low, high = 4, (spec.sensor.chip_px - 1) // 4  # chip_px / 4; 16 is the least there is
    if high >= low and fits(low * 4):
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if fits(middle * 4) else (low, middle - 1)
        return f"With sensor.chip_px {low * 4} it fits"
    small, large = 0, int(spec.gsd_range().max * 1000) - 1  # millimetres
    if large > 0 and not spec.fixed_pixel() and fits(gsd_m=0.001):
        small = 1
        while small < large:
            middle = (small + large + 1) // 2
            small, large = (middle, large) if fits(gsd_m=middle / 1000) else (small, middle - 1)
        return f"With view.gsd_m at most {small / 1000:g} it fits"
    return "No chip_px or view.gsd_m fits: the site has to be larger"


def lay_blocks(spec: DatasetSpec, area: Rect, top_m: float, margin_px: float) -> tuple[Block, ...]:
    """The blocks of the site's ground, each with its split, shuffled with the dataset's seed,
    drawn back from other splits' blocks by the buffer.

    Raises:
        SpecValidationError: the site is smaller than one chip, or too small for the splits
            to have ground of their own; the message says what would fit.
    """
    assert spec.site is not None  # noqa: S101 - a site dataset
    west, south, east, north = area
    width, depth = east - west, north - south
    radius = chip_radius_m(spec, top_m, margin_px)
    side = _side(spec, radius)
    needed = math.ceil(side * 10) / 10
    size = f"{width:.1f} m east to west and {depth:.1f} m north to south"
    counts = spec.splits.counts()
    splits = [name for name, c in zip(SPLITS, counts, strict=True) if c]
    grid = _grid(spec, width, depth, side)
    if grid is None:
        otherwise = (
            "lower view.off_nadir_deg or site.buffer_m, or make the site larger (site.area_m)"
        )
        fits = _what_fits(spec, width, depth, top_m, margin_px)
        if width < side or depth < side:
            raise _too_small(
                f"the site's ground is smaller than one chip: it is {size}, and one chip of "
                f"this plan needs {needed:.1f} x {needed:.1f} m (turned and tilted as drawn). "
                f"{fits}; or {otherwise}"
            )
        held = max(1, int(width // side)) * max(1, int(depth // side))
        raise _too_small(
            f"the site is too small for the splits {', '.join(splits)}: chips of different "
            f"splits may not share ground, so it needs {len(splits)} blocks of {needed:.1f} x "
            f"{needed:.1f} m and holds {held} ({size}). {fits}; or set val or test to 0 in "
            f"splits, or {otherwise}"
        )
    columns, rows = grid
    labels = [
        name
        for name, n in zip(SPLITS, _shares(counts, columns * rows), strict=True)
        for _ in range(n)
    ]
    order = np.random.default_rng(
        np.random.SeedSequence(spec.seed, spawn_key=(_BLOCKS_KEY,))
    ).permutation(len(labels))
    split = [[labels[int(order[r * columns + c])] for c in range(columns)] for r in range(rows)]
    w, d = width / columns, depth / rows
    back = spec.site.buffer_m / 2

    def other(r: int, c: int, cells: Sequence[tuple[int, int]]) -> float:
        """``back`` if a block of another split is among ``cells``, relative to ``r, c``."""
        for dr, dc in cells:
            y, x = r + dr, c + dc
            if 0 <= y < rows and 0 <= x < columns and split[y][x] != split[r][c]:
                return back
        return 0.0

    return tuple(
        (
            split[r][c],
            (
                west + c * w + other(r, c, ((-1, -1), (0, -1), (1, -1))),
                south + r * d + other(r, c, ((-1, -1), (-1, 0), (-1, 1))),
                west + (c + 1) * w - other(r, c, ((-1, 1), (0, 1), (1, 1))),
                south + (r + 1) * d - other(r, c, ((1, -1), (1, 0), (1, 1))),
            ),
        )
        for r in range(rows)
        for c in range(columns)
    )


def overlaps(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> bool:
    """Whether two convex polygons share ground (touching does not count): no edge of either
    separates them."""
    first, second = np.asarray(a, np.float64), np.asarray(b, np.float64)
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
        for normal in normals:
            p, q = first @ normal, second @ normal
            if p.max() <= q.min() or q.max() <= p.min():
                return False
    return True


@dataclass(frozen=True)
class SiteFacts:
    """What the draw of a chip needs to know of the site."""

    area: Rect
    top_m: float
    origin: tuple[float, float] | None
    """Latitude and longitude of the scene's origin, degrees."""
    written_sun: tuple[str, float, float]
    """The scene's own sun: the UTC time (empty if given by angles), zenith and azimuth."""
    scatter_ids: tuple[str, ...]
    """The scatter entries whose seeds are drawn: those not placed by a table."""
    blocks: tuple[Block, ...]
    margin_px: float = MARGIN_PX
    """Pixels beyond each side of a chip that count as seen."""
    placed: tuple[tuple[str, str, tuple[tuple[float, float], ...]], ...] = ()
    """Each object the scene places by hand or by table: its name, class and footprint
    (a convex polygon)."""


@dataclass(frozen=True)
class SiteModel:
    """A saved scene that has been read and validated once."""

    facts: SiteFacts
    scene: SceneSpec
    """As written."""
    expanded: SceneSpec
    """With its own seeds."""
    folder: Path
    """The scene document's folder, for its meshes and tables."""
    meshes: MeshBounds
    tables: Tables
    digest: str
    """Of the scene's text and the files it names."""
    warnings: tuple[str, ...] = ()
    stamps: tuple[tuple[str, int, int], ...] = ()
    """Size and time of each file the scene names, when it was read."""
    scene_sha256: str = ""
    """Of the scene's text."""

    def with_seeds(self, seeds: Mapping[str, int]) -> tuple[SceneSpec, SceneSpec]:
        """The scene and its expansion with the scatter seeds ``{entry: seed}``. Nothing is
        validated again; hand-placed objects and tables do not move.

        Raises:
            SpecValidationError: with these seeds a region is too full.
        """
        if not seeds:
            return self.scene, self.expanded
        scene = self.scene.model_copy(
            update={
                "scatter": {
                    name: entry.model_copy(update={"seed": seeds[name]}) if name in seeds else entry
                    for name, entry in self.scene.scatter.items()
                }
            }
        )
        return scene, expand_scatter(scene, self.meshes, self.tables)


def drawn_scatter(scene: SceneSpec) -> tuple[str, ...]:
    """The scatter entries whose places are drawn anew for each chip."""
    return tuple(name for name, e in scene.scatter.items() if not isinstance(e.layout, TableLayout))
