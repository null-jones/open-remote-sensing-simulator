"""Chips of one saved scene: what a site's ground is, where a chip may look and how the ground
is shared between the splits.

**The rule that keeps splits apart.** The site's ground is cut into equal blocks and every block
belongs to one split. A chip of a split is placed so that all the ground it sees lies inside one
block of its split, at least :data:`GAP_M` from its edges. Chips of different splits therefore
cannot share ground, whatever their number or the order they are made in.

**The ground a chip sees** (:func:`seen_offsets`) is the convex hull of where the rays through
the corners of the picture, :data:`MARGIN_PX` pixels beyond its sides (what the blur reaches),
meet the ground ``z = 0`` and the height of the scene's tallest object. Every point between
them that a pixel can show is inside that hull, also behind a tall object in a tilted view.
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
    "lay_blocks",
    "overlaps",
    "seen_offsets",
]

GAP_M = 0.01
"""Kept between what a chip sees and the edge of its block: above the rounding of the centre."""
MARGIN_PX = 4.0
"""Pixels beyond each side of the picture that count as seen."""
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


def _hull(points: NDArray[np.float64]) -> NDArray[np.float64]:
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
) -> NDArray[np.float64]:
    """The ground a chip sees, as the corners ``(n, 2)`` (east, north, metres) of a convex
    polygon about the point the camera looks at.

    Args:
        size_px: rows and columns of the chip.
        gsd_m: ground pixel at nadir, metres.
        altitude_m: camera height above the ground, metres.
        off_nadir_deg, view_azimuth_deg, image_top_azimuth_deg: the view, degrees.
        top_m: height of the tallest object, metres; below ``altitude_m``.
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
    low, high = -MARGIN_PX, size_px + MARGIN_PX
    u = np.array([low, high, high, low])
    v = np.array([low, low, high, high])
    origin, direction = camera.rays(u, v)
    points = [
        (origin + direction * ((height - origin[:, 2]) / direction[:, 2])[:, None])[:, :2]
        for height in (0.0, top_m)
    ]
    return _hull(np.concatenate(points))


def chip_radius_m(spec: DatasetSpec, top_m: float) -> float:
    """The radius about the point looked at that holds the ground any chip of ``spec`` sees:
    the largest over the turns of the picture, at the largest ground pixel and both ends of the
    off-nadir range."""
    sensor, view = spec.sensor, spec.view
    radius = 0.0
    for off_nadir in (view.off_nadir_deg.min, view.off_nadir_deg.max):
        for k in range(_HEADINGS):
            seen = seen_offsets(
                sensor.chip_px,
                view.gsd_m.max,
                sensor.altitude_m,
                off_nadir,
                0.0,
                k * 360.0 / _HEADINGS,
                top_m,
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


def lay_blocks(spec: DatasetSpec, area: Rect, radius_m: float) -> tuple[Block, ...]:
    """The blocks of the site's ground, each with its split, shuffled with the dataset's seed.

    Raises:
        SpecValidationError: the site is smaller than one chip, or too small for the splits
            to have ground of its own; the message says the size needed.
    """
    west, south, east, north = area
    width, depth = east - west, north - south
    side = 2.0 * (radius_m + GAP_M)
    needed = math.ceil(side * 10) / 10
    size = f"{width:.1f} m east to west and {depth:.1f} m north to south"
    if width < side or depth < side:
        raise _too_small(
            f"the site's ground is smaller than one chip: it is {size}, and one chip of "
            f"this plan needs {needed:.1f} x {needed:.1f} m (turned and tilted as drawn). Make "
            "the site larger (site.area_m), or lower sensor.chip_px, view.gsd_m or "
            "view.off_nadir_deg"
        )
    counts = spec.splits.counts()
    wanted = math.ceil(sum(counts) / min(c for c in counts if c))
    for step in _BLOCK_STEPS:
        columns, rows = max(1, int(width // (step * side))), max(1, int(depth // (step * side)))
        if columns * rows >= wanted:
            break
    splits = [name for name, c in zip(SPLITS, counts, strict=True) if c]
    if columns * rows < len(splits):
        raise _too_small(
            f"the site is too small for the splits {', '.join(splits)}: chips of "
            f"different splits may not share ground, so it needs {len(splits)} blocks of "
            f"{needed:.1f} x {needed:.1f} m and holds {columns * rows} ({size}). Make the site "
            "larger, lower sensor.chip_px, view.gsd_m or view.off_nadir_deg, or set val or "
            "test to 0 in splits"
        )
    labels = [
        name
        for name, n in zip(SPLITS, _shares(counts, columns * rows), strict=True)
        for _ in range(n)
    ]
    order = np.random.default_rng(
        np.random.SeedSequence(spec.seed, spawn_key=(_BLOCKS_KEY,))
    ).permutation(len(labels))
    w, d = width / columns, depth / rows
    return tuple(
        (
            labels[int(order[r * columns + c])],
            (west + c * w, south + r * d, west + (c + 1) * w, south + (r + 1) * d),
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
