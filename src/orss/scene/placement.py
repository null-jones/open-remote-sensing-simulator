"""Putting the objects of a scene on terrain (ADR-0003, decision 4).

A scene document gives heights above the ground under each thing; :func:`seat_scene` is the one
place where they become heights in the scene frame. The renderer and the geometry checks both
call it, so that what is checked is what is drawn.

The ground is the triangle mesh of :class:`~orss.geo.TerrainSurface`, linear inside each
triangle. Its lowest and highest value over a footprint are therefore found exactly: at a
corner of the footprint, at a post inside it, or where one of its edges crosses an edge of
the mesh.
"""

import itertools
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from orss.errors import OutsideTerrainError
from orss.geo import TerrainSurface
from orss.render.geometry import transform_matrix
from orss.scene.copies import Expansion, Posed
from orss.scene.footprints import Rings, contains, to_world
from orss.scene.polygon import make_polygon
from orss.scene.scatter import MeshBounds
from orss.scene.spec.models import (
    Box,
    Cylinder,
    ExtrudedPolygon,
    Mesh,
    Plane,
    SceneObject,
    SceneSpec,
    Sphere,
)

__all__ = [
    "GROUND_CONTACT_M",
    "SEATING_BYTES",
    "Placement",
    "default_seat",
    "footprint",
    "ground_range",
    "objects_extent",
    "seat_scene",
]

FloatArray = NDArray[np.float64]

GROUND_CONTACT_M = 0.01
"""An object whose base is no higher than this above the ground counts as standing on it."""
_CIRCLE_SIDES = 32
_MEDIAN_SAMPLES = 81  # a side of the grid the median ground is taken over
_TILT_SAMPLES = 9  # a side of the grid the slope under a tilted object is fitted to
SEATING_BYTES = 50_000_000
"""The most that seating holds at once: footprints are worked in bands of posts and blocks of
sides, however large (measured 38 MB for a 1000-cornered outline over 0.8 million posts)."""
_PAIRS = 200_000  # mesh edge against footprint side, tested at once
_BAND_POSTS = 100_000  # posts of the mesh looked at together


@dataclass(frozen=True, eq=False)
class Placement:
    """Where one object goes: turn by ``rotation`` about the point ``pivot`` of the ground and
    lift it so that the document's height 0 lies there. A draped object does not move here
    (its pivot's z is 0): :func:`orss.scene.drape.draped_mesh` builds it on the ground."""

    seat: str
    rotation: FloatArray  # (3, 3), the identity unless tilted
    pivot: FloatArray  # (3,): x and y as in the document, z the level it stands on
    ground_low_m: float  # lowest and highest ground under the footprint, scene z
    ground_high_m: float
    top_m: float  # highest point of the object above its level

    def apply(self, matrix: FloatArray) -> FloatArray:
        """The ``(3, 4)`` matrix of the placed object, from that of the document."""
        out = np.empty((3, 4))
        out[:, :3] = self.rotation @ matrix[:, :3]
        offset = matrix[:, 3] - np.array([self.pivot[0], self.pivot[1], 0.0])
        out[:, 3] = self.pivot + self.rotation @ offset
        return out


def default_seat(obj: SceneObject | Posed) -> str:
    """``obj.seat``, else by shape: buildings cut into a hill, trees stand where they grow."""
    if obj.seat is not None:
        return obj.seat
    if isinstance(obj.geometry, Box | Cylinder | ExtrudedPolygon):
        return "lowest"
    return "tilt" if isinstance(obj.geometry, Plane) else "centre"


@dataclass(frozen=True, eq=False)
class Footprint:
    """What an object covers, as the document places it."""

    rings: Rings  # world (east, north), of the shape as the document places it
    base_m: float  # lowest and highest point above the document's height 0
    top_m: float
    at: tuple[float, float]


def footprint(name: str, obj: SceneObject | Posed, meshes: MeshBounds) -> Footprint:
    """The footprint of one object; ``base_m`` and ``top_m`` count from the document's 0."""
    g, t = obj.geometry, obj.transform
    matrix = transform_matrix(t.translation_m, t.rotation_deg, t.scale)
    at = (t.translation_m[0], t.translation_m[1])
    upright = not (t.rotation_deg[0] or t.rotation_deg[1])
    if isinstance(g, ExtrudedPolygon) and upright:
        shape = make_polygon(g.outer_m, g.holes_m)
        rings = [
            to_world(shape.ring(k), matrix[:, :3] / t.scale, t.scale, t.translation_m)
            for k in range(shape.rings)
        ]
        z = [t.translation_m[2] + h * t.scale[2] for h in (g.base_m, g.top_m)]
        return Footprint(Rings.of(*rings), z[0], z[1], at)
    if isinstance(g, ExtrudedPolygon):
        points = np.asarray(g.outer_m, np.float64)
        low = (*points.min(axis=0), g.base_m)
        high = (*points.max(axis=0), g.top_m)
    elif isinstance(g, Mesh):
        if g.path not in meshes:
            low = high = (0.0, 0.0, 0.0)  # unknown extent: its position only
        else:
            low, high = meshes[g.path]
    else:
        if isinstance(g, Box):
            half = (g.size_m[0] / 2, g.size_m[1] / 2, g.size_m[2] / 2)
        elif isinstance(g, Plane):
            half = (g.size_m[0] / 2, g.size_m[1] / 2, 0.0)
        elif isinstance(g, Sphere):
            half = (g.radius_m, g.radius_m, g.radius_m)
        else:
            half = (g.radius_m, g.radius_m, g.height_m / 2)
        low, high = (-half[0], -half[1], -half[2]), half
    corners = np.array(list(itertools.product(*zip(low, high, strict=True))), np.float64)
    world = corners @ matrix[:, :3].T + matrix[:, 3]
    base, top = float(world[:, 2].min()), float(world[:, 2].max())
    if isinstance(g, Sphere | Cylinder) and upright and t.scale[0] == t.scale[1]:
        # a polygon round the circle, so that it holds all of it
        radius = g.radius_m * t.scale[0] / np.cos(np.pi / _CIRCLE_SIDES)
        turn = np.arange(_CIRCLE_SIDES) * (2 * np.pi / _CIRCLE_SIDES)
        ring = np.column_stack([at[0] + radius * np.cos(turn), at[1] + radius * np.sin(turn)])
    elif upright:
        local = [(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])]
        ring = np.array([(matrix @ [x, y, 0.0, 1.0])[:2] for x, y in local])
    else:  # tilted by the document: the rectangle round its corners in plan
        (x0, y0), (x1, y1) = world[:, :2].min(axis=0), world[:, :2].max(axis=0)
        ring = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return Footprint(Rings.of(ring), base, top, at)


def objects_extent(
    scene: SceneSpec | Expansion, mesh_bounds: MeshBounds | None = None
) -> tuple[float, float, float, float] | None:
    """``(x_min, y_min, x_max, y_max)`` round the footprints of an expanded scene, metres;
    ``None`` without objects."""
    points = [
        footprint(name, obj, mesh_bounds or {}).rings.points for name, obj in scene.objects.items()
    ]
    if not points:
        return None
    every = np.concatenate(points)
    (x0, y0), (x1, y1) = every.min(axis=0).tolist(), every.max(axis=0).tolist()
    return x0, y0, x1, y1


def ground_range(surface: TerrainSurface, rings: Rings) -> tuple[float, float]:
    """The lowest and highest terrain height (scene z, m) over the area of ``rings``
    (``(east, north)`` metres, holes excluded, edges included).

    Raises:
        OutsideTerrainError: a corner is not over the mesh.
    """
    corners = rings.points
    found = [np.asarray(surface.height(corners[:, 0], corners[:, 1]), np.float64)]
    mesh = surface.vertices_m
    low, high = corners.min(axis=0), corners.max(axis=0)
    # the columns and rows that come near the footprint, and one more on each side
    west, east, middle_x = surface.column_span_m
    south, north, middle_y = surface.row_span_m
    cols = np.flatnonzero((east >= low[0]) & (west <= high[0]))
    rows = np.flatnonzero((north >= low[1]) & (south <= high[1]))
    r0, r1 = _around(rows, low[1], middle_y, mesh.shape[0])
    c0, c1 = _around(cols, low[0], middle_x, mesh.shape[1])
    # in bands of rows, each sharing its last row with the next: a large footprint is not held
    # in memory at once
    band = max(1, _BAND_POSTS // (c1 - c0))
    for top in range(r0, r1 - 1, band):
        found += _band_heights(mesh[top : min(top + band + 1, r1), c0:c1], rings, low, high)
    heights = np.concatenate(found)
    return float(heights.min()), float(heights.max())


def _band_heights(
    window: FloatArray, rings: Rings, low: FloatArray, high: FloatArray
) -> list[FloatArray]:
    """The heights of the posts of ``window`` inside the rings, and where its mesh edges cross
    theirs."""
    found: list[FloatArray] = []
    posts = window.reshape(-1, 3)
    near = posts[((posts[:, :2] >= low) & (posts[:, :2] <= high)).all(axis=1)]
    if near.size:
        found.append(near[contains(rings, near[:, :2]), 2])
    # the mesh edges: along rows, along columns and the diagonal from north-west to south-east
    start = np.concatenate(
        [
            window[:, :-1].reshape(-1, 3),
            window[:-1, :].reshape(-1, 3),
            window[:-1, :-1].reshape(-1, 3),
        ]
    )
    end = np.concatenate(
        [window[:, 1:].reshape(-1, 3), window[1:, :].reshape(-1, 3), window[1:, 1:].reshape(-1, 3)]
    )
    keep = (
        (np.minimum(start[:, :2], end[:, :2]) <= high)
        & (np.maximum(start[:, :2], end[:, :2]) >= low)
    ).all(axis=1)
    start, end = start[keep], end[keep]
    lowest, highest = (
        np.minimum(rings.points[:, 1], rings.ends[:, 1]),
        np.maximum(rings.points[:, 1], rings.ends[:, 1]),
    )
    size = max(1, _PAIRS // len(rings.points))
    for first in range(0, len(start), size):
        p = start[first : first + size]
        edge = end[first : first + size] - p
        # only the sides of the footprint at these edges' northings can cross them
        level = (highest >= min(p[:, 1].min(), (p + edge)[:, 1].min())) & (
            lowest <= max(p[:, 1].max(), (p + edge)[:, 1].max())
        )
        a, along = rings.points[level], rings.ends[level] - rings.points[level]
        d = a[None, :, :] - p[:, None, :2]
        denominator = edge[:, None, 0] * along[None, :, 1] - edge[:, None, 1] * along[None, :, 0]
        safe = np.where(denominator != 0, denominator, 1.0)
        s = (d[..., 0] * along[None, :, 1] - d[..., 1] * along[None, :, 0]) / safe
        u = (d[..., 0] * edge[:, None, 1] - d[..., 1] * edge[:, None, 0]) / safe
        crossing = (denominator != 0) & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1)
        which, _ = np.nonzero(crossing)
        if which.size:
            found.append(p[which, 2] + s[crossing] * edge[which, 2])
    return found


def _around(near: NDArray[np.intp], at: float, middles: FloatArray, size: int) -> tuple[int, int]:
    """The slice of posts from one before the first of ``near`` to one after the last; when the
    footprint lies between two lines of posts, the cell that holds it."""
    if near.size:
        return max(int(near[0]) - 1, 0), min(int(near[-1]) + 2, size)
    closest = int(np.argmin(np.abs(middles - at)))
    return max(closest - 1, 0), min(closest + 2, size)


def _median_ground(surface: TerrainSurface, parts: list[Footprint]) -> float:
    """The median height of the ground under the footprints together, over the middles of one
    grid's cells, so that each part counts by its area."""
    every = np.concatenate([part.rings.points for part in parts])
    low, high = every.min(axis=0), every.max(axis=0)
    share = (np.arange(_MEDIAN_SAMPLES) + 0.5) / _MEDIAN_SAMPLES
    x, y = np.meshgrid(*(low[i] + share * (high[i] - low[i]) for i in (0, 1)))
    grid = np.column_stack([x.ravel(), y.ravel()])
    inside = np.zeros(len(grid), bool)
    for part in parts:
        inside |= contains(part.rings, grid)
    points = grid[inside] if inside.any() else every
    return float(np.median(surface.height(points[:, 0], points[:, 1])))


def _slope_plane(
    surface: TerrainSurface, parts: list[Footprint], at: tuple[float, float]
) -> tuple[float, FloatArray]:
    """The least-squares plane of the ground under the footprints: its height at ``at`` and the
    rotation that turns +z into its normal."""
    samples = []
    for part in parts:
        low, high = part.rings.points.min(axis=0), part.rings.points.max(axis=0)
        x, y = np.meshgrid(*(np.linspace(low[i], high[i], _TILT_SAMPLES) for i in (0, 1)))
        grid = np.column_stack([x.ravel(), y.ravel()])
        samples += [grid[contains(part.rings, grid)], part.rings.points]
    points = np.concatenate(samples)
    z = np.asarray(surface.height(points[:, 0], points[:, 1]), np.float64)
    design = np.column_stack([np.ones(len(points)), points - at])
    if np.linalg.matrix_rank(design, tol=1e-6) < 3:  # no area to fit: the ground's own slope
        normal = np.asarray(surface.normal(*at), np.float64).ravel()
        return float(surface.height(*at)), _turn_to(normal)
    level, east, north = np.linalg.lstsq(design, z, rcond=None)[0]
    normal = np.array([-east, -north, 1.0])
    return float(level), _turn_to(normal / np.linalg.norm(normal))


def _turn_to(normal: FloatArray) -> FloatArray:
    """The smallest rotation that takes +z to the unit ``normal`` (which points up)."""
    x, y, z = normal
    cross = np.array([[0.0, 0.0, x], [0.0, 0.0, y], [-x, -y, 0.0]])
    return np.asarray(np.eye(3) + cross + cross @ cross / (1.0 + z), np.float64)


def _placed_together(scene: SceneSpec | Expansion) -> list[list[str]]:
    """The object ids that share one seat: those of one group, and those joined by
    ``level_with`` (with the groups of both), in scene order."""
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def root(key: tuple[str, str]) -> tuple[str, str]:
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for name, obj in scene.objects.items():
        for other in (("group", obj.group), ("object", obj.level_with)):
            if other[1] is not None:
                parent[root(("object", name))] = root((other[0], other[1]))
    together: dict[tuple[str, str], list[str]] = {}
    for name in scene.objects:
        together.setdefault(root(("object", name)), []).append(name)
    return list(together.values())


def seat_scene(
    scene: SceneSpec | Expansion, surface: TerrainSurface, mesh_bounds: MeshBounds | None = None
) -> dict[str, Placement]:
    """Where every object of an expanded scene stands on ``surface``.

    Objects of one group, and those joined by ``level_with``, are placed as one. For 'lowest'
    the level is the lowest ground under the footprints of those that reach the ground (under
    all of them if none does), as OpenStreetMap measures a building's ``height``. For 'centre'
    it is the ground under the position; for 'tilt' the plane fitted to the ground.

    Args:
        mesh_bounds: ``{path: (low, high)}`` of mesh objects, metres in the file's frame; a
            mesh without an entry is placed by its position alone.

    Raises:
        OutsideTerrainError: a footprint reaches past the terrain (the object is named).
    """
    meshes: MeshBounds = mesh_bounds or {}
    # a plan asks twice, to compile and to check: the answer is kept with the surface
    asked = (
        "seats",
        tuple(
            # the transform's numbers, so that an object and a copy's pose are one key
            (
                name,
                o.geometry,
                t.translation_m,
                t.rotation_deg,
                t.scale,
                o.seat,
                o.group,
                o.level_with,
            )
            for name, o in scene.objects.items()
            for t in (o.transform,)
        ),
        tuple(
            (o.geometry.path, meshes.get(o.geometry.path))
            for o in scene.objects.values()
            if isinstance(o.geometry, Mesh)
        ),
    )
    if (kept := surface.memo.get(asked)) is not None:
        return dict(cast(dict[str, Placement], kept))
    together = _placed_together(scene)
    found: dict[str, Placement] = {}
    for names in together:
        parts: list[Footprint] = []
        ranges: list[tuple[float, float]] = []
        for name in names:
            part = footprint(name, scene.objects[name], meshes)
            try:
                ranges.append(ground_range(surface, part.rings))
            except OutsideTerrainError as exc:
                raise OutsideTerrainError(
                    f"objects.{name}",
                    f"reaches past the terrain ({exc}); move it, or use an elevation file that "
                    "covers it",
                ) from exc
            parts.append(part)
        seats = [default_seat(scene.objects[n]) for n in names]
        if "drape" in seats:  # alone, by validation: its mesh is built on the ground itself
            (name,), (part,), ((low, high),) = names, parts, ranges
            still = np.array([part.at[0], part.at[1], 0.0])
            found[name] = Placement("drape", np.eye(3), still, low, high, part.top_m)
            continue
        seat = next((s for s in ("plinth", "lowest", "centre") if s in seats), "tilt")
        at = (
            float(np.mean([p.at[0] for p in parts])),
            float(np.mean([p.at[1] for p in parts])),
        )
        rotation = np.eye(3)
        if seat == "plinth":
            pairs = zip(parts, ranges, strict=True)
            standing = [p for p, _ in pairs if p.base_m <= GROUND_CONTACT_M]
            level = _median_ground(surface, standing or parts)
        elif seat == "lowest":
            pairs = zip(parts, ranges, strict=True)
            grounded = [r for p, r in pairs if p.base_m <= GROUND_CONTACT_M]
            level = min(low for low, _ in grounded or ranges)
        elif seat == "centre":
            level = float(surface.height(*at))
        else:
            level, rotation = _slope_plane(surface, parts, at)
        pivot = np.array([at[0], at[1], level])
        for name, part, (low, high) in zip(names, parts, ranges, strict=True):
            found[name] = Placement(seat, rotation, pivot, low, high, part.top_m)
    surface.memo[asked] = found
    return dict(found)
