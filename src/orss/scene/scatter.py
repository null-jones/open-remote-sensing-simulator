"""Expand a scene's ``scatter`` entries into ordinary objects.

Random layout is random sequential addition: copies are drawn one at a time (which
choice, rotation, scale) and each is dropped at uniform random points of its
region until one is far enough from everything placed before. A new copy of
spacing ``s`` must be at least ``(s + s_other) / 2`` from the origin of another
scattered copy (``s`` itself within one entry), and its footprint (at least
``s / 2``) outside every obstacle.

Rows layout walks the places of each row in order (rows from the right of the
row direction to its left), and draws for every place whether it is empty, the
choice, heading, scale and jitter. A place whose copy would reach an obstacle,
or a copy of an earlier entry, stays empty.

Table layout places nothing: each row of the table is one copy, written where it
says. Table copies are never dropped, and they are obstacles to the other entries
as explicit objects are. The rows come from the caller (``tables``, read by
:func:`orss.services.specs.tables.read_tables`).

Obstacles are the explicit boxes, spheres, cylinders and meshes (their bounding
box on the ground). Planes, and meshes flatter than 1 cm, are painted patches
and not obstacles. They are found through :mod:`orss.scene.obstacle_index`.

``on`` and ``not_on`` name hard-edged layers of the ground's material
(:mod:`orss.scene.scatter_ground`): a copy stands only where what of it touches the ground
(:mod:`orss.scene.contact`) is on allowed ground. Spacing and keeping clear of objects use the
whole footprint. With ``density_per_ha`` the places are drawn over the whole region and those off
the
allowed ground are dropped, so the density on that ground is the one asked for; with ``count``
and in rows other places are tried instead.

Mesh extents come from the files: pass ``mesh_bounds`` (see
:func:`orss.services.specs.crosscheck.expand_scene`).

Determinism: each entry draws from ``numpy.random.default_rng`` seeded with a
``SeedSequence`` of its ``seed`` and id, using only ``Generator.random``.
Entries are placed in id order. Positions, angles and scales are rounded to
1e-6 before they are checked. Raising ``count`` keeps the earlier copies of an
entry where they were (in both layouts).

Work is bounded: at most :data:`MAX_ATTEMPTS` placement attempts and
:data:`MAX_CHECKS` distance comparisons per scene. Looking at the ground has a budget of its own,
:data:`MAX_GROUND_CHECKS`: it costs far more than a comparison and grows with the copies.
"""

import dataclasses
import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from orss.errors import SpecValidationError
from orss.scene.contact import CONTACT_HEIGHT_M
from orss.scene.obstacle_index import ObstacleIndex
from orss.scene.spec.common import polygon_area_m2
from orss.scene.spec.models import (
    MAX_INSTANCE_ID,
    MAX_SCENE_OBJECTS,
    Box,
    Cylinder,
    ExtrudedPolygon,
    Geometry,
    Mesh,
    Plane,
    PolygonRegion,
    RectangleRegion,
    RowsLayout,
    Scatter,
    ScatterChoice,
    SceneObject,
    SceneSpec,
    Sphere,
    TableLayout,
    Transform,
)
from orss.scene.spec.surfaces import Dirt
from orss.scene.tables import PlaceRow
from orss.specs.base import Problem
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import issues_from_problems

if TYPE_CHECKING:  # numpy is imported when something is placed: the document checks stay light
    import numpy as np
    from numpy.typing import NDArray

    from orss.scene.footprints import Rings
    from orss.scene.scatter_ground import GroundRule

__all__ = ["MAX_ATTEMPTS", "Bounds", "Tables", "expand_scatter", "scatter_problems"]

type Bounds = tuple[tuple[float, float, float], tuple[float, float, float]]
"""Lowest and highest corner of a mesh in its own frame (z up), metres."""
type MeshBounds = Mapping[str, Bounds]
type Tables = Mapping[str, Sequence[PlaceRow]]
"""The rows of each table entry, by scatter id."""

MAX_PLACES = 100_000
"""Most places a rows layout may have before empty places and obstacles."""
_FLAT_MESH_M = 0.01
MAX_ATTEMPTS = 600_000
"""Most placement attempts for one scene."""
MAX_CHECKS = 20_000_000
"""Most distance comparisons for one scene (a few seconds of work)."""
MAX_GROUND_CHECKS = 100_000_000
"""Most points of footprints looked at on the ground for one scene: many times what 20 000
trees need (well under a minute of work at worst)."""
GROUND_BLOCK = 1024
"""Copies whose first places are looked at together. It changes speed only, never results."""
_PLACEMENTS_KEPT = 2
_ATTEMPTS_PER_COPY = 200
_ATTEMPTS_FLOOR = 5_000
_MAX_DISC_PACKING = math.pi / math.sqrt(12)
_RANDOM_PACKING = 0.5
"""Coverage that random placement reaches comfortably (it jams near 0.547)."""


def _footprint_diameter_m(geometry: Geometry) -> float | None:
    """Diameter of the circle holding the unrotated, unscaled footprint; ``None`` for a mesh."""
    if isinstance(geometry, Box | Plane):
        return math.hypot(geometry.size_m[0], geometry.size_m[1])
    if isinstance(geometry, Sphere | Cylinder):
        return 2 * geometry.radius_m
    return None


def _rest_height_m(geometry: Geometry) -> float:
    if isinstance(geometry, Box):
        return geometry.size_m[2] / 2
    if isinstance(geometry, Cylinder):
        return geometry.height_m / 2
    if isinstance(geometry, Sphere):
        return geometry.radius_m
    return 0.0


@dataclass(frozen=True, slots=True)
class _Shape:
    """A rectangle (half sides, rotation) grown by a radius; a circle has zero half sides."""

    x: float
    y: float
    half_x: float
    half_y: float
    radius: float
    cos: float = 1.0
    sin: float = 0.0

    @property
    def corner_cost(self) -> int:
        """Comparisons an exact test of this shape counts as, beyond the one for looking."""
        return 0

    def distance(self, x: float, y: float) -> float:
        dx, dy = x - self.x, y - self.y
        u = abs(dx * self.cos + dy * self.sin) - self.half_x
        v = abs(dy * self.cos - dx * self.sin) - self.half_y
        return math.hypot(max(u, 0.0), max(v, 0.0)) - self.radius

    def corners(self) -> list[tuple[float, float]]:
        return [
            (
                self.x + a * self.half_x * self.cos - b * self.half_y * self.sin,
                self.y + a * self.half_x * self.sin + b * self.half_y * self.cos,
            )
            for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]

    def overlaps(self, other: "_Shape") -> bool:
        """Whether two shapes (each a grown rectangle) share any area."""
        a, b = self.corners(), other.corners()
        separated = False
        for c, s in (
            (self.cos, self.sin),
            (-self.sin, self.cos),
            (other.cos, other.sin),
            (-other.sin, other.cos),
        ):
            pa = [x * c + y * s for x, y in a]
            pb = [x * c + y * s for x, y in b]
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                separated = True
                break
        reach = self.radius + other.radius
        if not separated and min(self.half_x, self.half_y, other.half_x, other.half_y) > 0:
            return True
        # Separated (or one is a circle or line): compare the gap with the radii.
        bare_a = _Shape(self.x, self.y, self.half_x, self.half_y, 0.0, self.cos, self.sin)
        bare_b = _Shape(other.x, other.y, other.half_x, other.half_y, 0.0, other.cos, other.sin)
        gap = min(
            min(bare_b.distance(x, y) for x, y in a), min(bare_a.distance(x, y) for x, y in b)
        )
        return gap < reach


def _contact_shape(
    geometry: Geometry,
    meshes: MeshBounds,
    x: float,
    y: float,
    heading_deg: float,
    scale: float,
) -> "_Shape | None":
    """What of a copy stands on the ground (:mod:`orss.scene.contact`); ``None`` for a mesh
    whose extent is not known."""
    if isinstance(geometry, Sphere):
        radius, height = geometry.radius_m * scale, CONTACT_HEIGHT_M
        if radius > height:  # its widest cross-section below that height
            radius = math.sqrt(height * (2 * radius - height))
        return _Shape(x, y, 0.0, 0.0, radius)
    if isinstance(geometry, Mesh):
        contact = getattr(meshes.get(geometry.path), "contact", None)
        if contact is not None:
            low, high = ([v * scale for v in corner] for corner in contact.box(scale))
            return _placed_shape(low, high, x, y, heading_deg)
    return _copy_shape(geometry, meshes, x, y, heading_deg, scale)


def _placed_shape(
    low: Sequence[float], high: Sequence[float], x: float, y: float, heading_deg: float
) -> _Shape:
    """The footprint of an upright box ``low``..``high`` (object frame) at a position."""
    angle = math.radians(heading_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
    return _Shape(
        x + cx * cos - cy * sin,
        y + cx * sin + cy * cos,
        (high[0] - low[0]) / 2,
        (high[1] - low[1]) / 2,
        0.0,
        cos,
        sin,
    )


def _local_bounds(geometry: Geometry, meshes: MeshBounds) -> Bounds | None:
    """The object-frame bounding box, or ``None`` for a mesh whose extent is not known."""
    if isinstance(geometry, Mesh):
        return meshes.get(geometry.path)
    if isinstance(geometry, Box):
        half = (geometry.size_m[0] / 2, geometry.size_m[1] / 2, geometry.size_m[2] / 2)
    elif isinstance(geometry, Plane):
        half = (geometry.size_m[0] / 2, geometry.size_m[1] / 2, 0.0)
    elif isinstance(geometry, Sphere):
        half = (geometry.radius_m, geometry.radius_m, geometry.radius_m)
    else:
        half = (geometry.radius_m, geometry.radius_m, geometry.height_m / 2)
    return (-half[0], -half[1], -half[2]), half


def _copy_shape(
    geometry: Geometry,
    meshes: MeshBounds,
    x: float,
    y: float,
    heading_deg: float,
    scale: float,
) -> _Shape | None:
    """A scattered copy's footprint; ``None`` for a mesh whose extent is not known."""
    if isinstance(geometry, Sphere | Cylinder):
        return _Shape(x, y, 0.0, 0.0, geometry.radius_m * scale)
    bounds = _local_bounds(geometry, meshes)
    if bounds is None:
        return None
    low, high = ([v * scale for v in corner] for corner in bounds)
    return _placed_shape(low, high, x, y, heading_deg)


class _Outline(_Shape):
    """An obstacle with a footprint of its own, so that copies can stand in its yards. The
    rectangle fields are its bounding box."""

    __slots__ = ("rings",)
    rings: "Rings"

    def __init__(self, rings: "Rings") -> None:
        low, high = rings.points.min(axis=0), rings.points.max(axis=0)
        middle, half = (low + high) / 2, (high - low) / 2
        super().__init__(float(middle[0]), float(middle[1]), float(half[0]), float(half[1]), 0.0)
        object.__setattr__(self, "rings", rings)

    @property
    def corner_cost(self) -> int:
        return len(self.rings.points)

    def distance(self, x: float, y: float) -> float:
        from orss.scene.footprints import distance

        return distance(self.rings, x, y)

    def overlaps(self, other: _Shape) -> bool:
        from orss.scene.footprints import Rings, boundary_distance, distance, meets_rectangle

        if other.half_x > 0 and other.half_y > 0:
            box = (other.x, other.y, other.half_x, other.half_y, other.cos, other.sin)
            if meets_rectangle(self.rings, *box):
                return True
            return (
                other.radius > 0
                and boundary_distance(self.rings, Rings.of(other.corners())) < other.radius
            )
        return distance(self.rings, other.x, other.y) < other.radius


def _polygon_obstacle(geometry: ExtrudedPolygon, obj: SceneObject) -> _Shape:
    import numpy as np

    from orss.scene.footprints import Rings, to_world
    from orss.scene.polygon import make_polygon

    t = obj.transform
    shape = make_polygon(geometry.outer_m, geometry.holes_m)
    local = Rings.of(*(shape.ring(k) for k in range(shape.rings)))
    rx, ry, rz = t.rotation_deg
    if rx or ry:  # tilted: the circle that holds the whole shape
        high = max(abs(geometry.base_m), abs(geometry.top_m)) * t.scale[2]
        reach = math.hypot(float(np.abs(local.points).max()) * max(t.scale[:2]) * 2**0.5, high)
        return _Shape(t.translation_m[0], t.translation_m[1], 0.0, 0.0, reach)
    turn = np.radians(rz)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    points = to_world(local.points, rotation, t.scale, t.translation_m)
    return _Outline(Rings(points, local.following))


def _obstacle(obj: SceneObject, meshes: MeshBounds) -> _Shape | None:
    geometry, t = obj.geometry, obj.transform
    if isinstance(geometry, ExtrudedPolygon):
        return _polygon_obstacle(geometry, obj)
    bounds = None if isinstance(geometry, Plane) else _local_bounds(geometry, meshes)
    if bounds is None:
        return None
    if isinstance(geometry, Mesh) and bounds[1][2] - bounds[0][2] < _FLAT_MESH_M:
        return None
    x, y = t.translation_m[0], t.translation_m[1]
    rx, ry, rz = t.rotation_deg
    low, high = ([v * f for v, f in zip(corner, t.scale, strict=True)] for corner in bounds)
    if rx or ry:  # tilted: the circle that holds the whole shape
        reach = math.hypot(*(max(abs(a), abs(b)) for a, b in zip(low, high, strict=True)))
        return _Shape(x, y, 0.0, 0.0, reach)
    if isinstance(geometry, Sphere | Cylinder):
        return _Shape(x, y, 0.0, 0.0, max(high[0], high[1]))
    return _placed_shape(low, high, x, y, rz)


def _reaches(obstacle: _Shape, areas: Iterable["_Area"], spacing: float) -> bool:
    """Whether an obstacle can be within ``spacing`` of any region."""
    reach = math.hypot(obstacle.half_x, obstacle.half_y) + obstacle.radius + spacing
    return any(
        a.low[0] - reach <= obstacle.x <= a.low[0] + a.size[0] + reach
        and a.low[1] - reach <= obstacle.y <= a.low[1] + a.size[1] + reach
        for a in areas
    )


class _Area:
    """Uniform candidate points in a region, its area and perimeter."""

    def __init__(self, region: RectangleRegion | PolygonRegion) -> None:
        self.region = region
        if isinstance(region, RectangleRegion):
            w, h = region.size_m
            self.area, self.perimeter = w * h, 2 * (w + h)
            half = math.hypot(w, h) / 2  # holds the rectangle at any rotation
            self.low = (region.center_m[0] - half, region.center_m[1] - half)
            self.size = (2 * half, 2 * half)
        else:
            v = region.vertices_m
            self.area = polygon_area_m2(v)
            self.perimeter = sum(math.dist(a, b) for a, b in zip(v, (*v[1:], v[0]), strict=True))
            self.low = (min(p[0] for p in v), min(p[1] for p in v))
            self.size = (max(p[0] for p in v) - self.low[0], max(p[1] for p in v) - self.low[1])

    def corners(self) -> list[tuple[float, float]]:
        region = self.region
        if isinstance(region, PolygonRegion):
            return list(region.vertices_m)
        w, h = region.size_m
        return _placed_shape(
            (-w / 2, -h / 2), (w / 2, h / 2), *region.center_m, region.rotation_deg
        ).corners()

    def contains(self, x: float, y: float) -> bool:
        region = self.region
        if isinstance(region, RectangleRegion):
            w, h = region.size_m
            shape = _placed_shape(
                (-w / 2, -h / 2), (w / 2, h / 2), *region.center_m, region.rotation_deg
            )
            return shape.distance(x, y) <= 1e-6
        inside = False
        vertices = region.vertices_m
        for (ax, ay), (bx, by) in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
            if (ay > y) != (by > y) and x < ax + (y - ay) / (by - ay) * (bx - ax):
                inside = not inside
        return inside

    def points(
        self, uniform: "NDArray[np.float64]"
    ) -> "tuple[NDArray[np.float64], NDArray[np.bool_]]":
        """:meth:`point` of many pairs of uniform numbers: the points ``(n, 2)``, and which of
        them are in the region."""
        import numpy as np

        u, v = uniform[:, 0], uniform[:, 1]
        region = self.region
        if isinstance(region, RectangleRegion):
            angle = math.radians(region.rotation_deg)
            cos, sin = math.cos(angle), math.sin(angle)
            a, b = (u - 0.5) * region.size_m[0], (v - 0.5) * region.size_m[1]
            x = region.center_m[0] + a * cos - b * sin
            y = region.center_m[1] + a * sin + b * cos
            return np.column_stack([x, y]).round(6), np.ones(len(u), dtype=np.bool_)
        x = (self.low[0] + u * self.size[0]).round(6)
        y = (self.low[1] + v * self.size[1]).round(6)
        inside = np.zeros(len(u), dtype=np.bool_)
        vertices = region.vertices_m
        for (ax, ay), (bx, by) in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
            if ay != by:
                inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) / (by - ay) * (bx - ax))
        return np.column_stack([x, y]), inside

    def point(self, u: float, v: float) -> tuple[float, float] | None:
        """The point for two uniform numbers, or ``None`` if it falls outside a polygon."""
        region = self.region
        if isinstance(region, RectangleRegion):
            angle = math.radians(region.rotation_deg)
            a, b = (u - 0.5) * region.size_m[0], (v - 0.5) * region.size_m[1]
            x = region.center_m[0] + a * math.cos(angle) - b * math.sin(angle)
            y = region.center_m[1] + a * math.sin(angle) + b * math.cos(angle)
            return round(x, 6), round(y, 6)
        x, y = round(self.low[0] + u * self.size[0], 6), round(self.low[1] + v * self.size[1], 6)
        return (x, y) if self.contains(x, y) else None


def _copies(entry: Scatter, area: _Area) -> int:
    if entry.count is not None:
        return entry.count
    assert entry.density_per_ha is not None  # noqa: S101 - the model requires one of them
    return round(entry.density_per_ha * area.area / 10_000)


def _reach(shape: _Shape) -> float:
    """Half side of a square round the centre that holds the shape."""
    return math.hypot(shape.half_x, shape.half_y) + shape.radius


@dataclass(slots=True)
class _Placer:
    cell: float
    grid: dict[tuple[int, int], list[tuple[float, float, float]]]
    obstacles: list[_Shape]
    checks: int = 0
    """Distance comparisons left to make, counted down from :data:`MAX_CHECKS`."""
    ground_checks: int = dataclasses.field(default_factory=lambda: MAX_GROUND_CHECKS)
    """Looking at the ground left, counted down from :data:`MAX_GROUND_CHECKS`."""
    index: ObstacleIndex = dataclasses.field(init=False)

    def spent(self) -> bool:
        """Whether either budget is used up."""
        return self.checks <= 0 or self.ground_checks <= 0

    def __post_init__(self) -> None:
        boxes = [(o.x, o.y, _reach(o)) for o in self.obstacles]
        self.index = ObstacleIndex(boxes, self.cell)

    def apart(self, x: float, y: float, spacing: float) -> bool:
        """Whether a copy here keeps its distance from the copies placed so far."""
        i, j = math.floor(x / self.cell), math.floor(y / self.cell)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                near = self.grid.get((i + di, j + dj), ())
                self.checks -= len(near)
                for px, py, other in near:
                    if math.hypot(x - px, y - py) < (spacing + other) / 2:
                        return False
        return True

    def outside(self, x: float, y: float, clearance: float) -> bool:
        """Whether a point is at least ``clearance`` from every obstacle."""
        for number in self.index.near(x, y, clearance):
            obstacle = self.obstacles[number]
            self.checks -= 1
            if obstacle.corner_cost:
                # nothing is nearer than the box round it
                if _Shape.distance(obstacle, x, y) >= clearance:
                    continue
                self.checks -= obstacle.corner_cost
            if obstacle.distance(x, y) < clearance:
                return False
        return True

    def clear(self, shape: _Shape) -> bool:
        """Whether a footprint overlaps no obstacle."""
        own = _reach(shape)
        for number in self.index.near(shape.x, shape.y, own):
            obstacle = self.obstacles[number]
            self.checks -= 1
            reach = own + math.hypot(obstacle.half_x, obstacle.half_y) + obstacle.radius
            near = math.hypot(shape.x - obstacle.x, shape.y - obstacle.y) < reach
            if near:
                self.checks -= obstacle.corner_cost
                if obstacle.overlaps(shape):
                    return False
        return True

    def add(self, x: float, y: float, spacing: float) -> None:
        key = (math.floor(x / self.cell), math.floor(y / self.cell))
        self.grid.setdefault(key, []).append((x, y, spacing))


def _row_problems(name: str, entry: Scatter, rows: RowsLayout) -> list[Problem]:
    """Warnings for rows too close for their choices to stand side by side."""
    worst = [0.0, 0.0]
    for choice in entry.choices:
        diameter = _footprint_diameter_m(choice.geometry)
        if diameter is None:
            continue
        for heading in rows.headings_deg:
            for turn in (-rows.jitter_deg, 0.0, rows.jitter_deg):
                if isinstance(choice.geometry, Box | Plane):
                    length, width = choice.geometry.size_m[0], choice.geometry.size_m[1]
                    angle = math.radians(heading + turn)
                    c, s = abs(math.cos(angle)), abs(math.sin(angle))
                    extent = (length * c + width * s, length * s + width * c)
                else:
                    extent = (diameter, diameter)
                worst = [max(w, e * entry.scale[1]) for w, e in zip(worst, extent, strict=True)]
    problems = []
    for field, spacing, need in (
        ("spacing_along_m", rows.spacing_along_m, worst[0]),
        ("spacing_between_m", rows.spacing_between_m, worst[1]),
    ):
        if need and spacing < (need + 2 * rows.jitter_m) * (1 - 1e-9):
            problems.append(
                Problem(
                    ("scatter", name, "layout", field),
                    IssueCode.OVERLAP_POSSIBLE,
                    f"is {spacing:.6g} m but copies take up to {need:.6g} m that way, plus "
                    f"{2 * rows.jitter_m:.6g} m of jitter, so neighbours may overlap; use at "
                    f"least {need + 2 * rows.jitter_m:.6g} m",
                    spacing,
                    severity=Severity.WARNING,
                )
            )
    return problems


def _spacings(scene: SceneSpec) -> tuple[dict[str, float], list[Problem]]:
    """Each entry's spacing, and the problems with missing or small spacings."""
    spacings: dict[str, float] = {}
    problems: list[Problem] = []
    for name, entry in scene.scatter.items():
        if isinstance(entry.layout, TableLayout):
            continue
        if isinstance(entry.layout, RowsLayout):
            spacings[name] = min(entry.layout.spacing_along_m, entry.layout.spacing_between_m)
            problems += _row_problems(name, entry, entry.layout)
            continue
        diameters = [_footprint_diameter_m(c.geometry) for c in entry.choices]
        known = [d * entry.scale[1] for d in diameters if d is not None]
        if entry.min_spacing_m is None:
            if len(known) < len(diameters):
                problems.append(
                    Problem(
                        ("scatter", name, "min_spacing_m"),
                        IssueCode.REQUIRED,
                        "is required when a choice is a mesh, whose size is not known here; give "
                        "the least distance between copies in metres, at least the mesh's width "
                        "across",
                    )
                )
                continue
            spacings[name] = max(known)
            continue
        spacings[name] = entry.min_spacing_m
        if known and entry.min_spacing_m < max(known) * (1 - 1e-9):
            problems.append(
                Problem(
                    ("scatter", name, "min_spacing_m"),
                    IssueCode.OVERLAP_POSSIBLE,
                    f"is {entry.min_spacing_m:.6g} m but the largest choice is {max(known):.6g} m "
                    "across at the largest scale, so copies may overlap (depending on their "
                    "rotation); omit it for no overlap",
                    entry.min_spacing_m,
                    severity=Severity.WARNING,
                )
            )
    return spacings, problems


def _too_full(
    name: str,
    placed: int,
    wanted: int,
    area: _Area,
    spacing: float,
    ground: "GroundRule | None" = None,
) -> Problem:
    advice = (
        f"ask for at most about {max(placed, _estimate(area, spacing))} copies, enlarge the "
        "region or reduce min_spacing_m"
    )
    where = "less any explicit objects"
    if ground is not None:
        where = "less explicit objects and the ground that on/not_on leave out"
        advice = "ask for fewer copies, or for a region with more allowed ground"
    return Problem(
        ("scatter", name),
        IssueCode.TOO_MANY,
        f"the region is too full: placed {placed} of {wanted} copies with at least "
        f"{spacing:.6g} m between them in {area.area:.6g} m^2 ({where}); {advice}",
        wanted,
    )


def _grown_area(area: _Area, spacing: float) -> float:
    """Area that discs of diameter ``spacing`` with centres in the region can cover."""
    r = spacing / 2
    return area.area + area.perimeter * r + math.pi * r * r


def _estimate(area: _Area, spacing: float) -> int:
    return int(_RANDOM_PACKING * _grown_area(area, spacing) / (math.pi * (spacing / 2) ** 2))


def _copy(
    choice: ScatterChoice, x: float, y: float, heading: float, scale: float, instance_id: int
) -> SceneObject:
    z = choice.z_m if choice.z_m is not None else _rest_height_m(choice.geometry) * scale
    return SceneObject(
        geometry=choice.geometry,
        transform=Transform(
            translation_m=(x, y, round(z, 6)),
            rotation_deg=(0.0, 0.0, heading),
            scale=(scale, scale, scale),
        ),
        # With 'materials' each copy's own is drawn afterwards (:func:`_drawn`).
        material=choice.materials[0].material if choice.materials else choice.material,
        slots=choice.slots,
        detail=choice.detail,
        semantic_class=choice.semantic_class,
        instance_id=instance_id,
        seat=choice.seat,
    )


@dataclass(slots=True)
class _Job:
    """What one entry needs while it is placed."""

    name: str
    entry: Scatter
    area: _Area
    spacing: float
    rng: "np.random.Generator"
    meshes: MeshBounds
    scene_seed: int
    ground: "GroundRule | None" = None

    def foot(self, geometry: Geometry, heading: float, scale: float) -> tuple[float, ...]:
        """What of a copy at the origin stands on the ground: centre, half sides, radius,
        cosine and sine. A mesh of unknown size (checking a document alone) is its origin."""
        shape = _contact_shape(geometry, self.meshes, 0.0, 0.0, heading, scale)
        if shape is None:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        return (shape.x, shape.y, shape.half_x, shape.half_y, shape.radius, shape.cos, shape.sin)

    def clearance(self, choice: ScatterChoice, scale: float) -> float:
        """How far a copy's centre stays from objects."""
        half = _footprint_diameter_m(choice.geometry)
        clearance = max(self.spacing, (half or 0.0) * scale) / 2
        if isinstance(choice.geometry, Mesh) and choice.geometry.path in self.meshes:
            low, high = self.meshes[choice.geometry.path]
            radius = math.hypot(max(-low[0], high[0]), max(-low[1], high[1]))
            clearance = max(clearance, radius * scale)
        return clearance


def _numbered(job: _Job, choice: ScatterChoice, number: int, copy: SceneObject) -> SceneObject:
    return _drawn(job.scene_seed, job.entry.seed, f"{job.name}-{number:04d}", choice, copy)


def _random(
    job: _Job, placer: _Placer, count: int, attempts: int
) -> tuple[list[SceneObject], int, int]:
    """Up to ``count`` copies at random points, the number dropped because their ground does
    not allow them (with ``density_per_ha``), and the attempts left over."""
    if job.ground is not None:
        return _random_on_ground(job, job.ground, placer, count, attempts)
    copies: list[SceneObject] = []
    weights = [c.weight for c in job.entry.choices]
    headings = job.entry.rotation_deg or (0.0, 360.0)
    rng = job.rng
    for _ in range(count):
        choice = _choose(job.entry.choices, weights, float(rng.random()))
        heading = _between(headings, float(rng.random()))
        scale = _between(job.entry.scale, float(rng.random()))
        clearance = job.clearance(choice, scale)
        point = None
        while point is None and attempts > 0 and not placer.spent():
            attempts -= 1
            candidate = job.area.point(float(rng.random()), float(rng.random()))
            if (
                candidate is not None
                and placer.apart(*candidate, job.spacing)
                and placer.outside(*candidate, clearance)
            ):
                point = candidate
        if point is None:
            break
        placer.add(*point, job.spacing)
        copy = _copy(choice, *point, heading, scale, 1)
        copies.append(_numbered(job, choice, len(copies) + 1, copy))
    return copies, 0, attempts


type _Place = tuple[float, float, bool, int] | None
"""A place drawn for a copy: ``x``, ``y``, whether the ground allows the copy there and what
looking cost (both unset where its spacing already rules it out), or ``None`` outside a
polygon region."""
_VIABLE = 2
"""Places found for each copy of a block before any copy of the block is placed."""
_ROUNDS = 32
"""Most places drawn for each copy of a block at once, and for one copy afterwards."""


class _Proposals:
    """The places drawn for the copies of one entry, looked at on the ground many at once.

    Place ``r`` of copy ``k`` is made from numbers ``2k`` and ``2k + 1`` of part ``r`` of one
    stream, so it does not depend on which other places are drawn or looked at, or when. A
    place that keeps no distance from the copies placed so far never will, so it is not looked
    at: speculation changes neither results nor what is charged.
    """

    def __init__(self, job: _Job, ground: "GroundRule", placer: _Placer, thin: bool) -> None:
        import numpy as np

        self.job, self.ground, self.placer, self.thin = job, ground, placer, thin
        key = [job.entry.seed, *job.name.encode("ascii"), 256]
        self.attributes = np.random.default_rng(np.random.SeedSequence([*key, 0]))
        self.bits = np.random.PCG64(np.random.SeedSequence([*key, 1]))
        self.origin = self.bits.state
        self.rng = np.random.Generator(self.bits)

    def uniform(self, round_: int, first: int, count: int) -> "NDArray[np.float64]":
        self.bits.state = self.origin
        self.bits.advance((round_ << 40) + 2 * first)
        return self.rng.random((count, 2))

    def block(self, start: int, size: int) -> None:
        """Draw the attributes of copies ``start`` to ``start + size`` and their first places."""
        import numpy as np

        entry = self.job.entry
        weights = [c.weight for c in entry.choices]
        headings = entry.rotation_deg or (0.0, 360.0)
        self.start = start
        self.drawn: list[tuple[ScatterChoice, float, float]] = []
        for u in self.attributes.random((size, 3)).tolist():
            choice = _choose(entry.choices, weights, u[0])
            self.drawn.append((choice, _between(headings, u[1]), _between(entry.scale, u[2])))
        self.feet = np.array([self.job.foot(c.geometry, h, s) for c, h, s in self.drawn])
        self.clearances = [self.job.clearance(c, s) for c, _, s in self.drawn]
        self.places: list[list[_Place]] = [[] for _ in range(size)]
        self.seen = [False] * size  # a place inside the region has been drawn
        self.gone = [False] * size  # thinned away: its first place is off the ground
        viable = [0] * size
        need = list(range(size))
        for round_ in range(_ROUNDS):
            if not need or (round_ and len(need) <= 16):
                break
            points, inside = self.job.area.points(self.uniform(round_, start, size))
            found = self.look([(k, points[k], bool(inside[k])) for k in need])
            for k, ok in zip(need, found, strict=True):
                viable[k] += ok
            need = [k for k in need if viable[k] < _VIABLE and not self.gone[k]]

    def more(self, k: int) -> None:
        """Draw further places for one copy of the block."""
        done = len(self.places[k])
        rows = []
        # more at a time the longer a copy has looked
        for round_ in range(done, done + min(max(done, _ROUNDS), 16 * _ROUNDS)):
            points, inside = self.job.area.points(self.uniform(round_, self.start + k, 1))
            rows.append((k, points[0], bool(inside[0])))
        self.look(rows)

    def look(self, rows: "list[tuple[int, NDArray[np.float64], bool]]") -> list[bool]:
        """Add a place to the copy of each row, and return which of them would do now."""
        import numpy as np

        looked: list[tuple[int, int, int, float, float, bool]] = []
        firsts: list[bool] = []
        for row, (k, point, inside) in enumerate(rows):
            if not inside:
                self.places[k].append(None)
                continue
            x, y = float(point[0]), float(point[1])
            # a thinned copy's first place decides by its ground, wherever the others are
            first, self.seen[k] = self.thin and not self.seen[k], True
            free = self.free(x, y, self.clearances[k])
            if free or first:
                looked.append((row, k, len(self.places[k]), x, y, free))
                firsts.append(first)
            self.places[k].append((x, y, False, 0))
        would = [False] * len(rows)
        if looked:
            feet = self.feet[[one[1] for one in looked]].copy()
            feet[:, :2] += np.array([one[3:5] for one in looked])
            ok, cost = self.ground.allows(feet)
            for (row, k, at, x, y, free), allowed, spent, first in zip(
                looked, ok.tolist(), cost.tolist(), firsts, strict=True
            ):
                self.gone[k] |= first and not allowed
                self.places[k][at] = (x, y, allowed, spent)
                would[row] = free and allowed
        return would

    def free(self, x: float, y: float, clearance: float) -> bool:
        """Spacing and objects, not charged: the look ahead."""
        checks = self.placer.checks
        free = self.placer.apart(x, y, self.job.spacing) and self.placer.outside(x, y, clearance)
        self.placer.checks = checks
        return free


def _random_on_ground(
    job: _Job, ground: "GroundRule", placer: _Placer, count: int, attempts: int
) -> tuple[list[SceneObject], int, int]:
    """:func:`_random` for an entry with ``on`` or ``not_on``, looking at the ground for many
    places at once. Each copy's choice, heading and scale, and each of its places, come from
    streams of their own, so that results do not depend on how many are looked at together."""
    thin = job.entry.density_per_ha is not None
    proposals = _Proposals(job, ground, placer, thin)
    copies: list[SceneObject] = []
    dropped = 0
    for start in range(0, count, GROUND_BLOCK):
        if attempts <= 0 or placer.spent():
            break
        size = min(GROUND_BLOCK, count - start)
        proposals.block(start, size)
        for k, (choice, heading, scale) in enumerate(proposals.drawn):
            places, clearance = proposals.places[k], proposals.clearances[k]
            # When thinning, the first place in the region decides by its ground alone whether
            # the copy exists; spacing and obstacles only move it about the allowed ground.
            first, drop, point, tried = thin, False, None, 0
            while point is None and not drop:
                if attempts <= 0 or placer.spent():
                    return copies, dropped, attempts
                if tried == len(places):
                    proposals.more(k)
                attempts -= 1
                place = places[tried]
                tried += 1
                if place is None:
                    continue
                x, y, allowed, cost = place
                decides, first = first, False
                if decides:
                    placer.ground_checks -= cost
                    drop = not allowed
                    if drop:
                        continue
                if placer.apart(x, y, job.spacing) and placer.outside(x, y, clearance):
                    if not decides:
                        placer.ground_checks -= cost
                    if allowed:
                        point = (x, y)
            if drop:
                dropped += 1
                continue
            assert point is not None  # noqa: S101 - the loop ends with a place or a drop
            placer.add(*point, job.spacing)
            copy = _copy(choice, *point, heading, scale, 1)
            copies.append(_numbered(job, choice, len(copies) + 1, copy))
    return copies, dropped, attempts


def _places(area: _Area, rows: RowsLayout) -> list[tuple[float, float]] | None:
    """The places of a rows layout in order, or ``None`` if there would be too many."""
    angle = math.radians(rows.direction_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    corners = area.corners()
    along = [x * cos + y * sin for x, y in corners]
    across = [y * cos - x * sin for x, y in corners]
    columns = (max(along) - min(along)) / rows.spacing_along_m
    lines = (max(across) - min(across)) / rows.spacing_between_m
    if columns > MAX_PLACES or lines > MAX_PLACES or columns * lines > MAX_PLACES:
        return None
    places = []
    for k in range(math.floor(lines + 1e-9)):
        v = min(across) + (k + 0.5) * rows.spacing_between_m
        if rows.aisle_every_rows is not None and rows.aisle_width_m is not None:
            v += (k // rows.aisle_every_rows) * rows.aisle_width_m
        if v > max(across) - rows.spacing_between_m / 2 + 1e-6:
            break
        for i in range(math.floor(columns + 1e-9)):
            u = min(along) + (i + 0.5) * rows.spacing_along_m
            x, y = u * cos - v * sin, u * sin + v * cos
            if area.contains(x, y):
                places.append((x, y))
    return places


def _rows(
    job: _Job,
    rows: RowsLayout,
    places: Sequence[tuple[float, float]],
    placer: _Placer,
    limit: int,
) -> list[SceneObject]:
    """Copies in the free places, at most ``limit``."""
    copies: list[SceneObject] = []
    taken: list[tuple[float, float]] = []
    weights = [c.weight for c in job.entry.choices]
    for start in range(0, len(places), GROUND_BLOCK):
        if len(copies) >= limit or placer.spent():
            break
        block = places[start : start + GROUND_BLOCK]
        # Every place draws the same numbers, so changing one setting moves nothing else.
        drawn: list[tuple[ScatterChoice, float, float, float, float] | None] = []
        for (px, py), u in zip(block, job.rng.random((len(block), 7)).tolist(), strict=True):
            empty, which, turn, size, jx, jy, jr = u
            if empty < rows.empty_fraction:
                drawn.append(None)
                continue
            choice = _choose(job.entry.choices, weights, which)
            base = rows.headings_deg[
                min(int(turn * len(rows.headings_deg)), len(rows.headings_deg) - 1)
            ]
            heading = round((rows.direction_deg + base + (2 * jr - 1) * rows.jitter_deg) % 360, 6)
            scale = _between(job.entry.scale, size)
            x = round(px + (2 * jx - 1) * rows.jitter_m, 6)
            y = round(py + (2 * jy - 1) * rows.jitter_m, 6)
            drawn.append((choice, heading, scale, x, y))
        allowed, cost = _rows_on_ground(job, drawn)
        for k, one in enumerate(drawn):
            if len(copies) >= limit or placer.spent():
                break
            if one is None:
                continue
            choice, heading, scale, x, y = one
            shape = _copy_shape(choice.geometry, job.meshes, x, y, heading, scale)
            if shape is None:  # a mesh of unknown size: keep its place in the row clear
                shape = _placed_shape(
                    (-rows.spacing_along_m / 2, -rows.spacing_between_m / 2),
                    (rows.spacing_along_m / 2, rows.spacing_between_m / 2),
                    x,
                    y,
                    rows.direction_deg,
                )
            if not (placer.apart(x, y, job.spacing) and placer.clear(shape)):
                continue
            placer.ground_checks -= cost[k]
            if not allowed[k]:
                continue
            taken.append((x, y))
            copy = _copy(choice, x, y, heading, scale, 1)
            copies.append(_numbered(job, choice, len(copies) + 1, copy))
    # Added afterwards: within one entry the rows themselves set the spacing.
    for x, y in taken:
        placer.add(x, y, job.spacing)
    return copies


def _rows_on_ground(
    job: _Job, drawn: Sequence[tuple[ScatterChoice, float, float, float, float] | None]
) -> tuple[list[bool], list[int]]:
    """Whether the ground allows each drawn copy of a row, and what looking cost."""
    allowed, cost = [True] * len(drawn), [0] * len(drawn)
    if job.ground is None:
        return allowed, cost
    import numpy as np

    used = [(k, one) for k, one in enumerate(drawn) if one is not None]
    if not used:
        return allowed, cost
    feet = np.array([job.foot(c.geometry, h, size) for _, (c, h, size, _, _) in used])
    feet[:, :2] += [(x, y) for _, (_, _, _, x, y) in used]
    ok, looked = job.ground.allows(feet)
    for (k, _), a, b in zip(used, ok.tolist(), looked.tolist(), strict=True):
        allowed[k], cost[k] = a, b
    return allowed, cost


def _over_limit(total: int) -> Problem:
    return Problem(
        ("scatter",),
        IssueCode.TOO_MANY,
        f"objects and scatter entries together give {total} or more instances; a scene may have "
        f"at most {MAX_SCENE_OBJECTS}",
        total,
    )


def _from_tables(scene: SceneSpec, tables: Tables) -> dict[str, list[SceneObject]]:
    """The copies of every table entry, in row order, still without their instance ids."""
    found: dict[str, list[SceneObject]] = {}
    for name, entry in scene.scatter.items():
        if not isinstance(entry.layout, TableLayout):
            continue
        choices = {c.name: c for c in entry.choices}
        copies = []
        for row in tables[name]:
            choice = choices[row.choice]
            copy = _copy(choice, row.x_m, row.y_m, row.heading_deg, 1.0, 1)
            copies.append(_drawn(scene.seed, entry.seed, f"{name}-{row.id}", choice, copy))
        found[name] = copies
    return found


_PLACEMENTS: "OrderedDict[str, tuple[dict[str, SceneObject], list[Problem]]]" = OrderedDict()
_PLACEMENTS_LOCK = threading.Lock()


def _placement_key(scene: SceneSpec, meshes: MeshBounds, tables: Tables | None) -> str:
    """A hash of everything a placement depends on."""
    from_tables = any(isinstance(e.layout, TableLayout) for e in scene.scatter.values())
    outlines = [
        (path, tuple(box), getattr(getattr(box, "contact", None), "digest", None))
        for path, box in sorted(meshes.items())
    ]
    rows = None
    if from_tables and tables is not None:
        rows = sorted((name, repr(list(found))) for name, found in tables.items())
    limits = (MAX_ATTEMPTS, MAX_CHECKS, MAX_GROUND_CHECKS, GROUND_BLOCK)
    text = scene.model_dump_json(exclude={"sun"}) + repr((outlines, rows, limits))
    return hashlib.sha256(text.encode()).hexdigest()


def _place(
    scene: SceneSpec, meshes: MeshBounds, tables: Tables | None
) -> tuple[dict[str, SceneObject], list[Problem]]:
    """:func:`_placement`, kept for scenes with ``on`` or ``not_on``: checking a scene and then
    expanding it places it once."""
    if all(e.on is None and e.not_on is None for e in scene.scatter.values()):
        return _placement(scene, meshes, tables)
    key = _placement_key(scene, meshes, tables)
    with _PLACEMENTS_LOCK:
        found = _PLACEMENTS.get(key)
    if found is None:
        found = _placement(scene, meshes, tables)
        with _PLACEMENTS_LOCK:
            _PLACEMENTS[key] = found
            while len(_PLACEMENTS) > _PLACEMENTS_KEPT:
                _PLACEMENTS.popitem(last=False)
    return dict(found[0]), list(found[1])


def _placement(
    scene: SceneSpec, meshes: MeshBounds, tables: Tables | None
) -> tuple[dict[str, SceneObject], list[Problem]]:
    """The copies of every entry. With ``tables`` of ``None`` (checking a document alone, which
    opens no file) the table entries are left out."""
    import numpy as np

    spacings, problems = _spacings(scene)
    if any(p.severity is Severity.ERROR for p in problems):
        return {}, problems
    grounds: dict[str, GroundRule] = {}
    if any(e.on is not None or e.not_on is not None for e in scene.scatter.values()):
        from orss.scene.scatter_ground import ground_rules

        grounds, wrong = ground_rules(scene)
        if wrong:
            return {}, problems + wrong
    rules = {
        name: entry
        for name, entry in scene.scatter.items()
        if not isinstance(entry.layout, TableLayout)
    }
    areas = {name: _Area(entry.region) for name, entry in rules.items() if entry.region}
    counts: dict[str, int] = {}  # entries whose number of copies is known in advance
    row_places: dict[str, list[tuple[float, float]]] = {}
    for name, entry in rules.items():
        if isinstance(entry.layout, RowsLayout):
            places = _places(areas[name], entry.layout)
            if places is None:
                problems.append(
                    Problem(
                        ("scatter", name, "layout"),
                        IssueCode.TOO_MANY,
                        f"gives more than {MAX_PLACES} places in the region; increase "
                        "spacing_along_m or spacing_between_m, or shrink the region",
                    )
                )
                continue
            row_places[name] = places
            if entry.count is not None:
                counts[name] = entry.count
            continue
        counts[name] = count = _copies(entry, areas[name])
        if count == 0:
            field = "count" if entry.count is not None else "density_per_ha"
            problems.append(
                Problem(
                    ("scatter", name, field),
                    IssueCode.OUT_OF_RANGE,
                    f"gives no copies in a region of {areas[name].area:.6g} m^2; raise the "
                    "density or give 'count'",
                )
            )
        disc = math.pi * (spacings[name] / 2) ** 2
        if count * disc > _MAX_DISC_PACKING * _grown_area(areas[name], spacings[name]):
            problems.append(_too_full(name, 0, count, areas[name], spacings[name]))
    explicit = len(scene.objects)
    listed = 0 if tables is None else sum(len(tables.get(n, ())) for n in scene.scatter)
    total = explicit + listed + sum(counts.values())
    if total > MAX_SCENE_OBJECTS:
        problems.append(_over_limit(total))
    if any(p.severity is Severity.ERROR for p in problems):
        return {}, problems

    from_tables = {} if tables is None else _from_tables(scene, tables)
    placer = _Placer(1.0, {}, [], MAX_CHECKS)
    if rules:
        widest = max(spacings.values())
        largest = max(
            _footprint_diameter_m(c.geometry) or 0.0 for e in rules.values() for c in e.choices
        )
        margin = widest + largest * max(e.scale[1] for e in rules.values())
        solid = [*scene.objects.values(), *(o for c in from_tables.values() for o in c)]
        obstacles = [
            o
            for obj in solid
            if (o := _obstacle(obj, meshes)) is not None and _reaches(o, areas.values(), margin)
        ]
        placer = _Placer(widest, {}, obstacles, MAX_CHECKS)
    placed: dict[str, SceneObject] = {}
    budget = MAX_ATTEMPTS
    of_rules = 0  # copies placed by random and rows entries so far
    for name, entry in scene.scatter.items():
        if isinstance(entry.layout, TableLayout):
            if tables is not None:
                for row, copy in zip(tables[name], from_tables[name], strict=True):
                    placed[f"{name}-{row.id}"] = copy
            continue
        rng = np.random.default_rng(np.random.SeedSequence([entry.seed, *name.encode("ascii")]))
        job = _Job(
            name,
            entry,
            areas[name],
            spacings[name],
            rng,
            meshes,
            scene.seed,
            grounds.get(name),
        )
        room = MAX_SCENE_OBJECTS - explicit - listed - of_rules
        layout = entry.layout
        if isinstance(layout, RowsLayout):
            wanted = entry.count
            copies = _rows(job, layout, row_places[name], placer, wanted or room + 1)
            if placer.spent() or len(copies) < (wanted or 1):
                problems.append(
                    _ground_spent(name)
                    if placer.ground_checks <= 0
                    else _rows_full(
                        name, len(copies), wanted, len(row_places[name]), placer, job.ground
                    )
                )
                return {}, problems
            if len(copies) > room:
                problems.append(_over_limit(explicit + listed + of_rules + len(copies)))
                return {}, problems
        else:
            attempts = min(budget, _ATTEMPTS_PER_COPY * counts[name] + _ATTEMPTS_FLOOR)
            budget -= attempts
            copies, dropped, left = _random(job, placer, counts[name], attempts)
            budget += left  # unused attempts go to later entries
            if len(copies) + dropped < counts[name]:
                problems.append(
                    _ground_spent(name)
                    if placer.ground_checks <= 0
                    else _too_full(
                        name, len(copies), counts[name], areas[name], spacings[name], job.ground
                    )
                )
                return {}, problems
            if dropped and not copies:
                problems.append(_none_on_ground(name, entry, counts[name]))
        of_rules += len(copies)
        for index, copy in enumerate(copies):
            placed[f"{name}-{index + 1:04d}"] = copy
    return _with_instance_ids(scene, placed, problems)


def _with_instance_ids(
    scene: SceneSpec, placed: dict[str, SceneObject], problems: list[Problem]
) -> tuple[dict[str, SceneObject], list[Problem]]:
    """The copies numbered in order, above the largest instance id in ``objects``."""
    first = 1 + max((o.instance_id for o in scene.objects.values()), default=0)
    if placed and first + len(placed) - 1 > MAX_INSTANCE_ID:
        problems.append(
            Problem(
                ("scatter",),
                IssueCode.OUT_OF_RANGE,
                "copies get instance ids above the largest in objects; keep every instance_id "
                f"in objects at most {MAX_INSTANCE_ID - len(placed)} for these {len(placed)} "
                "copies",
            )
        )
        return {}, problems
    numbered = {
        name: copy.model_copy(update={"instance_id": number})
        for number, (name, copy) in enumerate(placed.items(), first)
    }
    return numbered, problems


def _none_on_ground(name: str, entry: Scatter, wanted: int) -> Problem:
    field_name = "on" if entry.on is not None else "not_on"
    return Problem(
        ("scatter", name, field_name),
        IssueCode.OUT_OF_RANGE,
        f"places no copy: none of {wanted} drawn places had the whole footprint on allowed "
        "ground; check that the region reaches that ground and that it is wider than a copy",
        severity=Severity.WARNING,
    )


def _ground_spent(name: str) -> Problem:
    return Problem(
        ("scatter", name),
        IssueCode.TOO_MANY,
        "looking at the ground for this many copies is too much work; use fewer copies, a "
        "smaller region or fewer layers in on/not_on",
    )


def _rows_full(
    name: str,
    filled: int,
    wanted: int | None,
    places: int,
    placer: _Placer,
    ground: "GroundRule | None" = None,
) -> Problem:
    if placer.checks <= 0:
        why = "too much work to place against so many objects; use fewer places or objects"
    elif wanted is None:
        why = (
            f"every one of the {places} places is empty or blocked by an object"
            f"{' or off the allowed ground' if ground else ''}; change the "
            "region, the spacings or empty_fraction"
        )
    else:
        why = (
            f"the rows have {places} places, of which {filled} are free (after empty_fraction "
            f"and objects{' and ground' if ground else ''}), but count is {wanted}; lower "
            "count, enlarge the region or close up the rows"
        )
    return Problem(("scatter", name), IssueCode.TOO_MANY, f"the region is too full: {why}", wanted)


def _choose(choices: Sequence[ScatterChoice], weights: Sequence[float], u: float) -> ScatterChoice:
    target = u * sum(weights)
    for choice, weight in zip(choices, weights, strict=True):
        target -= weight
        if target < 0:
            return choice
    return choices[-1]  # pragma: no cover - only rounding at u close to 1


def _unit(*parts: object) -> float:
    """A number in [0, 1) from a hash of ``parts``; it does not use the placement's generator."""
    text = "\x00".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:6], "little") / 2**48


def _drawn(
    scene_seed: int, entry_seed: int, name: str, choice: ScatterChoice, copy: SceneObject
) -> SceneObject:
    """The copy called ``name`` with its own material and dirt, drawn from the scene seed,
    the entry's seed and the copy's id, so that no other copy affects them."""
    key = (scene_seed, entry_seed, name)
    update: dict[str, object] = {}
    if choice.materials is not None:
        target = _unit(*key, "material") * sum(m.weight for m in choice.materials)
        for entry in choice.materials:
            target -= entry.weight
            if target < 0:
                break
        update["material"] = entry.material
    if choice.dirt is not None:
        low, high = choice.dirt.amount
        update["dirt"] = Dirt.model_validate(
            {
                **choice.dirt.model_dump(by_alias=True, exclude={"amount"}, exclude_none=True),
                "amount": low + (high - low) * _unit(*key, "dirt"),
            }
        )
    return copy.model_copy(update=update) if update else copy


def _between(limits: tuple[float, float], u: float) -> float:
    low, high = limits
    return min(high, max(low, round(low + u * (high - low), 6)))


def scatter_problems(scene: SceneSpec, mesh_bounds: MeshBounds | None = None) -> list[Problem]:
    """Everything wrong with a valid scene's scatter entries (errors and warnings).

    Runs the whole placement, so a region that is too full is found at check time. Table
    entries are left out: their files are read when a run is loaded, as meshes are.
    Meshes without ``mesh_bounds`` (their files are not read at check time) are
    not treated as obstacles here; :func:`expand_scatter` requires them.
    """
    return _place(scene, mesh_bounds or {}, None)[1] if scene.scatter else []


def expand_scatter(
    scene: SceneSpec, mesh_bounds: MeshBounds | None = None, tables: Tables | None = None
) -> SceneSpec:
    """``scene`` with every scatter entry replaced by its objects.

    Copies are named ``<scatter id>-0001``, ... (``<scatter id>-<row id>`` from a table) and
    numbered with instance ids
    following the largest in ``objects``, entry by entry in id order. The same
    scene always gives the same result. A scene without scatter is returned
    unchanged. ``mesh_bounds`` gives the extent of every mesh path in ``objects``,
    so that copies are kept out of them; ``tables`` gives the rows of every table entry (see
    :func:`orss.services.specs.tables.read_tables`).

    Raises:
        SpecValidationError: a region is too full, a needed spacing is missing or
            a limit is passed; each issue names the scatter entry.
    """
    if not scene.scatter:
        return scene
    meshes = mesh_bounds or {}
    unknown = [
        Problem(
            ("objects", key, "geometry", "path"),
            IssueCode.MISSING_DEPENDENCY,
            "has an unknown extent, needed to keep scattered copies out of it; expand with "
            "crosscheck.expand_scene(scene, base_dir), or use load_run_bundle's expanded_scene",
        )
        for key, obj in scene.objects.items()
        if isinstance(obj.geometry, Mesh) and obj.geometry.path not in meshes
    ]
    given = tables or {}
    by_table = {n: e for n, e in scene.scatter.items() if isinstance(e.layout, TableLayout)}
    unknown += [
        Problem(
            ("scatter", name, "layout", "path"),
            IssueCode.MISSING_DEPENDENCY,
            "is a table that was not read; expand with crosscheck.expand_scene(scene, "
            "base_dir), or use load_run_bundle's expanded_scene",
        )
        for name in by_table
        if name not in given
    ]
    if len(by_table) < len(scene.scatter):  # their copies are obstacles to the other entries
        unknown += [
            Problem(
                ("scatter", name, "choices", index, "geometry", "path"),
                IssueCode.MISSING_DEPENDENCY,
                "has an unknown extent, needed to keep scattered copies out of it; expand with "
                "crosscheck.expand_scene(scene, base_dir)",
            )
            for name, entry in by_table.items()
            for index, choice in enumerate(entry.choices)
            if isinstance(choice.geometry, Mesh) and choice.geometry.path not in meshes
        ]
    if unknown:
        raise SpecValidationError(issues_from_problems(unknown, "scene"))
    placed, problems = _place(scene, meshes, given)
    errors = [p for p in problems if p.severity is Severity.ERROR]
    if errors:
        raise SpecValidationError(issues_from_problems(errors, "scene"))
    objects = dict(sorted({**scene.objects, **placed}.items()))
    # Every part is already validated; building without validation keeps expansion cheap.
    return scene.model_copy(update={"objects": objects, "scatter": {}})
