"""Expand a scene's ``scatter`` entries into ordinary objects.

Placement is random sequential addition: copies are drawn one at a time (which
choice, rotation, scale) and each is dropped at uniform random points of its
region until one is far enough from everything placed before. A new copy of
spacing ``s`` must be at least ``(s + s_other) / 2`` from the origin of another
scattered copy (``s`` itself within one entry), and at least ``s / 2`` outside
the footprint of every explicit box, sphere or cylinder. Planes (painted
patches) and meshes (unknown extent) in ``objects`` are not obstacles.

Determinism: each entry draws from ``numpy.random.default_rng`` seeded with a
``SeedSequence`` of its ``seed`` and id, using only ``Generator.random``.
Entries are placed in id order. Positions, angles and scales are rounded to
1e-6 before they are checked. Raising ``count`` keeps the earlier copies of an
entry where they were.

Work is bounded: at most :data:`MAX_ATTEMPTS` placement attempts and
:data:`MAX_CHECKS` distance comparisons per scene.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from orss.errors import SpecValidationError
from orss.scene.spec.models import (
    MAX_INSTANCE_ID,
    MAX_OBJECTS,
    Box,
    Cylinder,
    Geometry,
    Mesh,
    Plane,
    PolygonRegion,
    RectangleRegion,
    Scatter,
    ScatterChoice,
    SceneObject,
    SceneSpec,
    Sphere,
    Transform,
    polygon_area_m2,
)
from orss.specs.base import Problem
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import issues_from_problems

__all__ = ["MAX_ATTEMPTS", "expand_scatter", "scatter_problems"]

MAX_ATTEMPTS = 600_000
"""Most placement attempts for one scene."""
MAX_CHECKS = 20_000_000
"""Most distance comparisons for one scene (a few seconds of work)."""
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
class _Obstacle:
    """A rectangle (half sides, rotation) grown by a radius; a circle has zero half sides."""

    x: float
    y: float
    half_x: float
    half_y: float
    radius: float
    cos: float = 1.0
    sin: float = 0.0

    def distance(self, x: float, y: float) -> float:
        dx, dy = x - self.x, y - self.y
        u = abs(dx * self.cos + dy * self.sin) - self.half_x
        v = abs(dy * self.cos - dx * self.sin) - self.half_y
        return math.hypot(max(u, 0.0), max(v, 0.0)) - self.radius


def _obstacle(obj: SceneObject) -> _Obstacle | None:
    geometry, t = obj.geometry, obj.transform
    if isinstance(geometry, Plane | Mesh):
        return None
    x, y = t.translation_m[0], t.translation_m[1]
    sx, sy, sz = t.scale
    rx, ry, rz = t.rotation_deg
    if isinstance(geometry, Box):
        half = (
            geometry.size_m[0] * sx / 2,
            geometry.size_m[1] * sy / 2,
            geometry.size_m[2] * sz / 2,
        )
    elif isinstance(geometry, Sphere):
        half = (geometry.radius_m * sx, geometry.radius_m * sy, geometry.radius_m * sz)
    else:
        half = (geometry.radius_m * sx, geometry.radius_m * sy, geometry.height_m * sz / 2)
    if rx or ry:  # tilted: bounding circle of the whole shape
        return _Obstacle(x, y, 0.0, 0.0, math.hypot(*half))
    if not isinstance(geometry, Box):
        return _Obstacle(x, y, 0.0, 0.0, max(half[0], half[1]))
    angle = math.radians(rz)
    return _Obstacle(x, y, half[0], half[1], 0.0, math.cos(angle), math.sin(angle))


def _reaches(obstacle: _Obstacle, areas: Iterable["_Area"], spacing: float) -> bool:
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
        inside = False
        vertices = region.vertices_m
        for (ax, ay), (bx, by) in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
            if (ay > y) != (by > y) and x < ax + (y - ay) / (by - ay) * (bx - ax):
                inside = not inside
        return (x, y) if inside else None


def _copies(entry: Scatter, area: _Area) -> int:
    if entry.count is not None:
        return entry.count
    assert entry.density_per_ha is not None  # noqa: S101 - the model requires one of them
    return round(entry.density_per_ha * area.area / 10_000)


@dataclass(slots=True)
class _Placer:
    cell: float
    grid: dict[tuple[int, int], list[tuple[float, float, float]]]
    obstacles: list[_Obstacle]
    checks: int = 0
    """Distance comparisons left to make, counted down from :data:`MAX_CHECKS`."""

    def free(self, x: float, y: float, spacing: float) -> bool:
        i, j = math.floor(x / self.cell), math.floor(y / self.cell)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                near = self.grid.get((i + di, j + dj), ())
                self.checks -= len(near)
                for px, py, other in near:
                    if math.hypot(x - px, y - py) < (spacing + other) / 2:
                        return False
        for obstacle in self.obstacles:
            self.checks -= 1
            if obstacle.distance(x, y) < spacing / 2:
                return False
        return True

    def add(self, x: float, y: float, spacing: float) -> None:
        key = (math.floor(x / self.cell), math.floor(y / self.cell))
        self.grid.setdefault(key, []).append((x, y, spacing))


def _spacings(scene: SceneSpec) -> tuple[dict[str, float], list[Problem]]:
    """Each entry's spacing, and the problems with missing or small spacings."""
    spacings: dict[str, float] = {}
    problems: list[Problem] = []
    for name, entry in scene.scatter.items():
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


def _too_full(name: str, placed: int, wanted: int, area: _Area, spacing: float) -> Problem:
    return Problem(
        ("scatter", name),
        IssueCode.TOO_MANY,
        f"the region is too full: placed {placed} of {wanted} copies with at least "
        f"{spacing:.6g} m between them in {area.area:.6g} m^2 (less any explicit objects); ask "
        f"for at most about {max(placed, _estimate(area, spacing))} copies, enlarge the region or "
        "reduce min_spacing_m",
        wanted,
    )


def _grown_area(area: _Area, spacing: float) -> float:
    """Area that discs of diameter ``spacing`` with centres in the region can cover."""
    r = spacing / 2
    return area.area + area.perimeter * r + math.pi * r * r


def _estimate(area: _Area, spacing: float) -> int:
    return int(_RANDOM_PACKING * _grown_area(area, spacing) / (math.pi * (spacing / 2) ** 2))


def _place(scene: SceneSpec) -> tuple[dict[str, SceneObject], list[Problem]]:
    spacings, problems = _spacings(scene)
    if any(p.severity is Severity.ERROR for p in problems):
        return {}, problems
    areas = {name: _Area(entry.region) for name, entry in scene.scatter.items()}
    counts = {name: _copies(entry, areas[name]) for name, entry in scene.scatter.items()}
    total = len(scene.objects) + sum(counts.values())
    for name, count in counts.items():
        field = "count" if scene.scatter[name].count is not None else "density_per_ha"
        if count == 0:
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
    if total > MAX_OBJECTS:
        problems.append(
            Problem(
                ("scatter",),
                IssueCode.TOO_MANY,
                f"objects and scatter entries together give {total} instances; a scene may have "
                f"at most {MAX_OBJECTS}",
                total,
            )
        )
    next_id = 1 + max((o.instance_id for o in scene.objects.values()), default=0)
    if next_id + total - len(scene.objects) - 1 > MAX_INSTANCE_ID:
        problems.append(
            Problem(
                ("scatter",),
                IssueCode.OUT_OF_RANGE,
                f"copies get instance ids above the largest in objects, which would pass "
                f"{MAX_INSTANCE_ID}; use smaller instance ids in objects",
            )
        )
    if any(p.severity is Severity.ERROR for p in problems):
        return {}, problems

    widest = max(spacings.values())
    obstacles = [
        o
        for obj in scene.objects.values()
        if (o := _obstacle(obj)) is not None and _reaches(o, areas.values(), widest)
    ]
    placer = _Placer(widest, {}, obstacles, MAX_CHECKS)
    placed: dict[str, SceneObject] = {}
    budget = MAX_ATTEMPTS
    for name, entry in scene.scatter.items():
        rng = np.random.default_rng(np.random.SeedSequence([entry.seed, *name.encode("ascii")]))
        weights = [c.weight for c in entry.choices]
        attempts = min(budget, _ATTEMPTS_PER_COPY * counts[name] + _ATTEMPTS_FLOOR)
        budget -= attempts
        spacing = spacings[name]
        for index in range(counts[name]):
            choice = _choose(entry.choices, weights, float(rng.random()))
            heading = _between(entry.rotation_deg, float(rng.random()))
            scale = _between(entry.scale, float(rng.random()))
            point = None
            while point is None and attempts > 0 and placer.checks > 0:
                attempts -= 1
                candidate = areas[name].point(float(rng.random()), float(rng.random()))
                if candidate is not None and placer.free(*candidate, spacing):
                    point = candidate
            if point is None:
                problems.append(_too_full(name, index, counts[name], areas[name], spacing))
                return {}, problems
            placer.add(*point, spacing)
            z = choice.z_m if choice.z_m is not None else _rest_height_m(choice.geometry) * scale
            placed[f"{name}-{index + 1:04d}"] = SceneObject(
                geometry=choice.geometry,
                transform=Transform(
                    translation_m=(*point, round(z, 6)),
                    rotation_deg=(0.0, 0.0, heading),
                    scale=(scale, scale, scale),
                ),
                material=choice.material,
                slots=choice.slots,
                semantic_class=choice.semantic_class,
                instance_id=next_id + len(placed),
            )
        budget += attempts  # unused attempts go to later entries
    return placed, problems


def _choose(choices: Sequence[ScatterChoice], weights: Sequence[float], u: float) -> ScatterChoice:
    target = u * sum(weights)
    for choice, weight in zip(choices, weights, strict=True):
        target -= weight
        if target < 0:
            return choice
    return choices[-1]  # pragma: no cover - only rounding at u close to 1


def _between(limits: tuple[float, float], u: float) -> float:
    low, high = limits
    return min(high, max(low, round(low + u * (high - low), 6)))


def scatter_problems(scene: SceneSpec) -> list[Problem]:
    """Everything wrong with a valid scene's scatter entries (errors and warnings).

    Runs the whole placement, so a region that is too full is found at check time.
    """
    return _place(scene)[1] if scene.scatter else []


def expand_scatter(scene: SceneSpec) -> SceneSpec:
    """``scene`` with every scatter entry replaced by its objects.

    Copies are named ``<scatter id>-0001``, ... and numbered with instance ids
    following the largest in ``objects``, entry by entry in id order. The same
    scene always gives the same result. A scene without scatter is returned
    unchanged.

    Raises:
        SpecValidationError: a region is too full, a needed spacing is missing or
            a limit is passed; each issue names the scatter entry.
    """
    if not scene.scatter:
        return scene
    placed, problems = _place(scene)
    errors = [p for p in problems if p.severity is Severity.ERROR]
    if errors:
        raise SpecValidationError(issues_from_problems(errors, "scene"))
    objects = dict(sorted({**scene.objects, **placed}.items()))
    # Every part is already validated; building without validation keeps expansion cheap.
    return scene.model_copy(update={"objects": objects, "scatter": {}})
