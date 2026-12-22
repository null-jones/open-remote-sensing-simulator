"""Masks that limit a layer to places, and ways to combine fields. All are coverage fields."""

import itertools
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from orss.scene.surface._common import (
    CoverageField,
    FloatArray,
    IntArray,
    as_points,
    require,
    require_non_negative,
    require_positive,
    smoothstep,
)
from orss.scene.surface._index import GridIndex
from orss.scene.surface.fields import Points, PolylineDistance


def _band(distance: FloatArray, distance_m: float, fade_m: float | None) -> FloatArray:
    """1 up to ``distance_m - fade_m``, falling smoothly to 0 at ``distance_m``; ``fade_m``
    ``None`` fades over the whole distance and 0 is a hard edge."""
    fade = distance_m if fade_m is None else fade_m
    if fade <= 0.0:
        return (distance <= distance_m).astype(np.float64)
    past = np.minimum((distance - (distance_m - fade)) / fade, 1.0)
    return np.asarray(1.0 - smoothstep(past), dtype=np.float64)


def _require_fade(fade_m: float | None, distance_m: float) -> None:
    require(
        fade_m is None or 0.0 <= fade_m <= distance_m,
        "fade_m",
        "must be from 0 to distance_m",
    )


def _ring(polygon: Points) -> Points:
    xy = np.asarray(polygon, dtype=np.float64)
    require(
        xy.ndim == 2 and len(xy) >= 3 and xy.shape[1] == 2 and bool(np.all(np.isfinite(xy))),
        "polygon",
        "must be at least three finite (x, y) vertices",
    )
    return (*polygon, polygon[0])


def _inside(points: FloatArray, polygon: Points) -> FloatArray:
    """Even-odd rule."""
    ring = np.asarray(_ring(polygon), dtype=np.float64)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    for (ax, ay), (bx, by) in itertools.pairwise(ring):
        if ay == by:
            continue
        crosses = (ay > y) != (by > y)
        inside ^= crosses & (x < ax + (y - ay) * (bx - ax) / (by - ay))
    return inside.astype(np.float64)


@dataclass(frozen=True)
class InsidePolygon:
    """1 inside the polygon, 0 outside."""

    polygon: Points

    def __post_init__(self) -> None:
        _ring(self.polygon)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        return _inside(as_points(points_m), self.polygon)


@dataclass(frozen=True)
class NearPolyline:
    """1 on the polylines, falling smoothly to 0 at ``distance_m`` from them."""

    polylines: tuple[Points, ...]
    distance_m: float
    fade_m: float | None = None

    def __post_init__(self) -> None:
        require_positive(self.distance_m, "distance_m")
        _require_fade(self.fade_m, self.distance_m)
        PolylineDistance(self.polylines, self.distance_m)

    @cached_property
    def _distance(self) -> PolylineDistance:
        return PolylineDistance(self.polylines, self.distance_m)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        return _band(self._distance(points_m), self.distance_m, self.fade_m)


@dataclass(frozen=True)
class NearEdge:
    """1 at the edge of the polygon, falling to 0 at ``distance_m``; with ``inside_only``
    it is 0 outside the polygon."""

    polygon: Points
    distance_m: float
    inside_only: bool = True
    fade_m: float | None = None

    def __post_init__(self) -> None:
        require_positive(self.distance_m, "distance_m")
        _require_fade(self.fade_m, self.distance_m)
        _ring(self.polygon)

    @cached_property
    def _edge(self) -> NearPolyline:
        return NearPolyline((_ring(self.polygon),), self.distance_m, self.fade_m)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        points = as_points(points_m)
        out = self._edge.evaluate(points)
        if self.inside_only:
            out *= _inside(points, self.polygon)
        return out


@dataclass(frozen=True)
class Footprint:
    """An object's outline on the ground: an oriented rectangle, ``length_m`` along
    ``heading_deg``."""

    centre: tuple[float, float]
    length_m: float
    width_m: float
    heading_deg: float = 0.0

    def __post_init__(self) -> None:
        require_positive(self.length_m, "length_m")
        require_positive(self.width_m, "width_m")
        require(bool(np.all(np.isfinite(self.centre))), "centre", "must be a finite (x, y)")
        require(bool(np.isfinite(self.heading_deg)), "heading_deg", "must be finite")


@dataclass(frozen=True)
class NearFootprints:
    """1 within the footprints, falling smoothly to 0 at ``distance_m`` outside them."""

    footprints: tuple[Footprint, ...]
    distance_m: float = 0.0
    fade_m: float | None = None

    def __post_init__(self) -> None:
        require_non_negative(self.distance_m, "distance_m")
        _require_fade(self.fade_m, self.distance_m)

    @cached_property
    def _shapes(self) -> tuple[FloatArray, GridIndex]:
        rows = np.array(
            [
                (
                    *item.centre,
                    np.cos(np.radians(item.heading_deg)),
                    np.sin(np.radians(item.heading_deg)),
                    item.length_m / 2.0,
                    item.width_m / 2.0,
                )
                for item in self.footprints
            ]
        ).reshape(-1, 6)
        reach = (np.hypot(rows[:, 4], rows[:, 5]) + self.distance_m)[:, None]
        boxes = np.concatenate([rows[:, :2] - reach, rows[:, :2] + reach], axis=1)
        return rows, GridIndex(boxes)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        rows, index = self._shapes

        def value(p: FloatArray, i: IntArray) -> FloatArray:
            x, y, cos, sin, half_length, half_width = rows[i].T
            dx, dy = p[:, 0] - x, p[:, 1] - y
            gap = np.hypot(
                np.maximum(np.abs(dx * cos + dy * sin) - half_length, 0.0),
                np.maximum(np.abs(dy * cos - dx * sin) - half_width, 0.0),
            )
            return _band(gap, self.distance_m, self.fade_m)

        return index.reduce(as_points(points_m), value)


@dataclass(frozen=True)
class Product:
    """The product of fields: where all of them are.

    Each field is asked only about the points where those before it are not 0, so the cheapest
    or most restrictive belong first.
    """

    fields: tuple[CoverageField, ...]

    def __post_init__(self) -> None:
        require(len(self.fields) > 0, "fields", "must list at least one field")

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        points = as_points(points_m)
        out = np.array(self.fields[0].evaluate(points), dtype=np.float64)
        for item in self.fields[1:]:
            left = np.flatnonzero(out)
            if not len(left):
                break
            out[left] *= item.evaluate(points[left])
        return out


@dataclass(frozen=True)
class Union:
    """``1 - prod (1 - c_i)``: where any of the fields is."""

    fields: tuple[CoverageField, ...]

    def __post_init__(self) -> None:
        require(len(self.fields) > 0, "fields", "must list at least one field")

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        points = as_points(points_m)
        out = np.ones(len(points))
        for item in self.fields:
            out *= 1.0 - item.evaluate(points)
        return 1.0 - out


@dataclass(frozen=True)
class Inverse:
    """``1 - c``."""

    field: CoverageField

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        return 1.0 - self.field.evaluate(points_m)


@dataclass(frozen=True)
class Scale:
    """``min(factor c + offset, 1)``."""

    field: CoverageField
    factor: float
    offset: float = 0.0

    def __post_init__(self) -> None:
        require_non_negative(self.factor, "factor")
        require_non_negative(self.offset, "offset")

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        return np.minimum(self.factor * self.field.evaluate(points_m) + self.offset, 1.0)
