"""Painted markings in metres: lines, arcs, rectangles, arrows and crossings, with wear.

Strokes have flat ("butt") ends, so their areas are those of the ideal shapes: a segment
``L w``, an arc ``R t w`` (radius of the centre line, sweep ``t`` in radians), a rectangle
outline ``2 (a + b) w`` (sides of the centre lines), a crossing ``n`` stripes of ``w L``.
Angles are degrees counter-clockwise from +x.
"""

import itertools
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from orss.scene.surface._common import (
    CHUNK_POINTS,
    CoverageField,
    FloatArray,
    IntArray,
    as_points,
    require,
    require_fraction,
    require_positive,
    require_seed,
    smoothstep,
)
from orss.scene.surface._index import GridIndex, segment_boxes, split_segments
from orss.scene.surface.noise import Warp, derive_seed, uniform_noise, warp_points

Point = tuple[float, float]

_MARGIN_M = 0.1
"""More than the farthest that edge nibbling moves a point."""


def _xy(value: Point, parameter: str) -> FloatArray:
    xy = np.asarray(value, dtype=np.float64)
    require(
        xy.shape == (2,) and bool(np.all(np.isfinite(xy))), parameter, "must be a finite (x, y)"
    )
    return xy


def _direction(angle_deg: float, parameter: str = "heading_deg") -> FloatArray:
    require(bool(np.isfinite(angle_deg)), parameter, "must be finite")
    turn = np.radians(angle_deg)
    return np.array([np.cos(turn), np.sin(turn)])


@dataclass(frozen=True)
class _Primitives:
    """Bars (butt-capped segments), discs, arcs and triangles."""

    bars: tuple[tuple[FloatArray, FloatArray, float], ...] = ()
    discs: tuple[tuple[FloatArray, float], ...] = ()
    arcs: tuple[tuple[FloatArray, float, float, float, float], ...] = ()
    triangles: tuple[FloatArray, ...] = ()


@dataclass(frozen=True)
class Segment:
    """A straight line from ``start`` to ``end``."""

    start: Point
    end: Point
    width_m: float = 0.1

    def primitives(self) -> _Primitives:
        require_positive(self.width_m, "width_m")
        a, b = _xy(self.start, "start"), _xy(self.end, "end")
        require(bool(np.any(a != b)), "end", "must differ from start")
        return _Primitives(bars=((a, b, self.width_m / 2.0),))


@dataclass(frozen=True)
class Polyline:
    """Straight lines through ``points`` with rounded corners."""

    points: tuple[Point, ...]
    width_m: float = 0.1

    def primitives(self) -> _Primitives:
        require_positive(self.width_m, "width_m")
        require(len(self.points) >= 2, "points", "must list at least two points")
        xy = [_xy(p, "points") for p in self.points]
        half = self.width_m / 2.0
        return _Primitives(
            bars=tuple((a, b, half) for a, b in itertools.pairwise(xy)),
            discs=tuple((p, half) for p in xy[1:-1]),
        )


@dataclass(frozen=True)
class Arc:
    """Part of a circle: centre-line ``radius_m``, from ``start_deg`` over ``sweep_deg``."""

    centre: Point
    radius_m: float
    start_deg: float = 0.0
    sweep_deg: float = 360.0
    width_m: float = 0.1

    def primitives(self) -> _Primitives:
        require_positive(self.width_m, "width_m")
        require(self.radius_m >= self.width_m / 2, "radius_m", "must be at least width_m / 2")
        require(0 < self.sweep_deg <= 360, "sweep_deg", "must be above 0 and at most 360")
        require(bool(np.isfinite(self.start_deg)), "start_deg", "must be finite")
        arc = (
            _xy(self.centre, "centre"),
            self.radius_m,
            self.width_m / 2.0,
            float(np.radians(self.start_deg % 360.0)),
            float(np.radians(self.sweep_deg)),
        )
        return _Primitives(arcs=(arc,))


@dataclass(frozen=True)
class RectangleOutline:
    """The outline of a rectangle; ``length_m`` along ``heading_deg``, sides to line centres."""

    centre: Point
    length_m: float
    breadth_m: float
    heading_deg: float = 0.0
    width_m: float = 0.1

    def primitives(self) -> _Primitives:
        require_positive(self.width_m, "width_m")
        require(self.length_m > self.width_m, "length_m", "must be above width_m")
        require(self.breadth_m > self.width_m, "breadth_m", "must be above width_m")
        c = _xy(self.centre, "centre")
        u = _direction(self.heading_deg)
        v = np.array([-u[1], u[0]])
        half = self.width_m / 2.0
        bars = []
        for sign in (-1.0, 1.0):
            side = c + sign * v * self.breadth_m / 2.0
            reach = u * (self.length_m / 2.0 + half)
            bars.append((side - reach, side + reach, half))
            end = c + sign * u * self.length_m / 2.0
            reach = v * (self.breadth_m / 2.0 - half)
            bars.append((end - reach, end + reach, half))
        return _Primitives(bars=tuple(bars))


@dataclass(frozen=True)
class Arrow:
    """A filled arrow from ``tail``: a shaft and a triangular head; ``length_m`` overall."""

    tail: Point
    heading_deg: float = 0.0
    length_m: float = 2.0
    shaft_width_m: float = 0.18
    head_length_m: float = 0.7
    head_width_m: float = 0.6

    def primitives(self) -> _Primitives:
        require_positive(self.shaft_width_m, "shaft_width_m")
        require_positive(self.head_length_m, "head_length_m")
        require(self.length_m > self.head_length_m, "length_m", "must be above head_length_m")
        require(
            self.head_width_m >= self.shaft_width_m,
            "head_width_m",
            "must be at least shaft_width_m",
        )
        tail = _xy(self.tail, "tail")
        u = _direction(self.heading_deg)
        v = np.array([-u[1], u[0]])
        neck = tail + u * (self.length_m - self.head_length_m)
        head = np.stack(
            [
                neck + v * self.head_width_m / 2.0,
                tail + u * self.length_m,
                neck - v * self.head_width_m / 2.0,
            ]
        )
        return _Primitives(bars=((tail, neck, self.shaft_width_m / 2.0),), triangles=(head,))

    @property
    def area_m2(self) -> float:
        """Shaft plus head."""
        shaft = (self.length_m - self.head_length_m) * self.shaft_width_m
        return shaft + 0.5 * self.head_length_m * self.head_width_m


@dataclass(frozen=True)
class Crossing:
    """A zebra crossing: stripes along the road, side by side across it.

    ``heading_deg`` is the walking direction. Stripes are ``stripe_m`` wide, ``gap_m`` apart,
    ``length_m`` long (along the road); as many whole stripes as fit in ``span_m``, centred.
    """

    centre: Point
    heading_deg: float = 0.0
    span_m: float = 6.0
    length_m: float = 3.0
    stripe_m: float = 0.5
    gap_m: float = 0.5

    @property
    def stripes(self) -> int:
        """Number of stripes."""
        return int((self.span_m + self.gap_m) // (self.stripe_m + self.gap_m))

    def primitives(self) -> _Primitives:
        for name in ("span_m", "length_m", "stripe_m", "gap_m"):
            require_positive(getattr(self, name), name)
        require(self.stripes >= 1, "span_m", "must hold at least one stripe")
        c = _xy(self.centre, "centre")
        u = _direction(self.heading_deg)
        v = np.array([-u[1], u[0]])
        pitch = self.stripe_m + self.gap_m
        first = -(self.stripes - 1) * pitch / 2.0
        bars = []
        for n in range(self.stripes):
            middle = c + u * (first + n * pitch)
            reach = v * self.length_m / 2.0
            bars.append((middle - reach, middle + reach, self.stripe_m / 2.0))
        return _Primitives(bars=tuple(bars))


Stroke = Segment | Polyline | Arc | RectangleOutline | Arrow | Crossing


@dataclass(frozen=True)
class _Geometry:
    bar_a: FloatArray
    bar_b: FloatArray
    bar_half: FloatArray
    bars: GridIndex
    discs_xyr: FloatArray
    discs: GridIndex
    arc_rows: FloatArray
    arcs: GridIndex
    triangle_xy: FloatArray
    triangles: GridIndex

    @classmethod
    def build(cls, strokes: tuple[Stroke, ...]) -> "_Geometry":
        parts = [stroke.primitives() for stroke in strokes]
        bars = [bar for part in parts for bar in part.bars]
        a = np.array([bar[0] for bar in bars]).reshape(-1, 2)
        b = np.array([bar[1] for bar in bars]).reshape(-1, 2)
        half = np.array([bar[2] for bar in bars])
        if bars:
            counts = np.maximum(np.ceil(np.hypot(*(b - a).T) / 2.0), 1).astype(np.int64)
            half = np.repeat(half, counts)
            a, b = split_segments(a, b, 2.0)
        discs = np.array([(*disc[0], disc[1]) for part in parts for disc in part.discs]).reshape(
            -1, 3
        )
        arcs = np.array([(*arc[0], *arc[1:]) for part in parts for arc in part.arcs]).reshape(-1, 6)
        triangles = np.array([t for part in parts for t in part.triangles]).reshape(-1, 3, 2)
        arc_reach = (arcs[:, 2] + arcs[:, 3])[:, None]
        return cls(
            a,
            b,
            half,
            GridIndex(segment_boxes(a, b, half)),
            discs,
            GridIndex(
                np.concatenate([discs[:, :2] - discs[:, 2:3], discs[:, :2] + discs[:, 2:3]], axis=1)
            ),
            arcs,
            GridIndex(np.concatenate([arcs[:, :2] - arc_reach, arcs[:, :2] + arc_reach], axis=1)),
            triangles,
            GridIndex(np.concatenate([triangles.min(axis=1), triangles.max(axis=1)], axis=1)),
        )

    @cached_property
    def surroundings(self) -> GridIndex:
        """Every primitive's box, grown by :data:`_MARGIN_M`."""
        boxes = [segment_boxes(self.bar_a, self.bar_b, self.bar_half + _MARGIN_M)]
        for rows, reach in (
            (self.discs_xyr, self.discs_xyr[:, 2]),
            (self.arc_rows, self.arc_rows[:, 2] + self.arc_rows[:, 3]),
        ):
            r = (reach + _MARGIN_M)[:, None]
            boxes.append(np.concatenate([rows[:, :2] - r, rows[:, :2] + r], axis=1))
        boxes.append(
            np.concatenate(
                [
                    self.triangle_xy.min(axis=1) - _MARGIN_M,
                    self.triangle_xy.max(axis=1) + _MARGIN_M,
                ],
                axis=1,
            )
        )
        return GridIndex(np.concatenate(boxes))

    def inside(self, points: FloatArray) -> FloatArray:
        def bar(p: FloatArray, i: IntArray) -> FloatArray:
            d = self.bar_b[i] - self.bar_a[i]
            rel = p - self.bar_a[i]
            length = np.hypot(d[:, 0], d[:, 1])
            along = (rel[:, 0] * d[:, 0] + rel[:, 1] * d[:, 1]) / length
            across = np.abs(rel[:, 1] * d[:, 0] - rel[:, 0] * d[:, 1]) / length
            hit = (along >= 0) & (along <= length) & (across <= self.bar_half[i])
            return np.asarray(hit, dtype=np.float64)

        def disc(p: FloatArray, i: IntArray) -> FloatArray:
            rel = p - self.discs_xyr[i, :2]
            return np.asarray(
                (np.hypot(rel[:, 0], rel[:, 1]) <= self.discs_xyr[i, 2]).astype(np.float64),
                dtype=np.float64,
            )

        def arc(p: FloatArray, i: IntArray) -> FloatArray:
            cx, cy, radius, half, start, sweep = self.arc_rows[i].T
            x, y = p[:, 0] - cx, p[:, 1] - cy
            ring = np.abs(np.hypot(x, y) - radius) <= half
            turn = np.mod(np.arctan2(y, x) - start, 2.0 * np.pi)
            return np.asarray((ring & (turn <= sweep)).astype(np.float64), dtype=np.float64)

        def triangle(p: FloatArray, i: IntArray) -> FloatArray:
            t = self.triangle_xy[i]
            signs = []
            for k in range(3):
                edge = t[:, (k + 1) % 3] - t[:, k]
                rel = p - t[:, k]
                signs.append(edge[:, 0] * rel[:, 1] - edge[:, 1] * rel[:, 0])
            low = np.minimum(np.minimum(signs[0], signs[1]), signs[2])
            high = np.maximum(np.maximum(signs[0], signs[1]), signs[2])
            return ((low >= 0) | (high <= 0)).astype(np.float64)

        out = self.bars.reduce(points, bar)
        for index, value in ((self.discs, disc), (self.arcs, arc), (self.triangles, triangle)):
            if index.size:
                out = np.maximum(out, index.reduce(points, value))
        return out


def paint_left(wear: float) -> float:
    """Mean fraction of the painted area still covered at ``wear`` (no extra wear).

    ``E[(1 - 0.75 w) (1 - 0.35 w)]`` with ``w`` uniform about ``wear`` of half width
    ``0.8 min(wear, 1 - wear)``; see :class:`Markings`. Good to about 0.01.
    """
    require_fraction(wear, "wear")
    variance = (1.6 * min(wear, 1.0 - wear)) ** 2 / 12.0
    return 1.0 - 1.1 * wear + 0.2625 * (wear**2 + variance)


MIN_PAINT_LEFT = paint_left(1.0)
"""The least paint :class:`Markings` can leave, at ``wear`` 1."""


def wear_for_paint_left(left: float) -> float:
    """The ``wear`` at which :func:`paint_left` is ``left``."""
    require(
        bool(MIN_PAINT_LEFT <= left <= 1.0),
        "paint_left",
        f"must be from {MIN_PAINT_LEFT:.4g} to 1, got {left!r}",
    )
    wears = np.linspace(0.0, 1.0, 2001)
    lefts = np.array([paint_left(float(w)) for w in wears])
    return float(np.interp(left, lefts[::-1], wears[::-1]))


@dataclass(frozen=True)
class Markings:
    """Paint: the union of ``strokes``, optionally worn.

    With ``wear`` above zero the paint breaks up as road paint does from above:

    * the local wear varies along the lines (some stretches survive, others are nearly gone):
      ``w = wear + 1.6 min(wear, 1 - wear) (u1 - 1/2)``, mean ``wear``;
    * flakes: the fraction ``0.75 w`` of the paint is missing, in irregular chips from a few
      centimetres to half a metre;
    * what remains is thinned, showing the surface through: ``c = 1 - 0.7 w u2``;
    * edges are nibbled.

    ``u1`` and ``u2`` are uniform noise. ``extra_wear`` (for example tyre tracks) raises the
    local wear towards 1: ``w' = 1 - (1 - w)(1 - e)``.
    """

    strokes: tuple[Stroke, ...]
    wear: float = 0.0
    seed: int = 0
    extra_wear: CoverageField | None = None

    def __post_init__(self) -> None:
        require_fraction(self.wear, "wear")
        require_seed(self.seed)
        require(len(self.strokes) > 0, "strokes", "must list at least one stroke")
        for stroke in self.strokes:
            stroke.primitives()

    @cached_property
    def _geometry(self) -> _Geometry:
        return _Geometry.build(self.strokes)

    def evaluate(self, points_m: npt.ArrayLike) -> FloatArray:
        """Paint coverage at the points."""
        points = as_points(points_m)
        out = np.empty(len(points))
        for start in range(0, len(points), CHUNK_POINTS):
            out[start : start + CHUNK_POINTS] = self._chunk(points[start : start + CHUNK_POINTS])
        return out

    def _chunk(self, points: FloatArray) -> FloatArray:
        worn = self.wear > 0.0 or self.extra_wear is not None
        if not worn:
            return self._geometry.inside(points)
        nibble = 0.004 + 0.014 * self.wear
        warps = (Warp(nibble, 0.08), Warp(nibble * 0.6, 0.025))
        near = self._geometry.surroundings.occupied(points)
        out = np.zeros(len(points))
        moved = warp_points(points[near], derive_seed(self.seed, 41), warps)
        out[near] = self._geometry.inside(moved)
        hit = np.flatnonzero(out > 0)
        if len(hit) == 0:
            return out
        p = points[hit]
        spread = 1.6 * min(self.wear, 1.0 - self.wear)
        u1 = uniform_noise(p, derive_seed(self.seed, 42), (5.0, 1.6))
        local = np.clip(self.wear + spread * (u1 - 0.5), 0.0, 1.0)
        if self.extra_wear is not None:
            local = 1.0 - (1.0 - local) * (1.0 - self.extra_wear.evaluate(p))
        flake = uniform_noise(
            p, derive_seed(self.seed, 43), (0.45, 0.13, 0.04, 0.015), (0.8, 0.8, 0.55, 0.35)
        )
        kept = smoothstep((flake - 0.75 * local) / 0.06 + 0.5)
        kept = np.where(local > 0.0, kept, 1.0)
        grain = uniform_noise(p, derive_seed(self.seed, 44), (0.2, 0.03, 0.012), (0.5, 0.8, 0.6))
        out[hit] *= kept * (1.0 - 0.7 * local * grain)
        return out
