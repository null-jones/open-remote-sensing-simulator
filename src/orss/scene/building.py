"""The mesh of an ``extruded_polygon`` that has a ``roof`` or a ``facade``.

A pure function of the document's numbers: nothing is drawn at random. Design:
``docs/development/design/buildings-in-map-scenes.md``.

**Roof.** The roof lies over the smallest rectangle along ``ridge_deg`` that holds the outline,
enlarged by the overhangs: ``eave_m`` on the long sides and on a hipped end, ``verge_m`` on a
gable end, and nothing (1 mm) on a side with a wall named in ``facade.blank``, so that joined
houses do not run into each other. Over that rectangle the top of the roof is the lower envelope
of equal slopes, ``z(p) = top_m + min_k tan(pitch) d_k(p)``, ``d_k`` the horizontal distance
from wall side ``k`` of the outline's rectangle inwards (negative outside it). So ``top_m`` is
the eaves at the wall and ``top_m + rise_m`` the ridge. A side with a party wall gets no slope:
a hipped house in a row is gabled towards its neighbour. The roof is a slab
:data:`THICKNESS_M` thick (vertically): walls end under it, the underside outside the outline
and its edges are the ``trim``.

**Walls.** ``facade`` cuts windows and doors flush into the walls: the wall and the panes share
their corners, so there are no gaps and no T-junctions. Storey ``k`` of ``storeys`` spans
``H = (eaves underside - base_m) / storeys``. A wall of length ``l`` has
``n = floor((l - 0.8) / spacing_m)`` windows a storey, spread equally over the wall less 0.4 m
at each end, their lower edges ``sill_m`` above the storey's floor. A window too high for its
storey is made lower, and is left out under :data:`LEAST_OPENING_M`; a door takes the place of
the windows it meets. Edges are numbered as in ``outer_m``: edge ``i`` runs from point ``i``
to the next.

Each wall is triangulated from its own openings and the corners it shares with its
neighbours, so an opening adds no triangles to the other walls.

**Parts.** A chimney or roof window stands on the roof with its whole foot inside the outline
(not over a courtyard, a notch or past a wall), a roof window in one slope, and no two parts
share ground.

**The mesh** is closed with every face outward. Chimneys and roof windows are closed solids of
their own that reach into the roof slab.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from orss.scene.polygon import make_polygon, triangulate
from orss.scene.spec.common import MAX_CORNERS, MIN_HEIGHT_M

if TYPE_CHECKING:
    from orss.scene.spec.models import ExtrudedPolygon, Facade, Roof

__all__ = [
    "LEAST_OPENING_M",
    "MAX_OPENINGS",
    "THICKNESS_M",
    "BuildingMesh",
    "building_mesh",
    "building_problems",
    "cover_of",
    "extent_of",
    "footprint_holds",
    "opening_count",
    "slot_names",
    "triangle_bound",
]

FloatArray = NDArray[np.float64]

THICKNESS_M = 0.12
"""Vertical thickness of a roof slab."""
MAX_OPENINGS = 5000
"""Most windows and doors of one building."""
LEAST_OPENING_M = 0.3
"""An opening that would be lower than this is left out."""
_NO_OVERHANG_M = 0.001
"""Least overhang of a roof, so that the outline stays inside it."""
_END_M = 0.4
"""Wall left free of windows at each end."""
_STEP_M = 0.05
"""Height of a door's sill above the base."""
_HEAD_M = 0.05
"""Least wall above an opening."""
_PANE_UP_M, _PANE_DOWN_M = 0.04, 0.02
_SLAB_CORNERS = MAX_CORNERS - 40
"""Most outline corners under a roof slab: its underside is triangulated with the outline as a
hole in the roof's rectangle and the corners of the slopes."""
_EDGE_M = 1e-6
_WELD_PER_M = 1e4
"""Corners within a tenth of a millimetre are one corner."""
_ON_SIDE_M = 0.3
"""A blank wall this near a side of the roof's rectangle, and along it, makes it a party side."""


def pitched(roof: "Roof | None") -> bool:
    return roof is not None and roof.form != "flat"


def _slab(roof: "Roof | None") -> bool:
    """Whether the roof is its own slab, not just the top face of the walls."""
    return roof is not None and (pitched(roof) or roof.eave_m > 0 or roof.verge_m > 0)


def slot_names(geometry: "ExtrudedPolygon") -> tuple[str, ...]:
    """The material slots the mesh has; ``walls`` and ``roof`` first."""
    roof, facade = geometry.roof, geometry.facade
    found = ["walls", "roof"]
    parts = [] if roof is None else [p.type for p in roof.parts]
    if (facade is not None and facade.window_m is not None) or "roof_window" in parts:
        found.append("windows")
    if facade is not None and facade.doors:
        found.append("doors")
    if _slab(roof) or "roof_window" in parts:
        found.append("trim")
    if "chimney" in parts:
        found.append("chimneys")
    return tuple(found)


@dataclass(frozen=True)
class _Frame:
    """The outline's rectangle: ``u`` along the ridge, ``v`` to its left, both from its
    centre; the walls lie in ``|u| <= along``, ``|v| <= across``."""

    origin: tuple[float, float]
    cos: float
    sin: float
    along: float
    across: float

    def local(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.origin[0], y - self.origin[1]
        return dx * self.cos + dy * self.sin, dy * self.cos - dx * self.sin

    def world(self, u: float, v: float) -> tuple[float, float]:
        return (
            self.origin[0] + u * self.cos - v * self.sin,
            self.origin[1] + u * self.sin + v * self.cos,
        )


def frame_of(outer: Sequence[Sequence[float]], ridge_deg: float) -> _Frame:
    """The smallest rectangle along ``ridge_deg`` that holds an open ring."""
    c, s = math.cos(math.radians(ridge_deg)), math.sin(math.radians(ridge_deg))
    u = [x * c + y * s for x, y in outer]
    v = [y * c - x * s for x, y in outer]
    mu, mv = (min(u) + max(u)) / 2, (min(v) + max(v)) / 2
    origin = (mu * c - mv * s, mu * s + mv * c)
    return _Frame(origin, c, s, (max(u) - min(u)) / 2, (max(v) - min(v)) / 2)


_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))
"""Outward direction (u, v) of each side of the rectangle: both ends, then both long sides."""


@dataclass(frozen=True)
class _Cover:
    """The planes of a roof over its frame."""

    frame: _Frame
    planes: tuple[tuple[float, float, float], ...]  # z = a u + b v + c
    low: tuple[float, float]  # the roof's rectangle, overhangs included
    high: tuple[float, float]

    def height(self, u: float, v: float) -> float:
        return min(a * u + b * v + c for a, b, c in self.planes)

    def which(self, u: float, v: float) -> int:
        values = [a * u + b * v + c for a, b, c in self.planes]
        return values.index(min(values))


def _party_sides(geometry: "ExtrudedPolygon", frame: _Frame) -> set[int]:
    facade = geometry.facade
    if facade is None or not facade.blank:
        return set()
    outer = _open_ring(geometry.outer_m)
    found = set()
    for edge in facade.blank:
        a, b = frame.local(*outer[edge]), frame.local(*outer[(edge + 1) % len(outer)])
        for number, (du, dv) in enumerate(_SIDES):
            reach = frame.along if du else frame.across
            if all(reach - (p[0] * du + p[1] * dv) <= _ON_SIDE_M for p in (a, b)):
                found.add(number)
    return found


def _cover(geometry: "ExtrudedPolygon") -> _Cover:
    roof = geometry.roof
    assert roof is not None  # noqa: S101 - callers have a slab
    frame = frame_of(_open_ring(geometry.outer_m), roof.ridge_deg)
    party = _party_sides(geometry, frame)
    along, across = frame.along, frame.across
    hips = [k for k in (0, 1) if roof.form == "hipped" and k not in party]
    over = []
    for number in range(4):
        if number in party:
            over.append(_NO_OVERHANG_M)
        else:
            value = roof.eave_m if number >= 2 or number in hips else roof.verge_m
            over.append(max(value, _NO_OVERHANG_M))
    top = geometry.top_m
    if roof.form == "flat":
        planes: list[tuple[float, float, float]] = [(0.0, 0.0, top)]
    else:
        run = min(across, along * (1 if len(hips) == 2 else 2)) if hips else across
        t = roof.rise_m / run
        planes = [(0.0, -t, top + t * across), (0.0, t, top + t * across)]
        if 0 in hips:
            planes.append((-t, 0.0, top + t * along))
        if 1 in hips:
            planes.append((t, 0.0, top + t * along))
    return _Cover(
        frame,
        tuple(planes),
        (-along - over[1], -across - over[3]),
        (along + over[0], across + over[2]),
    )


def cover_of(geometry: "ExtrudedPolygon") -> _Cover | None:
    """The planes of the roof's slab, or ``None`` where the top face of the walls is the roof."""
    return _cover(geometry) if _slab(geometry.roof) else None


def _open_ring(ring: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    found = [(float(p[0]), float(p[1])) for p in ring]
    return found[:-1] if len(found) > 1 and found[0] == found[-1] else found


def _lift(geometry: "ExtrudedPolygon") -> float:
    """The height of the walls' underside of the eaves: the top less the slab."""
    return geometry.top_m - (THICKNESS_M if _slab(geometry.roof) else 0.0)


@dataclass(frozen=True)
class _Opening:
    x0: float
    x1: float
    z0: float
    z1: float
    door: bool


def _ring_openings(
    facade: "Facade",
    length: float,
    doors: Sequence[float],
    blank: bool,
    base: float,
    head: float,
) -> list[_Opening]:
    """The openings of one wall; ``x`` along it from its start, ``doors`` their centres."""
    found: list[_Opening] = []
    door_w, door_h = facade.door_m
    door_z0 = base + _STEP_M
    door_z1 = min(door_z0 + door_h, head - _HEAD_M)
    if door_z1 - door_z0 >= LEAST_OPENING_M:
        found += [
            _Opening(at - door_w / 2, at + door_w / 2, door_z0, door_z1, True) for at in doors
        ]
    if blank or facade.window_m is None:
        return found
    width, height = facade.window_m
    bays = max(math.floor((length - 2 * _END_M) / facade.spacing_m), 0)
    storey = (head - base) / facade.storeys
    tall = min(height, storey - facade.sill_m - 2 * _HEAD_M)
    if tall < LEAST_OPENING_M or not bays:
        return found
    bay = (length - 2 * _END_M) / bays
    for k in range(facade.storeys):
        z0 = base + k * storey + facade.sill_m
        for i in range(bays):
            centre = _END_M + (i + 0.5) * bay
            x0, x1 = centre - width / 2, centre + width / 2
            if not any(
                o.door and x0 < o.x1 + 0.1 and o.x0 - 0.1 < x1 and z0 < o.z1 + 0.1 for o in found
            ):
                found.append(_Opening(x0, x1, z0, z0 + tall, False))
    return found


def _opening_count(geometry: "ExtrudedPolygon") -> float:
    facade = geometry.facade
    if facade is None:
        return 0
    total = float(len(facade.doors))
    if facade.window_m is not None:
        blank = set(facade.blank)
        for k, ring in enumerate((geometry.outer_m, *geometry.holes_m)):
            points = _open_ring(ring)
            for edge, (a, b) in enumerate(zip(points, [*points[1:], points[0]], strict=True)):
                if k == 0 and edge in blank:
                    continue
                bays = max(math.floor((math.dist(a, b) - 2 * _END_M) / facade.spacing_m), 0)
                total += bays * facade.storeys
    return total


def footprint_holds(
    geometry: "ExtrudedPolygon", frame: _Frame, u: float, v: float, half_u: float, half_v: float
) -> bool:
    """Whether the rectangle of half sizes ``half_u``, ``half_v`` (metres) at ``(u, v)`` of
    ``frame`` lies wholly inside the outline, clear of its courtyards. Touching a wall from
    inside counts as inside."""
    low = (u - half_u + _EDGE_M, v - half_v + _EDGE_M)
    high = (u + half_u - _EDGE_M, v + half_v - _EDGE_M)
    inside = False
    for ring in (geometry.outer_m, *geometry.holes_m):
        points = [frame.local(*p) for p in _open_ring(ring)]
        for a, b in zip(points, [*points[1:], points[0]], strict=True):
            if _meets(a, b, low, high):
                return False
            if (a[1] > v) != (b[1] > v) and u < a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]):
                inside = not inside
    return inside


def _meets(
    a: tuple[float, float],
    b: tuple[float, float],
    low: tuple[float, float],
    high: tuple[float, float],
) -> bool:
    """Whether the segment ``a b`` enters the box (Liang and Barsky's clipping)."""
    t0, t1 = 0.0, 1.0
    for axis in (0, 1):
        d = b[axis] - a[axis]
        if d == 0.0:
            if not low[axis] <= a[axis] <= high[axis]:
                return False
            continue
        near, far = sorted(((low[axis] - a[axis]) / d, (high[axis] - a[axis]) / d))
        t0, t1 = max(t0, near), min(t1, far)
    return t0 <= t1


def building_problems(geometry: "ExtrudedPolygon") -> list[tuple[tuple[str | int, ...], str]]:
    """``(path, message)`` of each thing that makes no building. The outline itself must have
    passed :func:`~orss.scene.polygon.make_polygon`."""
    roof, facade = geometry.roof, geometry.facade
    found: list[tuple[tuple[str | int, ...], str]] = []
    outer = _open_ring(geometry.outer_m)
    if facade is not None:
        for where, edges in (("blank", facade.blank), ("doors", [e for e, _ in facade.doors])):
            for k, edge in enumerate(edges):
                if not 0 <= edge < len(outer):
                    path: tuple[str | int, ...] = ("facade", where, k)
                    path += (0,) if where == "doors" else ()
                    found.append(
                        (path, f"is not an edge of outer_m, which has edges 0 to {len(outer) - 1}")
                    )
        width = facade.door_m[0]
        taken: list[tuple[int, float]] = []
        for k, (edge, at) in enumerate(facade.doors):
            if not 0 <= edge < len(outer):
                continue
            length = math.dist(outer[edge], outer[(edge + 1) % len(outer)])
            low, high = width / 2 + 0.1, length - width / 2 - 0.1
            if edge in facade.blank:
                found.append((("facade", "doors", k, 0), "is a blank wall, which has no openings"))
            elif not low <= at <= high:
                allowed = (
                    f"must be from {low:.2f} to {high:.2f} m"
                    if low <= high
                    else "has no room: choose a longer wall or a narrower door_m"
                )
                found.append(
                    (("facade", "doors", k, 1), f"{allowed} along edge {edge}; got {at!r}")
                )
            elif any(e == edge and abs(at - x) < width + 0.1 for e, x in taken):
                found.append(
                    (("facade", "doors", k), f"overlaps another door: move it {width + 0.1:.2f} m")
                )
            taken.append((edge, at))
        if facade.window_m is not None and facade.window_m[0] + 0.1 > facade.spacing_m:
            found.append(
                (
                    ("facade", "spacing_m"),
                    f"must be at least the window's width and 0.1 m, "
                    f"{facade.window_m[0] + 0.1:.2f} m",
                )
            )
        elif _opening_count(geometry) > MAX_OPENINGS:
            found.append(
                (
                    ("facade", "spacing_m"),
                    f"makes {_opening_count(geometry):.0f} windows and doors; at most "
                    f"{MAX_OPENINGS}: give a larger spacing_m or fewer storeys",
                )
            )
    if roof is None:
        return found
    if geometry.holes_m and _slab(roof):
        found.append(
            (
                ("roof", "form"),
                "a gabled or hipped roof, or one with an overhang, needs an outline without "
                "courtyards: remove holes_m, or give form: flat without eave_m and verge_m",
            )
        )
        return found
    if pitched(roof) and not roof.rise_m > 0:
        found.append((("roof", "rise_m"), f"must be above 0 for a {roof.form} roof"))
        return found
    if not pitched(roof) and roof.rise_m:
        found.append((("roof", "rise_m"), "must be 0 (or left out) for a flat roof"))
        return found
    corners_used = sum(len(r) for r in (geometry.outer_m, *geometry.holes_m))
    if _slab(roof) and corners_used > _SLAB_CORNERS:
        found.append(
            (
                ("roof", "form"),
                f"a gabled or hipped roof, or one with an overhang, needs an outline of at most "
                f"{_SLAB_CORNERS} points; got {corners_used}: simplify outer_m",
            )
        )
        return found
    if _slab(roof):
        cover = _cover(geometry)
        corners = [
            (u, v) for u in (cover.low[0], cover.high[0]) for v in (cover.low[1], cover.high[1])
        ]
        lowest = min(cover.height(u, v) for u, v in corners) - THICKNESS_M
        if lowest - geometry.base_m < MIN_HEIGHT_M:
            found.append(
                (
                    ("top_m",),
                    f"the eaves would reach the base: top_m must be at least "
                    f"{geometry.top_m + MIN_HEIGHT_M - (lowest - geometry.base_m):.2f} m",
                )
            )
    else:
        cover = None
    frame = frame_of(outer, roof.ridge_deg)
    boxes: list[tuple[float, float, float, float]] = []
    for k, part in enumerate(roof.parts):
        u, v = frame.local(*part.at_m)
        a, b = part.size_m[0] / 2, part.size_m[1] / 2
        if not footprint_holds(geometry, frame, u, v, a, b):
            found.append(
                (
                    ("roof", "parts", k, "at_m"),
                    "the part's foot is not wholly inside the outline: move it inwards or make "
                    "size_m smaller",
                )
            )
            continue
        if part.type == "roof_window" and cover is not None:
            corners = [(u + i * a * 0.999, v + j * b * 0.999) for i in (-1, 1) for j in (-1, 1)]
            if len({cover.which(*p) for p in corners}) > 1:
                found.append(
                    (
                        ("roof", "parts", k, "at_m"),
                        "a roof window lies in one slope: move it off the ridge or hip",
                    )
                )
        box = (u - a, u + a, v - b, v + b)
        if any(box[0] < o[1] and o[0] < box[1] and box[2] < o[3] and o[2] < box[3] for o in boxes):
            found.append((("roof", "parts", k, "at_m"), "overlaps another part: move it"))
        boxes.append(box)
    return found


@dataclass(frozen=True, eq=False)
class BuildingMesh:
    vertices: FloatArray  # (n, 3)
    faces: NDArray[np.int64]  # (nf, 3), counter-clockwise from outside
    face_slot: NDArray[np.int64]
    uvs_m: FloatArray  # (nf, 3, 2)
    slots: tuple[str, ...]


type _Point = tuple[float, float, float]


class _Builder:
    """Triangles with welded corners."""

    def __init__(self, slots: tuple[str, ...]) -> None:
        self.slots = slots
        self.points: list[_Point] = []
        self._at: dict[tuple[int, int, int], int] = {}
        self.faces: list[tuple[int, int, int]] = []
        self.slot: list[int] = []
        self.uvs: list[tuple[tuple[float, float], ...]] = []

    def vertex(self, p: _Point) -> int:
        # one computation of a point and another differ in the last bits only
        key = (round(p[0] * _WELD_PER_M), round(p[1] * _WELD_PER_M), round(p[2] * _WELD_PER_M))
        found = self._at.get(key)
        if found is None:
            found = self._at[key] = len(self.points)
            self.points.append(p)
        return found

    def triangle(
        self,
        a: _Point,
        b: _Point,
        c: _Point,
        slot: str,
        uvs: tuple[tuple[float, float], ...] | None = None,
    ) -> None:
        face = (self.vertex(a), self.vertex(b), self.vertex(c))
        if len(set(face)) < 3:
            return
        self.faces.append(face)
        self.slot.append(self.slots.index(slot))
        self.uvs.append(uvs or ((a[0], a[1]), (b[0], b[1]), (c[0], c[1])))

    def fan(self, ring: Sequence[_Point], slot: str) -> None:
        """A convex face, its corners counter-clockwise from outside."""
        for i in range(1, len(ring) - 1):
            self.triangle(ring[0], ring[i], ring[i + 1], slot)


def _cross_at(
    p: tuple[float, float], q: tuple[float, float], fp: float, fq: float
) -> tuple[float, float]:
    """Where the segment ``p q`` meets the line on which ``f`` is 0; the same whichever way the
    segment or the sign of ``f`` is given."""
    if q < p:
        p, q, fp, fq = q, p, fq, fp
    t = fp / (fp - fq)
    return p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])


def _clip(
    ring: list[tuple[float, float]], plane: tuple[float, float, float]
) -> list[tuple[float, float]]:
    """The part of a convex ring where ``a u + b v + c <= 0``."""
    a, b, c = plane
    values = [a * u + b * v + c for u, v in ring]
    values = [0.0 if abs(f) < 1e-9 else f for f in values]
    out: list[tuple[float, float]] = []
    for i, p in enumerate(ring):
        j = (i + 1) % len(ring)
        if values[i] <= 0:
            out.append(p)
        if values[i] * values[j] < 0:
            out.append(_cross_at(p, ring[j], values[i], values[j]))
    return out


def _regions(cover: _Cover, ring: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """The part of a convex ring ``(u, v)`` under each plane of the roof."""
    out = []
    for k, (a, b, c) in enumerate(cover.planes):
        piece = ring
        for j, (d, e, f) in enumerate(cover.planes):
            if j != k:
                piece = _clip(piece, (a - d, b - e, c - f))
                if len(piece) < 3:
                    break
        out.append(piece if len(piece) >= 3 else [])
    return out


def _chain_strip(
    builder: _Builder,
    low: Sequence[tuple[float, float]],
    high: Sequence[tuple[float, float]],
    wall: "_Wall",
    slot: str,
) -> None:
    """The face between two chains of ``(s, z)`` of a wall, each from left to right."""
    i = j = 0
    while i < len(low) - 1 or j < len(high) - 1:
        advance_low = j == len(high) - 1 or (i < len(low) - 1 and low[i + 1][0] <= high[j + 1][0])
        if advance_low:
            wall.triangle(builder, (low[i], low[i + 1], high[j]), slot)
            i += 1
        else:
            wall.triangle(builder, (low[i], high[j + 1], high[j]), slot)
            j += 1


@dataclass(frozen=True)
class _Wall:
    a: tuple[float, float]
    b: tuple[float, float]
    start: float  # u of the wall's start in the surface coordinates
    offset_v: float
    base: float

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    def point(self, s: float, z: float) -> _Point:
        if s <= 0.0:
            return (*self.a, z)
        if s >= self.length:
            return (*self.b, z)
        t = s / self.length
        return (
            self.a[0] + t * (self.b[0] - self.a[0]),
            self.a[1] + t * (self.b[1] - self.a[1]),
            z,
        )

    def triangle(
        self, builder: _Builder, corners: tuple[tuple[float, float], ...], slot: str
    ) -> None:
        uvs = tuple((self.start + s, self.offset_v + z - self.base) for s, z in corners)
        a, b, c = (self.point(s, z) for s, z in corners)
        builder.triangle(a, b, c, slot, uvs)


def _walls_of(
    geometry: "ExtrudedPolygon", rings: Sequence[FloatArray]
) -> list[tuple[_Wall, list[float], bool]]:
    """Each wall of the normalised rings, with the centres of its doors and whether it is
    blank; edges of the outline are numbered as in ``outer_m``."""
    facade = geometry.facade
    outer = _open_ring(geometry.outer_m)
    n = len(outer)
    reverse = tuple(rings[0][0]) != outer[0] or tuple(rings[0][1]) != outer[1]
    doors: dict[int, list[float]] = {}
    blank: set[int] = set()
    if facade is not None:

        def normal(edge: int) -> int:
            return (n - 2 - edge) % n if reverse else edge

        blank = {normal(e) for e in facade.blank}
        for edge, at in facade.doors:
            length = math.dist(outer[edge], outer[(edge + 1) % n])
            doors.setdefault(normal(edge), []).append(length - at if reverse else at)
    out: list[tuple[_Wall, list[float], bool]] = []
    for k, ring in enumerate(rings):
        points = [(float(x), float(y)) for x, y in ring]
        run = 0.0
        for i, a in enumerate(points):
            b = points[(i + 1) % len(points)]
            wall = _Wall(a, b, float(rings[0][0][0]) + run, float(rings[0][0][1]), geometry.base_m)
            out.append((wall, sorted(doors.get(i, [])) if k == 0 else [], k == 0 and i in blank))
            run += math.dist(a, b)
    return out


def _upright_strip(
    builder: _Builder,
    wall: _Wall,
    left: tuple[float, Sequence[float]],
    right: tuple[float, Sequence[float]],
) -> None:
    """The wall between two upright lines, each ``(s, heights from the bottom up)``."""
    (s0, zl), (s1, zr) = left, right
    i = j = 0
    while i < len(zl) - 1 or j < len(zr) - 1:
        if j == len(zr) - 1 or (i < len(zl) - 1 and zl[i + 1] <= zr[j + 1]):
            wall.triangle(builder, ((s1, zr[j]), (s0, zl[i + 1]), (s0, zl[i])), "walls")
            i += 1
        else:
            wall.triangle(builder, ((s1, zr[j]), (s1, zr[j + 1]), (s0, zl[i])), "walls")
            j += 1


def _face(
    builder: _Builder,
    wall: _Wall,
    openings: Sequence[_Opening],
    heights: tuple[float, float],
    left: Sequence[float],
    right: Sequence[float],
) -> None:
    """One wall up to the eaves. ``left`` and ``right`` are the heights of the corners it
    shares with the walls beside it. Openings lie in a rectangle inset from the wall, so that
    no height of theirs is a corner of the wall's own edges."""
    length = wall.length
    if not openings:
        _upright_strip(builder, wall, (0.0, left), (length, right))
        return
    base, head = heights
    a = min(o.x0 for o in openings) / 2
    b = (max(o.x1 for o in openings) + length) / 2
    c0 = (base + min(o.z0 for o in openings)) / 2
    c1 = (max(o.z1 for o in openings) + head) / 2
    levels = sorted({c0, c1, *(z for o in openings for z in (o.z0, o.z1))})
    _upright_strip(builder, wall, (0.0, left), (a, levels))
    _upright_strip(builder, wall, (b, levels), (length, right))
    _chain_strip(builder, [(0.0, base), (length, base)], [(a, c0), (b, c0)], wall, "walls")
    _chain_strip(builder, [(a, c1), (b, c1)], [(0.0, head), (length, head)], wall, "walls")
    chains = [
        sorted({a, b, *(x for o in openings if o.z0 <= z <= o.z1 for x in (o.x0, o.x1))})
        for z in levels
    ]
    for k, (z0, z1) in enumerate(pairwise(levels)):
        here = sorted((o for o in openings if o.z0 <= z0 and o.z1 >= z1), key=lambda o: o.x0)
        edges = [a, *(x for o in here for x in (o.x0, o.x1)), b]
        for number, (xa, xb) in enumerate(pairwise(edges)):
            slot = "walls"
            if number % 2:
                slot = "doors" if here[number // 2].door else "windows"
            low = [(x, z0) for x in chains[k] if xa <= x <= xb]
            high = [(x, z1) for x in chains[k + 1] if xa <= x <= xb]
            _chain_strip(builder, low, high, wall, slot)


def _openings_of(
    geometry: "ExtrudedPolygon", rings: Sequence[FloatArray]
) -> list[tuple[_Wall, list[_Opening]]]:
    facade = geometry.facade
    base, head = geometry.base_m, _lift(geometry)
    return [
        (
            wall,
            [] if facade is None else _ring_openings(facade, wall.length, doors, blank, base, head),
        )
        for wall, doors, blank in _walls_of(geometry, rings)
    ]


def _walls(builder: _Builder, geometry: "ExtrudedPolygon", rings: Sequence[FloatArray],
           cover: _Cover | None) -> None:  # fmt: skip
    base, head = geometry.base_m, _lift(geometry)
    walls = _openings_of(geometry, rings)
    levels = [sorted({base, head, *(z for o in found for z in (o.z0, o.z1))}) for _, found in walls]
    first = 0
    for ring in rings:
        count = len(ring)
        for i in range(count):
            here = first + i
            wall, found = walls[here]
            left = sorted({*levels[here], *levels[first + (i - 1) % count]})
            right = sorted({*levels[here], *levels[first + (i + 1) % count]})
            # the corners take the heights of both walls, whether or not one has openings
            if found:
                _face(builder, wall, found, (base, head), left, right)
            else:
                _upright_strip(builder, wall, (0.0, left), (wall.length, right))
            if cover is not None:
                _gable_wall(builder, wall, cover, head)
        first += count


def opening_count(geometry: "ExtrudedPolygon") -> tuple[int, int]:
    """``(windows, doors)`` the walls of a building have, and its roof windows as windows."""
    roof_windows = sum(p.type == "roof_window" for p in geometry.roof.parts) if geometry.roof else 0
    if geometry.facade is None:
        return roof_windows, 0
    polygon = make_polygon(geometry.outer_m, geometry.holes_m)
    rings = [polygon.ring(k) for k in range(polygon.rings)]
    found = [o for _, openings in _openings_of(geometry, rings) for o in openings]
    doors = sum(o.door for o in found)
    return len(found) - doors + roof_windows, doors


def asked_openings(geometry: "ExtrudedPolygon") -> int:
    """The windows and doors a facade asks for: an upper bound, cheap to count."""
    return int(_opening_count(geometry))


def triangle_bound(geometry: "ExtrudedPolygon") -> int:
    """An upper bound of the triangles of :func:`building_mesh`, from the numbers of the
    document alone (nothing is built)."""
    facade, roof = geometry.facade, geometry.roof
    total = 0
    for k, ring in enumerate((geometry.outer_m, *geometry.holes_m)):
        points = _open_ring(ring)
        walls: list[tuple[int, int]] = []  # (openings, heights) of each wall
        for edge, (a, b) in enumerate(zip(points, [*points[1:], points[0]], strict=True)):
            openings, heights = 0, 2
            if facade is not None:
                doors = sum(e == edge for e, _ in facade.doors) if k == 0 else 0
                bays = 0
                if facade.window_m is not None and not (k == 0 and edge in facade.blank):
                    bays = max(math.floor((math.dist(a, b) - 2 * _END_M) / facade.spacing_m), 0)
                openings = bays * facade.storeys + doors
                heights += (2 * facade.storeys if bays else 0) + (2 if doors else 0)
            walls.append((openings, heights))
        for i, (openings, heights) in enumerate(walls):
            beside = walls[i - 1][1] + walls[(i + 1) % len(walls)][1] + 2 * heights
            total += beside + (8 * heights + 4 * openings + 12 if openings else 2)
    corners = sum(len(r) for r in (geometry.outer_m, *geometry.holes_m))
    caps = 4 * corners + 8 * len(geometry.holes_m)
    slab = 8 * corners + 100 if _slab(roof) else 0
    parts = 12 * len(roof.parts) if roof else 0
    return total + caps + slab + parts


def _gable_wall(builder: _Builder, wall: _Wall, cover: _Cover, head: float) -> None:
    """What of a wall rises above the eaves, up to the underside of the roof."""
    a, b = cover.frame.local(*wall.a), cover.frame.local(*wall.b)
    cuts = {0.0, 1.0}
    for i, p in enumerate(cover.planes):
        for q in cover.planes[i + 1 :]:
            d, e, f = (x - y for x, y in zip(p, q, strict=True))
            fa, fb = d * a[0] + e * a[1] + f, d * b[0] + e * b[1] + f
            if fa * fb < 0 and abs(fa) > 1e-9 and abs(fb) > 1e-9:
                point = _cross_at(a, b, fa, fb)
                value = p[0] * point[0] + p[1] * point[1] + p[2]
                if value - cover.height(*point) > 1e-7:
                    continue  # the two planes cross above the roof
                cuts.add(math.dist(a, point) / math.dist(a, b))
    top = []
    for t in sorted(cuts):
        u, v = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        z = cover.height(u, v) - THICKNESS_M
        top.append((t * wall.length, max(z, head)))
    if all(z - head < 1e-6 for _, z in top):
        return
    _chain_strip(builder, [(0.0, head), (wall.length, head)], top, wall, "walls")


def _roof_slab(
    builder: _Builder, geometry: "ExtrudedPolygon", cover: _Cover, outline: FloatArray
) -> None:
    frame = cover.frame
    low, high = cover.low, cover.high
    rect = [(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])]

    def at(p: tuple[float, float], down: float = 0.0) -> _Point:
        return (*frame.world(*p), cover.height(*p) - down)

    regions = _regions(cover, rect)
    for piece in regions:
        builder.fan([at(p) for p in piece], "roof")
    # the rectangle's boundary with the corners of every slope on it, in order round it
    edge: dict[tuple[int, float], tuple[float, float]] = {}
    for piece in [rect, *regions]:
        for u, v in piece:
            if abs(v - low[1]) < 1e-7:
                edge[(0, round(u, 6))] = (u, v)
            elif abs(u - high[0]) < 1e-7:
                edge[(1, round(v, 6))] = (u, v)
            elif abs(v - high[1]) < 1e-7:
                edge[(2, -round(u, 6))] = (u, v)
            elif abs(u - low[0]) < 1e-7:
                edge[(3, -round(v, 6))] = (u, v)
    ring = [edge[key] for key in sorted(edge)]
    for p, q in zip(ring, [*ring[1:], ring[0]], strict=True):
        a, b, c, d = at(p, THICKNESS_M), at(q, THICKNESS_M), at(q), at(p)
        builder.triangle(a, b, c, "trim")
        builder.triangle(a, c, d, "trim")
    # the underside outside the outline: the rectangle less the outline, cut at the slopes
    around = make_polygon(
        [frame.world(*p) for p in ring], [[(float(x), float(y)) for x, y in outline]]
    )
    corners = [(float(x), float(y)) for x, y in around.points_m]
    for face in triangulate(around):
        triangle = [frame.local(*corners[i]) for i in face]
        for piece in _regions(cover, triangle):
            builder.fan([at(p, THICKNESS_M) for p in reversed(piece)], "trim")


def _box(
    builder: _Builder,
    low: Sequence[_Point],
    high: Sequence[_Point],
    top_slot: str,
    side_slot: str,
) -> None:
    """A closed solid between two quadrilaterals, counter-clockwise seen from above."""
    builder.fan(list(high), top_slot)
    builder.fan(list(reversed(low)), side_slot)
    for i in range(4):
        j = (i + 1) % 4
        builder.triangle(low[i], low[j], high[j], side_slot)
        builder.triangle(low[i], high[j], high[i], side_slot)


def _parts(builder: _Builder, geometry: "ExtrudedPolygon", cover: _Cover | None) -> None:
    roof = geometry.roof
    if roof is None:
        return
    frame = frame_of(_open_ring(geometry.outer_m), roof.ridge_deg)
    for part in roof.parts:
        under, height = _under(geometry, frame, cover, part)
        xy = [frame.world(*p) for p in _part_rect(frame, part)]
        if part.type == "chimney":
            bottom, top = min(under) - THICKNESS_M / 2, max(under) + part.height_m
            _box(
                builder,
                [(*p, bottom) for p in xy],
                [(*p, top) for p in xy],
                "chimneys",
                "chimneys",
            )
        else:
            _box(
                builder,
                [(*p, z - _PANE_DOWN_M) for p, z in zip(xy, height, strict=True)],
                [(*p, z + _PANE_UP_M) for p, z in zip(xy, height, strict=True)],
                "windows",
                "trim",
            )


def building_mesh(geometry: "ExtrudedPolygon") -> BuildingMesh:
    """The closed mesh of a building in its own frame, metres.

    Raises:
        PolygonError: an outline that makes no solid.
    """
    polygon = make_polygon(geometry.outer_m, geometry.holes_m)
    rings = [polygon.ring(k) for k in range(polygon.rings)]
    builder = _Builder(slot_names(geometry))
    cover = _cover(geometry) if _slab(geometry.roof) else None
    _walls(builder, geometry, rings, cover)
    cap = triangulate(polygon)
    corners = [(float(x), float(y)) for x, y in polygon.points_m]
    for face in cap:
        builder.fan([(corners[i][0], corners[i][1], geometry.base_m) for i in face[::-1]], "walls")
    if cover is None:
        for face in cap:
            builder.fan([(corners[i][0], corners[i][1], geometry.top_m) for i in face], "roof")
    else:
        _roof_slab(builder, geometry, cover, rings[0])
    _parts(builder, geometry, cover)
    return BuildingMesh(
        np.array(builder.points, np.float64),
        np.array(builder.faces, np.int64),
        np.array(builder.slot, np.int64),
        np.array(builder.uvs, np.float64),
        builder.slots,
    )


def extent_of(
    geometry: "ExtrudedPolygon",
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """``(lowest, highest)`` corner of the box along the axes that just holds the mesh, in the
    object's frame, metres: overhangs, ridge and chimneys included."""
    points = [(float(x), float(y)) for x, y in _open_ring(geometry.outer_m)]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    top = geometry.top_m
    roof = geometry.roof
    cover = None
    if roof is not None and _slab(roof):
        cover = _cover(geometry)
        rect = [
            (cover.low[0], cover.low[1]),
            (cover.high[0], cover.low[1]),
            (cover.high[0], cover.high[1]),
            (cover.low[0], cover.high[1]),
        ]
        corners = [cover.frame.world(*p) for p in rect]
        xs += [p[0] for p in corners]
        ys += [p[1] for p in corners]
        top = max(cover.height(*p) for piece in _regions(cover, rect) for p in piece)
    if roof is not None:
        frame = frame_of(_open_ring(geometry.outer_m), roof.ridge_deg)
        for part in roof.parts:
            under, at_corners = _under(geometry, frame, cover, part)
            top = max(
                top,
                max(under) + part.height_m
                if part.type == "chimney"
                else max(at_corners) + _PANE_UP_M,
            )
    return (min(xs), min(ys), geometry.base_m), (max(xs), max(ys), float(top))


def _part_rect(frame: _Frame, part: Any) -> list[tuple[float, float]]:
    u, v = frame.local(*part.at_m)
    a, b = part.size_m[0] / 2, part.size_m[1] / 2
    return [(u - a, v - b), (u + a, v - b), (u + a, v + b), (u - a, v + b)]


def _under(
    geometry: "ExtrudedPolygon", frame: _Frame, cover: _Cover | None, part: Any
) -> tuple[list[float], list[float]]:
    """The roof's heights under a part: at every corner of the slopes under it, and at its
    own four corners."""
    rect = _part_rect(frame, part)
    if cover is None:
        return [geometry.top_m], [geometry.top_m] * 4
    under = [cover.height(*p) for piece in _regions(cover, rect) for p in piece]
    return under, [cover.height(*p) for p in rect]


def highest_m(geometry: Any) -> float:
    """The top of the solid above the object's origin, metres."""
    if geometry.roof is None:
        return float(geometry.top_m)
    return extent_of(geometry)[1][2]
