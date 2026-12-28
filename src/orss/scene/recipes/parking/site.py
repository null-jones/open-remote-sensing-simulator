"""A car park as plain data, and the placing of bays along its aisles.

A :class:`Site` is everything seen from above: the paved outline, the aisles (middle lines with
width and direction), the bays, planted islands, buildings and the roads out. The layout types
(:mod:`~orss.scene.recipes.parking.types`) and a caller with mapped outlines and aisles (the
OpenStreetMap builder) make bays with the same two functions, :func:`fill` and
:func:`propose_aisles`.

Sizes (metres). ``uk``: bays 2.4 x 4.8 and parallel 2.0 x 6.0 (Surrey County Council, Healthy
Streets 10.4), accessible 2.8 with a 1.2 shared strip (chosen: Surrey asks at least 2.7 x 6.6);
aisle 6.0 two-way, one-way 4.2 at 60 and 3.6 at 45 degrees (Nottinghamshire parking guidance,
seen only as a search summary).
``nl``: bays 2.5 x 5.13, parallel 2.0 x 6.0, accessible 3.5; aisle 6.0 square, 4.0 angled (ASVV
2021 as quoted in lokaleregelgeving.overheid.nl/CVDR740425/2). ``us``: bays 2.74 x 5.49, ADA
access strip 1.52, one-way aisle 3.96 / 5.49 / 7.32 at 45 / 60 / 90 degrees (town codes such as
Forest Lake MN, seen only as search summaries). The keep-left side of ``uk`` is used on roads.
Real sites differ from the minimum: the types draw bay sizes and aisle widths around these.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from orss.scene.recipes.parking.geometry import (
    PLACED_M,
    Occupied,
    Point,
    Polygon,
    add,
    left_of,
    segment_box,
    simplified,
    unit,
    within,
)

Kind = Literal["car", "accessible", "parallel"]
Planting = Literal["grass", "tree", "shrubs", "hedge"]


@dataclass(frozen=True)
class Dims:
    """The sizes of one standard. ``one_way_m`` is by bay angle in degrees."""

    bay_width_m: float
    bay_depth_m: float
    two_way_m: float
    one_way_m: tuple[tuple[int, float], ...]
    parallel_m: tuple[float, float]
    """Length along the road and width of a parallel bay."""
    accessible_width_m: float
    hatch_m: float
    keeps_left: bool

    def one_way(self, angle: int) -> float:
        return dict(self.one_way_m)[angle]


DIMS: dict[str, Dims] = {
    "uk": Dims(2.4, 4.8, 6.0, ((45, 3.6), (60, 4.2), (90, 6.0)), (6.0, 2.0), 2.8, 1.2, True),
    "nl": Dims(2.5, 5.13, 6.0, ((45, 4.0), (60, 4.0), (90, 6.0)), (6.0, 2.0), 3.5, 0.0, False),
    "us": Dims(
        2.74, 5.49, 7.3, ((45, 3.96), (60, 5.49), (90, 7.32)), (6.7, 2.44), 2.74, 1.52, False
    ),
}


@dataclass(frozen=True)
class Aisle:
    """A straight driving lane from ``a`` to ``b``; traffic goes that way if ``one_way``."""

    a: Point
    b: Point
    width_m: float
    one_way: bool = False


@dataclass(frozen=True)
class Run:
    """A row of bays to be placed along one side of an aisle, between ``s0`` and ``s1`` metres
    from its start. ``side`` is +1 for the left of the direction ``a`` to ``b``, -1 for the
    right. ``angle`` is 90, 60, 45 (leaning the way of travel) or 0 (parallel)."""

    aisle: int
    side: int
    s0: float
    s1: float
    angle: int = 90
    depth_m: float | None = None
    """This row's bay length, where it differs from the others'."""


@dataclass(frozen=True)
class Bay:
    """``polygon``: the open end first (two points), then the far end, going round.

    ``axis_deg`` is the direction of the bay's length, from its open end inwards (along the
    road for a parallel bay); a car parked nose in heads that way. ``length_m`` and ``width_m``
    are the rectangle about the centre that a car has to fit in. ``run`` numbers the row.
    """

    polygon: Polygon
    axis_deg: float
    length_m: float
    width_m: float
    kind: Kind
    aisle: int
    run: int

    @property
    def centre(self) -> Point:
        p = self.polygon
        return ((p[0][0] + p[2][0]) / 2, (p[0][1] + p[2][1]) / 2)


@dataclass(frozen=True)
class Island:
    polygon: Polygon
    planting: Planting


@dataclass(frozen=True)
class Zone:
    """A section of a large lot and how it differs from the rest: how full it is (a weight on
    its bays), its paint (a factor on the share left) and its surface."""

    polygon: Polygon
    occupancy: float
    paint: float
    surface: Literal["new", "old", "as the rest"]


@dataclass(frozen=True)
class Site:
    standard: str
    outline: Polygon
    aisles: tuple[Aisle, ...]
    bays: tuple[Bay, ...]
    islands: tuple[Island, ...]
    hatches: tuple[Polygon, ...]
    buildings: tuple[Polygon, ...]
    roads: tuple[Aisle, ...]
    """The access roads, from an aisle to the edge of the scene."""
    door: Point
    """Where people walk to: the building's entrance, else the way in."""
    extent: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """``(west, south, east, north)`` of the scene; the roads end on it."""
    street: Aisle | None = None
    """The road the car park belongs to, from edge to edge of the scene."""
    drives: tuple[Polygon, ...] = ()
    paths: tuple[Polygon, ...] = ()
    """Paved footpaths from the lot to a building's door."""
    walkways: tuple[Polygon, ...] = ()
    """Paved strips on the lot, between rows."""
    shelters: tuple[Polygon, ...] = ()
    """Trolley shelters, each in the place of a bay."""
    chargers: tuple[Point, ...] = ()
    """Charging posts for cars, beyond the far end of a bay."""
    marked: tuple[Polygon, ...] = ()
    """Bays near the door marked in yellow, for parents with children."""
    crossings: tuple[Polygon, ...] = ()
    """The stripes of the pedestrian crossings."""
    zones: tuple[Zone, ...] = ()
    bay_zones: tuple[int, ...] = ()
    """The zone of each bay, -1 for none; empty for a site without zones."""


def _past_the_door(aisles: Sequence[Aisle], runs: Sequence[Run], door: Point) -> list[Run]:
    """Runs cut in two where they pass the door, so that each side starts beside it."""
    out = []
    for run in runs:
        aisle = aisles[run.aisle]
        t = unit(aisle.a, aisle.b)
        at = (door[0] - aisle.a[0]) * t[0] + (door[1] - aisle.a[1]) * t[1]
        if run.s0 + 6.0 < at < run.s1 - 6.0:
            out += [replace(run, s1=at), replace(run, s0=at)]
        else:
            out.append(run)
    return out


def _bay_at(aisle: Aisle, run: Run, s: float, width: float, depth: float) -> tuple[Polygon, float]:
    """``(polygon, axis in degrees)`` of the bay whose open edge starts ``s`` metres along the
    aisle. ``depth`` is its length (along the road for a parallel bay)."""
    t = unit(aisle.a, aisle.b)
    n = left_of(t)
    n = (n[0] * run.side, n[1] * run.side)
    start = add(add(aisle.a, t, s), n, aisle.width_m / 2)
    if run.angle == 0:
        end = add(start, t, depth)
        polygon = (start, end, add(end, n, width), add(start, n, width))
        return polygon, math.degrees(math.atan2(t[1], t[0])) % 360.0
    theta = math.radians(run.angle)
    sin, cos = math.sin(theta), math.cos(theta)
    u = (cos * t[0] + sin * n[0], cos * t[1] + sin * n[1])
    end = add(start, t, width / sin)
    line = depth + width * cos / sin  # so that a depth x width rectangle fits between the ends
    polygon = (start, end, add(end, u, line), add(start, u, line))
    return polygon, math.degrees(math.atan2(u[1], u[0])) % 360.0


def lanes(aisles: Sequence[Aisle]) -> list[Polygon]:
    """What driving needs: each aisle's rectangle, half a width longer where it meets the end
    of another, so that a bend stays open."""
    out = []
    for number, aisle in enumerate(aisles):
        t = unit(aisle.a, aisle.b)
        ends = []
        for end, sign in ((aisle.a, -1.0), (aisle.b, 1.0)):
            joins = any(
                i != number and min(math.dist(end, other.a), math.dist(end, other.b)) < 0.01
                for i, other in enumerate(aisles)
            )
            ends.append(add(end, t, sign * aisle.width_m / 2) if joins else end)
        out.append(segment_box(ends[0], ends[1], aisle.width_m))
    return out


@dataclass(frozen=True)
class Filled:
    bays: tuple[Bay, ...]
    hatches: tuple[Polygon, ...]


def fill(
    outline: Polygon,
    aisles: Sequence[Aisle],
    runs: Sequence[Run],
    dims: Dims,
    door: Point,
    *,
    accessible: int = 0,
    keep_clear: Sequence[Polygon] = (),
    bay_width_m: float | None = None,
    bay_depth_m: float | None = None,
) -> Filled:
    """Bays along each run that lie inside ``outline`` and on nothing: no aisle, no earlier bay,
    no polygon of ``keep_clear``. A run is filled from its end nearer the ``door``; runs nearer
    the door are filled first and take the ``accessible`` bays (never parallel ones)."""
    width = dims.bay_width_m if bay_width_m is None else bay_width_m
    depth = dims.bay_depth_m if bay_depth_m is None else bay_depth_m
    taken = Occupied(PLACED_M)
    for polygon in (*lanes(aisles), *keep_clear):
        taken.add(polygon)

    def near_end(run: Run) -> tuple[float, bool]:
        aisle = aisles[run.aisle]
        t = unit(aisle.a, aisle.b)
        first, last = (math.dist(add(aisle.a, t, s), door) for s in (run.s0, run.s1))
        return min(first, last), last < first

    def free(polygon: Polygon) -> bool:
        return within(polygon, outline, PLACED_M) and not taken.hits(polygon)

    bays: list[Bay] = []
    hatches: list[Polygon] = []
    wanted = accessible
    runs = _past_the_door(aisles, runs, door)
    for number in sorted(range(len(runs)), key=lambda i: (near_end(runs[i])[0], i)):
        run = runs[number]
        aisle = aisles[run.aisle]
        backwards = near_end(run)[1]
        parallel = run.angle == 0
        sin = 1.0 if parallel else math.sin(math.radians(run.angle))
        cursor = run.s1 if backwards else run.s0
        given = 0
        while True:
            kind: Kind = "parallel" if parallel else "car"
            w, d = width, depth if run.depth_m is None else run.depth_m
            if parallel:
                d, w = dims.parallel_m
            elif wanted:
                kind = "accessible"
                if run.angle == 90:  # angled ones keep the row's depth: the strip makes room
                    w = max(width, dims.accessible_width_m)
            step = d if parallel else w / sin
            s = cursor - step if backwards else cursor
            if s < run.s0 - 1e-6 or s + step > run.s1 + 1e-6:
                break
            polygon, axis = _bay_at(aisle, run, s, w, d)
            if not free(polygon):
                cursor += -0.25 if backwards else 0.25  # past what is in the way
                continue
            bays.append(Bay(polygon, axis, d, w, kind, run.aisle, number))
            taken.add(polygon)
            cursor = s if backwards else s + step
            if kind == "accessible":
                wanted -= 1
                given += 1
                hatch = dims.hatch_m if run.angle == 90 else max(dims.hatch_m, 1.0)
                if given % 2 == 1 and hatch:  # each pair shares a strip
                    size = hatch / sin
                    h = cursor - size if backwards else cursor
                    strip = _bay_at(aisle, run, h, hatch, d)[0]
                    if free(strip):
                        hatches.append(strip)
                        taken.add(strip)
                        cursor = h if backwards else h + size
    return Filled(tuple(bays), tuple(hatches))


def propose_aisles(
    outline: Polygon, dims: Dims, one_way: bool = False
) -> tuple[list[Aisle], list[Run]]:
    """Aisles and rows for an outline that has none mapped: rows along the outline's longest
    side, an aisle for every two rows. Fill the outline with the result by :func:`fill`."""
    edges = [(outline[i], outline[(i + 1) % len(outline)]) for i in range(len(outline))]
    t = unit(*max(edges, key=lambda e: math.dist(*e)))
    n = left_of(t)
    along = [p[0] * t[0] + p[1] * t[1] for p in outline]
    across = [p[0] * n[0] + p[1] * n[1] for p in outline]
    width = dims.two_way_m
    module = 2 * dims.bay_depth_m + width
    deep = max(across) - min(across)
    count = max(1, math.floor(deep / module))
    spare = max(deep - count * module, 0.0)
    aisles, runs = [], []
    for k in range(count):
        v = min(across) + spare / 2 + k * module + module / 2
        ends = [(u * t[0] + v * n[0], u * t[1] + v * n[1]) for u in (min(along), max(along))]
        aisles.append(Aisle(ends[0], ends[1], width, one_way))
        runs += [Run(k, side, 0.0, max(along) - min(along)) for side in (1, -1)]
    return aisles, runs


def moved(site: Site, dx: float, dy: float) -> Site:
    """The site shifted, coordinates rounded to 1 mm."""

    def p(q: Point) -> Point:
        return (round(q[0] + dx, 3) + 0.0, round(q[1] + dy, 3) + 0.0)

    def poly(q: Polygon) -> Polygon:
        return simplified(tuple(p(x) for x in q))

    def aisle(q: Aisle) -> Aisle:
        return replace(q, a=p(q.a), b=p(q.b), width_m=round(q.width_m, 3))

    x0, y0, x1, y1 = site.extent
    return Site(
        site.standard,
        poly(site.outline),
        tuple(aisle(a) for a in site.aisles),
        tuple(replace(b, polygon=poly(b.polygon)) for b in site.bays),
        tuple(replace(i, polygon=poly(i.polygon)) for i in site.islands),
        tuple(poly(h) for h in site.hatches),
        tuple(poly(b) for b in site.buildings),
        tuple(aisle(r) for r in site.roads),
        p(site.door),
        (*p((x0, y0)), *p((x1, y1))),
        None if site.street is None else aisle(site.street),
        tuple(poly(d) for d in site.drives),
        tuple(poly(q) for q in site.paths),
        **_more(site, p, poly),
    )


def _more(
    site: Site, point: Callable[[Point], Point], polygon: Callable[[Polygon], Polygon]
) -> dict[str, Any]:
    """The fields of a large lot, moved by ``point`` and ``polygon``."""
    return {
        "walkways": tuple(polygon(q) for q in site.walkways),
        "shelters": tuple(polygon(q) for q in site.shelters),
        "chargers": tuple(point(q) for q in site.chargers),
        "marked": tuple(polygon(q) for q in site.marked),
        "crossings": tuple(polygon(q) for q in site.crossings),
        "zones": tuple(replace(z, polygon=polygon(z.polygon)) for z in site.zones),
        "bay_zones": site.bay_zones,
    }


def turned(site: Site, degrees: float) -> Site:
    """The site turned ``degrees`` anticlockwise about the origin (``extent`` is not turned:
    set it afterwards)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))

    def p(q: Point) -> Point:
        return (c * q[0] - s * q[1], s * q[0] + c * q[1])

    def poly(q: Polygon) -> Polygon:
        return tuple(p(x) for x in q)

    def aisle(q: Aisle) -> Aisle:
        return replace(q, a=p(q.a), b=p(q.b))

    return Site(
        site.standard,
        poly(site.outline),
        tuple(aisle(a) for a in site.aisles),
        tuple(
            replace(b, polygon=poly(b.polygon), axis_deg=(b.axis_deg + degrees) % 360.0)
            for b in site.bays
        ),
        tuple(replace(i, polygon=poly(i.polygon)) for i in site.islands),
        tuple(poly(h) for h in site.hatches),
        tuple(poly(b) for b in site.buildings),
        tuple(aisle(r) for r in site.roads),
        p(site.door),
        site.extent,
        None if site.street is None else aisle(site.street),
        tuple(poly(d) for d in site.drives),
        tuple(poly(q) for q in site.paths),
        **_more(site, p, poly),
    )


def centred(site: Site) -> Site:
    """With the site's extent about the origin, so that a camera over the scene's origin sees
    all of it."""
    x0, y0, x1, y1 = site.extent
    return moved(site, -(x0 + x1) / 2, -(y0 + y1) / 2)
