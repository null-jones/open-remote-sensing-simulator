"""From a layout type, a number of bays and a seed to a :class:`~.site.Site`."""

import itertools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes._common import stream
from orss.scene.recipes._parking import accessible_bays
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Point,
    Polygon,
    add,
    bounds,
    contains_point,
    left_of,
    overlaps,
    segment_box,
    shrunk,
    unit,
    within,
)
from orss.scene.recipes.parking.site import (
    DIMS,
    Aisle,
    Bay,
    Island,
    Planting,
    Site,
    _more,
    centred,
    fill,
    lanes,
    turned,
)
from orss.scene.recipes.parking.types import TYPES, Draws, Plan, _chamfer

EDGE_M = 8.0
"""How far the scene reaches past the site; the access roads end there."""


def choose(bays: int, seed: int) -> str:
    """The type ``any`` draws: by the weights of ``TYPES``, among those that take ``bays``."""
    fits = {n: t.weight for n, t in TYPES.items() if t.least <= bays <= t.most}
    drawn = float(stream(seed, "layout_type").random()) * sum(fits.values())
    for name, weight in fits.items():
        drawn -= weight
        if drawn < 0:
            return name
    return list(fits)[-1]


STREET_SIDE_M = 2.0
"""The pavement along the street (chosen)."""


_FAR_M = 2000.0
"""Longer than any scene: how far a road and the street run before they are cut to it."""


def _chamfer_free(outline: Polygon, corner: int, cut: float, aisles: list[Aisle]) -> Polygon:
    """``outline`` (a rectangle from its south west corner) with a corner cut, no nearer to an
    aisle than the bays of a row reach."""
    return _chamfer(outline, [corner], 0, cut, [segment_box(a.a, a.b, a.width_m + 11.0)
                                                for a in aisles])  # fmt: skip


def _street(plan: Any, width_m: float, gap_m: float) -> tuple[Point, Point]:
    """A point of the street and the direction to it: straight out of the first way in, past
    everything."""
    start, way, _, _ = plan.roads[0]
    points = [*plan.outline, *(p for b in plan.buildings for p in b)]
    far = max((p[0] - start[0]) * way[0] + (p[1] - start[1]) * way[1] for p in points)
    return add(start, way, far + width_m / 2 + gap_m), way


def _ray(start: Point, way: Point, width: float, flow: int) -> Aisle:
    """A road not yet cut to the scene; a one-way road runs ``a`` to ``b``."""
    far = add(start, way, _FAR_M)
    return Aisle(far, start, width, True) if flow < 0 else Aisle(start, far, width, flow != 0)


def _clipped(p: Point, t: Point, extent: tuple[float, float, float, float]) -> tuple[Point, Point]:
    """The line through ``p`` along ``t``, from edge to edge of ``extent``."""
    low, high = -math.inf, math.inf
    for axis in (0, 1):
        if abs(t[axis]) > 1e-9:
            a = (extent[axis] - p[axis]) / t[axis]
            b = (extent[axis + 2] - p[axis]) / t[axis]
            low, high = max(low, min(a, b)), min(high, max(a, b))
    return add(p, t, low), add(p, t, high)


def _foot(p: Point, line: Aisle) -> Point:
    """The point of the line through ``line`` nearest ``p``."""
    t = unit(line.a, line.b)
    return add(line.a, t, (p[0] - line.a[0]) * t[0] + (p[1] - line.a[1]) * t[1])


def _cut(site: Site, flows: list[int], edge_m: float = EDGE_M) -> Site:
    """The scene's edge round the site, and the roads and street cut to it: a road heading for
    the street ends on it, any other at the edge."""
    edge_m = max(edge_m, EDGE_M)
    points = [*site.outline, *(p for q in (*site.buildings, *site.drives) for p in q)]
    street = site.street
    if street is not None:
        half = street.width_m / 2 + STREET_SIDE_M
        side = left_of(unit(street.a, street.b))
        points += [add(_foot(p, street), side, s) for p in list(points) for s in (-half, half)]
    x0, y0, x1, y1 = bounds(points)
    extent = (x0 - edge_m, y0 - edge_m, x1 + edge_m, y1 + edge_m)
    roads = []
    for road, flow in zip(site.roads, flows, strict=True):
        start, far = (road.b, road.a) if flow < 0 else (road.a, road.b)
        way = unit(start, far)
        reach = []
        if street is not None:
            to_street = (_foot(start, street)[0] - start[0], _foot(start, street)[1] - start[1])
            length = math.hypot(*to_street)
            if (to_street[0] * way[0] + to_street[1] * way[1]) > 0.99 * length:
                reach = [length]
        if not reach:
            for axis in (0, 1):
                if abs(way[axis]) > 1e-9:
                    edge = extent[axis + 2] if way[axis] > 0 else extent[axis]
                    reach.append((edge - start[axis]) / way[axis])
        end = add(start, way, min(reach))
        a, z = (end, start) if flow < 0 else (start, end)
        roads.append(replace(road, a=a, b=z))
    if street is not None:
        street = Aisle(
            *_clipped(street.a, unit(street.a, street.b), extent), street.width_m, street.one_way
        )
    return replace(site, roads=tuple(roads), street=street, extent=extent)


_TURN_M = 3.6
"""The length of a turning place: a bay space and a half, left free (chosen)."""
_DEAD_END_M = 30.0
"""Our rule, not a code's: a two-way aisle that runs further than this past its last junction
gets a turning place at its end."""


def _turning_places(
    aisles: list[Aisle], rays: list[Aisle], outline: Polygon, depth_m: float
) -> list[Polygon]:
    """Bay spaces kept free on both sides of the dead end of each long two-way aisle."""
    boxes = lanes(aisles)
    starts = [p for r in rays for p in (r.a, r.b)]
    out: list[Polygon] = []
    for number, aisle in enumerate(aisles):
        if aisle.one_way:
            continue
        length = math.dist(aisle.a, aisle.b)
        t = unit(aisle.a, aisle.b)
        joined = [
            i * 0.5
            for i in range(int(length / 0.5) + 2)
            for q in (add(aisle.a, t, min(i * 0.5, length)),)
            if any(math.dist(q, p) <= aisle.width_m / 2 + 0.1 for p in starts)
            or any(contains_point(box, q) for j, box in enumerate(boxes) if j != number)
        ]
        ends = []
        # measured to the near edge of the joining aisle, up to half its width short of the
        # junction itself
        reach = _DEAD_END_M - 4.0
        if not joined or min(joined) > reach:
            ends.append(0.0)
        if not joined or length - max(joined) > reach:
            ends.append(length - _TURN_M)
        n = left_of(t)
        for s, side in itertools.product(ends, (1.0, -1.0)):
            a = add(add(aisle.a, t, s), n, side * aisle.width_m / 2)
            b = add(a, t, _TURN_M)
            place = (a, b, add(b, n, side * depth_m), add(a, n, side * depth_m))
            if within(place, outline, 0.05):
                out.append(place if side > 0 else place[::-1])
    return out


def _footpaths(buildings: list[Polygon], outline: Polygon) -> list[Polygon]:
    """From the wall of each building nearest the lot, the shortest way to the paving."""

    def nearest(p: Point) -> Point:
        found = []
        for a, b in itertools.pairwise((*outline, outline[0])):
            t = unit(a, b)
            s = min(max((p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1], 0.0), math.dist(a, b))
            found.append(add(a, t, s))
        return min(found, key=lambda q: math.dist(p, q))

    out = []
    for building in buildings:
        middles = [
            ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            for p, q in itertools.pairwise((*building, building[0]))
        ]
        door = min(middles, key=lambda m: math.dist(m, nearest(m)))
        end = nearest(door)
        if math.dist(door, end) > 0.3:
            out.append(segment_box(door, add(end, unit(door, end), 0.3), 2.0))
    return out


def pieces(
    p: Point, q: Point, blocked: list[Polygon], step_m: float = 0.5
) -> list[tuple[Point, Point]]:
    """What is left of the segment without the ``blocked`` polygons, to about ``step_m``."""
    length = math.dist(p, q)
    n = max(1, int(length / step_m))
    t = ((q[0] - p[0]) / length, (q[1] - p[1]) / length)
    out: list[tuple[Point, Point]] = []
    start = None
    for i in range(n + 1):
        here = add(p, t, length * i / n)
        free = not any(contains_point(polygon, here) for polygon in blocked)
        if free and start is None:
            start = here
        if start is not None and (not free or i == n):
            end = here if free else add(p, t, length * (i - 1) / n)
            if math.dist(start, end) > step_m:
                out.append((start, end))
            start = None
    return out


def _edge_planting(seed: int, outline: Polygon, blocked: list[Polygon]) -> list[Island]:
    """Hedges, or strips with trees, along some sides of the lot, outside it."""
    rng = stream(seed, "layout_edges")
    sides = {}
    for side in ("north", "east", "south", "west"):
        if rng.random() < 0.55:
            hedge = rng.random() < 0.6
            width = float(rng.uniform(0.7, 1.2) if hedge else rng.uniform(2.0, 3.2))
            sides[side] = ("hedge" if hedge else "tree", width)
    out: list[Island] = []
    for i, p in enumerate(outline):
        q = outline[(i + 1) % len(outline)]
        length = math.dist(p, q)
        if length < 6.0:
            continue
        t = unit(p, q)
        n = (t[1], -t[0])  # outward: the outline runs anticlockwise
        side = ("east" if n[0] > 0 else "west") if abs(n[0]) > abs(n[1]) else (
            "north" if n[1] > 0 else "south"
        )  # fmt: skip
        if side not in sides:
            continue
        planting, width = sides[side]
        a, b = add(add(p, t, 1.0), n, 0.3 + width / 2), add(add(q, t, -1.0), n, 0.3 + width / 2)
        for start, end in pieces(a, b, blocked):
            if math.dist(start, end) > 3.0:
                out.append(Island(segment_box(start, end, width), planting))  # type: ignore[arg-type]
    return out


def _wedges(plan: Plan, bays: tuple[Bay, ...]) -> list[Island]:
    """The bare triangles at the ends of angled rows, planted."""
    if plan.row_ends is None:
        return []
    rows: dict[tuple[int, bool], list[Bay]] = {}
    for bay in bays:  # a row is one side of one aisle, however many runs filled it
        aisle = plan.aisles[bay.aisle]
        rows.setdefault((bay.aisle, bay.centre[1] > aisle.a[1]), []).append(bay)
    out = []
    for found in rows.values():
        for x, sign in ((plan.row_ends[0], 1.0), (plan.row_ends[1], -1.0)):
            end = min(found, key=lambda b: sign * b.centre[0])
            near = min(end.polygon[:2], key=lambda v: sign * v[0])  # on the aisle
            far = min(end.polygon[2:], key=lambda v: sign * v[0])
            gap = min(sign * (near[0] - x), sign * (far[0] - x))
            if max(sign * (near[0] - x), sign * (far[0] - x)) > 1.0 and gap >= 0.2:
                quad = (
                    (x, near[1]),
                    (near[0] - sign * 0.1, near[1]),
                    (far[0] - sign * 0.1, far[1]),
                    (x, far[1]),
                )
                out.append(
                    Island(quad if (sign > 0) == (far[1] > near[1]) else quad[::-1], "grass")
                )
    return out


def _tidy(plan: Plan, ways: list[Polygon], paved: list[Polygon]) -> None:
    """Drop what a type drew where it may not be: an island off the lot, in an aisle or a road,
    or on another; a building on the lot or a road."""
    taken = Occupied()
    for polygon in (*lanes(plan.aisles), *ways, *paved):
        taken.add(polygon)
    islands = []
    for island in plan.islands:
        if within(island.polygon, plan.outline) and not taken.hits(island.polygon):
            islands.append(island)
            taken.add(island.polygon)
    plan.islands = islands
    plan.buildings = [
        b
        for b in plan.buildings
        if not any(overlaps(b, w) for w in ways) and not _on_lot(b, plan.outline)
    ]


def _on_lot(polygon: Polygon, outline: Polygon) -> bool:
    small = shrunk(polygon, 0.05)
    return any(contains_point(outline, p) for p in small) or any(
        contains_point(small, p) for p in outline
    )


_OFFSET_M = 0.2
"""Ends this much out of line still make one island."""
_SOIL: tuple[Planting, ...] = ("tree", "shrubs", "grass")
"""Plantings that merge, the one that wins first."""


def _signed_area(polygon: Polygon) -> float:
    pairs = itertools.pairwise((*polygon, polygon[0]))
    return sum(p[0] * q[1] - q[0] * p[1] for p, q in pairs) / 2


def _joined(a: Polygon, b: Polygon, gap_m: float, taken: Occupied) -> Polygon | None:
    """One four-cornered shape for two that lie side by side, their facing edges less than
    ``gap_m`` apart and nothing ``taken`` between, else None."""
    if len(a) != 4 or len(b) != 4:
        return None
    if _signed_area(a) < 0:
        a = a[::-1]
    if _signed_area(b) < 0:
        b = b[::-1]
    for i, j in itertools.product(range(4), range(4)):
        p, q = a[i], a[(i + 1) % 4]
        if math.dist(p, b[(j + 1) % 4]) < gap_m and math.dist(q, b[j]) < gap_m:
            whole = (a[(i + 2) % 4], a[(i + 3) % 4], b[(j + 2) % 4], b[(j + 3) % 4])
            gap = _signed_area(whole) - _signed_area(a) - _signed_area(b)
            if (
                -0.5 <= gap <= gap_m * math.dist(p, q)
                and within(a, whole, _OFFSET_M)
                and within(b, whole, _OFFSET_M)
                and not taken.hits(whole)
            ):
                return whole
    return None


def _merged(islands: list[Island], gap_m: float, kept_clear: list[Polygon]) -> list[Island]:
    """Neighbouring islands as one: a gap narrower than ``gap_m`` (a bay) is good for nothing."""
    taken = Occupied()
    for polygon in kept_clear:
        taken.add(polygon)
    out = list(islands)
    found = True
    while found:
        found = False
        for i, j in itertools.combinations(range(len(out)), 2):
            a, b = out[i], out[j]
            if a.planting not in _SOIL or b.planting not in _SOIL:
                continue
            whole = _joined(a.polygon, b.polygon, gap_m, taken)
            if whole is not None:
                out[i] = Island(whole, min(a.planting, b.planting, key=_SOIL.index))
                del out[j]
                found = True
                break
    return out


Found = tuple[Plan, tuple[Bay, ...], tuple[Polygon, ...]]


def _grown(at: Callable[[float], Found], target: int, spare: int, what: str) -> Found:
    """The smallest size found whose plan holds ``target`` bays, or one with at most ``spare``
    more. The number of bays grows about in step with the size, so the next size tried is read
    off the line through the last two."""
    low, low_count = 0.0, 0
    best: Found | None = None
    high, high_count = 0.0, 0
    k = 30.0
    for _ in range(24):
        tried = at(k)
        count = len(tried[1])
        if count >= target:
            best, high, high_count = tried, k, count
            if count <= target + spare:
                return tried
        else:
            low, low_count = k, count
        if best is None:
            k = min(k * min(3.0, max(1.2, (target + 1) / max(count, 1))), 4000.0)
            continue
        if high - low <= 1.0:
            break
        share = (target + spare / 2 - low_count) / max(high_count - low_count, 1)
        k = low + (high - low) * min(0.85, max(0.15, share))
    if best is None:  # a shape that stops growing: a bug, not a user's error
        raise AssertionError(f"{what}: cannot hold {target} bays")
    return best


def make_site(
    layout: str, bays: int, standard: str, seed: int, heading_deg: float | None = None
) -> Site:
    """A site of exactly ``bays`` bays of one layout type, or of a drawn one for ``any``,
    turned ``heading_deg`` anticlockwise (drawn from the seed if ``None``).

    The rows are lengthened until the bays fit, with a few more that are then lost to a tree
    pit or a bin; what is over beyond that is planted at the ends furthest from the door.

    Raises:
        InvalidRecipeParameterError: ``bays`` is outside what the type takes.
    """
    if layout == "any":
        layout = choose(bays, seed)
    kind = TYPES[layout]
    if not kind.least <= bays <= kind.most:
        raise InvalidRecipeParameterError(
            "bays", f"the {layout!r} layout takes {kind.least} to {kind.most} bays"
        )
    dims = DIMS[standard]
    rng = stream(seed, "layout_lost")
    lost = int(rng.integers(0, 2 + min(1, bays // 50)))
    wanted = accessible_bays(bays)
    target = bays + lost
    gap = float(stream(seed, "layout_street").uniform(4.0, 10.0))
    street_m = round(float(stream(seed, "layout_street_width").uniform(5.5, 7.0)), 2)

    def at(k: float) -> tuple[Plan, tuple[Bay, ...], tuple[Polygon, ...]]:
        plan = kind.build(Draws(seed, dims), bays, k)
        ways = [
            segment_box(start, add(start, way, 2000.0), width)
            for start, way, width, _ in plan.roads
        ]
        street = []
        if layout != "roadside":
            point, way = _street(plan, street_m, gap)
            across = (-way[1], way[0])
            street = [
                segment_box(add(point, across, -_FAR_M), add(point, across, _FAR_M), street_m + 0.1)
            ]
        rays = [_ray(*road) for road in plan.roads]
        turns = _turning_places(plan.aisles, rays, plan.outline, plan.bay_depth_m)
        _tidy(plan, [*ways, *street], [*plan.drives, *turns])  # a drive ends at its house
        found = fill(
            plan.outline,
            plan.aisles,
            plan.runs,
            dims,
            plan.door,
            accessible=wanted,
            keep_clear=[i.polygon for i in plan.islands]
            + plan.buildings
            + ways
            + plan.drives
            + turns,
            bay_width_m=plan.bay_width_m,
            bay_depth_m=plan.bay_depth_m,
        )
        return plan, found.bays, (*found.hatches, *turns)

    plan, found, hatches = _grown(at, target, max(3, bays // 20), f"{layout} seed {seed}")

    # what is over: single bays lost here and there, then the far ends
    usable = [i for i, b in enumerate(found) if b.kind != "accessible"]
    pits = rng.choice(usable, size=min(lost, len(found) - bays), replace=False)
    gone = {int(i) for i in pits}
    far = sorted(
        (i for i in usable if i not in gone),
        key=lambda i: (-math.dist(found[i].centre, plan.door), i),
    )
    ends = set(far[: len(found) - bays - len(gone)])
    islands = list(plan.islands)
    fillers: tuple[Planting, ...] = ("tree", "tree", "shrubs")
    for i in sorted(gone):
        planting = fillers[int(rng.integers(len(fillers)))]
        islands.append(Island(shrunk(found[i].polygon, 0.15), planting))
    islands += [Island(shrunk(found[i].polygon, 0.1), "grass") for i in sorted(ends)]
    kept = tuple(b for i, b in enumerate(found) if i not in gone and i not in ends)

    rays = [_ray(*road) for road in plan.roads]
    line = None
    if layout != "roadside":
        point, way = _street(plan, street_m, gap)
        across = (-way[1], way[0])
        line = Aisle(add(point, across, -_FAR_M), add(point, across, _FAR_M), street_m)
    paths = [] if plan.drives else _footpaths(plan.buildings, plan.outline)
    ways = [segment_box(r.a, r.b, r.width_m + 0.4) for r in (*rays, line) if r is not None]
    blocked = [*ways, *plan.buildings, *plan.drives, *(shrunk(q, -0.4) for q in paths)]
    islands += _wedges(plan, kept)
    islands += _edge_planting(seed, plan.outline, blocked)
    driven = [*ways, *(segment_box(a.a, a.b, a.width_m) for a in plan.aisles)]
    islands = _merged(
        [i for i in islands if not any(overlaps(i.polygon, w) for w in driven)],
        min(b.width_m for b in kept if b.kind != "parallel") - 0.1
        if any(b.kind != "parallel" for b in kept)
        else 0.45,
        [*driven, *hatches, *(b.polygon for b in kept), *paths],
    )
    clear: list[Island] = []
    taken = Occupied()
    for island in islands:  # one thing in one place
        if not taken.hits(island.polygon):
            taken.add(island.polygon)
            clear.append(island)
    site = Site(
        standard,
        plan.outline,
        tuple(plan.aisles),
        kept,
        tuple(clear),
        hatches,
        tuple(plan.buildings),
        tuple(rays),
        plan.door,
        street=line,
        drives=tuple(plan.drives),
        paths=tuple(paths),
    )
    if stream(seed, "layout_mirror").random() < 0.5:
        site = _mirrored(site)
    if heading_deg is None:
        heading_deg = float(stream(seed, "layout_heading").uniform(0.0, 360.0))
    site = turned(site, heading_deg)
    return centred(_cut(site, [flow for _, _, _, flow in plan.roads]))


def _mirrored(site: Site) -> Site:
    """East and west exchanged (the traffic keeps its direction along each aisle)."""

    def p(q: Point) -> Point:
        return (-q[0], q[1])

    def poly(q: Polygon) -> Polygon:
        first, second, *rest = (p(x) for x in q)
        return (second, first, *reversed(rest))  # the open end stays first, the turn stays

    def aisle(q: Aisle) -> Aisle:
        return replace(q, a=p(q.a), b=p(q.b))

    return Site(
        site.standard,
        poly(site.outline),
        tuple(aisle(a) for a in site.aisles),
        tuple(
            replace(b, polygon=poly(b.polygon), axis_deg=(180.0 - b.axis_deg) % 360.0)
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
