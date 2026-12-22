"""From a layout type, a number of bays and a seed to a :class:`~.site.Site`."""

import itertools
import math
from collections.abc import Callable
from dataclasses import replace

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes._common import stream
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Point,
    Polygon,
    add,
    bounds,
    contains_point,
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
    centred,
    fill,
    lanes,
)
from orss.scene.recipes.parking.types import TYPES, Draws, Plan

EDGE_M = 8.0
"""How far the scene reaches past the site; the access roads end there."""


def accessible_bays(bays: int) -> int:
    """ADA 2010 table 208.2 up to 500 spaces."""
    for limit, count in ((25, 1), (50, 2), (75, 3), (100, 4), (150, 5), (200, 6), (300, 7),
                         (400, 8)):  # fmt: skip
        if bays <= limit:
            return count
    return 9


def choose(bays: int, seed: int) -> str:
    """The type ``any`` draws: by the weights of ``TYPES``, among those that take ``bays``."""
    fits = {n: t.weight for n, t in TYPES.items() if t.least <= bays <= t.most}
    drawn = float(stream(seed, "layout_type").random()) * sum(fits.values())
    for name, weight in fits.items():
        drawn -= weight
        if drawn < 0:
            return name
    return list(fits)[-1]


STREET_M = 6.0
STREET_SIDE_M = 2.0
"""The pavement along the street (chosen)."""


def _leave(
    plan: Plan, extent: tuple[float, float, float, float], meet: tuple[Point, Point] | None
) -> list[Aisle]:
    """The access roads: to the street if they head for it, else to the edge of the scene.
    ``meet`` is a point on the street and the direction towards it."""
    x0, y0, x1, y1 = extent
    roads = []
    for start, (dx, dy), width, flow in plan.roads:
        reach = []
        if meet is not None and dx * meet[1][0] + dy * meet[1][1] > 0.99:
            reach = [(meet[0][0] - start[0]) * dx + (meet[0][1] - start[1]) * dy]
        else:
            if abs(dx) > 1e-9:
                reach.append(((x1 if dx > 0 else x0) - start[0]) / dx)
            if abs(dy) > 1e-9:
                reach.append(((y1 if dy > 0 else y0) - start[1]) / dy)
        end = add(start, (dx, dy), min(reach))
        a, z = (end, start) if flow < 0 else (start, end)  # a one-way road runs a to b
        roads.append(Aisle(a, z, width, flow != 0))
    return roads


def _street(plan: Plan, gap_m: float) -> tuple[Point, Point]:
    """A point of the street and the direction to it: straight out of the first way in, past
    everything."""
    start, way, _, _ = plan.roads[0]
    points = [*plan.outline, *(p for b in plan.buildings for p in b)]
    far = max((p[0] - start[0]) * way[0] + (p[1] - start[1]) * way[1] for p in points)
    return add(start, way, far + STREET_M / 2 + gap_m), way


def _clipped(p: Point, t: Point, extent: tuple[float, float, float, float]) -> tuple[Point, Point]:
    """The line through ``p`` along ``t``, from edge to edge of ``extent``."""
    low, high = -math.inf, math.inf
    for axis in (0, 1):
        if abs(t[axis]) > 1e-9:
            a = (extent[axis] - p[axis]) / t[axis]
            b = (extent[axis + 2] - p[axis]) / t[axis]
            low, high = max(low, min(a, b)), min(high, max(a, b))
    return add(p, t, low), add(p, t, high)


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
    rows: dict[int, list[Bay]] = {}
    for bay in bays:
        rows.setdefault(bay.run, []).append(bay)
    out = []
    for found in rows.values():
        for x, sign in ((plan.row_ends[0], 1.0), (plan.row_ends[1], -1.0)):
            end = min(found, key=lambda b: sign * b.centre[0])
            near, far = sorted(end.polygon, key=lambda v: sign * v[0])[:2]
            near, far = (near, far) if near in end.polygon[:2] else (far, near)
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


def _tidy(plan: Plan, ways: list[Polygon]) -> None:
    """Drop what a type drew where it may not be: an island off the lot, in an aisle or a road,
    or on another; a building on the lot or a road."""
    taken = Occupied()
    for polygon in (*lanes(plan.aisles), *ways):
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


def make_site(layout: str, bays: int, standard: str, seed: int) -> Site:
    """A site of exactly ``bays`` bays of one layout type, or of a drawn one for ``any``.

    The rows are lengthened until the bays fit, with a few more that are then lost to a lamp, a
    tree pit or a bin; what is over beyond that is planted at the ends furthest from the door.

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

    def at(k: float) -> tuple[Plan, tuple[Bay, ...], tuple[Polygon, ...]]:
        plan = kind.build(Draws(seed, dims), bays, k)
        ways = [
            segment_box(start, add(start, way, 2000.0), width)
            for start, way, width, _ in plan.roads
        ]
        street = []
        if layout != "roadside":
            point, way = _street(plan, gap)
            across = (-way[1], way[0])
            street = [
                segment_box(add(point, across, -2000), add(point, across, 2000), STREET_M + 0.1)
            ]
        _tidy(plan, [*ways, *street, *plan.drives])
        found = fill(
            plan.outline,
            plan.aisles,
            plan.runs,
            dims,
            plan.door,
            accessible=wanted,
            keep_clear=[i.polygon for i in plan.islands] + plan.buildings + ways + plan.drives,
            bay_width_m=plan.bay_width_m,
            bay_depth_m=plan.bay_depth_m,
        )
        return plan, found.bays, found.hatches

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

    meet = None
    points = [*plan.outline, *(p for b in plan.buildings for p in b)]
    if layout != "roadside":
        meet = _street(plan, gap)
        points.append(add(meet[0], meet[1], STREET_M / 2 + STREET_SIDE_M))
    x0, y0, x1, y1 = bounds(points)
    extent = (x0 - EDGE_M, y0 - EDGE_M, x1 + EDGE_M, y1 + EDGE_M)
    street = None
    if meet is not None:
        across = (-meet[1][1], meet[1][0])
        street = Aisle(*_clipped(meet[0], across, extent), STREET_M)
    roads = _leave(plan, extent, meet)
    ways = [segment_box(r.a, r.b, r.width_m + 0.4) for r in (*roads, street) if r is not None]
    blocked = [*ways, *plan.buildings, *plan.drives]
    islands += _wedges(plan, kept)
    islands += _edge_planting(seed, plan.outline, blocked)
    driven = [*ways, *(segment_box(a.a, a.b, a.width_m) for a in plan.aisles)]
    islands = _merged(
        [i for i in islands if not any(overlaps(i.polygon, w) for w in driven)],
        min(b.width_m for b in kept if b.kind != "parallel") - 0.1
        if any(b.kind != "parallel" for b in kept)
        else 0.45,
        [*driven, *hatches, *(b.polygon for b in kept)],
    )
    site = Site(
        standard,
        plan.outline,
        tuple(plan.aisles),
        kept,
        tuple(islands),
        hatches,
        tuple(plan.buildings),
        tuple(roads),
        plan.door,
        extent,
        street,
        tuple(plan.drives),
    )
    if stream(seed, "layout_mirror").random() < 0.5:
        site = _mirrored(site)
    return centred(site)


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
        (-site.extent[2], site.extent[1], -site.extent[0], site.extent[3]),
        None if site.street is None else aisle(site.street),
        tuple(poly(d) for d in site.drives),
    )
