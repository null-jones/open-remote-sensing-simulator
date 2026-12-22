"""From a layout type, a number of bays and a seed to a :class:`~.site.Site`."""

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


def _leave(plan: Plan, extent: tuple[float, float, float, float]) -> list[Aisle]:
    """The access roads, straight to the edge of the scene."""
    x0, y0, x1, y1 = extent
    roads = []
    for start, (dx, dy), width, flow in plan.roads:
        reach = []
        if abs(dx) > 1e-9:
            reach.append(((x1 if dx > 0 else x0) - start[0]) / dx)
        if abs(dy) > 1e-9:
            reach.append(((y1 if dy > 0 else y0) - start[1]) / dy)
        end = add(start, (dx, dy), min(reach))
        a, z = (end, start) if flow < 0 else (start, end)  # a one-way road runs a to b
        roads.append(Aisle(a, z, width, flow != 0))
    return roads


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
    lost = int(rng.integers(0, 2 + min(3, bays // 25)))
    wanted = accessible_bays(bays)
    target = bays + lost

    def at(k: float) -> tuple[Plan, tuple[Bay, ...], tuple[Polygon, ...]]:
        plan = kind.build(Draws(seed, dims), bays, k)
        ways = [
            segment_box(start, add(start, way, 2000.0), width)
            for start, way, width, _ in plan.roads
        ]
        _tidy(plan, ways)
        found = fill(
            plan.outline,
            plan.aisles,
            plan.runs,
            dims,
            plan.door,
            accessible=wanted,
            keep_clear=[i.polygon for i in plan.islands] + plan.buildings + ways,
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
    fillers: tuple[Planting, ...] = ("tree", "lamp", "shrubs", "tree")
    for i in sorted(gone):
        planting = fillers[int(rng.integers(len(fillers)))]
        islands.append(Island(shrunk(found[i].polygon, 0.15), planting))
    islands += [Island(shrunk(found[i].polygon, 0.1), "grass") for i in sorted(ends)]
    kept = tuple(b for i, b in enumerate(found) if i not in gone and i not in ends)

    x0, y0, x1, y1 = bounds([*plan.outline, *(p for b in plan.buildings for p in b)])
    roads = _leave(plan, (x0 - EDGE_M, y0 - EDGE_M, x1 + EDGE_M, y1 + EDGE_M))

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
    )
