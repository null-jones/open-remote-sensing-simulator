"""What every car park site must satisfy, written independently of how it was built."""

import itertools
import math

from orss.scene.recipes.parking.build import accessible_bays
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Point,
    Polygon,
    contains_point,
    overlaps,
    segment_box,
    shrunk,
    unit,
    within,
)
from orss.scene.recipes.parking.site import Aisle, Bay, Site


def _off_line(p: Point, aisle: Aisle) -> tuple[float, float]:
    """``(distance from the aisle's line, position along it)``."""
    t = unit(aisle.a, aisle.b)
    d = (p[0] - aisle.a[0], p[1] - aisle.a[1])
    return abs(d[0] * t[1] - d[1] * t[0]), d[0] * t[0] + d[1] * t[1]


def car_box(bay: Bay, length: float, width: float) -> Polygon:
    c, s = math.cos(math.radians(bay.axis_deg)), math.sin(math.radians(bay.axis_deg))
    x, y = bay.centre
    return tuple(
        (x + c * u * length / 2 - s * v * width / 2, y + s * u * length / 2 + c * v * width / 2)
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    )


def _meets(a: Aisle, b: Aisle) -> list[tuple[float, float]]:
    """``(position along a, position along b)`` where the two aisles join."""
    ta, tb = unit(a.a, a.b), unit(b.a, b.b)
    reach = max(a.width_m, b.width_m) / 2 + 0.05
    length_a, length_b = math.dist(a.a, a.b), math.dist(b.a, b.b)
    cross = ta[0] * tb[1] - ta[1] * tb[0]
    if abs(cross) < 1e-3:  # in line: joined end to end
        return [
            (sa, sb)
            for sa, p in ((0.0, a.a), (length_a, a.b))
            for sb, q in ((0.0, b.a), (length_b, b.b))
            if math.dist(p, q) < reach
        ]
    dx, dy = b.a[0] - a.a[0], b.a[1] - a.a[1]
    sa = (dx * tb[1] - dy * tb[0]) / cross
    sb = (dx * ta[1] - dy * ta[0]) / cross
    if -reach <= sa <= length_a + reach and -reach <= sb <= length_b + reach:
        return [(min(max(sa, 0.0), length_a), min(max(sb, 0.0), length_b))]
    return []


def drivable(site: Site) -> list[str]:
    """From the scene's edge every aisle can be reached, and left again, the right way round."""
    ways = [*site.aisles, *site.roads]
    if site.street is not None:
        ways.append(site.street)
    cuts: list[set[float]] = [{0.0, math.dist(w.a, w.b)} for w in ways]
    joins = []
    for i, a in enumerate(ways):
        for j in range(i + 1, len(ways)):
            for sa, sb in _meets(a, ways[j]):
                cuts[i].add(sa)
                cuts[j].add(sb)
                joins.append(((i, sa), (j, sb)))
    forward: dict[tuple[int, float], set[tuple[int, float]]] = {}
    back: dict[tuple[int, float], set[tuple[int, float]]] = {}

    def edge(u: tuple[int, float], v: tuple[int, float]) -> None:
        forward.setdefault(u, set()).add(v)
        back.setdefault(v, set()).add(u)

    for i, way in enumerate(ways):
        order = sorted(cuts[i])
        for s0, s1 in itertools.pairwise(order):
            edge((i, s0), (i, s1))
            if not way.one_way:
                edge((i, s1), (i, s0))
    for u, v in joins:
        edge(u, v)
        edge(v, u)
    outside = []
    if site.street is not None:
        last = len(ways) - 1
        outside = [(last, 0.0), (last, math.dist(site.street.a, site.street.b))]
    for i, road in enumerate(site.roads, start=len(site.aisles)):
        if site.street is not None:
            x0, y0, x1, y1 = site.extent
            for at, p in ((0.0, road.a), (math.dist(road.a, road.b), road.b)):
                if min(abs(p[0] - x0), abs(p[0] - x1), abs(p[1] - y0), abs(p[1] - y1)) < 0.01:
                    outside.append((i, at))
            continue
        # the end further from every aisle is the one outside
        start = min(_off_line(road.a, a)[0] for a in site.aisles)
        end = min(_off_line(road.b, a)[0] for a in site.aisles)
        outside.append((i, 0.0 if start > end else math.dist(road.a, road.b)))

    def reach(graph: dict[tuple[int, float], set[tuple[int, float]]]) -> set[int]:
        seen = set(outside)
        stack = list(outside)
        while stack:
            for v in graph.get(stack.pop(), ()):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return {i for i, _ in seen}

    wanted = set(range(len(site.aisles)))
    problems = []
    if not site.roads:
        problems.append("no road")
    if missing := wanted - reach(forward):
        problems.append(f"aisles {sorted(missing)} cannot be reached")
    if stuck := wanted - reach(back):
        problems.append(f"aisles {sorted(stuck)} cannot be left")
    return problems


def check(site: Site, bays: int) -> list[str]:
    problems = drivable(site)
    x0, y0, x1, y1 = site.extent

    def on_edge(p: Point) -> bool:
        return min(abs(p[0] - x0), abs(p[0] - x1), abs(p[1] - y0), abs(p[1] - y1)) < 0.01

    if site.street is not None:
        if not (on_edge(site.street.a) and on_edge(site.street.b)):
            problems.append("the street does not cross the scene")
        met = [
            r for r in site.roads if min(_off_line(p, site.street)[0] for p in (r.a, r.b)) < 0.01
        ]
        if not met:
            problems.append("no road meets the street")
    elif not all(on_edge(r.a) or on_edge(r.b) for r in site.roads):
        problems.append("a road stops short of the scene's edge")
    if len(site.bays) != bays:
        problems.append(f"{len(site.bays)} bays, not {bays}")
    taken = Occupied()
    for what in (
        [segment_box(a.a, a.b, a.width_m) for a in (*site.aisles, *site.roads)],
        [i.polygon for i in site.islands],
        list(site.buildings),
        list(site.hatches),
    ):
        for polygon in what:
            taken.add(polygon)
    for n, bay in enumerate(site.bays):
        if taken.hits(bay.polygon):
            problems.append(f"bay {n} lies on an aisle, island, building, hatch or bay")
        taken.add(bay.polygon)
        if not within(bay.polygon, site.outline):
            problems.append(f"bay {n} is off the lot")
        aisle = site.aisles[bay.aisle]
        for p in bay.polygon[:2]:
            off, along = _off_line(p, aisle)
            if abs(off - aisle.width_m / 2) > 0.01:
                problems.append(f"bay {n} does not open onto its aisle")
            # half a width past an end that turns into another aisle
            others = [q for a in site.aisles if a is not aisle for q in (a.a, a.b)]
            past = [
                aisle.width_m / 2 if any(math.dist(end, q) < 0.01 for q in others) else 0.0
                for end in (aisle.a, aisle.b)
            ]
            if not -past[0] - 0.01 <= along <= math.dist(aisle.a, aisle.b) + past[1] + 0.01:
                problems.append(f"bay {n} reaches past the end of its aisle")
        if not within(car_box(bay, bay.length_m - 0.01, bay.width_m - 0.01), bay.polygon):
            problems.append(f"bay {n} cannot hold its own car")
        t = unit(aisle.a, aisle.b)
        lean = (
            math.cos(math.radians(bay.axis_deg)) * t[0]
            + math.sin(math.radians(bay.axis_deg)) * t[1]
        )
        if bay.kind != "parallel" and aisle.one_way and lean < -0.01:
            problems.append(f"bay {n} leans against the one-way traffic")
    lanes_ = [segment_box(a.a, a.b, a.width_m) for a in (*site.aisles, *site.roads)]
    for n, island in enumerate(site.islands):
        if any(overlaps(island.polygon, lane) for lane in lanes_):
            problems.append(f"island {n} lies in an aisle or road")
    for n, building in enumerate(site.buildings):
        if any(contains_point(site.outline, p) for p in shrunk(building, 0.05)):
            problems.append(f"building {n} stands on the lot")
    marked = sum(b.kind == "accessible" for b in site.bays)
    if any(b.kind != "parallel" for b in site.bays) and marked != accessible_bays(bays):
        problems.append(f"{marked} accessible bays, not {accessible_bays(bays)}")
    return problems
