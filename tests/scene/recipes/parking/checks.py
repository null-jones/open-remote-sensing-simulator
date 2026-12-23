"""What every car park site must satisfy. The geometry is the tests' own (``geometry.py``
here), so that a fault in the package's does not hide itself."""

import itertools
import math

from tests.scene.recipes.parking.geometry import (
    Point,
    along,
    box,
    inside,
    points_of,
    shared_area,
)

from orss.scene.recipes.parking.site import Aisle, Bay, Site

Polygon = tuple[Point, ...]
_TOUCH_M2 = 0.02
"""Shapes sharing less than this only touch (coordinates are rounded to 1 mm)."""


def accessible_bays(bays: int) -> int:
    """ADA 2010 Standards, table 208.2 (numbers of accessible spaces for up to 400)."""
    table = {25: 1, 50: 2, 75: 3, 100: 4, 150: 5, 200: 6, 300: 7, 400: 8}
    return next((n for limit, n in table.items() if bays <= limit), 9)


def _off_line(p: Point, aisle: Aisle) -> tuple[float, float]:
    """``(distance from the aisle's line, position along it)``."""
    t = along(aisle.a, aisle.b)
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
    ta, tb = along(a.a, a.b), along(b.a, b.b)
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


def shrunk(polygon: Polygon, by: float) -> Polygon:
    """Every corner ``by`` metres nearer the middle."""
    x = sum(p[0] for p in polygon) / len(polygon)
    y = sum(p[1] for p in polygon) / len(polygon)
    return tuple(
        (p[0] + (x - p[0]) * f, p[1] + (y - p[1]) * f)
        for p in polygon
        for f in (min(0.5, by / max(math.dist(p, (x, y)), 1e-9)),)
    )


def on_paving(outline: Polygon, shape: Polygon, within_m: float = 0.02) -> bool:
    """Whether the outline of ``shape`` lies inside ``outline``, to ``within_m``."""
    return all(inside(outline, p) for p in points_of(shrunk(shape, within_m)))


def _lot_end(site: Site, road: Aisle) -> tuple[Point, Point]:
    """``(end of the road on the lot, direction from it back into the lot)``."""

    def apart(p: Point, a: Aisle) -> float:
        off, at = _off_line(p, a)
        beyond = max(-at, at - math.dist(a.a, a.b), 0.0)
        return math.hypot(off, beyond)

    near = min((road.a, road.b), key=lambda p: min(apart(p, a) for a in site.aisles))
    far = road.b if near == road.a else road.a
    return near, along(far, near)


def unpaved(site: Site) -> list[str]:
    """Aisles and road mouths that leave the paving."""
    problems = []
    for n, aisle in enumerate(site.aisles):
        if not on_paving(site.outline, tuple(box(aisle.a, aisle.b, aisle.width_m - 0.1)), 0.05):
            problems.append(f"aisle {n} runs off the paving")
    for n, road in enumerate(site.roads):
        end, back = _lot_end(site, road)
        inner = (end[0] + back[0], end[1] + back[1])
        if not on_paving(site.outline, tuple(box(end, inner, road.width_m - 0.1)), 0.05):
            problems.append(f"road {n} starts off the paving")
    return problems


def blocked_bends(site: Site) -> list[str]:
    """Bays that stand in the corner where one aisle turns into the next."""
    problems = []
    for first, second in itertools.combinations(site.aisles, 2):
        joint = next(
            (p for p in (first.a, first.b) for q in (second.a, second.b) if math.dist(p, q) < 0.01),
            None,
        )
        t, u = along(first.a, first.b), along(second.a, second.b)
        if joint is None or abs(t[0] * u[1] - t[1] * u[0]) < 0.05:
            continue
        reach = min(first.width_m, second.width_m) / 2 - 0.3
        around = [
            (joint[0] + reach * math.cos(a), joint[1] + reach * math.sin(a))
            for a in (k * math.pi / 8 for k in range(16))
        ]
        for n, bay in enumerate(site.bays):
            if any(inside(bay.polygon, p) for p in around):
                problems.append(f"bay {n} closes a bend")
    return problems


def dead_ends(site: Site) -> list[str]:
    """Our rule: a two-way aisle does not run more than 30 m past its last junction without a
    place to turn at its end."""
    ways = [*site.aisles, *site.roads]
    problems = []
    for n, aisle in enumerate(site.aisles):
        if aisle.one_way:
            continue
        length = math.dist(aisle.a, aisle.b)
        joined = [sa for j, other in enumerate(ways) if j != n for sa, _ in _meets(aisle, other)]
        for end, at, p in (("start", 0.0, aisle.a), ("end", length, aisle.b)):
            if joined and min(abs(at - s) for s in joined) <= 31.0:
                continue
            if not any(
                min(math.dist(p, corner) for corner in h) < aisle.width_m / 2 + 1.0
                for h in site.hatches
            ):
                problems.append(f"aisle {n} has a long dead end at its {end}")
    return problems


def drawn_kerbs(site: Site, shapes: list[list[Point]]) -> list[str]:
    """What a document draws as raised islands: off every lane and bay, inside an island's
    polygon (the polygon alone can be right while the box drawn for it is not)."""
    lanes_ = [
        box(a.a, a.b, a.width_m)
        for a in (*site.aisles, *site.roads, *([site.street] if site.street else []))
    ]
    problems = []
    for n, shape in enumerate(shapes):
        if any(shared_area(shape, lane) > _TOUCH_M2 for lane in lanes_):
            problems.append(f"kerbed box {n} lies in a lane")
        if any(shared_area(shape, list(b.polygon)) > _TOUCH_M2 for b in site.bays):
            problems.append(f"kerbed box {n} lies on a bay")
        if not any(on_paving(island.polygon, tuple(shape)) for island in site.islands):
            problems.append(f"kerbed box {n} leaves its polygon")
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
    taken: list[tuple[str, list[Point]]] = [
        *(("aisle", box(a.a, a.b, a.width_m)) for a in (*site.aisles, *site.roads)),
        *(("island", list(i.polygon)) for i in site.islands),
        *(("building", list(b)) for b in site.buildings),
        *(("hatch", list(h)) for h in site.hatches),
    ]
    for n, bay in enumerate(site.bays):
        for what, other in taken:
            if shared_area(bay.polygon, other) > _TOUCH_M2:
                problems.append(f"bay {n} lies on a {what}")
                break
        taken.append(("bay", list(bay.polygon)))
        if not on_paving(site.outline, bay.polygon):
            problems.append(f"bay {n} is off the lot")
        aisle = site.aisles[bay.aisle]
        for p in bay.polygon[:2]:
            off, at = _off_line(p, aisle)
            if abs(off - aisle.width_m / 2) > 0.01:
                problems.append(f"bay {n} does not open onto its aisle")
            # half a width past an end that turns into another aisle
            others = [q for a in site.aisles if a is not aisle for q in (a.a, a.b)]
            past = [
                aisle.width_m / 2 if any(math.dist(end, q) < 0.01 for q in others) else 0.0
                for end in (aisle.a, aisle.b)
            ]
            if not -past[0] - 0.01 <= at <= math.dist(aisle.a, aisle.b) + past[1] + 0.01:
                problems.append(f"bay {n} reaches past the end of its aisle")
        if not on_paving(bay.polygon, car_box(bay, bay.length_m - 0.02, bay.width_m - 0.02)):
            problems.append(f"bay {n} cannot hold its own car")
        t = along(aisle.a, aisle.b)
        lean = (
            math.cos(math.radians(bay.axis_deg)) * t[0]
            + math.sin(math.radians(bay.axis_deg)) * t[1]
        )
        if bay.kind != "parallel" and aisle.one_way and lean < -0.01:
            problems.append(f"bay {n} leans against the one-way traffic")
    lanes_ = [
        box(a.a, a.b, a.width_m)
        for a in (*site.aisles, *site.roads, *([site.street] if site.street else []))
    ]
    for n, island in enumerate(site.islands):
        if any(shared_area(island.polygon, lane) > _TOUCH_M2 for lane in lanes_):
            problems.append(f"island {n} lies in an aisle or road")
    for n, building in enumerate(site.buildings):
        if any(inside(site.outline, p) for p in points_of(shrunk(building, 0.05))):
            problems.append(f"building {n} stands on the lot")
        if any(shared_area(building, lane) > _TOUCH_M2 for lane in lanes_):
            problems.append(f"building {n} stands in an aisle or road")
    problems += unpaved(site)
    problems += blocked_bends(site) + dead_ends(site)
    marked = sum(b.kind == "accessible" for b in site.bays)
    if any(b.kind != "parallel" for b in site.bays) and marked != accessible_bays(bays):
        problems.append(f"{marked} accessible bays, not {accessible_bays(bays)}")
    return problems
