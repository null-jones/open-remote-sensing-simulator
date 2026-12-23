"""The layout types: each turns a seed and one size into a :class:`Plan`.

A type draws its shape (proportions, bay angle, how the rows are offset, where the islands are)
from streams of the seed that do not depend on the size ``k``, so that
:func:`~orss.scene.recipes.parking.build.make_site` can lengthen the rows until the bays asked
for fit. ``k`` is a length in metres. All amounts here are chosen; they follow no survey.
"""

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from orss.scene.recipes._common import stream
from orss.scene.recipes.parking.geometry import (
    Point,
    Polygon,
    add,
    bounds,
    left_of,
    overlaps,
    rectangle,
    segment_box,
    simplified,
    unit,
)
from orss.scene.recipes.parking.site import Aisle, Dims, Island, Planting, Run

MARGIN_M = 0.3
FOOTWAY_M = 2.4


@dataclass
class Plan:
    """What a type lays out, before the bays are placed."""

    outline: Polygon
    aisles: list[Aisle]
    runs: list[Run]
    door: Point
    bay_width_m: float
    bay_depth_m: float
    roads: list[tuple[Point, Point, float, int]] = field(default_factory=list)
    """``(start on an aisle, direction away from the lot, width, flow)`` of each road; ``flow``
    is 0 for two-way traffic, +1 for a one-way way out, -1 for a one-way way in."""
    islands: list[Island] = field(default_factory=list)
    buildings: list[Polygon] = field(default_factory=list)
    drives: list[Polygon] = field(default_factory=list)
    """Paved ways from a road to a house; nothing parks on them."""
    row_ends: tuple[float, float] | None = None
    """For angled rows: the x where each row's bare wedge begins and ends, to be planted."""


class Draws:
    """The random numbers of one seed and standard."""

    def __init__(self, seed: int, dims: Dims) -> None:
        self.seed = seed
        self.dims = dims
        self.shape = stream(seed, "layout_shape")
        sizes = stream(seed, "layout_sizes")
        self.width = round(dims.bay_width_m + float(sizes.uniform(-0.05, 0.25)), 3)
        self.depth = round(dims.bay_depth_m + float(sizes.uniform(-0.1, 0.35)), 3)
        self.extra = float(sizes.uniform(0.0, 0.8))

    def at(self, name: str) -> np.random.Generator:
        """A stream of its own for one row or part."""
        return stream(self.seed, f"layout_{name}")

    def two_way(self) -> float:
        return round(self.dims.two_way_m + self.extra, 3)

    def one_way(self, angle: int) -> float:
        return round(self.dims.one_way(angle) + self.extra, 3)

    def uniform(self, low: float, high: float) -> float:
        return float(self.shape.uniform(low, high))

    def chance(self, probability: float) -> bool:
        return bool(self.shape.random() < probability)

    def planting(self) -> Planting:
        names: tuple[Planting, ...] = ("hedge", "tree", "grass", "shrubs")
        return names[int(self.shape.integers(len(names)))]


def _runs(
    aisle: int, length: float, angle: int = 90, sides: tuple[int, ...] = (1, -1)
) -> list[Run]:
    return [Run(aisle, side, 0.0, length, angle) for side in sides]


def _ways_kept(
    aisles: list[Aisle], cross: list[Aisle], roads: list[tuple[Point, Point, float, int]]
) -> list[Polygon]:
    """What a cut corner may not touch: the aisles, and a margin of its own width on either
    side of every cross aisle and road."""
    out = [segment_box(a.a, a.b, a.width_m) for a in aisles]
    out += [segment_box(a.a, a.b, 3 * a.width_m) for a in cross]
    out += [segment_box(add(s, way, -w), add(s, way, 100.0), 3 * w) for s, way, w, _ in roads]
    return out


def _chamfer(
    outline: Polygon,
    corners: list[int],
    first: int,
    cut: float,
    keep: list[Polygon],
) -> Polygon:
    """``outline`` with one of its ``corners`` cut off, ``cut`` metres along both edges (less on
    short edges): the one at ``first``, else the next. The cut is shortened until it is clear of
    every polygon of ``keep``; none is made if no corner takes a cut of 2 m."""
    for turn in range(len(corners)):
        at = corners[(first + turn) % len(corners)] % len(outline)
        p, before, after = outline[at], outline[at - 1], outline[(at + 1) % len(outline)]
        length = min(cut, 0.45 * math.dist(p, before), 0.45 * math.dist(p, after))
        while length >= 2.0:
            ends = (add(p, unit(p, before), length), add(p, unit(p, after), length))
            removed = (p, ends[0], ends[1])
            if not any(overlaps(removed, k) for k in keep):
                return (*outline[:at], *ends, *outline[at + 1 :])
            length *= 0.75
    return outline


def _row_islands(
    draws: Draws,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    *,
    along_x: bool = True,
    breaks: tuple[tuple[float, float], ...] = (),
) -> list[Island]:
    """The islands of a row from ``x0`` to ``x1``, ``y0`` to ``y1`` deep (with ``along_x``
    false the row runs north). Islands stand in columns, the same in every row of the lot, and
    at the row's ends, also where an aisle (``breaks``) cuts it."""
    site = draws.at("columns")
    spacing = float(site.uniform(10, 24)) * draws.width
    offset = float(site.uniform(0.2, 1.0)) * spacing
    wide = round(float(site.uniform(1.2, 2.4)), 2)
    names: tuple[Planting, ...] = ("tree", "tree", "shrubs", "grass")
    column = names[int(site.integers(len(names)))]
    ends = float(site.uniform(0.6, 1.0))
    rng = draws.at(name)

    def box(a: float) -> Polygon:
        return rectangle(a, y0, a + wide, y1) if along_x else rectangle(y0, a, y1, a + wide)

    at = [
        (x, column)
        for x in np.arange(offset, x1, spacing)
        if x0 + 2 * wide < x < x1 - 3 * wide
        and not any(b0 - 2 * wide < x < b1 + wide for b0, b1 in breaks)
    ]
    places = [x0, x1 - wide, *(p for b0, b1 in breaks for p in (b0 - wide, b1))]
    for place in places:
        if rng.random() < ends and x0 <= place <= x1 - wide:
            at.append((place, "tree" if rng.random() < 0.6 else "shrubs"))
    return [Island(box(float(x)), planting) for x, planting in at]


def _module_count(draws: Draws, bays: int, most: int) -> int:
    """Double rows (an aisle with bays on both sides) for a lot of a drawn shape."""
    aspect = draws.uniform(0.9, 2.4)
    deep = 2 * draws.depth + draws.two_way()
    ideal = math.sqrt(bays * draws.width / (2 * aspect * deep))
    return max(1, min(most, round(ideal), max(1, bays // 8)))


def _between(span: tuple[float, float], holes: list[tuple[float, float]]) -> list[Point]:
    """What is left of ``span`` without ``holes``, pieces of at least 2 m."""
    out: list[Point] = []
    start = span[0]
    for a, b in sorted(holes):
        if a - start >= 2.0:
            out.append((start, min(a, span[1])))
        start = max(start, b)
    if span[1] - start >= 2.0:
        out.append((start, span[1]))
    return out


def _building(
    draws: Draws, outline: Polygon, way: Point, road_x: float, road_width: float
) -> tuple[Polygon, Point]:
    """A building by a lot whose first road leaves it north or south (``way``) at ``road_x``:
    across the lot from the road, beside the lot, or beside the road on the street's side.
    Returns it and where people walk to on the lot's edge."""
    x0, y0, x1, y1 = bounds(outline)
    where = draws.shape.random()
    deep = draws.uniform(8.0, 18.0)
    gap = FOOTWAY_M + draws.uniform(0.0, 4.0)
    share, at = draws.uniform(0.4, 0.9), draws.uniform(0.0, 1.0)
    if where >= 0.8:  # beside the road, on the wider side of it
        low, high = max(
            ((x0, road_x - road_width / 2 - 2.0), (road_x + road_width / 2 + 2.0, x1)),
            key=lambda span: span[1] - span[0],
        )
        if high - low >= 9.0:
            wide = max(8.0, (high - low) * share)
            left = low + (high - low - wide) * at
            base = y1 + gap if way[1] > 0 else y0 - gap - deep
            door = (left + wide / 2, y1 if way[1] > 0 else y0)
            return rectangle(left, base, left + wide, base + deep), door
    elif where >= 0.45:  # beside the lot
        long = (y1 - y0) * max(share - 0.1, 0.35)
        low = y0 + (y1 - y0 - long) * at
        east = where >= 0.62
        left = x1 + gap if east else x0 - gap - deep
        door = (x1 if east else x0, low + long / 2)
        return rectangle(left, low, left + deep, low + long), door
    wide = (x1 - x0) * share
    left = x0 + (x1 - x0 - wide) * at
    base = y1 + gap if way[1] < 0 else y0 - gap - deep
    door = (left + wide / 2, y1 if way[1] < 0 else y0)
    return rectangle(left, base, left + wide, base + deep), door


# --------------------------------------------------------------------------- blocks


def blocks(draws: Draws, bays: int, k: float) -> Plan:
    """Square bays in one to six double rows of unequal length, cross aisles through them."""
    d, a = draws.depth, draws.two_way()
    count = _module_count(draws, bays, 6)
    gaps: list[tuple[float, Planting]] = [(0.0, "grass")]
    for _ in range(1, count):
        wide = round(draws.uniform(1.0, 2.8), 2) if draws.chance(0.45) else 0.0
        gaps.append((wide, draws.planting()))
    single_first = count > 1 and draws.chance(0.3)
    # how far each double row is short of the longest, at its left and right ends
    short = [
        (draws.uniform(0, 0.12), draws.uniform(0, 0.4) if draws.chance(0.6) else 0.0)
        for _ in range(count)
    ]
    k = max(k, a + 8.0)
    extents = [(left * k, k + a - right * k) for left, right in short]
    low = max(e[0] for e in extents)
    high = max(low + a, min(e[1] for e in extents))
    spines = [low]
    if draws.chance(0.45):
        spines = [low + draws.uniform(0.0, 0.5) * (high - low - a)]
    if count > 1 and high - spines[0] > 3 * a and draws.chance(0.5):
        spines.append(high - a)

    aisles: list[Aisle] = []
    runs: list[Run] = []
    islands: list[Island] = []
    bands: list[tuple[float, float, float, float]] = []
    y = MARGIN_M
    for i, (x0, x1) in enumerate(extents):
        base = y
        gap, planting = gaps[i]
        if gap:
            inner = (max(x0, extents[i - 1][0]) + 0.3, min(x1, extents[i - 1][1]) - 0.3)
            for c0, c1 in _between(inner, [(s - 0.5, s + a + 0.5) for s in spines]):
                islands.append(Island(rectangle(c0, y, c1, y + gap), planting))
            y += gap
        single = single_first and i == 0
        south = 0.0 if single else d
        middle = y + south + a / 2
        number = len(aisles)
        aisles.append(Aisle((x0, middle), (x1, middle), a))
        runs += _runs(number, x1 - x0, sides=(1,) if single else (1, -1))
        rows = [(y + south + a, y + south + a + d)] + ([] if single else [(y, y + d)])
        for j, (r0, r1) in enumerate(rows):
            islands += _row_islands(
                draws, f"row{i}_{j}", x0, x1, r0, r1, breaks=tuple((s, s + a) for s in spines)
            )
        y = y + south + a + d
        bands.append((base, y, x0 - MARGIN_M, x1 + MARGIN_M))
    top = y + MARGIN_M
    bands[0] = (0.0, *bands[0][1:])
    bands[-1] = (bands[-1][0], top, *bands[-1][2:])
    points: list[Point] = []
    for b0, b1, _, x1 in bands:
        points += [(x1, b0), (x1, b1)]
    for b0, b1, x0, _ in reversed(bands):
        points += [(x0, b1), (x0, b0)]
    # bottom right, top right, top left, bottom left; rows ending at one x repeat a point
    ends = [points[i] for i in (0, 2 * count - 1, 2 * count, 4 * count - 1)]
    outline = simplified(tuple(points))
    cross = [Aisle((s + a / 2, 0.0), (s + a / 2, top), a) for s in spines]
    roads = [((spines[0] + a / 2, 0.0), (0.0, -1.0), a, 0)]
    if draws.chance(0.35):
        roads.append(((spines[-1] + a / 2, top), (0.0, 1.0), a, 0))
    if draws.chance(0.5):
        corners = [min(range(len(outline)), key=lambda i: math.dist(outline[i], p)) for p in ends]
        outline = _chamfer(outline, corners, int(draws.shape.integers(4)),
                           draws.uniform(4.0, 14.0), _ways_kept(aisles, cross, roads))  # fmt: skip
    aisles += cross
    buildings: list[Polygon] = []
    door = (spines[0] + a / 2, 0.0)
    if draws.chance(0.55):
        building, door = _building(draws, outline, (0.0, -1.0), spines[0] + a / 2, a)
        buildings.append(building)
    elif draws.chance(0.5):
        door = (extents[0][1], MARGIN_M)
    return Plan(outline, aisles, runs, door, draws.width, d, roads, islands, buildings)


# --------------------------------------------------------------------------- angled


def angled(draws: Draws, bays: int, k: float) -> Plan:
    """Bays at 60 or 45 degrees along one-way aisles that alternate, two-way aisles at both
    ends."""
    angle = 60 if draws.chance(0.65) else 45
    theta = math.radians(angle)
    w, d = draws.width, draws.depth
    a, cross = draws.one_way(angle), draws.two_way()
    deep = d * math.sin(theta) + w * math.cos(theta)
    count = _module_count(draws, bays, 5)
    single_last = count > 1 and draws.chance(0.3)
    start_east = draws.chance(0.5)
    short = [draws.uniform(0, 0.3) if draws.chance(0.4) else 0.0 for _ in range(count)]
    k = max(k, 3.0 * w)
    inner = MARGIN_M + cross
    width = inner + k + cross + MARGIN_M
    ends_x = (MARGIN_M + cross / 2, inner + k + cross / 2)
    aisles: list[Aisle] = []
    runs: list[Run] = []
    islands: list[Island] = []
    y = MARGIN_M
    for i in range(count):
        if i and draws.chance(0.4):
            gap = round(draws.uniform(1.0, 2.5), 2)
            islands.append(Island(rectangle(inner + 1.0, y, inner + k - 1.0, y + gap),
                                  draws.planting()))  # fmt: skip
            y += gap
        single = single_last and i == count - 1
        middle = y + deep + a / 2
        east = start_east == (i % 2 == 0)
        x0, x1 = ends_x
        number = len(aisles)
        aisles.append(Aisle((x0 if east else x1, middle), (x1 if east else x0, middle), a, True))
        north = 1 if east else -1
        sides = (-north,) if single else (north, -north)
        stop = (1.0 - short[i]) * (x1 - x0)
        s0, s1 = (0.0, stop) if east else (x1 - x0 - stop, x1 - x0)
        runs += [Run(number, side, s0, s1, angle) for side in sides]
        for j, side in enumerate(sides):
            r0 = middle + a / 2 if side == north else middle - a / 2 - deep
            islands += _row_islands(
                draws, f"row{i}_{j}", inner + 3.0, inner + k - 3.0, r0, r0 + deep
            )
        y = middle + a / 2 + (0.0 if single else deep)
    top = y + MARGIN_M
    ends = [Aisle((x, 0.0), (x, top), cross) for x in ends_x]
    outline: Polygon = rectangle(0.0, 0.0, width, top)
    way_in = int(draws.shape.integers(2))
    south = draws.chance(0.5)
    edge, out = (0.0, -1.0) if south else (top, 1.0)
    roads = [((ends_x[way_in], edge), (0.0, out), cross, 0)]
    if draws.chance(0.4) or count == 1:  # one one-way aisle alone needs both ends open
        roads.append(((ends_x[1 - way_in], edge), (0.0, out), cross, 0))
    if draws.chance(0.5):
        outline = _chamfer(outline, [0, 1, 2, 3], int(draws.shape.integers(4)),
                           draws.uniform(4.0, 12.0), _ways_kept(aisles, ends, roads))  # fmt: skip
    aisles += ends
    buildings: list[Polygon] = []
    door = (inner + k * draws.uniform(0.2, 0.8), top if south else 0.0)
    if draws.chance(0.55):
        building, door = _building(draws, outline, (0.0, out), ends_x[way_in], cross)
        buildings.append(building)
    return Plan(
        outline, aisles, runs, door, w, d, roads, islands, buildings, row_ends=(inner, inner + k)
    )


# --------------------------------------------------------------------------- l_shape


def l_shape(draws: Draws, bays: int, k: float) -> Plan:
    """Two blocks of square bays at right angles, in the corner round a building."""
    d, a = draws.depth, draws.two_way()
    module = 2 * d + a
    rows_a = 1 if bays < 70 or draws.chance(0.4) else 2
    rows_b = 1 if bays < 110 or draws.chance(0.6) else 2
    ratio = draws.uniform(0.7, 1.6)
    rise = draws.uniform(0.6, 1.3)
    k = max(k, 14.0)
    wide_b = MARGIN_M + a + rows_b * module  # the spine lies west of the second block
    tall_a = MARGIN_M + rows_a * module
    width = wide_b + k * ratio
    height = tall_a + k * rise + a
    aisles: list[Aisle] = []
    runs: list[Run] = []
    islands: list[Island] = []
    for i in range(rows_a):
        middle = MARGIN_M + i * module + d + a / 2
        aisles.append(Aisle((MARGIN_M, middle), (width - MARGIN_M, middle), a))
        runs += _runs(len(aisles) - 1, width - 2 * MARGIN_M)
        for j, r0 in enumerate((middle - a / 2 - d, middle + a / 2)):
            islands += _row_islands(draws, f"a{i}_{j}", MARGIN_M + a, width - MARGIN_M, r0, r0 + d)
    low = MARGIN_M + (rows_a - 1) * module + d + a / 2
    high = height - a / 2 - MARGIN_M
    for i in range(rows_b):
        middle = MARGIN_M + a + i * module + d + a / 2
        aisles.append(Aisle((middle, low), (middle, high), a))
        runs += [Run(len(aisles) - 1, side, tall_a - low, high - low - a / 2) for side in (1, -1)]
        for j, r0 in enumerate((middle - a / 2 - d, middle + a / 2)):
            islands += _row_islands(
                draws, f"b{i}_{j}", tall_a, high - a / 2, r0, r0 + d, along_x=False
            )
    x_spine = MARGIN_M + a / 2
    cross = [Aisle((x_spine, 0.0), (x_spine, height), a), Aisle((x_spine, high), (wide_b, high), a)]
    outline: Polygon = (
        (0.0, 0.0),
        (width, 0.0),
        (width, tall_a),
        (wide_b + MARGIN_M, tall_a),
        (wide_b + MARGIN_M, height),
        (0.0, height),
    )
    roads = [((x_spine, 0.0), (0.0, -1.0), a, 0)]
    if draws.chance(0.4):
        roads.append(((x_spine, height), (0.0, 1.0), a, 0))
    if draws.chance(0.4):
        outline = _chamfer(outline, [0, 1, 2, 4], int(draws.shape.integers(4)),
                           draws.uniform(4.0, 12.0), _ways_kept(aisles, cross, roads))  # fmt: skip
    aisles += cross
    gap = FOOTWAY_M + draws.uniform(0.0, 4.0)
    x0, y0 = wide_b + MARGIN_M + gap, tall_a + gap
    x1 = x0 + max(6.0, (width - x0) * draws.uniform(0.7, 1.0))
    y1 = y0 + max(6.0, (height - y0) * draws.uniform(0.6, 1.1))
    buildings = [rectangle(x0, y0, x1, y1)]
    # the door is in the middle of a wall that faces the rows
    door = ((x0 + x1) / 2, y0) if draws.chance(0.5) else (x0, (y0 + y1) / 2)
    return Plan(outline, aisles, runs, door, draws.width, d, roads, islands, buildings)


# --------------------------------------------------------------------------- ring


def ring(draws: Draws, bays: int, k: float) -> Plan:
    """A loop aisle with bays round the edge and rows in the middle, a building beside it."""
    d = draws.depth
    one_way = draws.chance(0.3)
    a = draws.one_way(90) if one_way else draws.two_way()
    aspect = draws.uniform(1.0, 2.2)
    least = 2 * d + 2 * a + 4.0
    height = k + least
    width = max(height * aspect, least + 8.0)
    inset = MARGIN_M + d + a / 2
    x0, x1, y0, y1 = inset, width - inset, inset, height - inset
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))  # anticlockwise: inside is on the left
    aisles = [Aisle(corners[i], corners[(i + 1) % 4], a, one_way) for i in range(4)]
    runs: list[Run] = []
    islands: list[Island] = []
    for i, aisle in enumerate(aisles):
        runs.append(Run(i, -1, -a / 2, math.dist(aisle.a, aisle.b) + a / 2))
    free = height - 2 * (inset + a / 2)  # between the loop's inner edges
    module = 2 * d + a
    if free >= 2 * d + 1.0:
        for i in (0, 2):
            runs.append(Run(i, 1, a / 2, math.dist(aisles[i].a, aisles[i].b) - a / 2))
        left, right = inset + a / 2, width - inset - a / 2
        inner_rows = max(0, int((free - 2 * d - a) // module))
        spare = free - 2 * d - inner_rows * module
        if inner_rows == 0 and spare >= 1.0:
            gap = min(spare, 6.0)
            y = height / 2 - gap / 2
            islands.append(Island(rectangle(left + 2.0, y, right - 2.0, y + gap),
                                  draws.planting()))  # fmt: skip
        else:
            # equal strips of planting between the double rows
            strip = (spare - a * (inner_rows > 0)) / (inner_rows + 1)
            for n in range(inner_rows):
                middle = inset + a / 2 + d + (strip + module) * n + strip + d + a / 2
                if middle + a / 2 + d > height - inset - a / 2 - d:
                    break
                aisles.append(Aisle((x0, middle), (x1, middle), a))
                runs += _runs(len(aisles) - 1, x1 - x0)
        islands += _row_islands(draws, "mid0", left, right, inset + a / 2, inset + a / 2 + d)
        islands += _row_islands(draws, "mid1", left, right, y1 - a / 2 - d, y1 - a / 2)
    for cx0 in (MARGIN_M, width - MARGIN_M - d):  # planting in the corners of the outer rows
        for cy0 in (MARGIN_M, height - MARGIN_M - d):
            islands.append(Island(rectangle(cx0, cy0, cx0 + d, cy0 + d), "tree"))
    outline: Polygon = rectangle(0.0, 0.0, width, height)
    north = draws.chance(0.5)  # the building north, else south; the way in on the other side
    edge_y, out = (y0, -1.0) if north else (y1, 1.0)
    run_x = x0 if draws.chance(0.5) else x1
    roads = [((run_x, edge_y), (0.0, out), a, -1 if one_way else 0)]
    if draws.chance(0.35) or one_way:
        roads.append(((x1 if run_x == x0 else x0, edge_y), (0.0, out), a, int(one_way)))
    keep = _ways_kept(aisles, [], roads)
    for corner in range(3, -1, -1):  # from the last, so that the earlier corners keep their place
        if draws.chance(0.3):
            outline = _chamfer(outline, [corner], 0, draws.uniform(5.0, 14.0), keep)
    way = (0.0, -1.0) if north else (0.0, 1.0)
    building, door = _building(draws, outline, way, run_x, a)
    buildings = [building]
    return Plan(outline, aisles, runs, door, draws.width, d, roads, islands, buildings)


# --------------------------------------------------------------------------- along a line


def _path(draws: Draws, length: float, bends: int, most_deg: float) -> list[Point]:
    """A line of ``bends + 1`` straight pieces from the origin, turning by at most
    ``most_deg`` at each bend."""
    shares = np.array([draws.uniform(0.6, 1.4) for _ in range(bends + 1)])
    shares = shares / shares.sum()
    heading = 0.0
    points = [(0.0, 0.0)]
    for i, share in enumerate(shares):
        if i:
            turn = draws.uniform(0.35, 1.0) * most_deg
            heading += math.radians(turn if draws.chance(0.5) else -turn)
        direction = (math.cos(heading), math.sin(heading))
        points.append(add(points[-1], direction, length * float(share)))
    return points


def _offset(points: list[Point], distance: list[float]) -> list[Point]:
    """The line moved to its left by ``distance`` (one per point), corners mitred."""
    out = []
    for i, p in enumerate(points):
        before = unit(points[i - 1], p) if i else unit(p, points[i + 1])
        after = unit(p, points[i + 1]) if i + 1 < len(points) else before
        n0, n1 = left_of(before), left_of(after)
        scale = distance[i] / (1.0 + n0[0] * n1[0] + n0[1] * n1[1])
        out.append((p[0] + (n0[0] + n1[0]) * scale, p[1] + (n0[1] + n1[1]) * scale))
    return out


def _lean_depth(draws: Draws, angle: int) -> float:
    """How far from the aisle an angled bay reaches."""
    theta = math.radians(angle)
    return draws.depth * math.sin(theta) + draws.width * math.cos(theta)


def strip(draws: Draws, bays: int, k: float) -> Plan:
    """A narrow lot along one aisle with up to two bends, bays on one side or both; one side
    may run out where the lot tapers."""
    angle = 90
    if draws.chance(0.25):
        angle = 60 if draws.chance(0.6) else 45
    one_way = angle != 90
    a = draws.one_way(angle) if one_way else draws.two_way()
    deep = _lean_depth(draws, angle)
    both = draws.chance(0.8)
    bends = int(draws.shape.integers(0, 3))
    k = max(k, 3.0 * draws.width + 4.0)
    points = _path(draws, k, bends, 24.0)
    full = a / 2 + deep + MARGIN_M
    bare = a / 2 + MARGIN_M
    right = [full if both else bare] * len(points)
    if both and draws.chance(0.55):
        end = 0 if draws.chance(0.5) else len(points) - 1
        right[end] = bare + draws.uniform(0.0, 0.4) * deep
    upper = _offset(points, [full] * len(points))
    lower = _offset(points, [-r for r in right])
    outline = tuple(lower + upper[::-1])
    aisles = [Aisle(p, q, a, one_way) for p, q in itertools.pairwise(points)]
    runs: list[Run] = []
    for i, aisle in enumerate(aisles):
        runs += _runs(i, math.dist(aisle.a, aisle.b), angle, (1, -1) if both else (1,))
    islands: list[Island] = []
    if len(aisles) == 1:
        islands += _row_islands(draws, "n", 0.0, k, a / 2, a / 2 + deep)
    first, last = unit(points[0], points[1]), unit(points[-2], points[-1])
    roads = [(points[0], (-first[0], -first[1]), a, -int(one_way))]
    if draws.chance(0.5) or one_way:
        roads.append((points[-1], last, a, int(one_way)))
    buildings: list[Polygon] = []
    door = points[0] if draws.chance(0.5) else points[-1]
    if draws.chance(0.5):
        along = unit(points[0], points[-1])
        side = left_of(along)
        edge = upper
        if draws.chance(0.5):
            side, edge = (-side[0], -side[1]), lower
        mid = ((points[0][0] + points[-1][0]) / 2, (points[0][1] + points[-1][1]) / 2)
        half = k * draws.uniform(0.15, 0.35)
        depth_m = draws.uniform(8.0, 16.0)
        reach = max(p[0] * side[0] + p[1] * side[1] for p in edge)
        base = add(mid, side, reach - (mid[0] * side[0] + mid[1] * side[1]) + FOOTWAY_M)
        near = (add(base, along, -half), add(base, along, half))
        four = (*near, add(near[1], side, depth_m), add(near[0], side, depth_m))
        buildings.append(four if side == left_of(along) else four[::-1])
        door = base
    return Plan(outline, aisles, runs, door, draws.width, draws.depth, roads, islands, buildings)


def roadside(draws: Draws, bays: int, k: float) -> Plan:
    """A road through the scene with parallel bays, or echelon bays on a one-way road, in
    groups between kerb build-outs, houses along it."""
    dims = draws.dims
    angle = 0
    if draws.chance(0.3):
        angle = 60 if draws.chance(0.5) else 45
    one_way = angle != 0
    a = draws.one_way(angle) if one_way else draws.two_way()
    deep = dims.parallel_m[1] if angle == 0 else _lean_depth(draws, angle)
    step = dims.parallel_m[0] if angle == 0 else draws.width / math.sin(math.radians(angle))
    both = draws.chance(0.55)
    bends = int(draws.shape.integers(0, 2))
    k = max(k, 20.0)
    points = _path(draws, k, bends, 15.0)
    upper = _offset(points, [a / 2 + deep + MARGIN_M] * len(points))
    lower = _offset(points, [-(a / 2 + (deep if both else 0.0) + MARGIN_M)] * len(points))
    outline = tuple(lower + upper[::-1])
    aisles = [Aisle(p, q, a, one_way) for p, q in itertools.pairwise(points)]
    runs: list[Run] = []
    islands: list[Island] = []
    names: tuple[Planting, ...] = ("tree", "grass", "shrubs", "tree")
    for i, aisle in enumerate(aisles):
        length = math.dist(aisle.a, aisle.b)
        t = unit(aisle.a, aisle.b)
        for side in (1, -1) if both else (1,):
            n = left_of(t)
            n = (n[0] * side, n[1] * side)
            rng = draws.at(f"road{i}_{side}")
            s = float(rng.uniform(0.0, 8.0))
            while s < length:
                stop = s + float(rng.integers(3, 8)) * step + (0.0 if angle == 0 else deep)
                runs.append(Run(i, side, s, min(stop, length), angle))
                wide = float(rng.uniform(2.0, 6.0))
                kind = names[int(rng.integers(len(names)))]
                if stop + wide < length - 1.0:
                    base = add(add(aisle.a, t, stop), n, a / 2)
                    far = add(base, t, wide)
                    islands.append(Island((base, far, add(far, n, deep), add(base, n, deep)), kind))
                s = stop + wide
    first, last = unit(points[0], points[1]), unit(points[-2], points[-1])
    roads = [
        (points[0], (-first[0], -first[1]), a, -int(one_way)),
        (points[-1], last, a, int(one_way)),
    ]
    buildings, drives = _houses(draws, points, a / 2 + (deep if both else 0.0))
    door = points[len(points) // 2]
    return Plan(
        outline, aisles, runs, door, draws.width, draws.depth, roads, islands, buildings, drives
    )


def _houses(
    draws: Draws, points: list[Point], road_side_m: float
) -> tuple[list[Polygon], list[Polygon]]:
    """Houses in a line south of a road, set back behind front gardens, each with its drive."""
    setback = draws.uniform(5.0, 9.0)
    houses: list[Polygon] = []
    drives: list[Polygon] = []
    for i, (p, q) in enumerate(itertools.pairwise(points)):
        t = unit(p, q)
        out = (t[1], -t[0])
        rng = draws.at(f"houses{i}")
        s = float(rng.uniform(2.0, 8.0))
        while True:
            wide, deep = float(rng.uniform(13.0, 16.0)), float(rng.uniform(10.0, 13.0))
            if s + wide > math.dist(p, q) - 2.0:
                break
            front = add(add(p, t, s), out, road_side_m + setback)
            corners = (front, add(front, out, deep))
            houses.append(
                (corners[0], corners[1], add(corners[1], t, wide), add(corners[0], t, wide))
            )
            edge = add(add(p, t, s + 0.3), out, abs(road_side_m))
            end = add(add(p, t, s + 0.3), out, road_side_m + setback + 1.5)  # to the wall
            drives.append((edge, end, add(end, t, 3.0), add(edge, t, 3.0)))
            s += wide + float(rng.uniform(3.0, 9.0))
    return houses, drives


@dataclass(frozen=True)
class LayoutType:
    build: Callable[[Draws, int, float], Plan]
    weight: float
    """Its share of ``any``."""
    least: int
    most: int
    """The numbers of bays it can be asked for."""


TYPES: dict[str, LayoutType] = {
    "blocks": LayoutType(blocks, 0.35, 24, 400),
    "angled": LayoutType(angled, 0.15, 8, 400),
    "l_shape": LayoutType(l_shape, 0.12, 30, 400),
    "ring": LayoutType(ring, 0.15, 30, 400),
    "strip": LayoutType(strip, 0.13, 4, 100),
    "roadside": LayoutType(roadside, 0.10, 4, 60),
}
