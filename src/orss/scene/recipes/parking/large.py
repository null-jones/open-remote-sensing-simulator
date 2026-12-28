"""A large car park made to a ground size: the ``large`` layout.

The other layout types grow to hold a number of bays; this one fills ``width_m`` by ``depth_m``
and holds what fits. A store stands along one edge with a road before it; drive-through aisles
with planted strips run up to it from the street, cross aisles part the rest into sections, and a
big lot has a loop round its edge. Each section draws its own row direction (or angled rows),
island spacing, planting, how full it is and how worn its paint and surface are. All amounts are
chosen; they follow no survey.

The frame before turning: x east from 0 to ``width_m``, y north from 0 to ``depth_m``, the store
beyond the north edge and the street beyond the south edge.
"""

import itertools
import math
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from orss.scene.recipes._common import stream
from orss.scene.recipes._parking import accessible_bays
from orss.scene.recipes.parking.boxes import inscribed
from orss.scene.recipes.parking.build import (
    _FAR_M,
    _chamfer_free,
    _cut,
    _edge_planting,
    _footpaths,
    _merged,
    _mirrored,
    _ray,
    _street,
    _turning_places,
)
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Polygon,
    add,
    bounds,
    contains_point,
    left_of,
    overlaps,
    rectangle,
    segment_box,
    shrunk,
    unit,
)
from orss.scene.recipes.parking.site import (
    DIMS,
    Aisle,
    Bay,
    Dims,
    Island,
    Planting,
    Run,
    Site,
    Zone,
    fill,
    moved,
    turned,
)

__all__ = ["LEAST_SIDE_M", "MOST_SIDE_M", "make_large"]

LEAST_SIDE_M = 32.0
MOST_SIDE_M = 260.0
"""The sides a large lot may have, in metres: under 32 m there is no room for a drive and two
rows, and 260 m square holds some 2,000 bays."""

_MARGIN_M = 0.3
_LOOP_FROM_M = 58.0
"""A lot whose sides are both this long has a loop road with bays round the edge."""
_WALK_WIDE_M = 2.6
_CROSSING_WIDE_M = 3.0
_WALK_COLUMN_M = 14.0
"""The narrowest column of sections that can have the walkway."""
_LANE_MOST_M = 7.0
_ONE_WAY_MOST_M = 5.0
"""The widest two-way and one-way lanes of a large lot (chosen)."""
_MEDIAN_WIDE_M = 2.4
_ANGLED_FROM_M = 24.0
"""The shortest section with angled rows: five bays and an island at each end."""
_LEAST_ROW = 5
"""The fewest bays of an angled row."""
_MEDIAN_FROM_M = 9.0
"""The shortest island that may stand by a lane with no bay against its side."""
_STRIPS_FROM_M = 70.0
"""Drive-throughs of a lot this wide have planted strips beside them."""


@dataclass(frozen=True)
class _Cell:
    """A section between driving lanes: its box, and on which sides a lane runs."""

    x0: float
    x1: float
    y0: float
    y1: float
    west: float | None
    """The x of the centre line of the lane west of it, ``None`` at the edge of the lot."""
    east: float | None
    south: float | None
    north: float | None


@dataclass
class _Draft:
    aisles: list[Aisle]
    runs: list[Run]
    zone_of: list[int]
    """The section of each run."""
    islands: list[Island]
    paths: list[Polygon]


def _box_of(cell: _Cell, along_x: bool, u0: float, u1: float, v0: float, v1: float) -> Polygon:
    """A rectangle of a section, ``u`` along its rows and ``v`` across them."""
    if along_x:
        return rectangle(u0, v0, u1, v1)
    return rectangle(v0, u0, v1, u1)


def _islands_of_row(
    rng: np.random.Generator,
    cell: _Cell,
    along_x: bool,
    u: tuple[float, float],
    v: tuple[float, float],
    spacing: float,
    wide: float,
    planting: Planting,
    ends: tuple[bool, bool],
) -> list[Island]:
    """Islands at the ends of a row that ``ends`` names and every ``spacing`` metres along it."""
    lo, hi = u
    out = []
    at = [place for place, end in zip((lo, hi - wide), ends, strict=True) if end]
    x = lo + spacing * float(rng.uniform(0.6, 1.1))
    while x < hi - wide - 0.55 * spacing:
        at.append(x)
        x += spacing * float(rng.uniform(0.85, 1.15))
    for place in at:
        kind = planting if rng.random() < 0.7 else ("shrubs" if rng.random() < 0.5 else "grass")
        out.append(Island(_box_of(cell, along_x, place, place + wide, *v), kind))
    return out


@dataclass(frozen=True)
class _Sizes:
    """The sizes of one lot's rows and lanes, in metres."""

    bay_m: float
    """The width of a bay."""
    depth_m: float
    lane_m: float
    """A two-way lane."""
    one_way_m: float


@dataclass(frozen=True)
class _Side:
    """One side of a section across its rows: where it starts and the lane there, if rows can
    stand against it."""

    at: float
    lane: float | None


def _sides(cell: _Cell, along_x: bool, strips: set[float], lane_m: float) -> tuple[_Side, _Side]:
    """The two sides of a section across its rows. A lane with a planted strip beside it
    serves no row."""
    low, high = (cell.y0, cell.y1) if along_x else (cell.x0, cell.x1)
    before, after = (cell.south, cell.north) if along_x else (cell.west, cell.east)
    if not along_x:
        before = None if before in strips else before
        after = None if after in strips else after
    return (
        _Side(low if before is None else before + lane_m / 2, before),
        _Side(high if after is None else after - lane_m / 2, after),
    )


def _row_depth(way: str, size: _Sizes) -> tuple[int, float, float]:
    """``(angle, depth of a row, width of its lane)`` of the rows within a section."""
    if way != "angled":
        return 90, size.depth_m, size.lane_m
    theta = math.radians(60)
    deep = size.depth_m * math.sin(theta) + size.bay_m * math.cos(theta)
    return 60, deep, size.one_way_m


def _stack(
    cell: _Cell, way: str, size: _Sizes, strips: set[float]
) -> tuple[bool, bool, int, bool, float]:
    """How many rows fit across a section: ``(a row against the lower lane, one against the
    upper, whole modules of row, lane, row, one more row with its lane, what is over)``."""
    low, high = _sides(cell, way != "ns", strips, size.lane_m)
    _, deep, lane = _row_depth(way, size)
    room = high.at - low.at + 1e-6
    under = low.lane is not None and room >= size.depth_m
    over = high.lane is not None and room >= size.depth_m * (1 + under)
    rest = room - size.depth_m * (under + over)
    module = 2 * deep + lane
    count = max(0, int(rest // module))
    rest -= count * module
    half = rest >= deep + lane
    if half:
        rest -= deep + lane
    return under, over, count, half, max(0.0, rest - 1e-6)


def _holds(cell: _Cell, way: str, size: _Sizes, strips: set[float]) -> int:
    """About how many bays a section holds with its rows ``way``; 0 where angled rows would
    not be whole rows."""
    under, over, count, half, _ = _stack(cell, way, size, strips)
    length = (cell.x1 - cell.x0) if way != "ns" else (cell.y1 - cell.y0)
    edge = max(0, int((length - 3.0) // size.bay_m))
    inner = 2 * count + half
    if way == "angled":
        if length < _ANGLED_FROM_M or not inner:
            return 0
        return (under + over) * edge + inner * max(0, int((length - 8.0) // (size.bay_m * 1.155)))
    return (under + over + inner) * edge


def _fill_cell(
    draft: _Draft,
    zone: int,
    cell: _Cell,
    way: str,
    size: _Sizes,
    lanes: dict[tuple[bool, float], int],
    strips: set[float],
    rng: np.random.Generator,
) -> None:
    """Rows across one section, ``way`` ``'ew'``, ``'ns'`` or ``'angled'`` (rows east-west,
    leaning): back to back with lanes of ordinary width between, and a row against each lane
    that bounds the section. What is over becomes planted medians and slightly wider lanes."""
    along_x = way != "ns"
    angle, deep, lane_m = _row_depth(way, size)
    lo, hi = (cell.x0, cell.x1) if along_x else (cell.y0, cell.y1)
    low, high = _sides(cell, along_x, strips, size.lane_m)
    before, after = (cell.west, cell.east) if along_x else (cell.south, cell.north)
    under, over, count, half, rest = _stack(cell, way, size, strips)

    # from the lower side up: "E" a row against a bounding lane, "r" and "u" the rows below
    # and above a lane of the section, "A" that lane
    parts = [["r", "A", "u"] for _ in range(count)]
    if half:
        at = int(rng.integers(count + 1))
        if at == 0 and low.lane is None:
            lower = True
        elif at == count and high.lane is None:
            lower = False
        elif at in (0, count) and count:
            lower = at == 0
        else:
            lower = bool(rng.random() < 0.5)
        parts.insert(at, ["r", "A"] if lower else ["A", "u"])
    items = (["E"] if under else []) + [x for part in parts for x in part] + (["F"] if over else [])
    if not items:
        return
    gaps = [0.0] * (len(items) + 1)
    medians = [i for i in range(1, len(items)) if "A" not in (items[i - 1], items[i])]
    lane_count = items.count("A")
    wider = 0.0
    if medians:
        each = min(rest / len(medians), _MEDIAN_WIDE_M)
        for i in medians:
            gaps[i] = each
        rest -= each * len(medians)
    if lane_count:
        most = _ONE_WAY_MOST_M if way == "angled" else _LANE_MOST_M
        wider = min(rest / lane_count, max(0.0, most - lane_m))
        rest -= wider * lane_count
    if low.lane is None:
        gaps[0] = rest
    elif high.lane is None:
        gaps[-1] = rest
    elif medians:
        for i in medians:
            gaps[i] += rest / len(medians)

    # a row that runs up to a planted strip needs no island of its own beside it
    ends = (before not in strips, after not in strips) if along_x else (True, True)
    spacing = float(rng.uniform(14.0, 30.0)) * size.bay_m / 2.5
    wide = round(float(rng.uniform(1.1, 2.0)), 2)
    planting: Planting = ("tree", "tree", "shrubs", "grass")[int(rng.integers(4))]
    east = rng.random() < 0.5
    starts: list[float] = []
    sizes = [size.depth_m if x in "EF" else (lane_m + wider if x == "A" else deep) for x in items]
    v = low.at
    for gap, take in zip(gaps, sizes, strict=False):
        v += gap
        starts.append(v)
        v += take

    numbers: dict[int, int] = {}
    for i, item in enumerate(items):
        if item != "A":
            continue
        line = starts[i] + sizes[i] / 2
        start = before if before is not None else lo
        end = after if after is not None else hi
        a_end, b_end = (start, line), (end, line)
        if not along_x:
            a_end, b_end = (line, start), (line, end)
        one_way = way == "angled"
        if one_way and (len(numbers) % 2 == 0) != east:
            a_end, b_end = b_end, a_end
        numbers[i] = len(draft.aisles)
        draft.aisles.append(Aisle(a_end, b_end, sizes[i], one_way))

    for i, item in enumerate(items):
        if i in medians and gaps[i] >= 1.0:
            top = starts[i] - 0.1
            box = _box_of(cell, along_x, lo + 0.3, hi - 0.3, top - gaps[i] + 0.2, top)
            draft.islands.append(Island(box, planting))
        if item == "A":
            continue
        if item in "EF":
            side = low if item == "E" else high
            assert side.lane is not None  # noqa: S101
            number = lanes[along_x, side.lane]
            rows_angle = 90
        else:
            number = numbers[i + 1 if item == "r" else i - 1]
            rows_angle = angle
        aisle = draft.aisles[number]
        t = unit(aisle.a, aisle.b)
        normal = left_of(t)
        middle = starts[i] + sizes[i] / 2
        line = aisle.a[1] if along_x else aisle.a[0]
        towards = 1.0 if middle > line else -1.0
        leftward = normal[1] if along_x else normal[0]
        s = []
        for u in (lo, hi):
            point = (u, line) if along_x else (line, u)
            s.append((point[0] - aisle.a[0]) * t[0] + (point[1] - aisle.a[1]) * t[1])
        draft.runs.append(
            Run(number, 1 if leftward * towards > 0 else -1, min(s), max(s), rows_angle)
        )
        draft.zone_of.append(zone)
        draft.islands += _islands_of_row(
            rng, cell, along_x, (lo, hi), (starts[i], starts[i] + sizes[i]),
            spacing if rows_angle == 90 else math.inf, wide, planting, ends,
        )  # fmt: skip


def _fitted(
    splits: list[float], low: float, high: float, south: bool, d: float, a: float
) -> list[float]:
    """The cross lanes moved so that rows fill each section below the last exactly: rows
    against its lanes and whole modules between. ``south``: a lane runs along ``low``."""
    out: list[float] = []
    at = low
    for i, y in enumerate(splits):
        lane_below = south or i > 0
        start = at + a / 2 if lane_below else at
        edges = d * (1 + lane_below)
        fits = [edges + k * (2 * d + a) + h * (d + a) for k in range(16) for h in (0, 1)]
        room = y - a / 2 - start
        fit = min(fits, key=lambda f: abs(f - room))
        at = start + fit + a / 2 + 0.01
        if at > high - 2 * d - a:  # no room for the section above
            break
        out.append(at)
    return out


def _walk_x(columns: list[tuple[float, float]], door_x: float) -> float | None:
    """Where the walkway runs from the store to the street: in the column of sections before
    the door if it is wide enough, else in the widest; ``None`` if none is. In a narrow column
    it keeps to one side, so that the rows there keep their length."""
    wide = [c for c in columns if c[1] - c[0] >= _WALK_COLUMN_M]
    if not wide:
        return None
    x0, x1 = next((c for c in wide if c[0] <= door_x <= c[1]), max(wide, key=lambda c: c[1] - c[0]))
    if x1 - x0 < 24.0:
        return x0 + 1.5 if door_x - x0 < x1 - door_x else x1 - 1.5
    return min(max(door_x, x0 + 8.0), x1 - 8.0)


def _walk(aisles: list[Aisle], x: float, top: float) -> tuple[list[Polygon], list[Polygon]]:
    """``(strips, crossings)`` of a walkway along ``x`` from the lot's south edge to ``top``:
    a strip between each two lanes and a crossing over each lane, so that every strip and
    crossing ends on another, on the store's footway or at the edge of the lot by the street.

    A crossing is a rectangle whose first edge and third edge are its two ends."""
    half = _WALK_WIDE_M / 2
    spans: list[tuple[float, float]] = []
    for aisle in aisles:
        (ax, ay), (bx, by) = aisle.a, aisle.b
        if abs(ay - by) < 1e-6 and min(ax, bx) - half <= x <= max(ax, bx) + half:
            spans.append((ay - aisle.width_m / 2, ay + aisle.width_m / 2))
    merged: list[tuple[float, float]] = []
    for low, high in sorted(spans):
        if merged and low < merged[-1][1] + 0.6:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    strips: list[Polygon] = []
    crossings: list[Polygon] = []
    at = 0.05  # just on the paving
    for low, high in merged:
        strips.append(rectangle(x - half, at, x + half, low))
        wide = _CROSSING_WIDE_M / 2
        crossings.append(((x - wide, high), (x + wide, high), (x + wide, low), (x - wide, low)))
        at = high
    strips.append(rectangle(x - half, at, x + half, top))
    return strips, crossings


def _ways_of(
    cells: list[_Cell],
    size: _Sizes,
    strips: set[float],
    walk_x: float | None,
    rng: np.random.Generator,
) -> list[str]:
    """A row direction for each section, among those that hold nearly as many bays as the
    best; not all alike where another direction holds enough."""
    holds = []
    for cell in cells:
        ways = ["ew", "ns", "angled"]
        if walk_x is not None and cell.x0 <= walk_x <= cell.x1:
            ways = ["ew"]  # rows along the walkway, or leaning, would be cut to pieces by it
        holds.append({way: _holds(cell, way, size, strips) for way in ways})
    out = []
    for found in holds:
        best = max(found.values())
        options = [w for w, n in found.items() if n >= (0.75 if w == "angled" else 0.85) * best]
        out.append(options[int(rng.integers(len(options)))])
    if len(cells) > 1 and len(set(out)) == 1:
        for i in rng.permutation(len(cells)):
            best = max(holds[i].values())
            others = [w for w, n in holds[i].items() if w != out[i] and n >= 0.7 * best > 0]
            if others:
                out[i] = others[0]
                break
    return out


def _splits(low: float, high: float, parts: int, rng: np.random.Generator) -> list[float]:
    """``parts - 1`` places that cut ``low`` to ``high`` into uneven parts."""
    share = rng.uniform(0.75, 1.25, parts)
    return [float(low + (high - low) * s) for s in np.cumsum(share / share.sum())[:-1]]


@dataclass
class _Lot:
    outline: Polygon
    draft: _Draft
    cells: list[_Cell]
    roads: list[tuple[tuple[float, float], tuple[float, float], float, int]]
    buildings: list[Polygon]
    door: tuple[float, float]
    bay_width_m: float
    bay_depth_m: float
    drives: int
    """The drive-throughs: the aisles after the first, this many."""
    walk_x: float | None
    crossings: list[Polygon]


def _through(aisles: list[Aisle]) -> list[Aisle]:
    """Each lane that ends on the middle of another, 0.5 m longer: what reads where lanes join
    (the turning places of dead ends) then finds the joint."""

    def on(p: tuple[float, float], other: Aisle) -> bool:
        t = unit(other.a, other.b)
        along = (p[0] - other.a[0]) * t[0] + (p[1] - other.a[1]) * t[1]
        off = (p[0] - other.a[0]) * t[1] - (p[1] - other.a[1]) * t[0]
        return abs(off) < 1e-6 and 0.01 < along < math.dist(other.a, other.b) - 0.01

    out = []
    for aisle in aisles:
        t = unit(aisle.a, aisle.b)
        ends = []
        for end, sign in ((aisle.a, -1.0), (aisle.b, 1.0)):
            met = any(on(end, other) for other in aisles if other is not aisle)
            ends.append(add(end, t, 0.5 * sign) if met else end)
        out.append(replace(aisle, a=ends[0], b=ends[1]))
    return out


def _layout(seed: int, width_m: float, depth_m: float, dims: Dims) -> _Lot:
    rng = stream(seed, "large_shape")
    w = round(dims.bay_width_m * float(rng.uniform(1.0, 1.04)), 3)
    d = round(dims.bay_depth_m * float(rng.uniform(1.0, 1.03)), 3)
    a = round(min(dims.two_way_m * float(rng.uniform(1.0, 1.08)), _LANE_MOST_M), 2)
    wanted = dims.one_way(60) * float(rng.uniform(1.0, 1.1))
    one_way = round(min(max(wanted, 4.0), _ONE_WAY_MOST_M), 2)
    width, height, m = width_m, depth_m, _MARGIN_M
    loop = min(width, height) >= _LOOP_FROM_M
    front = height - m - d - a / 2  # the road before the store, a row of bays north of it
    south = m + d + a / 2 if loop else None
    west = m + d + a / 2 if loop else None
    east = width - m - d - a / 2 if loop else None
    x_lo = west if west is not None else m
    x_hi = east if east is not None else width - m
    y_lo = south if south is not None else m

    drives = 1 if width < 125.0 else (2 if width < 215.0 else 3)
    if drives == 1:
        # near the middle where a narrow lot has no loop: a lane longer than 25 m past the
        # drive-through would need a turning place
        lo, hi = x_lo + 0.34 * (x_hi - x_lo), x_lo + 0.66 * (x_hi - x_lo)
        if not loop:
            lo, hi = max(lo, x_hi - 25.0), min(hi, x_lo + 25.0)
        spines = [float(rng.uniform(lo, hi)) if lo < hi else (x_lo + x_hi) / 2]
    else:
        spines = _splits(x_lo, x_hi, drives + 1, rng)
    deep = front - y_lo
    crosses = _splits(y_lo, front, 1 + sum(deep >= least for least in (52.0, 100.0, 150.0)), rng)
    crosses = _fitted(crosses, y_lo, front, south is not None, d, a)
    strip = float(rng.uniform(1.6, 2.4)) if width >= _STRIPS_FROM_M else 0.0

    draft = _Draft([], [], [], [], [])
    draft.aisles.append(Aisle((x_lo, front), (x_hi, front), a))
    for x in spines:
        draft.aisles.append(Aisle((x, y_lo), (x, front), a))
    for y in crosses:
        draft.aisles.append(Aisle((x_lo, y), (x_hi, y), a))
    if loop:
        assert west is not None  # noqa: S101
        assert east is not None  # noqa: S101
        assert south is not None  # noqa: S101
        draft.aisles += [
            Aisle((west, south), (east, south), a),
            Aisle((west, south), (west, front), a),
            Aisle((east, south), (east, front), a),
        ]
    boundary = -1  # the section of the bays along the edge
    # the rows outside the lanes round the lot, and north of the store's road
    outer: list[tuple[Aisle, int]] = []
    if loop:
        outer = [
            (draft.aisles[-3], -1),
            (draft.aisles[-2], 1),
            (draft.aisles[-1], -1),
        ]
    outer.append((draft.aisles[0], 1))
    index = {id(x): n for n, x in enumerate(draft.aisles)}
    for aisle, side in outer:
        length = math.dist(aisle.a, aisle.b)
        past = a / 2 if loop else 0.0  # into the corner, where another lane turns in
        draft.runs.append(Run(index[id(aisle)], side, -past, length + past, 90))
        draft.zone_of.append(boundary)

    xs: list[tuple[float, float | None]] = [(x_lo, west), *((x, x) for x in spines), (x_hi, east)]
    ys: list[tuple[float, float | None]] = [
        (y_lo, south), *((y, y) for y in crosses), (front, front)
    ]  # fmt: skip
    cells = []
    for (xa, west_of), (xb, east_of) in itertools.pairwise(xs):
        for (ya, south_of), (yb, north_of) in itertools.pairwise(ys):
            x0 = xa if west_of is None else xa + a / 2 + (strip if west_of in spines else 0.2)
            x1 = xb if east_of is None else xb - a / 2 - (strip if east_of in spines else 0.2)
            y0 = ya if south_of is None else ya + a / 2 + 0.2
            y1 = yb if north_of is None else yb - a / 2 - 0.2
            cells.append(_Cell(x0, x1, y0, y1, west_of, east_of, south_of, north_of))
    store_wide = min(width, float(rng.uniform(0.45, 0.95)) * width)
    store_deep = float(rng.uniform(14.0, max(15.0, min(34.0, 0.3 * height))))
    left = float(rng.uniform(0.0, width - store_wide))
    walk = float(rng.uniform(3.0, 4.5))
    door_x = left + store_wide * float(rng.uniform(0.3, 0.7))
    walk_x = _walk_x(sorted({(c.x0, c.x1) for c in cells}), door_x)
    size = _Sizes(w, d, a, one_way)
    planted = set(spines) if strip else set()
    # the lane along each line that bounds a section, by whether it runs east-west
    lanes: dict[tuple[bool, float], int] = {}
    for n, aisle in enumerate(draft.aisles):
        along_x = aisle.a[1] == aisle.b[1]
        lanes[along_x, aisle.a[1] if along_x else aisle.a[0]] = n
    ways = _ways_of(cells, size, planted, walk_x, rng)
    for zone, (cell, way) in enumerate(zip(cells, ways, strict=True)):
        _fill_cell(draft, zone, cell, way, size, lanes, planted, stream(seed, f"large_cell_{zone}"))

    # planted strips beside the drive-throughs, broken where an aisle joins
    if strip:
        names: tuple[Planting, ...] = ("tree", "tree", "grass", "shrubs")
        planting = names[int(rng.integers(len(names)))]
        for x in spines:
            for sign in (-1.0, 1.0):
                x0 = x + sign * (a / 2 + 0.15)
                x1 = x + sign * (a / 2 + strip - 0.25)
                cuts = [y_lo - a, *(y for y, _ in ys)]
                mouths = sorted(
                    {(o.a[1], o.width_m) for o in draft.aisles if abs(o.a[1] - o.b[1]) < 1e-6}
                )
                edges = [(y - wide / 2 - 1.0, y + wide / 2 + 1.0) for y, wide in mouths]
                start = cuts[1] if south is None else south + a / 2 + 0.4
                top = front - a / 2 - 0.4
                for lo_edge, hi_edge in [*edges, (top, top)]:
                    if min(lo_edge, top) - start > 2.5:
                        draft.islands.append(
                            Island(
                                rectangle(min(x0, x1), start, max(x0, x1), min(lo_edge, top)),
                                planting,
                            )
                        )
                    start = max(start, hi_edge)

    draft.aisles[:] = _through(draft.aisles)
    outline: Polygon = rectangle(0.0, 0.0, width, height)
    for corner in (0, 1):  # a cut corner on the street's side
        if rng.random() < 0.3:
            outline = _chamfer_free(
                outline, corner, float(rng.uniform(5.0, 12.0)), draft.aisles
            )  # fmt: skip

    building = rectangle(left, height + walk, left + store_wide, height + walk + store_deep)
    reach = (left - 1.0, left + store_wide + 1.0)
    strips: list[Polygon] = []
    crossings: list[Polygon] = []
    if walk_x is not None:  # the store's footway reaches the walkway
        reach = (min(reach[0], walk_x - 2.0), max(reach[1], walk_x + 2.0))
        strips, crossings = _walk(draft.aisles, walk_x, height - 0.05)
    draft.paths += strips
    draft.paths.append(rectangle(reach[0], height + 0.05, reach[1], height + walk))
    door = (door_x, height)

    roads = [((spines[0], y_lo), (0.0, -1.0), a, 0)]
    if len(spines) > 1:
        roads.append(((spines[-1], y_lo), (0.0, -1.0), a, 0))
    if loop:
        assert west is not None  # noqa: S101
        assert east is not None  # noqa: S101
        for x, way_out in ((west, -1.0), (east, 1.0)):
            if rng.random() < (0.45 if len(roads) > 1 else 0.7):
                y = float(rng.choice(crosses)) if crosses else float(rng.uniform(y_lo, front))
                roads.append(((x, y), (way_out, 0.0), a, 0))
    return _Lot(
        outline, draft, cells, roads, [building], door, w, d, len(spines), walk_x, crossings
    )


def _spread(
    rng: np.random.Generator, bays: tuple[Bay, ...], usable: list[int], count: int, apart_m: float
) -> list[int]:
    """``count`` of ``usable`` bays, no two within ``apart_m``."""
    out: list[int] = []
    for i in rng.permutation(usable):
        if len(out) >= count:
            break
        if all(math.dist(bays[i].centre, bays[j].centre) > apart_m for j in out):
            out.append(int(i))
    return sorted(out)


def _has_its_place(island: Polygon, rows: Occupied, bound: Occupied, main: Occupied) -> bool:
    """Whether an island ends or parts a row, its long side by a bay; or is a long strip along
    the edge of the lot; or is a median of some length beside a main lane with bays near."""
    box = inscribed(island)
    theta = math.radians(box.angle_deg)
    across = (-math.sin(theta), math.cos(theta))

    def bay_within(reach_m: float) -> bool:
        middle = (box.x, box.y)
        out = box.width_m / 2 + reach_m
        return rows.hits(
            segment_box(add(middle, across, -out), add(middle, across, out), box.length_m * 0.6)
        )

    if bay_within(0.8):
        return True
    if box.length_m < _MEDIAN_FROM_M:
        return False
    shape = shrunk(island, -0.6)
    return bound.hits(shape) or (main.hits(shape) and bay_within(8.0))


def make_large(
    width_m: float, depth_m: float, standard: str, seed: int, heading_deg: float | None = None
) -> Site:
    """A large car park about ``width_m`` by ``depth_m`` metres, turned ``heading_deg``
    anticlockwise (drawn from the seed if ``None``), its middle at the origin.

    Args:
        width_m: the lot's side along the store front, ``LEAST_SIDE_M`` to ``MOST_SIDE_M``.
        depth_m: the other side, towards the street.
        standard: bay sizes, a key of ``DIMS``.
        seed: everything else is drawn from it.
        heading_deg: turn of the site.
    """
    dims = DIMS[standard]
    lot = _layout(seed, width_m, depth_m, dims)
    draft = lot.draft
    ways = [segment_box(s, add(s, way, _FAR_M), wide) for s, way, wide, _ in lot.roads]
    plan_roads = lot.roads
    rays = [_ray(*road) for road in plan_roads]
    turns = _turning_places(draft.aisles, rays, lot.outline, lot.bay_depth_m)

    taken = Occupied()
    for polygon in (*(segment_box(x.a, x.b, x.width_m) for x in draft.aisles), *ways, *turns):
        taken.add(polygon)
    islands: list[Island] = []
    paths: list[Polygon] = []
    walk = draft.paths[-1]  # before the store, off the lot
    for path in draft.paths[:-1]:
        paths.append(path)
        taken.add(path)
    for island in draft.islands:
        if not taken.hits(island.polygon) and all(
            contains_point(lot.outline, p) for p in shrunk(island.polygon, 0.05)
        ):
            islands.append(island)
            taken.add(island.polygon)

    keep = [*(i.polygon for i in islands), *paths, *ways, *turns]

    def placed(accessible: int) -> tuple[tuple[Bay, ...], tuple[Polygon, ...]]:
        found = fill(
            lot.outline,
            draft.aisles,
            draft.runs,
            dims,
            lot.door,
            accessible=accessible,
            keep_clear=keep,
            bay_width_m=lot.bay_width_m,
            bay_depth_m=lot.bay_depth_m,
        )
        return found.bays, found.hatches

    # filled for the count before any are taken out: the extra ones are then plain bays
    bays, hatches = placed(accessible_bays(len(placed(0)[0])))

    # the section of each bay, by where it lies
    def zone_of(bay: Bay) -> int:
        x, y = bay.centre
        for n, cell in enumerate(lot.cells):
            if cell.x0 - 0.5 <= x <= cell.x1 + 0.5 and cell.y0 - 0.5 <= y <= cell.y1 + 0.5:
                return n
        return -1

    def leans(bay: Bay) -> bool:
        lane = draft.aisles[bay.aisle]
        t = unit(lane.a, lane.b)
        axis = math.radians(bay.axis_deg)
        return abs(math.cos(axis) * t[0] + math.sin(axis) * t[1]) > 0.2

    row = Counter(b.run for b in bays if leans(b))
    bays = tuple(b for b in bays if not leans(b) or row[b.run] >= _LEAST_ROW)

    rng = stream(seed, "large_things")
    usable = [i for i, b in enumerate(bays) if b.kind == "car" and not leans(b)]
    shelters = _spread(rng, bays, usable, max(0, round(len(bays) / 70)), 24.0)
    usable = [i for i in usable if i not in set(shelters)]
    # the bays of a section that a tree island or a bin took
    holes = _spread(rng, bays, usable, round(len(bays) * float(rng.uniform(0.004, 0.02))), 8.0)
    usable = [i for i in usable if i not in set(holes)]
    near = sorted(usable, key=lambda i: (math.dist(bays[i].centre, lot.door), i))
    near = near[: round(len(bays) * float(rng.uniform(0.02, 0.05)))]
    edge = [
        i for i in usable
        if i not in set(near)
        and not contains_point(lot.outline, add(bays[i].centre, (
            math.cos(math.radians(bays[i].axis_deg)), math.sin(math.radians(bays[i].axis_deg))
        ), bays[i].length_m / 2 + 0.6))
        and bays[i].centre[1] < depth_m - lot.bay_depth_m - 1.0
    ]  # fmt: skip
    chargers = []
    if edge and rng.random() < 0.5:
        first = int(rng.integers(max(1, len(edge) - 8)))
        for i in edge[first : first + int(rng.integers(3, 9))]:
            bay = bays[i]
            u = (math.cos(math.radians(bay.axis_deg)), math.sin(math.radians(bay.axis_deg)))
            chargers.append(add(bay.centre, u, bay.length_m / 2 + 0.45))
    marked = [bays[i].polygon for i in near]
    removed = set(shelters) | set(holes)
    shelter_shapes = [shrunk(bays[i].polygon, 0.15) for i in shelters]
    fillers: tuple[Planting, ...] = ("tree", "tree", "shrubs", "grass")
    for i in holes:
        planting = fillers[int(rng.integers(len(fillers)))]
        islands.append(Island(shrunk(bays[i].polygon, 0.15), planting))
    kept = tuple(b for i, b in enumerate(bays) if i not in removed)

    zones = []
    for n, cell in enumerate(lot.cells):
        draw = stream(seed, f"large_wear_{n}")
        kind = draw.random()
        zones.append(
            Zone(
                rectangle(cell.x0, cell.y0, cell.x1, cell.y1),
                occupancy=float(draw.uniform(0.45, 1.5)),
                # a section surfaced again has its lines painted again
                # never so worn that a half-empty section reads as bare paving
                paint=float(draw.uniform(1.02, 1.12) if kind < 0.16 else draw.uniform(0.86, 1.0)),
                surface="new" if kind < 0.16 else ("old" if kind < 0.34 else "as the rest"),
            )
        )
    spare = sorted(
        (i for i, b in enumerate(kept) if b.kind == "accessible"),
        key=lambda i: (math.dist(kept[i].centre, lot.door), i),
    )[accessible_bays(len(kept)) :]
    kept = tuple(replace(b, kind="car") if i in set(spare) else b for i, b in enumerate(kept))
    of_bay = tuple(zone_of(b) for b in kept)
    # bare asphalt with no rows on it is not a section anyone surfaced apart
    zones = [
        z if of_bay.count(n) >= 6 else replace(z, surface="as the rest")
        for n, z in enumerate(zones)
    ]

    point, way = _street(lot, 6.6, float(stream(seed, "layout_street").uniform(4.0, 10.0)))
    across = (-way[1], way[0])
    street = Aisle(add(point, across, -_FAR_M), add(point, across, _FAR_M), 6.6)
    road_boxes = [segment_box(r.a, r.b, r.width_m + 0.4) for r in (*rays, street)]
    building = lot.buildings
    footpaths = _footpaths(building, lot.outline)
    if lot.walk_x is not None and point[1] < -3.6:  # on from the walkway to the street's footway
        footpaths.append(segment_box((lot.walk_x, point[1] + 3.4), (lot.walk_x, 0.1), 2.2))
    blocked = [*road_boxes, *building, walk, *(shrunk(q, -0.4) for q in footpaths)]
    islands += _edge_planting(seed, lot.outline, blocked)
    driven = [*road_boxes, *(segment_box(x.a, x.b, x.width_m) for x in draft.aisles)]
    islands = _merged(
        [i for i in islands if not any(overlaps(i.polygon, q) for q in driven)],
        min(b.width_m for b in kept) - 0.1,
        [
            *driven,
            *hatches,
            *turns,
            *(b.polygon for b in kept),
            *paths,
            *shelter_shapes,
            *footpaths,
        ],
    )
    clear: list[Island] = []
    taken = Occupied()
    for polygon in (*paths, *shelter_shapes, *footpaths, *lot.crossings):
        taken.add(polygon)
    rows, bound, main = Occupied(), Occupied(), Occupied()
    for bay in kept:
        rows.add(bay.polygon)
    for a, b in itertools.pairwise((*lot.outline, lot.outline[0])):
        bound.add(segment_box(a, b, 3.0))
    for x in draft.aisles[: 1 + lot.drives]:  # the lanes round the lot and the drive-throughs
        main.add(segment_box(x.a, x.b, x.width_m + 2.0))
    for island in islands:
        if not _has_its_place(island.polygon, rows, bound, main):
            continue  # alone in open paving
        if not taken.hits(island.polygon):
            taken.add(island.polygon)
            clear.append(island)

    site = Site(
        standard,
        lot.outline,
        tuple(draft.aisles),
        kept,
        tuple(clear),
        (*hatches, *turns),
        tuple(building),
        tuple(rays),
        lot.door,
        street=street,
        paths=(walk, *footpaths),
        walkways=tuple(paths),
        shelters=tuple(shelter_shapes),
        chargers=tuple(chargers),
        marked=tuple(marked),
        crossings=tuple(lot.crossings),
        zones=tuple(zones),
        bay_zones=of_bay,
    )
    if stream(seed, "layout_mirror").random() < 0.5:
        site = _mirrored(site)
    if heading_deg is None:
        heading_deg = float(stream(seed, "layout_heading").uniform(0.0, 360.0))
    site = turned(site, heading_deg)
    # the lot's middle at the origin, and ground round it for a picture that reaches past
    x0, y0, x1, y1 = bounds(site.outline)
    middle = ((x0 + x1) / 2, (y0 + y1) / 2)
    reach = 0.22 * max(width_m, depth_m)
    cut = _cut(site, [flow for _, _, _, flow in plan_roads], edge_m=reach)
    return moved(cut, -middle[0], -middle[1])
