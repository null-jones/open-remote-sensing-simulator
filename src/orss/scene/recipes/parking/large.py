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
_WALK_COLUMN_M = 8.0
"""The narrowest column of sections that can have the walkway."""
_MEDIAN_FROM_M = 9.0
"""The shortest island that may stand by a lane with no bay against its side."""
_STRIPS_FROM_M = 50.0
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
) -> list[Island]:
    """Islands at both ends of a row and every ``spacing`` metres along it."""
    lo, hi = u
    out = []
    at = [lo, hi - wide]
    x = lo + spacing * float(rng.uniform(0.6, 1.1))
    while x < hi - wide - 0.55 * spacing:
        at.append(x)
        x += spacing * float(rng.uniform(0.85, 1.15))
    for place in at:
        kind = planting if rng.random() < 0.7 else ("shrubs" if rng.random() < 0.5 else "grass")
        out.append(Island(_box_of(cell, along_x, place, place + wide, *v), kind))
    return out


def _fill_cell(
    draft: _Draft,
    zone: int,
    cell: _Cell,
    way: str,
    dims: Dims,
    aisle_m: float,
    one_way_m: float,
    depth: float,
    width: float,
    rng: np.random.Generator,
) -> None:
    """Modules of an aisle with a row on each side across one section, ``way`` ``'ew'``,
    ``'ns'`` or ``'angled'`` (rows east-west, leaning)."""
    along_x = way != "ns"
    angle = 90
    a = aisle_m
    deep = depth
    if way == "angled":
        angle = 60 if rng.random() < 0.7 else 45
        theta = math.radians(angle)
        a = one_way_m
        deep = depth * math.sin(theta) + width * math.cos(theta)
    lo, hi = (cell.x0, cell.x1) if along_x else (cell.y0, cell.y1)
    low, high = (cell.y0, cell.y1) if along_x else (cell.x0, cell.x1)
    before, after = (cell.west, cell.east) if along_x else (cell.south, cell.north)
    under, over = (cell.south, cell.north) if along_x else (cell.west, cell.east)
    module = 2 * deep + a
    room = high - low
    count = int((room + 1e-6) // module)
    spare = room - count * module
    half = count > 0 and spare >= deep + a
    if half:
        spare -= deep + a
    if count == 0:
        if room < deep + a - 1e-6:
            return
        half, spare = True, room - deep - a
    slots = count + int(half)
    # what is over lies between the modules, and before the first where no lane runs there
    gaps = [float(g) for g in rng.dirichlet(np.ones(slots + 1)) * spare]
    # a row lies close by a lane: what would be bare beside one goes between the modules
    for edge, lane in ((0, under), (-1, over)):
        if lane is not None and slots > 1:
            gaps[1:-1] = [g + gaps[edge] / (slots - 1) for g in gaps[1:-1]]
            gaps[edge] = 0.0
    spacing = float(rng.uniform(9.0, 24.0)) * width / 2.5
    wide = round(float(rng.uniform(1.1, 2.3)), 2)
    planting: Planting = ("tree", "tree", "shrubs", "grass")[int(rng.integers(4))]
    east = rng.random() < 0.5
    single_at = int(rng.integers(slots)) if half else -1
    v = low
    for i in range(slots):
        gap = gaps[i]
        inner = (lo + 0.3, hi - 0.3)
        if gap >= 1.0 and i > 0:
            box = _box_of(cell, along_x, *inner, v + 0.1, v + gap - 0.1)
            draft.islands.append(Island(box, planting))
        v += gap
        single = i == single_at
        first_side = (rng.random() < 0.5) if single else True
        rows = []
        if not single or first_side:
            rows.append(-1)
        if not single or not first_side:
            rows.append(1)
        line = v + (deep if -1 in rows else 0.0) + a / 2
        start = before if before is not None else lo
        end = after if after is not None else hi
        a_end, b_end = (start, line), (end, line)
        if not along_x:
            a_end, b_end = (line, start), (line, end)
        heading_east = (i % 2 == 0) == east
        one_way = way == "angled"
        if one_way and not heading_east:
            a_end, b_end = b_end, a_end
        number = len(draft.aisles)
        draft.aisles.append(Aisle(a_end, b_end, a, one_way))
        t = unit(a_end, b_end)
        normal = left_of(t)
        for below in rows:  # -1: the row on the lower side of the lane, +1: on the upper
            across = (0.0, 1.0) if along_x else (1.0, 0.0)
            side = 1 if normal[0] * across[0] + normal[1] * across[1] > 0 else -1
            s = []
            for u in (lo, hi):
                point = (u, line) if along_x else (line, u)
                s.append((point[0] - a_end[0]) * t[0] + (point[1] - a_end[1]) * t[1])
            draft.runs.append(Run(number, side * below, min(s), max(s), angle))
            draft.zone_of.append(zone)
            near = line + below * a / 2
            far = line + below * (a / 2 + deep)
            draft.islands += _islands_of_row(
                rng, cell, along_x, (lo, hi), (min(near, far), max(near, far)),
                spacing, wide, planting,
            )  # fmt: skip
        v = line + a / 2 + (deep if 1 in rows else 0.0)


def _walk_x(columns: list[tuple[float, float]], door_x: float) -> float | None:
    """Where the walkway runs from the store to the street: in the column of sections before
    the door if it is wide enough, else in the widest; ``None`` if none is."""
    wide = [c for c in columns if c[1] - c[0] >= _WALK_COLUMN_M]
    if not wide:
        return None
    x0, x1 = next((c for c in wide if c[0] <= door_x <= c[1]), max(wide, key=lambda c: c[1] - c[0]))
    return min(max(door_x, x0 + 3.5), x1 - 3.5)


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


def _ways_of(cells: list[_Cell], rng: np.random.Generator) -> list[str]:
    """A row direction for each section: not all alike where there are two or more."""
    out = []
    for cell in cells:
        across = cell.west is not None and cell.east is not None
        upright = cell.south is not None or cell.north is not None
        options = ["ew", "ew"]
        if upright:
            options += ["ns", "ns"]
        if across:
            options += ["angled"]
        if cell.x1 - cell.x0 < 16.0 and upright:
            options = ["ns"]
        elif cell.y1 - cell.y0 < 16.0:
            options = ["ew"]
        out.append(options[int(rng.integers(len(options)))])
    if len(cells) > 1 and len(set(out)) == 1:
        for i in rng.permutation(len(cells)):
            cell = cells[i]
            other = "ns" if out[i] == "ew" else "ew"
            if min(cell.x1 - cell.x0, cell.y1 - cell.y0) >= 16.0 and (
                other == "ew" or cell.south is not None or cell.north is not None
            ):
                out[i] = other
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
    a = round(dims.two_way_m * float(rng.uniform(1.0, 1.08)), 2)
    one_way = round(dims.one_way(60) * float(rng.uniform(1.0, 1.15)), 2)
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
    strip = float(rng.uniform(1.6, 3.2)) if width >= _STRIPS_FROM_M else 0.0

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
    ways = _ways_of(cells, rng)
    for i, cell in enumerate(cells):
        if walk_x is not None and cell.x0 <= walk_x <= cell.x1 and ways[i] == "ns":
            ways[i] = "ew"  # a lane along the walkway would leave no room for it
    for zone, (cell, way) in enumerate(zip(cells, ways, strict=True)):
        _fill_cell(
            draft, zone, cell, way, dims, a, one_way, d, w, stream(seed, f"large_cell_{zone}")
        )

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

    rng = stream(seed, "large_things")
    usable = [i for i, b in enumerate(bays) if b.kind == "car"]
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
                paint=float(draw.uniform(1.02, 1.12) if kind < 0.16 else draw.uniform(0.7, 1.0)),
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
