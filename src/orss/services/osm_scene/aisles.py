"""Fitting bay rows to what flanks a mapped aisle.

A car park's rows stand with their heads against whatever runs along the aisle: a mapped hedge or
wall, a kerb round grass or water, or the car park's edge. Where one flanks, the row's head is
:data:`HEAD_GAP_M` short of its drawn edge and the lane takes what is left between the rows. The
mapped line stays the lane's middle unless both sides are flanked, when the lane lies midway
between the two heads. A lane is at least :data:`TWO_WAY_M` (:data:`ONE_WAY_M` where one-way or
angled) and a bay at least :data:`SHORTEST_M` long, else that row is dropped. Without anything
alongside, the standard's lane and bay stay. All of it is assumed.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from orss.osm.features import Features, Polygon
from orss.scene.recipes.parking.site import DIMS, Aisle, Run
from orss.services.osm_scene import geometry, hedges
from orss.services.osm_scene.footprints import HEDGE_RAGGED_M

HEAD_GAP_M = 0.3
TWO_WAY_M = 5.0
ONE_WAY_M = 3.5
SHORTEST_M = 4.5
_WALL_M = 0.3
_PARALLEL_RAD = math.radians(15)
_REACH_M = 2.0
"""A flank farther than a standard lane's half and bay plus this is not alongside."""
_NEAREST_M = 1.5
_SHORT_M = 2.5
"""A stretch shorter than a bay's width takes its neighbour's fit."""


@dataclass(frozen=True)
class Flank:
    a: Sequence[float]
    b: Sequence[float]
    half_m: float
    """From the line to its drawn edge."""


@dataclass(frozen=True)
class Fitted:
    aisles: list[Aisle]
    runs: list[Run]
    lanes_m: list[float]
    """The lane's width in each stretch lined up with a flank."""
    lined: int
    """Rows (an aisle's side) that stand against a flank somewhere."""
    dropped: int
    """Rows left out somewhere, for lack of room."""


def _ring(ring: Sequence[Sequence[float]], half_m: float = 0.0) -> list[Flank]:
    return [Flank(a, b, half_m) for a, b in geometry.edges(ring)]


def flanks(features: Features, parking: Polygon) -> list[Flank]:
    """Everything a row could stand against, near a car park or not."""
    found = _ring(parking.outer)
    for hole in parking.holes:
        found += _ring(hole)
    for barrier in features.barriers:
        if barrier.kind == "hedge":
            half = hedges.width_of(barrier)[0] / 2 + HEDGE_RAGGED_M
        elif barrier.kind == "wall":
            half = min(barrier.width_m or _WALL_M, 2.0) / 2
        else:
            continue
        found += [Flank(a, b, half) for a, b in itertools.pairwise(barrier.line)]
    areas = [p for a in features.areas if a.category in ("hedge", "grass", "leisure", "park")
             for p in a.polygons]  # fmt: skip
    areas += [p for w in features.water_areas for p in w.polygons]
    for polygon in areas:
        for ring in (polygon.outer, *polygon.holes):
            found += _ring(ring)
    return found


def _extent(depth_m: float, width_m: float, angle: int) -> float:
    """How far a row reaches from the lane."""
    if angle == 0:
        return DIMS["nl"].parallel_m[1]
    theta = math.radians(angle)
    return depth_m * math.sin(theta) + width_m * math.cos(theta)


def _solve(
    heads: dict[int, float | None], full: float, least: float, lane_min: float, lane: float
) -> tuple[float, float, dict[int, float], int]:
    """``(offset of the lane's middle, lane, reach of each row kept, rows lined up)``; ``heads``
    are the flanks' heads left (+1) and right (-1) of the mapped line."""
    left, right = heads[1], heads[-1]
    if left is not None and right is not None:
        reach = min(full, (left + right - lane_min) / 2)
        if reach >= least - 1e-6:
            return (left - right) / 2, left + right - 2 * reach, {1: reach, -1: reach}, 2
        gone = 1 if left < right else -1
        offset, width, kept, lined = _solve(
            {gone: None, -gone: heads[-gone]}, full, least, lane_min, lane
        )
        kept.pop(gone, None)
        return offset, width, kept, lined
    for side in (1, -1):
        head = heads[side]
        if head is None:
            continue
        reach = min(full, head - lane_min / 2)
        if reach >= least - 1e-6:
            width = 2 * (head - reach)
            return 0.0, width, {side: reach, -side: full}, 1
        return 0.0, lane, {-side: full}, 0
    return 0.0, lane, {1: full, -1: full}, 0


def fit(aisles: Sequence[Aisle], angle: int, found: Sequence[Flank]) -> Fitted:
    """The aisles cut where what flanks them changes, each with the lane and rows that fit."""
    dims = DIMS["nl"]
    width, theta = dims.bay_width_m, math.radians(angle or 90)
    full = _extent(dims.bay_depth_m, width, angle)
    least = _extent(min(SHORTEST_M, dims.bay_depth_m), width, angle)
    out_aisles: list[Aisle] = []
    out_runs: list[Run] = []
    lanes_m: list[float] = []
    lined_rows: set[tuple[int, int]] = set()
    dropped_rows: set[tuple[int, int]] = set()
    for original, aisle in enumerate(aisles):
        length = math.dist(aisle.a, aisle.b)
        t = ((aisle.b[0] - aisle.a[0]) / length, (aisle.b[1] - aisle.a[1]) / length)
        n = (-t[1], t[0])
        alongside: list[tuple[int, float, float, float]] = []  # side, from, to, head
        for flank in found:
            ends = [
                (
                    (p[0] - aisle.a[0]) * t[0] + (p[1] - aisle.a[1]) * t[1],
                    (p[0] - aisle.a[0]) * n[0] + (p[1] - aisle.a[1]) * n[1],
                )
                for p in (flank.a, flank.b)
            ]
            (s0, v0), (s1, v1) = sorted(ends)
            if s1 - s0 <= 0 or abs(math.atan2(v1 - v0, s1 - s0)) > _PARALLEL_RAD:
                continue
            low, high = max(s0, 0.0), min(s1, length)
            if high - low < 1.0:
                continue
            at = [v0 + (v1 - v0) * (s - s0) / (s1 - s0) for s in (low, high)]
            if at[0] * at[1] <= 0:
                continue
            away = min(map(abs, at))
            edge = away - flank.half_m
            if away < _NEAREST_M or edge > aisle.width_m / 2 + full + _REACH_M:
                continue
            alongside.append((1 if at[0] > 0 else -1, low, high, edge - HEAD_GAP_M))
        cuts = sorted({0.0, length, *(s for f in alongside for s in f[1:3])})
        stretches: list[tuple[float, float, dict[int, float | None]]] = []
        for p, q in itertools.pairwise(cuts):
            middle = (p + q) / 2
            heads = {
                side: min((h for s, a, b, h in alongside if s == side and a <= middle <= b),
                          default=None)
                for side in (1, -1)
            }  # fmt: skip
            if stretches and (q - p < _SHORT_M or stretches[-1][2] == heads):
                stretches[-1] = (stretches[-1][0], q, stretches[-1][2])
            elif stretches and stretches[-1][1] - stretches[-1][0] < _SHORT_M:
                stretches[-1] = (stretches[-1][0], q, heads)
            else:
                stretches.append((p, q, heads))
        lane_min = ONE_WAY_M if aisle.one_way or angle not in (0, 90) else TWO_WAY_M
        for p, q, heads in stretches:
            offset, lane, kept, lined = _solve(heads, full, least, lane_min, aisle.width_m)
            if q - p >= _SHORT_M:
                dropped_rows |= {(original, side) for side in (1, -1) if side not in kept}
                if lined:
                    lanes_m.append(lane)
                    lined_rows |= {(original, s) for s in kept if heads[s] is not None}
            ends_m = [
                (aisle.a[0] + t[0] * s + n[0] * offset, aisle.a[1] + t[1] * s + n[1] * offset)
                for s in (p, q)
            ]
            number = len(out_aisles)
            out_aisles.append(Aisle(ends_m[0], ends_m[1], lane, aisle.one_way))
            for side, reach in sorted(kept.items(), reverse=True):
                depth = dims.bay_depth_m
                if angle:
                    depth = min(depth, (reach - width * math.cos(theta)) / math.sin(theta))
                out_runs.append(Run(number, side, 0.0, q - p, angle, depth))
    return Fitted(out_aisles, out_runs, lanes_m, len(lined_rows), len(dropped_rows))
