"""Car parks: bays along the mapped aisles of an ``amenity=parking`` area.

The outline, the aisles and the ``capacity`` and ``orientation`` tags are mapped. Where the bays
and the cars in them are is invented, by the car park recipe's placement
(:mod:`orss.scene.recipes.parking`) with the Dutch bay sizes.
"""

import functools
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from orss.osm.features import Area, Features, Road, Source
from orss.scene.recipes._common import Materials as RecipeMaterials
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking import place_cars
from orss.scene.recipes.parking.build import accessible_bays
from orss.scene.recipes.parking.site import DIMS, Aisle, Bay, Run, Site, fill, propose_aisles
from orss.scene.spec.surfaces import MAX_CENTERS, MAX_STROKES
from orss.services.osm_scene import geometry
from orss.services.osm_scene.buildings import element_key, element_rng
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.report import BuildReport

STANDARD = "nl"
_STRAIGHT_M = 0.6  # a bend that leaves the chord by less than this is one straight aisle
_SHORTEST_AISLE_M = 8.0
_ANGLES = {"perpendicular": 90, "diagonal": 60, "parallel": 0}


@dataclass(frozen=True)
class CarPark:
    source: Source
    outline: tuple[geometry.Point, ...]
    aisles: tuple[Aisle, ...]
    bays: tuple[Bay, ...]
    door: geometry.Point
    mapped_aisles: bool


def _inside_parts(
    line: Sequence[geometry.Point], outline: Sequence[geometry.Point]
) -> list[list[geometry.Point]]:
    """The stretches of ``line`` inside ``outline``."""
    parts: list[list[geometry.Point]] = []
    current: list[geometry.Point] = []
    for a, b in itertools.pairwise(line):
        cuts = [0.0, 1.0]
        for p, q in geometry.edges(outline):
            d = (b[0] - a[0]) * (q[1] - p[1]) - (b[1] - a[1]) * (q[0] - p[0])
            if d == 0:
                continue
            t = ((p[0] - a[0]) * (q[1] - p[1]) - (p[1] - a[1]) * (q[0] - p[0])) / d
            u = ((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) / d
            if 0 < t < 1 and 0 <= u <= 1:
                cuts.append(t)
        cuts.sort()
        for t0, t1 in itertools.pairwise(cuts):
            ends = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in (t0, t1)]
            middle = ((ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2)
            if not geometry.inside(middle, outline):
                if current:
                    parts.append(current)
                    current = []
                continue
            if not current:
                current.append(ends[0])
            current.append(ends[1])
    if current:
        parts.append(current)
    return parts


def _aisles(roads: Sequence[Road], outline: Sequence[geometry.Point]) -> list[Aisle]:
    """Straight aisles from the service roads inside the outline."""
    found: list[Aisle] = []
    for road in roads:
        if road.value != "service" or road.source.tunnel or road.source.underground:
            continue
        width = DIMS[STANDARD].two_way_m
        one_way = road.source.tags.get("oneway") == "yes"
        for part in _inside_parts(road.line, outline):
            straight = geometry.simplify(part, frozenset(), _STRAIGHT_M)
            found += [
                Aisle((a[0], a[1]), (b[0], b[1]), width, one_way)
                for a, b in itertools.pairwise(straight)
                if math.dist(a, b) >= _SHORTEST_AISLE_M
            ]
    return found


def _door(features: Features, outline: Sequence[geometry.Point]) -> geometry.Point:
    """Where people walk to: the nearest of the buildings, else the middle of the lot."""
    middle = geometry.centroid(outline)
    centres = [
        geometry.centroid(p.outer)
        for b in features.buildings
        for p in b.polygons
        if geometry.ring_area(p.outer) > 200
    ]
    return min(centres, key=lambda c: math.dist(c, middle), default=middle)


def _touches(bay: Bay, rings: Sequence[Sequence[geometry.Point]]) -> bool:
    """Whether the bay reaches into one of the rings, or one of their corners into the bay."""
    points = [*bay.polygon, bay.centre]
    return any(
        any(geometry.inside(p, ring) for p in points)
        or any(geometry.inside(q, bay.polygon) for q in ring)
        for ring in rings
    )


def _angle(area: Area) -> int:
    tags = area.source.tags
    return _ANGLES.get(tags.get("parking:orientation", tags.get("orientation", "")), 90)


def _place(
    outline: tuple[geometry.Point, ...],
    aisles: Sequence[Aisle],
    runs: Sequence[Run],
    door: geometry.Point,
    blocked: Sequence[Sequence[geometry.Point]],
    trees: Sequence[geometry.Point],
    accessible: int,
) -> list[Bay]:
    """The bays that fit, clear of buildings, holes and mapped trees."""
    found = fill(outline, aisles, runs, DIMS[STANDARD], door, accessible=accessible)
    return [
        bay
        for bay in found.bays
        if not _touches(bay, blocked)
        and not any(geometry.inside(tree, bay.polygon) for tree in trees)
    ]


def car_parks(features: Features, report: BuildReport) -> list[CarPark]:
    """The car parks on the ground, with their bays."""
    blocks = [list(p.outer) for b in features.buildings if not b.part for p in b.polygons]
    blocks += [list(p.outer) for w in features.water_areas for p in w.polygons]
    for barrier in features.barriers:
        if barrier.kind == "hedge":
            blocks += _strips(barrier.line, 0.2)
    for water in features.water_lines:
        if not water.source.tunnel:
            blocks += _strips(water.line, water.width_m or 1.5)
    trees = [t.position for t in features.trees]
    trees += [s.position for s in features.standing if s.value == "street_lamp" and not s.on_road]
    parks: list[CarPark] = []
    for area in features.areas:
        source = area.source
        if area.category != "parking" or area.parking or source.underground or source.tunnel:
            continue
        for polygon in area.polygons:
            outline = tuple((p[0], p[1]) for p in geometry.clean_ring(polygon.outer))
            if len(outline) < 3:
                continue
            aisles = _aisles(features.roads, outline)
            mapped = bool(aisles)
            angle = _angle(area)
            if mapped:
                runs = [
                    Run(i, side, 0.0, math.dist(a.a, a.b), angle)
                    for i, a in enumerate(aisles)
                    for side in (1, -1)
                ]
            else:
                aisles, runs = propose_aisles(outline, DIMS[STANDARD])
                runs = [Run(r.aisle, r.side, r.s0, r.s1, angle) for r in runs]
            door = _door(features, outline)
            holes = [list(h) for h in polygon.holes]
            near = [r for r in (*blocks, *holes) if _near(r, outline)]

            place = functools.partial(_place, outline, aisles, runs, door, near, trees)
            count = len(place(0))
            bays = place(accessible_bays(count)) if count else []
            capacity = source.tags.get("capacity", "")
            limited = capacity.isdigit() and int(capacity) < len(bays)
            if limited:
                bays = sorted(bays, key=lambda b: math.dist(b.centre, door))[: int(capacity)]
            if not bays:
                report.note(f"{source.kind} {source.id}: no parking bay fits, none drawn")
                continue
            report.note(
                f"{source.kind} {source.id}: {len(bays)} parking bays laid out "
                f"({'from capacity' if limited else 'as many as fit'}, along "
                f"{'the mapped aisles' if mapped else 'assumed aisles'}); bays and cars are "
                "invented, not mapped"
            )
            parks.append(CarPark(source, outline, tuple(aisles), tuple(bays), door, mapped))
    return parks


def _strips(line: Sequence[geometry.Point], width_m: float) -> list[list[geometry.Point]]:
    """A quadrilateral for each segment of a line with a width."""
    out = []
    for a, b in itertools.pairwise(line):
        length = math.dist(a, b)
        if not length:
            continue
        nx = -(b[1] - a[1]) / length * width_m / 2
        ny = (b[0] - a[0]) / length * width_m / 2
        out.append([(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                    (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)])  # fmt: skip
    return out


def _near(ring: Sequence[geometry.Point], outline: Sequence[geometry.Point]) -> bool:
    ax, ay = [p[0] for p in ring], [p[1] for p in ring]
    bx, by = [p[0] for p in outline], [p[1] for p in outline]
    return min(ax) <= max(bx) and max(ax) >= min(bx) and min(ay) <= max(by) and max(ay) >= min(by)


def _by_row(park: CarPark, seed: int, occupancy: float) -> list[tuple[list[Bay], float]]:
    """The bays of each row with the share of them used: ``occupancy`` over the car park, rows
    near the door fuller, and no two alike."""
    rows: dict[int, list[Bay]] = {}
    for bay in park.bays:
        rows.setdefault(bay.run, []).append(bay)
    ordered = [rows[k] for k in sorted(rows)]
    rng = element_rng(seed, park.source, "rows")
    weights = []
    for bays in ordered:
        near = min(math.dist(b.centre, park.door) for b in bays)
        weights.append((0.35 + math.exp(-near / 40.0)) * float(rng.lognormal(0.0, 0.35)))
    left = round(occupancy * len(park.bays))
    quota = [0] * len(ordered)
    while left > 0:  # one car at a time to the row furthest behind its share
        open_rows = [i for i, bays in enumerate(ordered) if quota[i] < len(bays)]
        best = max(open_rows, key=lambda i: weights[i] * len(ordered[i]) / (quota[i] + 1))
        quota[best] += 1
        left -= 1
    return [(bays, n / len(bays)) for bays, n in zip(ordered, quota, strict=True)]


def drip_lines(parks: Sequence[CarPark], seed: int) -> list[dict[str, object]]:
    """A short dark line in most bays, where engines drip, at the end a car's engine stands."""
    strokes: list[dict[str, object]] = []
    for park in parks:
        rng = element_rng(seed, park.source, "drips")
        for bay in park.bays:
            used, reach, shift = rng.random(), rng.uniform(0.5, 1.4), rng.normal(0.0, 0.12)
            if used > 0.8 or bay.kind == "parallel":
                continue
            a = math.radians(bay.axis_deg)
            u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
            end = bay.length_m / 2 - 0.6
            x, y = bay.centre[0] + v[0] * shift, bay.centre[1] + v[1] * shift
            strokes.append(
                {"type": "segment",
                 "start_m": [geometry.mm(x + u[0] * end), geometry.mm(y + u[1] * end)],
                 "end_m": [geometry.mm(x + u[0] * (end - reach)),
                           geometry.mm(y + u[1] * (end - reach))],
                 "width_m": 0.22}
            )  # fmt: skip
    return strokes


def bay_lines(parks: Sequence[CarPark], width_m: float = 0.12) -> list[dict[str, object]]:
    """The painted sides of the bays, each drawn once where two bays share one."""
    seen: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    strokes: list[dict[str, object]] = []
    for park in parks:
        for bay in park.bays:
            p = bay.polygon  # open end (0, 1), then the far end
            for a, b in ((p[1], p[2]), (p[3], p[0])):
                start, end = (
                    (geometry.mm(a[0]), geometry.mm(a[1])),
                    (
                        geometry.mm(b[0]),
                        geometry.mm(b[1]),
                    ),
                )
                key = (min(start, end), max(start, end))
                rounded = (
                    (round(key[0][0], 1), round(key[0][1], 1)),
                    (round(key[1][0], 1), round(key[1][1], 1)),
                )
                if rounded in seen or start == end:
                    continue
                seen.add(rounded)
                strokes.append(
                    {"type": "segment", "start_m": list(start), "end_m": list(end),
                     "width_m": width_m}
                )  # fmt: skip
    return strokes


@dataclass(frozen=True)
class Furnished:
    """What the car parks add to a scene."""

    objects: dict[str, dict[str, Any]]
    sources: dict[str, Source]
    layers: list[dict[str, Any]]
    """Ground layers, to lie on top of the others."""


def furnish(
    parks: Sequence[CarPark],
    seed: int,
    occupancy: float,
    condition: float,
    pixel_m: float,
    library: AssetLibrary | None,
    use: Materials,
    recipe: RecipeMaterials,
    report: BuildReport,
) -> Furnished:
    """The bay lines, drips, oil stains and cars of the car parks. All of it is invented.

    ``recipe`` is the recipes' materials table of the cars."""
    if not parks:
        return Furnished({}, {}, [])
    objects: dict[str, dict[str, Any]] = {}
    sources: dict[str, Source] = {}
    stains: list[list[float]] = []
    for park in parks:
        source = park.source
        report.tally("car parks: bay positions", True, (source.kind, source.id))
        report.tally("car parks: cars", True, (source.kind, source.id))
        own = int(element_rng(seed, source, "cars").integers(2**53))
        for row, (bays, share) in enumerate(_by_row(park, seed, occupancy)):
            site = Site(STANDARD, park.outline, park.aisles, tuple(bays), (), (), (), (), park.door)
            parked = place_cars(
                site, recipe, library, seed=(own + row) % 2**53, occupancy=share,
                condition=condition, pixel_m=pixel_m,
                prefix=f"park_{element_key(source)}_{len(objects)}_{row}_",
            )  # fmt: skip
            for name, entry in parked.objects:
                objects[name] = entry
                sources[name] = source
            stains += parked.stains
    layers: list[dict[str, Any]] = []
    if stains:
        layers.append(
            {"type": "spots", "name": "oil_stains", "material": use("oil"),
             "centers_m": stains[:MAX_CENTERS], "diameter_m": [0.2, 0.6],
             "strength": [0.15, 0.45], "softness": 0.7, "droplets": 8, "scatter_m": 0.2}
        )  # fmt: skip
    drips = drip_lines(parks, seed)
    for start in range(0, len(drips), MAX_STROKES):
        layers.append(
            {"type": "markings", "name": f"drip_lines_{start // MAX_STROKES + 1}",
             "material": use("oil"), "wear": 0.6,
             "strokes": drips[start : start + MAX_STROKES]}
        )  # fmt: skip
    strokes = bay_lines(parks)
    for start in range(0, len(strokes), MAX_STROKES):
        layers.append(
            {"type": "markings", "name": f"bay_lines_{start // MAX_STROKES + 1}",
             "material": use("paint"), "wear": round(0.1 + 0.3 * condition, 3),
             "strokes": strokes[start : start + MAX_STROKES]}
        )  # fmt: skip
    return Furnished(objects, sources, layers)
