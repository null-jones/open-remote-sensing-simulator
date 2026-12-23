"""What lies around the container terminal: sea, shore, industry, roads, farmland and trees.

So that a satellite sensor's frame does not end at the terminal's fence. The coast bends and has a
bank, works stand in touching plots along the road behind the terminal and thin out inland, and
fields that share their borders fill the rest, with tracks and hedges between them. No
new models: flat surfaces, the library's buildings and trees. Every size and share is chosen, not
surveyed, and the place is invented.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from orss.scene.recipes._common import Document, Materials, stream

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Bounds = tuple[float, float, float, float]
"""West, south, east and north in metres."""

ROAD_X_M = 156.0
"""x of the road that leaves the gate northwards."""
MAX_TREES = 350
WOOD_STRIP_M = 9.0
QUAY_RUN_M = 40.0
"""How far the quay runs on straight to the west before the shore begins to bend."""
#: (metres beyond the terminal's side, y) through which the shore is drawn, west then east.
# fmt: off
_COAST_WEST = (
    (0, -105), (40, -105), (100, -128), (165, -215), (215, -245), (265, -195), (320, -75),
    (375, -35), (440, -90), (560, -150), (700, -118), (2000, -135),
)
_COAST_EAST = (
    (0, -105), (50, -100), (130, -45), (215, 30), (300, 52), (380, 18), (440, -75), (520, -170),
    (640, -205), (780, -150), (2000, -165),
)
# fmt: on
#: What a field carries: name, share of the fields, semantic class.
_CROPS = (
    ("pasture", 0.42, "vegetation"),
    ("lush", 0.3, "vegetation"),
    ("stubble", 0.18, "vegetation"),
    ("ploughed", 0.1, "soil"),
)  # fmt: skip
#: The spectrum of each field, one measured sample each: a random draw of a class can give a red
#: desert soil or an orange leaf litter, both of which read pink from above.
SPECTRA = {
    "pasture": "ecosis:5b9931c8a78fc802388fd4f1",
    "lush": "ecosis:5b9931d6a78fc802388fd617",
    "stubble": "usgs_splib07:splib07a_Grass_AETR70_CA01-AETR-2_NPV_ASDFRa_AREF",
    "ploughed": "ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic",
}
#: Library buildings the works are made of: id, length and width in metres, bays side by side.
_BUILDINGS = (
    ("warehouse_metal_roof", 13.4, 33.9, 4), ("warehouse_metal_roof", 13.4, 33.9, 2),
    ("warehouse_gable_long", 55.0, 33.0, 1), ("hangar_open_industrial", 60.0, 49.8, 1),
    ("brick_mill_building", 47.6, 27.1, 1), ("office_midrise_panel", 21.5, 10.0, 1),
    ("office_cabin_portable", 5.9, 11.3, 3), ("storage_tank_flat_roof", 17.8, 17.8, 2),
    ("quonset_hut", 10.7, 8.0, 3),
)  # fmt: skip


@dataclass(frozen=True)
class Field:
    outline: Polygon
    crop: str


@dataclass(frozen=True)
class Border:
    """A line shared by neighbouring fields: a ``track`` or a ``hedge``."""

    start: Point
    end: Point
    kind: str


@dataclass(frozen=True)
class Building:
    asset: str
    x: float
    y: float
    heading_deg: float
    roof: int


@dataclass(frozen=True)
class Land:
    """The plan of the land around the terminal."""

    regions: tuple[Bounds, ...]
    """Farmland: west of the terminal, east of it and north of the road behind it."""
    fields: tuple[Field, ...]
    borders: tuple[Border, ...]
    plots: tuple[Bounds, ...]
    """Paved plots of the works."""
    buildings: tuple[Building, ...]
    roads: tuple[tuple[Point, ...], ...]
    woods: tuple[Polygon, ...]
    west_coast: tuple[Point, ...]
    """The shore west of the terminal, from the far edge to the quay."""
    east_coast: tuple[Point, ...]
    south_m: float


def overlaps(a: Bounds, b: Bounds) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def area_m2(outline: Polygon) -> float:
    x = np.array([p[0] for p in outline])
    y = np.array([p[1] for p in outline])
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _clip(outline: Polygon, at: Point, normal: Point) -> tuple[Polygon, list[Point]]:
    """The part of a convex outline behind the line through ``at``, and where it was cut."""
    kept: list[Point] = []
    cuts: list[Point] = []
    for n, a in enumerate(outline):
        b = outline[(n + 1) % len(outline)]
        da = (a[0] - at[0]) * normal[0] + (a[1] - at[1]) * normal[1]
        db = (b[0] - at[0]) * normal[0] + (b[1] - at[1]) * normal[1]
        if da <= 0:
            kept.append(a)
        if da * db < 0:
            t = da / (da - db)
            cut = (round(a[0] + t * (b[0] - a[0]), 2), round(a[1] + t * (b[1] - a[1]), 2))
            kept.append(cut)
            cuts.append(cut)
    return tuple(kept), cuts


def _split(rng: np.random.Generator, outline: Polygon, fields: list[Polygon],
           borders: list[tuple[Point, Point]], depth: int = 0) -> None:  # fmt: skip
    """Cut a convex outline into fields of 1 to 12 ha by slightly turned, uneven cuts."""
    wanted = math.exp(rng.uniform(math.log(2.2e4), math.log(1.2e5)))
    if area_m2(outline) <= wanted or depth > 12:
        fields.append(outline)
        return
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    wide = max(xs) - min(xs) >= max(ys) - min(ys)
    extent = max(xs) - min(xs) if wide else max(ys) - min(ys)
    shift = float(rng.uniform(-0.17, 0.17)) * extent
    at = ((min(xs) + max(xs)) / 2 + (shift if wide else 0.0),
          (min(ys) + max(ys)) / 2 + (0.0 if wide else shift))  # fmt: skip
    turn_rad = math.radians(float(rng.uniform(-13.0, 13.0))) + (0.0 if wide else math.pi / 2)
    normal = (math.cos(turn_rad), math.sin(turn_rad))
    first, cuts = _clip(outline, at, normal)
    second, _ = _clip(outline, at, (-normal[0], -normal[1]))
    if len(first) < 3 or len(second) < 3 or min(area_m2(first), area_m2(second)) < 8e3:
        fields.append(outline)
        return
    if len(cuts) == 2:
        borders.append((cuts[0], cuts[1]))
    _split(rng, first, fields, borders, depth + 1)
    _split(rng, second, fields, borders, depth + 1)


def _coast(rng: np.random.Generator, shape: tuple[tuple[int, int], ...], from_x: float,
           side: float, reach: float) -> list[Point]:  # fmt: skip
    """The shore from the terminal's side outwards, a smoothed line with small irregularity."""
    out = np.arange(0.0, reach + 20.0, 20.0, dtype=np.float64)
    y = np.interp(out, [p[0] for p in shape], [p[1] for p in shape])
    kernel = np.ones(3) / 3
    y = np.convolve(np.pad(y, 1, mode="edge"), kernel, mode="valid")
    ragged = np.convolve(rng.normal(0.0, 16.0, len(out) + 2), np.ones(3) / 3, mode="valid")
    ragged[out < QUAY_RUN_M + 20] = 0.0
    y = np.where(out <= QUAY_RUN_M, -105.0, y + ragged)
    return [
        (round(from_x + side * float(d), 1), round(float(v), 1))
        for d, v in zip(out, y, strict=True)
    ]


def shore_y(coast: tuple[Point, ...], x: float) -> float:
    ordered = sorted(coast)
    return float(np.interp(x, [p[0] for p in ordered], [p[1] for p in ordered]))


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    ax, ay, dx, dy = a[0], a[1], b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else min(1.0, max(0.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def _near_road(roads: tuple[tuple[Point, ...], ...] | list[tuple[Point, ...]], box: Bounds,
               clear_m: float) -> bool:  # fmt: skip
    grown = (box[0] - clear_m, box[1] - clear_m, box[2] + clear_m, box[3] + clear_m)
    for road in roads:
        for a, b in itertools.pairwise(road):
            steps = max(2, int(math.dist(a, b) / 6))
            for i in range(steps + 1):
                x = a[0] + (b[0] - a[0]) * i / steps
                y = a[1] + (b[1] - a[1]) * i / steps
                if grown[0] < x < grown[2] and grown[1] < y < grown[3]:
                    return True
    return False


def _curve(*points: Point) -> tuple[Point, ...]:
    """A smooth line through the points (Catmull-Rom)."""
    padded = np.array((points[0], *points, points[-1]), dtype=np.float64)
    t = np.arange(8)[:, None] / 8
    out: list[Point] = []
    for i in range(len(points) - 1):
        p0, p1, p2, p3 = padded[i : i + 4]
        span = 0.5 * (
            2 * p1
            + (p2 - p0) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
            + (3 * p1 - p0 - 3 * p2 + p3) * t**3
        )
        out += [(round(float(x), 2), round(float(y), 2)) for x, y in span]
    out.append(points[-1])
    return tuple(out)


def _works(rng: np.random.Generator, half_m: float, road_north_m: float, top_m: float,
           wide_m: float, roads: list[tuple[Point, ...]],
           ) -> tuple[list[Bounds], list[Building]]:  # fmt: skip
    """Touching paved plots with buildings, in rows behind the road, thinner further inland."""
    plots: list[Bounds] = []
    buildings: list[Building] = []
    y = road_north_m + 9.0
    for share, reach in ((1.0, half_m + 250.0), (0.62, half_m + 170.0), (0.25, half_m + 120.0)):
        depth = float(rng.uniform(80, 105))
        if y + depth > top_m - 10:
            break
        x = -min(reach, wide_m - 20) + float(rng.uniform(0, 60))
        while x < min(reach + 40, wide_m - 60):
            width = float(rng.uniform(48, 135))
            deep = depth * float(rng.uniform(0.7, 1.0))
            low = y + float(rng.uniform(0.0, depth - deep))
            box = (round(x, 1), round(low, 1), round(x + width, 1), round(low + deep, 1))
            if _near_road(roads, box, 6.0):
                x += 12.0
                continue
            if rng.random() < share:
                plots.append(box)
                buildings += _furnish(rng, box)
                x += width
            else:
                x += width * float(rng.uniform(0.5, 1.0))
        y += depth + 11.0
    return plots, buildings


def _furnish(rng: np.random.Generator, plot: Bounds) -> list[Building]:
    """One to three buildings side by side in a plot, the rest of it left as yard."""
    found: list[Building] = []
    x = plot[0] + 5.0
    for _ in range(int(rng.integers(1, 4))):
        order = rng.permutation(len(_BUILDINGS))
        for k in order:
            asset, length, width, bays = _BUILDINGS[int(k)]
            turned = bool(rng.random() < 0.3)
            across, deep = (width, length * bays) if turned else (length * bays, width)
            if x + across <= plot[2] - 4 and deep <= plot[3] - plot[1] - 8:
                y = float(rng.uniform(plot[1] + 4 + deep / 2, plot[3] - 4 - deep / 2))
                for bay in range(bays):
                    along = length * (bay + 0.5) + 0.04 * bay
                    at = (x + width / 2, y - deep / 2 + along) if turned else (x + along, y)
                    found.append(
                        Building(
                            asset,
                            round(at[0], 2),
                            round(at[1], 2),
                            90.0 if turned else 0.0,
                            int(rng.integers(5)),
                        )
                    )
                x += across + float(rng.uniform(5, 16))
                break
    return found


def land_plan(
    seed: int,
    far_m: float,
    half_m: float,
    quay_m: float,
    fence_m: float,
    road_m: tuple[float, float],
) -> Land:
    """The land and shore ``far_m`` beyond a terminal ``half_m`` to either side."""
    rng = stream(seed, "surroundings")
    south, north = road_m
    wide, top = half_m + far_m, fence_m + far_m
    bottom = quay_m - far_m
    reach = far_m
    west = _coast(rng, _COAST_WEST, -half_m, -1.0, reach)[::-1]
    east = _coast(rng, _COAST_EAST, half_m, 1.0, reach)
    regions = (
        (-wide, bottom, -half_m, south - 4.0),
        (half_m, bottom, wide, south - 4.0),
        (-wide, north + 8.0, wide, max(top, north + 8.5)),
    )
    lane = north + 278.0
    # fmt: off
    roads = [
        ((ROAD_X_M, fence_m), (ROAD_X_M, north)),
        _curve((ROAD_X_M, north), (ROAD_X_M + 3, north + 130), (ROAD_X_M + 45, lane - 30),
               (ROAD_X_M + 170, lane + 110), (ROAD_X_M + 250, lane + 260),
               (ROAD_X_M + 420, max(top, lane + 330) - 5)),
        _curve((-wide + 5, lane + 45), (-half_m - 180, lane - 4), (-60, lane + 6),
               (ROAD_X_M + 45, lane - 30), (half_m + 190, lane - 85), (wide - 5, lane - 40)),
        _curve((-half_m - 25, north + 6), (-half_m - 70, 75), (-half_m - 170, 42),
               (-half_m - 320, 30), (-wide + 5, 55)),
    ]
    # fmt: on
    plots, buildings = _works(rng, half_m, north, top, wide, roads)
    outlines: list[Polygon] = []
    cuts: list[tuple[Point, Point]] = []
    for w, s, e, n in regions:
        if e > w and n > s:
            _split(rng, ((w, s), (e, s), (e, n), (w, n)), outlines, cuts)
    shares = np.array([c[1] for c in _CROPS])
    fields = tuple(
        Field(outline, _CROPS[int(rng.choice(len(_CROPS), p=shares / shares.sum()))][0])
        for outline in outlines
    )
    kinds = ("track", "hedge")
    borders = tuple(Border(a, b, kinds[int(rng.choice(2, p=(0.45, 0.55)))]) for a, b in cuts)
    woods = _woods(rng, regions[2], roads, plots, far_m)
    return Land(regions, fields, borders, tuple(plots), tuple(buildings), tuple(roads), woods,
                tuple(west), tuple(east), bottom)  # fmt: skip


def _woods(rng: np.random.Generator, region: Bounds, roads: list[tuple[Point, ...]],
           plots: list[Bounds], far_m: float) -> tuple[Polygon, ...]:  # fmt: skip
    """Two small woods inland, clear of roads and works."""
    woods: list[Polygon] = []
    for _ in range(200):
        if len(woods) == 2 or region[3] - region[1] < 200 or far_m < 200:
            break
        r = float(rng.uniform(40, 65))
        cx = float(rng.uniform(region[0] + r, region[2] - r))
        cy = float(rng.uniform(region[1] + r, region[3] - r))
        box = (cx - r * 1.6, cy - r, cx + r * 1.6, cy + r)
        apart = all(math.dist((cx, cy), w[0]) > 300 for w in woods)
        if apart and not _near_road(roads, box, 6.0) and not any(overlaps(box, p) for p in plots):
            radii = r * rng.uniform(0.35, 1.0, 14)
            outline = [
                (
                    round(float(cx + 1.6 * d * math.cos(math.tau * i / 14)), 1),
                    round(float(cy + 0.8 * d * math.sin(math.tau * i / 14)), 1),
                )
                for i, d in enumerate(radii)
            ]
            woods.append(tuple(outline))
    return tuple(woods)


def _inside(p: Point, outline: Polygon) -> bool:
    inside = False
    for n, a in enumerate(outline):
        b = outline[(n + 1) % len(outline)]
        crosses = (a[1] > p[1]) != (b[1] > p[1])
        if crosses and p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]):
            inside = not inside
    return inside


def trees(seed: int, land: Land, room: int) -> list[tuple[float, float, float, float]]:
    """(x, y, turn in degrees, scale) of at most ``room`` trees: woods, rows along the borders of
    fields and a few clumps."""
    rng = stream(seed, "surroundings_trees")
    wanted = max(0, min(room, MAX_TREES))
    found: list[tuple[float, float, float, float]] = []

    def plant(x: float, y: float, scale: float, apart: float) -> bool:
        if len(found) >= wanted or not any(
            r[0] + 6 < x < r[2] - 6 and r[1] + 30 < y < r[3] - 6 for r in land.regions
        ):
            return False
        # dry land only: the sea and its bank cover what lies below the shore
        low = max(shore_y(land.west_coast, x), shore_y(land.east_coast, x))
        if y < max(low + 30, -80.0):
            return False
        crown = (x - 4.0, y - 4.0, x + 4.0, y + 4.0)
        if any(overlaps(crown, p) for p in land.plots) or _near_road(land.roads, crown, 3.0):
            return False
        if any(math.hypot(x - a, y - b) < apart for a, b, _, _ in found):
            return False
        turn = float(rng.uniform(0, 360))
        found.append((round(x, 2), round(y, 2), round(turn, 1), round(scale, 3)))
        return True

    for wood in land.woods:
        xs, ys = [p[0] for p in wood], [p[1] for p in wood]
        grown = 0
        for y in np.arange(min(ys), max(ys), 10.5):
            for x in np.arange(min(xs), max(xs), 10.5):
                at = (float(x + rng.normal(0, 2.5)), float(y + rng.normal(0, 2.5)))
                if grown < 85 and _inside(at, wood):
                    grown += plant(at[0], at[1], float(rng.uniform(1.0, 1.35)), 6.0)
    hedges = list(land.borders)
    for k in rng.permutation(len(hedges)):
        if len(found) >= wanted - 60:
            break
        border = hedges[int(k)]
        if rng.random() < 0.6:
            continue
        length = math.dist(border.start, border.end)
        for d in np.arange(6.0, min(length - 6.0, 140.0), 9.5):
            t = d / length
            plant(
                border.start[0] + t * (border.end[0] - border.start[0]),
                border.start[1] + t * (border.end[1] - border.start[1]),
                float(rng.uniform(0.75, 1.1)),
                6.0,
            )
    for _ in range(60):
        region = land.regions[int(rng.integers(len(land.regions)))]
        cx = float(rng.uniform(region[0], region[2]))
        cy = float(rng.uniform(region[1], region[3]))
        for _member in range(int(rng.integers(3, 10))):
            plant(cx + float(rng.normal(0, 9)), cy + float(rng.normal(0, 9)),
                  float(rng.uniform(0.7, 1.2)), 5.0)  # fmt: skip
    return found


def roof_material(use: Materials, roof: int) -> str:
    """One of five roof finishes, so that the works do not look all alike."""
    role, other, share, factor = (
        ("roof_metal", "dirt", 0.1, 1.0), ("roof_metal", "dirt", 0.5, 0.8),
        ("roof_metal", "concrete", 0.6, 1.3), ("roof_metal", "car_brown", 0.6, 1.0),
        ("asphalt_aged", "roof_metal", 0.3, 1.0),
    )[roof]  # fmt: skip
    return use.tone(f"far_roof_{roof}", role, other, share, factor)


def _strips(outline: Polygon, step_m: float) -> list[tuple[Point, ...]]:
    """Parallel east-west lines ``step_m`` apart across a convex or nearly convex outline."""
    ys = [p[1] for p in outline]
    lines: list[tuple[Point, ...]] = []
    for y in np.arange(min(ys) + step_m / 2, max(ys), step_m):
        crossings = [
            a[0] + (float(y) - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
            for a, b in zip(outline, (*outline[1:], outline[0]), strict=True)
            if (a[1] > y) != (b[1] > y)
        ]
        if len(crossings) >= 2:
            row = round(float(y), 1)
            lines.append(((round(min(crossings), 1), row), (round(max(crossings), 1), row)))
    return lines


def _box(box: Bounds) -> Polygon:
    w, s, e, n = box
    return ((w, s), (e, s), (e, n), (w, n))


def _bank(coast: tuple[Point, ...], start_m: float) -> Polygon:
    """A strip of 8 to 13 m along the shore, from ``start_m`` of the middle outwards."""
    shore = sorted(p for p in coast if abs(p[0]) >= start_m)
    back = [(x, y + 8.0 + 5.0 * math.sin(x / 37.0) ** 2) for x, y in reversed(shore)]
    return (*shore, *back)


def rectangles(boxes: tuple[Bounds, ...] | list[Bounds]) -> Document:
    """A mask of the inside of rectangles."""
    return polygons([_box(box) for box in boxes])


def polygons(outlines: list[Polygon] | tuple[Polygon, ...]) -> Document:
    """A mask of the inside of outlines."""
    return {"type": "inside_areas",
            "areas": [{"outer_m": [[x, y] for x, y in o]} for o in outlines]}  # fmt: skip


def _noise(name: str, material: str, mask: Document, *, coverage: float = 1.0,
           scales: tuple[float, ...] = (1.0,), cv: float = 0.0,
           label: str | None = None) -> Document:  # fmt: skip
    layer: Document = {"type": "noise", "name": name, "material": material, "coverage": coverage,
                       "scales_m": list(scales), "softness": 1.0, "masks": [mask]}  # fmt: skip
    if cv:
        layer["brightness"] = {"cv": cv, "scales_m": [45.0, 9.0, 1.5]}
    if label:
        layer["semantic_class"] = label
    return layer


def _lines(name: str, material: str, lines: list[tuple[Point, ...]], width_m: float,
           label: str | None = None) -> Document:  # fmt: skip
    layer: Document = {
        "type": "markings", "name": name, "material": material,
        "strokes": [{"type": "polyline", "points_m": [[x, y] for x, y in line],
                     "width_m": width_m} for line in lines],
    }  # fmt: skip
    if label:
        layer["semantic_class"] = label
    return layer


def surfaces(
    land: Land, use: Materials, far_m: float, half_m: float, quay_m: float
) -> list[Document]:
    """The ground layers around the terminal, to lie under the terminal's own."""
    wide = half_m + far_m
    crops = {name: f"far_{name}_field" for name in SPECTRA}
    for name, spectrum in SPECTRA.items():
        use.table[crops[name]] = {"reflectance": {"type": "library", "spectrum_ids": [spectrum]}}
    layers: list[Document] = []
    for name, _, label in _CROPS:
        outlines = [f.outline for f in land.fields if f.crop == name]
        if outlines:
            cv = 0.07 if name == "ploughed" else 0.13
            layers.append(
                _noise(f"far_{name}", crops[name], polygons(outlines), cv=cv, label=label)
            )
    hedge = use.tone("hedge", "leaves", "soil", 0.1, 0.85)
    tracks: list[tuple[Point, ...]] = [(b.start, b.end) for b in land.borders if b.kind == "track"]
    if tracks:
        track = use.tone("farm_track", "dirt", "concrete", 0.55)
        layers.append(_lines("far_tracks", track, tracks, 6.0, "ground"))
    # hedges, and in the same layer the floor of the woods: strips side by side
    hedges: list[tuple[Point, ...]] = [(b.start, b.end) for b in land.borders if b.kind == "hedge"]
    floor: list[tuple[Point, ...]] = [
        strip for wood in land.woods for strip in _strips(wood, WOOD_STRIP_M)
    ]
    if hedges or floor:
        layer = _lines("far_hedges", hedge, hedges, 9.0, "vegetation")
        layer["strokes"] += _lines("floor", hedge, floor, WOOD_STRIP_M + 1.0)["strokes"]
        layers.append(layer)
    # paved yards; the quay runs on a little to the west among them
    paving = use.tone("far_paving", "asphalt_aged", "asphalt_dark", 0.3)
    quay = (-half_m - QUAY_RUN_M, quay_m, -half_m, quay_m + 22.0)
    yards = rectangles([quay, *land.plots[0::2]])
    layers.append(_noise("far_yards", paving, yards, cv=0.14, label="ground"))
    # gravel yards, and sand along the eastern shore
    gravel = use.tone("far_gravel", "concrete", "dirt", 0.2, 0.9)
    soft = [_box(b) for b in land.plots[1::2]] + [_bank(land.east_coast, half_m)]
    layers.append(_noise("far_gravel", gravel, polygons(soft), cv=0.18, label="ground"))
    layers.append(
        _lines(
            "far_roads",
            use.tone("far_road", "concrete", "asphalt_aged", 0.35, 1.25),
            list(land.roads),
            11.0,
            "road",
        )
    )
    rock = use.tone("riprap", "concrete", "asphalt_dark", 0.5)
    bank = polygons([_bank(land.west_coast, half_m + QUAY_RUN_M)])
    layers.append(_noise("far_rock", rock, bank, label="ground"))
    seas = []
    for coast, edge in ((land.west_coast, -wide), (land.east_coast, wide)):
        shore = sorted(coast)
        outer = (edge, land.south_m - 20.0)
        inner = (shore[-1][0] if edge < 0 else shore[0][0], land.south_m - 20.0)
        seas.append((*shore, inner, outer) if edge < 0 else (*shore, outer, inner))
    layers.append(_noise("far_sea", "illustrative_water", polygons(seas), cv=0.04, label="water"))
    return layers
