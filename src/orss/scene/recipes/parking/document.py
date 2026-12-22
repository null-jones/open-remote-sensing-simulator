"""A :class:`~.site.Site` as a scene document: surfaces, markings, cars, kerbs and planting.

The wear, the cars and the planting follow the ``rows`` layout of
:mod:`~orss.scene.recipes.car_park`, along the site's own aisles and bays. Amounts not taken
from there are chosen.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from orss.scene.recipes import _grass
from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    curve,
    description,
    mm,
    pick,
    stream,
    xy,
)
from orss.scene.recipes._place import matching, mesh_object, metadata, shapes_note, stretch_note
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.recipes.car_park import (
    _CARS,
    _CRACK_AREA,
    _MIX,
    _PAINTS,
    BROKEN,
    KERB_HEIGHT_M,
    CarParkParams,
    _ageing,
    _arrow,
    _asphalt,
    _car,
    _crack,
    _engine_at_back,
    _model_shares,
    _models,
    _oil_layers,
    _paler,
    _patch,
    _segment,
    _Standard,
    _tree,
)
from orss.scene.recipes.parking.build import STREET_M, STREET_SIDE_M, choose, make_site, pieces
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Polygon,
    add,
    centre,
    contains_point,
    left_of,
    overlaps,
    segment_box,
    unit,
)
from orss.scene.recipes.parking.site import DIMS, Aisle, Bay, Island, Site

_MAX_STROKES = 1000
_KERB_M = 0.15
_HEDGE_M = 1.0
_MAX_TREES = 16
"""Library trees have up to 0.6 million triangles and the renderer holds 20 million in all:
at most this many are trees (spread over the places that ask for one), the rest shrubs."""
_PARALLEL_FIT_M = 2.2
"""Widest car in a parallel bay: its far mirror may reach over the footway (chosen)."""


@dataclass(frozen=True)
class _Box:
    """An oriented rectangle: centre, size along and across ``angle_deg``."""

    x: float
    y: float
    length_m: float
    width_m: float
    angle_deg: float

    def footprint(self) -> Document:
        return {
            "center_m": xy(self.x, self.y),
            "size_m": xy(self.length_m, self.width_m),
            "rotation_deg": round(self.angle_deg % 360.0, 3),
        }

    def solid(self, height: float, material: str, label: str, foot: float = 0.0) -> Document:
        return {
            "geometry": {
                "type": "box",
                "size_m": [mm(self.length_m), mm(self.width_m), mm(height)],
            },
            "transform": {
                "translation_m": [mm(self.x), mm(self.y), mm(foot + height / 2)],
                "rotation_deg": [0.0, 0.0, round(self.angle_deg % 360.0, 3)],
            },
            "material": material,
            "semantic_class": label,
        }


def _along(a: Point, b: Point, width: float) -> _Box:
    return _Box(
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        math.dist(a, b),
        width,
        math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])),
    )


def _inscribed(polygon: Polygon) -> _Box:
    """The rectangle along the longest edge that lies inside a rectangle, parallelogram or
    trapezoid."""
    edges = itertools.pairwise((*polygon, polygon[0]))
    u = unit(*max(edges, key=lambda e: math.dist(*e)))
    n = left_of(u)
    along = sorted(p[0] * u[0] + p[1] * u[1] for p in polygon)
    across = [p[0] * n[0] + p[1] * n[1] for p in polygon]
    s = (along[1] + along[-2]) / 2
    v = (min(across) + max(across)) / 2
    return _Box(
        s * u[0] + v * n[0],
        s * u[1] + v * n[1],
        max(along[-2] - along[1], 0.2),
        max(max(across) - min(across), 0.2),
        math.degrees(math.atan2(u[1], u[0])),
    )


def _lanes(ways: list[Aisle]) -> list[list[list[float]]]:
    """The middle of each driving lane."""
    out = []
    for way in ways:
        n = left_of(unit(way.a, way.b))
        for side in (0.0,) if way.one_way else (-1.0, 1.0):
            shift = side * way.width_m / 4
            out.append([xy(*add(way.a, n, shift)), xy(*add(way.b, n, shift))])
    return out


def _area(polygon: Polygon) -> float:
    pairs = itertools.pairwise((*polygon, polygon[0]))
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in pairs)) / 2


def _near(footprints: list[Document], **options: object) -> Document:
    return {"type": "near_footprints", "footprints": footprints, **options}


def _markings(name: str, material: str, strokes: list[Document], left: float) -> list[Document]:
    """As many markings layers as the strokes need."""
    return [
        {
            "type": "markings",
            "name": name if start == 0 else f"{name}_{start // _MAX_STROKES + 1}",
            "material": material,
            "strokes": strokes[start : start + _MAX_STROKES],
            "paint_left": left,
        }
        for start in range(0, len(strokes), _MAX_STROKES)
    ]


# --------------------------------------------------------------------------- the ground


def _wear(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    c = params.condition
    ageing = _ageing(params)
    lot = list(site.aisles)
    ways = [*lot, *site.roads, *([site.street] if site.street else [])]
    lanes = _lanes(ways)
    layers: list[Document] = []
    tracks = pick(params.tyre_tracks, c, 0.2, 0.3)
    paler = _paler(use, ageing)
    if tracks > 0:
        layers.append(
            {"type": "paths", "name": "tyre_tracks", "material": paler, "polylines_m": lanes,
             "width_m": 0.6, "gauge_m": 1.6, "softness_m": 0.6, "strength": tracks,
             "patchiness": 0.5}
        )  # fmt: skip
        layers.append(
            {"type": "paths", "name": "pale_aisles", "material": paler,
             "polylines_m": [[xy(*w.a), xy(*w.b)] for w in lot],
             "width_m": mm(DIMS[site.standard].two_way_m * 0.6), "softness_m": 2.0,
             "strength": min(1.0, 2 * tracks), "patchiness": 0.6}
        )  # fmt: skip
    drips = round(curve(c, 0.08, 0.2), 4)
    if drips > 0:
        layers.append(
            {"type": "paths", "name": "drip_line", "material": use("oil"), "polylines_m": lanes,
             "width_m": 0.3, "softness_m": 0.6, "strength": drips, "patchiness": 0.9}
        )  # fmt: skip
    patches = pick(params.patch_share, c, 0.03, 0.10)
    if patches > 0:
        rng = stream(params.seed, "repair_zones")
        zones = []
        for _ in range(2 + int(_area(site.outline) > 2000)):
            way = lot[int(rng.integers(len(lot)))]
            at = add(way.a, unit(way.a, way.b), math.dist(way.a, way.b) * float(rng.uniform()))
            zones.append({"center_m": xy(*at), "size_m": [9.0, 5.0]})
        inside = 45.0 * len(zones)
        layers.append(
            {"type": "patches", "name": "patches", "material": _patch(use, ageing),
             "coverage": round(min(0.35, patches * _area(site.outline) / inside), 4),
             "size_m": [0.4, 4.5], "aspect_min": 0.18, "ragged_m": 0.12,
             "rotation_jitter_deg": 3.0, "brightness": {"cv": 0.06, "scales_m": [2.5, 0.8]},
             "seam": {"material": _crack(use, ageing), "width_m": 0.02},
             "masks": [_near(zones, distance_m=2.0, fade_m=2.0)]}
        )  # fmt: skip
    length = pick(params.crack_m_per_m2, c, 0.25, 1.0)
    share = params.sealed_share
    if share is None:
        share = 0.5 if c <= 0.5 else round(0.5 - 0.6 * (c - 0.5), 4)
    for name, material, part, width in (
        ("cracks_sealed", use("sealant"), share, 0.03),
        ("cracks", _crack(use, ageing), 1.0 - share, curve(c, 0.006, 0.019, new=0.006)),
    ):
        if length * part >= 0.002:
            spacing = 2 * (1 - BROKEN) * _CRACK_AREA / (length * part)
            layers.append(
                {"type": "cracks", "name": name, "material": material,
                 "spacing_m": mm(min(spacing, 1000.0)), "width_m": mm(width),
                 "broken": BROKEN, "rotation_deg": 0.0, "jagged_m": 0.02}
            )  # fmt: skip
    fatigue = round(max(0.0, curve(c, 0.0, 0.3)), 4)
    if params.crack_m_per_m2 is None and fatigue > 0:
        layers.append(
            {"type": "cracks", "name": "fatigue", "material": _crack(use, ageing),
             "pattern": "block", "spacing_m": 0.3, "width_m": 0.012, "area_fraction": fatigue,
             "masks": [{"type": "near_polyline", "polylines_m": _lanes(lot), "distance_m": 1.2,
                        "fade_m": 0.4}]}
        )  # fmt: skip
    return layers


def _frontage(site: Site) -> list[Document]:
    """The footway before the houses: along each straight stretch that has drives."""
    stretches: dict[tuple[float, float], list[Polygon]] = {}
    for drive in site.drives:
        t = unit(drive[0], drive[3])
        stretches.setdefault((round(t[0], 3), round(t[1], 3)), []).append(drive)
    out = []
    for drives in stretches.values():
        start, t = drives[0][0], unit(drives[0][0], drives[0][3])
        away = unit(drives[0][0], drives[0][1])
        along = [(p[0] - start[0]) * t[0] + (p[1] - start[1]) * t[1] for d in drives for p in d]
        a = add(add(start, t, min(along) - 6.0), away, STREET_SIDE_M / 2)
        b = add(add(start, t, max(along) + 6.0), away, STREET_SIDE_M / 2)
        out.append(_along(a, b, STREET_SIDE_M).footprint())
    return out


def _paving(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    """Concrete footways: round buildings, along the street, and the drives."""
    slabs = []
    for building in () if site.drives else site.buildings:
        box = _inscribed(building)
        slabs.append(
            _Box(box.x, box.y, box.length_m + 3.0, box.width_m + 3.0, box.angle_deg).footprint()
        )
    if site.street is not None:
        n = left_of(unit(site.street.a, site.street.b))
        for side in (-1.0, 1.0):
            shift = side * (STREET_M + STREET_SIDE_M) / 2
            a, b = add(site.street.a, n, shift), add(site.street.b, n, shift)
            slabs.append(_along(a, b, STREET_SIDE_M).footprint())
    slabs += [_inscribed(d).footprint() for d in site.drives] + _frontage(site)
    if not slabs:
        return []
    # not on what is driven on
    driven = [
        _along(w.a, w.b, w.width_m).footprint()
        for w in (*site.roads, *([site.street] if site.street else []))
    ]
    masks = [_near(slabs)]
    if driven:
        masks.append(_near(driven, invert=True))
    c = params.condition
    layers = [
        _grass.noise(
            "concrete",
            use("concrete"),
            1.0,
            [1.0],
            masks=masks,
            brightness=curve(c, 0.08, 0.12, new=0.03),
        )
    ]
    grime = curve(c, 0.25, 0.6)
    if grime > 0:  # footways age with the lot
        layers.append(
            _grass.noise("footway_grime", use("grime"), grime, [2.0, 0.5, 0.12], softness=1.0,
                         masks=masks)
        )  # fmt: skip
    moss = curve(c, 0.04, 0.15)
    if moss > 0:
        layers.append(
            _grass.noise("footway_weeds", use("weeds"), moss, [0.9, 0.25, 0.08], softness=0.3,
                         masks=masks)
        )  # fmt: skip
    cracked = curve(c, 0.5, 1.0)
    if cracked > 0:
        layers.append(
            {"type": "cracks", "name": "footway_cracks", "material": use("crack"),
             "spacing_m": mm(max(0.6, 0.9 / cracked)), "width_m": 0.008, "broken": 0.3,
             "rotation_deg": 0.0, "jagged_m": 0.02, "masks": masks}
        )  # fmt: skip
    return layers + _markings("footway_joints", use("crack"), _joints(site, slabs), 0.9)


def _joints(site: Site, slabs: list[Document]) -> list[Document]:
    """Joints across every narrow footway slab, about two metres apart, off the roads."""
    ways = [*site.roads, *([site.street] if site.street else [])]
    driven = [segment_box(w.a, w.b, w.width_m) for w in ways]
    out: list[Document] = []
    for slab in slabs:
        (x, y), (length, width) = slab["center_m"], slab["size_m"]
        turn = math.radians(slab["rotation_deg"])
        u = (math.cos(turn), math.sin(turn))
        n = left_of(u)
        if width > 4.0:  # a building's surround, not a strip
            continue
        for s in np.arange(-length / 2 + 1.0, length / 2 - 0.5, 1.8):
            at = add((x, y), u, float(s))
            p, q = add(at, n, -width / 2), add(at, n, width / 2)
            if not any(overlaps(segment_box(p, q, 0.05), d) for d in driven):
                out.append(_segment(p, q))
    return out


def _wheelchair(bay: Bay) -> list[Document]:
    """The symbol, read from the aisle."""
    theta = math.radians(bay.axis_deg)
    up = (math.cos(theta), math.sin(theta))
    right = (up[1], -up[0])
    start = add(bay.centre, up, -bay.length_m / 2)

    def at(u: float, v: float) -> list[float]:
        return xy(*add(add(start, right, u), up, v + 1.6))

    return [
        {"type": "arc", "center_m": at(-0.05, -0.25), "radius_m": 0.36,
         "start_deg": round((110.0 + bay.axis_deg - 90.0) % 360.0, 3), "sweep_deg": 290.0,
         "width_m": 0.1},
        {"type": "arc", "center_m": at(-0.08, 0.6), "radius_m": 0.07, "width_m": 0.14},
        {"type": "polyline",
         "points_m": [at(-0.08, 0.44), at(-0.02, -0.1), at(0.28, -0.1), at(0.42, -0.45)],
         "width_m": 0.12},
        {"type": "segment", "start_m": at(-0.04, 0.2), "end_m": at(0.28, 0.2), "width_m": 0.1},
    ]  # fmt: skip


def _bay_lines(site: Site) -> list[Document]:
    """Both sides of every bay and, where rows meet back to back or the lot ends, its far
    end; a parallel bay has its ends and its road side. A line two bays share is drawn once."""
    seen: set[tuple[tuple[float, float], ...]] = set()
    out = []
    for bay in site.bays:
        p = bay.polygon
        edges = [(p[1], p[2]), (p[3], p[0])]
        if bay.kind == "parallel":
            edges.append((p[0], p[1]))
        for a, b in edges:
            key = tuple(
                sorted(((round(a[0], 1), round(a[1], 1)), (round(b[0], 1), round(b[1], 1))))
            )
            if key not in seen:
                seen.add(key)
                out.append(_segment(a, b))
    return out


def _markings_of(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    left = params.paint_left
    if left is None:
        left = round(1.0 - curve(params.condition, 0.40, 0.75), 4)
    fade = round(curve(params.condition, 0.30, 0.75), 4)
    white = use.tone("line_paint", "white_paint", "asphalt_aged", fade)
    traffic = round(max(0.17, 1.0 - 1.3 * (1.0 - left)), 4)

    yellow: list[Document] = []
    for zone in site.hatches:
        a, b, c, d = zone
        length = math.dist(b, c)
        u, along = unit(b, c), unit(a, b)
        wide = math.dist(a, b)
        step = 0.3
        while step + wide < length:
            yellow.append(_segment(add(a, u, step), add(add(a, u, step + wide), along, wide)))
            step += 0.6
        yellow += [_segment(a, d), _segment(b, c)]
    yellow += [s for bay in site.bays if bay.kind == "accessible" for s in _wheelchair(bay)]

    arrows: list[Document] = []
    for way in site.aisles:
        length = math.dist(way.a, way.b)
        if not way.one_way or length < 8.0:
            continue
        t = unit(way.a, way.b)
        heading = math.degrees(math.atan2(t[1], t[0])) % 360.0
        for share in np.arange(1, max(2, round(length / 25.0)) + 1):
            middle = add(way.a, t, length * float(share) / (max(2, round(length / 25.0)) + 1))
            arrows.append(_arrow(middle[0], middle[1], round(heading, 3)))
    if site.street is not None:
        street = site.street
        t = unit(street.a, street.b)
        for s in np.arange(1.0, math.dist(street.a, street.b) - 3.0, 9.0):
            arrows.append(_segment(add(street.a, t, float(s)), add(street.a, t, float(s) + 3.0)))
        for road in site.roads:  # where a road meets the street: give way
            end = min(
                (road.a, road.b),
                key=lambda p: abs((p[0] - street.a[0]) * t[1] - (p[1] - street.a[1]) * t[0]),
            )
            out = unit(road.b if end == road.a else road.a, end)
            line = add(end, out, -(STREET_M / 2 + 0.5))
            n = left_of(out)
            half = road.width_m / 2 - 0.2
            if abs(out[0] * t[0] + out[1] * t[1]) < 0.5:
                arrows.append(_segment(add(line, n, -half), add(line, n, half), 0.3))

    drains = []
    for way in site.aisles:
        t = unit(way.a, way.b)
        n = left_of(t)
        for part in (0.3, 0.75):
            at = add(add(way.a, t, math.dist(way.a, way.b) * part), n, way.width_m / 2 - 0.45)
            drains.append(_segment(add(at, t, -0.22), add(at, t, 0.22), 0.3))

    return [
        *_markings("bay_lines", white, _bay_lines(site), left),
        *_markings("accessible_marks", use("yellow_paint"), yellow, left),
        *_markings("aisle_marks", white, arrows, traffic),
        {"type": "markings", "name": "drains", "material": use("metal"), "strokes": drains},
    ]


def _dirt(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    c = params.condition
    kerb = [[xy(*p) for p in (*site.outline, site.outline[0])]]
    layers: list[Document] = []

    def near_kerb(distance: float, fade: float) -> list[Document]:
        return [{"type": "near_polyline", "polylines_m": kerb, "distance_m": distance,
                 "fade_m": fade}]  # fmt: skip

    edge = pick(params.kerb_dirt, c, 0.30, 0.70)
    if edge > 0:
        layers.append(
            _grass.noise("kerb_dirt", use("dirt"), edge, [3.0, 0.8, 0.2, 0.05],
                   masks=near_kerb(0.6, 0.4))
        )  # fmt: skip
    field = pick(params.dirt, c, 0.02, 0.08)
    if field > 0:
        layers.append(
            _grass.noise("dirt", use("grime"), field, [2.5, 0.6, 0.2, 0.07], softness=1.0,
                   warp=(0.3, 1.0))
        )  # fmt: skip
    weeds = pick(params.weeds, c, 0.08, 0.35)
    if weeds > 0:
        layers.append(
            _grass.noise("weeds", use("weeds"), weeds, [1.5, 0.3, 0.08], softness=0.3,
                   masks=near_kerb(0.3, 0.1))
        )  # fmt: skip
    litter = pick(params.litter_per_100m2, c, 0.2, 1.0)
    if litter > 0:
        layers.append(
            {"type": "spots", "name": "litter", "material": use("litter"),
             "density_per_m2": round(litter / 100.0, 6), "diameter_m": [0.06, 0.25],
             "strength": [0.7, 1.0], "softness": 0.1, "irregularity": 1.4, "core": 0.0}
        )  # fmt: skip
    return layers


def _verge(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    """Grass off the lot, the roads, the footways and the drives."""
    c = params.condition
    paved = [
        _along(w.a, w.b, w.width_m).footprint()
        for w in (*site.roads, *([site.street] if site.street else []))
    ]
    if site.street is not None:
        paved.append(_along(site.street.a, site.street.b, STREET_M + 2 * STREET_SIDE_M).footprint())
    for building in () if site.drives else site.buildings:
        box = _inscribed(building)
        paved.append(
            _Box(box.x, box.y, box.length_m + 3.0, box.width_m + 3.0, box.angle_deg).footprint()
        )
    paved += [_inscribed(d).footprint() for d in site.drives] + _frontage(site)
    outside: list[Document] = [
        {"type": "inside_polygon", "polygon_m": [xy(*p) for p in site.outline], "invert": True}
    ]
    if paved:
        outside.append(_near(paved, invert=True))
    turf = _grass.turf(
        use, curve(c, 0.5, 0.7, new=0.3), dry=curve(c, 0.2, 0.45), thatch=curve(c, 0.03, 0.08)
    )
    layers = [{"type": "blend", "name": "verge", "masks": outside, **turf}]
    soil = curve(c, 0.05, 0.2)
    if soil > 0:
        layers.append(
            _grass.noise("verge_soil", use("soil"), soil, [1.6, 0.6, 0.2, 0.07], softness=0.7,
                         masks=outside, warp=(0.25, 1.2))
        )  # fmt: skip
    return layers


# --------------------------------------------------------------------------- cars


def _car_shape(
    base: Point, across: Point, offset: float, car: tuple[float, float, float]
) -> tuple[Point, Polygon]:
    """``(middle, footprint)`` of a car ``(length, width, heading in degrees)``, moved
    ``offset`` along ``across`` from ``base``."""
    length, width, heading = car
    middle = add(base, across, offset)
    ahead = (math.cos(math.radians(heading)), math.sin(math.radians(heading)))
    a, b = add(middle, ahead, -length / 2), add(middle, ahead, length / 2)
    return middle, segment_box(a, b, width)


def _cars(
    params: CarParkParams, site: Site, use: Materials, library: AssetLibrary | None
) -> tuple[list[tuple[str, Document]], dict[str, Document], list[list[float]]]:
    """``(cars, their layered surfaces, oil stain places)``. Bays near the door fill first;
    every bay draws its car whether used or not."""
    n = len(site.bays)
    dims = DIMS[site.standard]
    standard = "uk" if params.standard == "nl" else params.standard
    rng = stream(params.seed, "cars")
    kinds = rng.choice(len(_CARS), size=n, p=[t.share for t in _CARS])
    paints = _PAINTS[standard]
    paint = rng.choice(len(paints), size=n, p=[s for _, s in paints])
    offsets = np.clip(rng.normal(0.0, (0.08, 0.12), size=(n, 2)), -0.25, 0.25)
    yaw = np.clip(rng.normal(0.0, 1.5, size=n), -4.0, 4.0)
    swapped = rng.random(n) < 0.1
    at_back = _engine_at_back(params.seed, n) ^ swapped
    drawn = stream(params.seed, "models").random(n)
    soil = stream(params.seed, "car_dirt").random(n)
    careless = stream(params.seed, "careless").random(n) < 0.04  # over the line
    most = params.car_dirt if params.car_dirt is not None else curve(params.condition, 0.12, 0.3)

    narrow = min((b.width_m for b in site.bays if b.kind != "parallel"), default=_PARALLEL_FIT_M)
    fleets: dict[bool, tuple[list[Asset], npt.NDArray[np.float64]]] = {}
    mix = _MIX[standard]
    for parallel, width, depth in (
        (False, narrow, dims.bay_depth_m),
        (True, _PARALLEL_FIT_M, dims.parallel_m[0] - 0.7),
    ):
        fit = _Standard(width, depth, 0.0, 0.0, dims.keeps_left)
        models = _models(library, fit, params.pixel_m)
        fleet = [a for found in models.values() for a in found]
        edges = np.asarray(np.cumsum(_model_shares(models, mix) if fleet else []), np.float64)
        fleets[parallel] = (fleet, edges)

    keys = stream(params.seed, "occupancy").random(n)
    order = []
    for i, bay in enumerate(site.bays):
        weight = 0.25 + math.exp(-math.dist(bay.centre, site.door) / 20.0)
        if bay.kind == "accessible":
            weight *= 0.3
        order.append((-(keys[i] ** (1.0 / weight)), i))
    used = sorted(i for _, i in sorted(order)[: round(params.occupancy * n)])

    stain_share = params.oil_bay_share
    if stain_share is None:
        stain_share = curve(params.condition, 0.40, 0.70)
    stained = stream(params.seed, "oil").permutation(n)[: round(stain_share * n)]
    stains = []
    for i in sorted(int(s) for s in stained):
        bay = site.bays[i]
        theta = math.radians(bay.axis_deg)
        end = bay.length_m / 2 - 1.0
        sign = 1.0 if at_back[i] else -1.0
        stains.append(xy(*add(bay.centre, (math.cos(theta), math.sin(theta)), sign * end)))

    placed = Occupied()
    objects: list[tuple[str, Document]] = []
    surfaces: dict[str, Document] = {}
    for number, index in enumerate(used, start=1):
        bay = site.bays[index]
        kind = _CARS[kinds[index]]
        length, width, height = kind.size
        asset = None
        fleet, edges = fleets[bay.kind == "parallel"]
        if fleet:
            found = int(np.searchsorted(edges, drawn[index]))
            asset = fleet[min(found, len(fleet) - 1)]
            length, width, height = asset.length_m, asset.width_m, asset.height_m
        towards = bay.axis_deg
        u = (math.cos(math.radians(towards)), math.sin(math.radians(towards)))
        v = left_of(u)
        if bay.kind == "parallel":
            # with the traffic of its side of the road
            aisle = site.aisles[bay.aisle]
            t = unit(aisle.a, aisle.b)
            to_left = (bay.centre[0] - aisle.a[0]) * -t[1] + (bay.centre[1] - aisle.a[1]) * t[0]
            if not aisle.one_way and (to_left > 0) != dims.keeps_left:
                towards += 180.0
        elif not at_back[index] and not site.aisles[bay.aisle].one_way:
            towards += 180.0
        spare = max(0.0, bay.width_m - 0.02 - width)
        limit = max(0.0, math.degrees(math.asin(min(1.0, spare / length))) - 0.005)
        turn = float(np.clip(yaw[index], -limit, limit))
        cos, sin = abs(math.cos(math.radians(turn))), abs(math.sin(math.radians(turn)))
        reach_u = (length * cos + width * sin) / 2
        reach_v = (length * sin + width * cos) / 2
        slack_v = max(0.0, bay.width_m / 2 - reach_v - 0.001)
        slack_u = max(0.0, bay.length_m / 2 - reach_u - 0.001)
        across = float(np.clip(offsets[index, 0], -slack_v, slack_v))
        along = float(np.clip(offsets[index, 1], -slack_u, slack_u))
        if 2 * reach_u > bay.length_m and bay.kind != "parallel":  # out into the aisle
            along = bay.length_m / 2 - reach_u

        base = add(bay.centre, u, along)
        heading = towards + turn
        car = (length, width, heading)
        middle, shape = _car_shape(base, v, across, car)
        if careless[index]:  # a wheel over the line, if the neighbour leaves room
            wide = math.copysign(slack_v + 0.18, offsets[index, 0])
            other, over = _car_shape(base, v, wide, car)
            clear = bay.width_m + 0.3
            if not placed.hits(over) and not any(
                math.dist(other, site.bays[j].centre) < clear and j != index and j in used
                for j in range(index + 1, n)
            ):
                middle, shape = other, over
        placed.add(shape)
        name = f"car_{number:03d}"
        entry, glazed = _car(
            params,
            use,
            name,
            (middle[0], middle[1], round(heading % 360.0, 2)),
            kind.name,
            (length, width, height),
            asset,
            paints[paint[index]][0],
            round(float(most * soil[index]), 3),
        )
        surfaces |= glazed
        objects.append((name, entry))
    return objects, surfaces, stains


# --------------------------------------------------------------------------- kerbs and planting


def _kerbs(site: Site, use: Materials) -> list[Document]:
    """Kerbs round the lot and along the roads, open where they join."""
    ways = [*site.roads, *([site.street] if site.street else [])]
    boxes = [segment_box(w.a, w.b, w.width_m) for w in ways]
    mouths = [*boxes, *site.drives]
    material = use("concrete")
    out = []

    def kerb(p: Point, q: Point, blocked: list[Polygon]) -> None:
        for a, b in pieces(p, q, blocked, 0.25):
            out.append(_along(a, b, _KERB_M).solid(KERB_HEIGHT_M, material, "kerb"))

    for p, q in itertools.pairwise((*site.outline, site.outline[0])):
        t = unit(p, q)
        outward = (t[1], -t[0])
        kerb(add(p, outward, _KERB_M / 2), add(q, outward, _KERB_M / 2), mouths)
    for i, way in enumerate(ways):
        n = left_of(unit(way.a, way.b))
        others = [b for j, b in enumerate(boxes) if j != i]
        for side in (-1.0, 1.0):
            shift = side * (way.width_m + _KERB_M) / 2
            a, b = add(way.a, n, shift), add(way.b, n, shift)
            kerb(a, b, [*others, *site.drives, site.outline])
    return out


def _planting(
    params: CarParkParams, site: Site, use: Materials, library: AssetLibrary | None
) -> list[tuple[str, Document]]:
    """Islands, hedges, strips with trees and street lamps."""
    rng = stream(params.seed, "planting")
    trees = matching(library, params.pixel_m, "vegetation", "tree")
    trees += matching(library, params.pixel_m, "vegetation", "conifer")
    # the lightest shrub model (some have fifteen times the triangles of others)
    shrubs = sorted(
        matching(library, params.pixel_m, "vegetation", "shrub"),
        key=lambda a: (a.levels[a.level_for(params.pixel_m)].path.stat().st_size, a.id),
    )[:1]
    wanted: list[tuple[Point, float, float]] = []
    lamps = matching(library, params.pixel_m, "infrastructure", "street_lamp")
    out: list[tuple[str, Document]] = []
    counts: dict[str, int] = {}

    def put(kind: str, entry: Document) -> None:
        counts[kind] = counts.get(kind, 0) + 1
        out.append((f"{kind}_{counts[kind]}", entry))

    def clear(at: Point, reach: float) -> bool:
        """Whether a crown of this radius stays off the buildings."""
        reach *= math.sqrt(2)  # the turned mesh's box reaches further than its crown
        square = segment_box((at[0] - reach, at[1]), (at[0] + reach, at[1]), 2 * reach)
        return not any(overlaps(square, building) for building in site.buildings)

    def tree(at: Point, radius: float, foot: float) -> None:
        wanted.append((at, radius, foot))

    def plant_tree(at: Point, radius: float, foot: float) -> None:
        if trees:
            model = trees[int(rng.integers(len(trees)))]
            crown = max(model.length_m, model.width_m)
            grown = min(2.0, 2 * radius / crown)
            if not clear(at, crown / 2 * grown):
                return
            put("tree", mesh_object(model, params.pixel_m, use, (at[0], at[1], foot),
                                    float(rng.uniform(0, 360)), "tree", scale=grown))  # fmt: skip
        else:
            size = mm(min(radius, 3.0))
            if not clear(at, size):
                return
            put("tree", _tree([mm(at[0]), mm(at[1])], size, size + 1.6, use))

    paved = [
        site.outline,
        *site.drives,
        *(segment_box(w.a, w.b, w.width_m + 1.0) for w in site.roads),
    ]
    if site.street is not None:
        paved.append(segment_box(site.street.a, site.street.b, STREET_M + 2 * STREET_SIDE_M))
    crowns = Occupied()

    def verge_tree(at: Point, radius: float) -> bool:
        """A tree in the grass, its crown clear of what is paved, built or planted."""
        square = segment_box((at[0] - radius, at[1]), (at[0] + radius, at[1]), 2 * radius)
        if any(overlaps(square, p) for p in paved) or not clear(at, radius) or crowns.hits(square):
            return False
        crowns.add(square)
        tree(at, radius, 0.0)
        return True

    def shrub(at: Point, width: float, foot: float) -> None:
        model = shrubs[int(rng.integers(len(shrubs)))]
        size = max(model.length_m, model.width_m)
        grown = float(rng.uniform(0.7, 1.0)) * min(1.0, width / size)
        put("shrub", mesh_object(model, params.pixel_m, use, (at[0], at[1], foot),
                                 float(rng.uniform(0, 360)), "shrub", scale=grown))  # fmt: skip

    def lamp(at: Point, foot: float) -> None:
        if lamps:
            put("lamp", mesh_object(lamps[0], params.pixel_m, use, (at[0], at[1], foot),
                                    float(rng.uniform(0, 360)), "pole"))  # fmt: skip
        else:
            put(
                "lamp",
                {
                    "geometry": {"type": "cylinder", "radius_m": 0.12, "height_m": 6.0},
                    "transform": {"translation_m": [mm(at[0]), mm(at[1]), mm(foot + 3.0)]},
                    "material": use("metal"),
                    "semantic_class": "pole",
                },
            )

    def hedge(box: _Box, foot: float) -> None:
        width = min(box.width_m, _HEDGE_M)
        u = (math.cos(math.radians(box.angle_deg)), math.sin(math.radians(box.angle_deg)))
        a = add((box.x, box.y), u, -box.length_m / 2)
        if shrubs:
            for s in np.arange(width / 2, box.length_m - width / 4, width * 0.9):
                shrub(add(a, u, float(s)), width * 1.1, foot)
        else:
            low = _Box(box.x, box.y, box.length_m, width * 0.8, box.angle_deg)
            put("hedge", low.solid(0.9, use("leaves"), "shrub", foot))

    def planted(box: _Box, island: Island, foot: float) -> None:
        u = (math.cos(math.radians(box.angle_deg)), math.sin(math.radians(box.angle_deg)))
        start = add((box.x, box.y), u, -box.length_m / 2)
        if island.planting == "tree":
            if box.length_m > 9.0:
                for s in np.arange(3.0, box.length_m - 2.0, float(rng.uniform(6.0, 10.0))):
                    tree(add(start, u, float(s)), float(rng.uniform(1.25, 2.25)), foot)
            else:
                tree((box.x, box.y), float(rng.uniform(1.25, 2.25)), foot)
        elif island.planting == "shrubs" and shrubs:
            for k in range(int(rng.integers(2, 4))):
                at = add(start, u, box.length_m * (0.2 + 0.3 * k))
                shrub(at, min(box.width_m, 1.6), foot)
        elif island.planting == "hedge":
            hedge(box, foot)
        elif island.planting == "lamp":
            lamp((box.x, box.y), foot)

    kerbed = KERB_HEIGHT_M
    for island in site.islands:
        box = _inscribed(island.polygon)
        x, y = centre(island.polygon)
        on_lot = any(overlaps(island.polygon, (p, q, centre(site.outline))) for p, q in
                     itertools.pairwise((*site.outline, site.outline[0])))  # fmt: skip
        inside = on_lot and contains_point(site.outline, (x, y))
        if not inside:  # off the lot: in the grass
            if island.planting == "tree":
                for s in np.arange(2.0, box.length_m, 9.0):
                    theta = math.radians(box.angle_deg)
                    u = (math.cos(theta), math.sin(theta))
                    at = add((box.x, box.y), u, float(s) - box.length_m / 2)
                    verge_tree(at, float(rng.uniform(1.5, 5.0)))
            else:
                planted(box, island, 0.0)
            continue
        put("kerbed", box.solid(kerbed, use("concrete"), "island"))
        if box.length_m > 2 * _KERB_M + 0.2 and box.width_m > 2 * _KERB_M + 0.2:
            soil = _Box(
                box.x, box.y, box.length_m - 2 * _KERB_M, box.width_m - 2 * _KERB_M, box.angle_deg
            )
            put("island", soil.solid(0.01, "island_surface", "island", kerbed))
        planted(box, island, kerbed + 0.01)

    if site.street is not None:
        t = unit(site.street.a, site.street.b)
        n = left_of(t)
        for s in np.arange(12.0, math.dist(site.street.a, site.street.b) - 4.0, 28.0):
            at = add(add(site.street.a, t, float(s)), n, STREET_M / 2 + STREET_SIDE_M - 0.4)
            if not any(contains_point(w, at) for w in (site.outline, *site.buildings)):
                lamp(at, 0.0)
    x0, y0, x1, y1 = site.extent
    left = int((x1 - x0) * (y1 - y0) / 700.0)
    for _ in range(12 * left):
        if left <= 0:
            break
        at = (float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)))
        left -= verge_tree(at, float(rng.uniform(1.5, 5.0)))
    step = max(1.0, len(wanted) / _MAX_TREES)
    chosen = {int(k * step) for k in range(min(len(wanted), _MAX_TREES))}
    for number, (at, radius, foot) in enumerate(wanted):
        if number in chosen or not shrubs:
            plant_tree(at, radius, foot)
        else:
            shrub(at, 1.6, foot)
    return out


_ROOFS = (
    ("roof_gravel", 0.3),
    ("roof_membrane", 0.2),
    ("roof_bitumen", 0.35),
    ("roof_metal", 0.15),
)
"""The kinds of flat roof and how often each is drawn (chosen)."""
_UNITS = ((1.0, 0.8, 0.6), (2.2, 1.4, 1.0), (3.4, 2.2, 1.6))
"""Length, width and height of roof units (chosen)."""
_HOUSES = (
    "farmhouse_american",
    "mobile_home_gable",
    "rural_bungalow",
    "rural_two_storey_house",
    "rural_stilt_house",
)
"""The library's dwellings (its other buildings are halls and towers, or need their maps)."""


def _house_slots(entry: Document, asset: Asset, use: Materials, roof: str) -> None:
    """The materials of a house: its roof drawn per house, its walls by their class."""
    for slot in asset.slots:
        kind = slot.material_class
        if kind.startswith("roof."):
            role = "roof_metal" if "metal" in kind else roof
        elif kind.startswith("wall."):
            role = {"wall.brick": "wall_brick", "wall.timber_cladding": "wall_timber"}.get(
                kind, "wall_render"
            )
        elif kind.startswith("pavement."):
            role = "concrete"
        else:
            continue
        entry["slots"][slot.name] = use(role)


def _houses(
    params: CarParkParams, site: Site, use: Materials, library: AssetLibrary | None
) -> list[tuple[str, Document]]:
    """Library houses on the plots, facing the road; none where the library has none."""
    models = matching(library, params.pixel_m, "buildings", *_HOUSES)
    if not models:
        return []
    rng = stream(params.seed, "houses")
    out = []
    for plot in site.buildings:
        a, b, c, _ = plot  # front corner, back corner, far back corner
        deep, wide = math.dist(a, b), math.dist(b, c)
        model = models[int(rng.integers(len(models)))]
        roof = ("roof_shingle", "roof_tile", "roof_slab")[int(rng.integers(3))]
        front = unit(b, a)  # towards the road
        heading = math.degrees(math.atan2(front[1], front[0]))
        if model.id == "mobile_home_gable":  # its long side to the road
            heading += 90.0
            across, along = model.length_m, model.width_m
        else:
            across, along = model.width_m, model.length_m
        grown = min(1.0, (wide + 1.0) / across, (deep + 2.0) / along)
        x, y = centre(plot)
        entry = mesh_object(
            model, params.pixel_m, use, (x, y, 0.0), heading, "building", scale=grown
        )
        _house_slots(entry, model, use, roof)
        out.append(("house", entry))
    return out


def _roof(params: CarParkParams, use: Materials, box: _Box, kind: str) -> Document:
    """The surface of one flat roof, with its seams or ribs."""
    c = params.condition
    cv, scales = {
        "roof_gravel": (0.14, [1.2, 0.3, 0.1]),
        "roof_membrane": (0.04, [4.0, 1.0]),
        "roof_bitumen": (0.08, [3.0, 0.6]),
        "roof_metal": (0.05, [6.0, 1.5]),
    }[kind]
    layers = [
        _grass.noise("stains", use("grime"), curve(c, 0.05, 0.2), [3.0, 0.8, 0.2], softness=1.0)
    ]
    seam = {
        "roof_membrane": (2.0, "grime"),
        "roof_bitumen": (1.0, "sealant"),
        "roof_metal": (0.6, "galvanised"),
    }.get(kind)
    if seam is not None:
        theta = math.radians(box.angle_deg)
        u = (math.cos(theta), math.sin(theta))
        n = left_of(u)
        lines = []
        for s in np.arange(-box.length_m / 2 + seam[0], box.length_m / 2 - 0.2, seam[0]):
            at = add((box.x, box.y), u, float(s))
            lines.append(_segment(add(at, n, -box.width_m / 2), add(at, n, box.width_m / 2), 0.07))
        layers += _markings("seams", use(seam[1]), lines, 1.0)
    base = {"material": use(kind), "brightness": {"cv": cv, "scales_m": scales}}
    return {"type": "layered", "base": base, "layers": layers}


def _buildings(
    params: CarParkParams, site: Site, use: Materials
) -> tuple[list[tuple[str, Document]], dict[str, Document]]:
    """``(flat-roofed buildings with parapet and units, their roof surfaces)``."""
    rng = stream(params.seed, "buildings")
    out: list[tuple[str, Document]] = []
    surfaces: dict[str, Document] = {}
    for number, building in enumerate(site.buildings, start=1):
        box = _inscribed(building)
        height = round(float(rng.uniform(3.5, 8.0)), 2)
        kind = _ROOFS[int(rng.choice(len(_ROOFS), p=[s for _, s in _ROOFS]))][0]
        name = f"roof_surface_{number}"
        surfaces[name] = _roof(params, use, box, kind)
        parts = [box.solid(height, name, "building")]
        theta = math.radians(box.angle_deg)
        u = (math.cos(theta), math.sin(theta))
        n = left_of(u)
        rise = round(float(rng.uniform(0.25, 0.7)), 2)
        rim = use("concrete" if rng.random() < 0.5 else "roof_metal")
        for side in (-1.0, 1.0):  # parapet
            mid = add((box.x, box.y), n, side * (box.width_m - 0.3) / 2)
            edge = _Box(mid[0], mid[1], box.length_m, 0.3, box.angle_deg)
            parts.append(edge.solid(rise, rim, "building", height))
            mid = add((box.x, box.y), u, side * (box.length_m - 0.3) / 2)
            edge = _Box(mid[0], mid[1], 0.3, box.width_m - 0.6, box.angle_deg)
            parts.append(edge.solid(rise, rim, "building", height))
        taken = Occupied()
        for _ in range(int(box.length_m * box.width_m // 90)):
            long, wide, tall = _UNITS[int(rng.integers(len(_UNITS)))]
            reach_u = max(box.length_m / 2 - 1.0 - long / 2, 0.0)
            reach_v = max(box.width_m / 2 - 1.0 - wide / 2, 0.0)
            at = add((box.x, box.y), u, float(rng.uniform(-reach_u, reach_u)))
            at = add(at, n, float(rng.uniform(-reach_v, reach_v)))
            square = segment_box(add(at, u, -long / 2), add(at, u, long / 2), wide)
            if taken.hits(square):
                continue
            taken.add(square)
            unit_box = _Box(at[0], at[1], long, wide, box.angle_deg)
            metal = use("metal" if rng.random() < 0.6 else "galvanised")
            parts.append(unit_box.solid(tall, metal, "building", height))
        for part in parts:
            part["group"] = f"building_{number}"
            out.append((f"building_{number}", part))
    return out, surfaces


# --------------------------------------------------------------------------- the document


def build_layout(params: CarParkParams, library: AssetLibrary | None) -> Document:
    """The scene document of a car park whose ``layout`` is not ``rows``."""
    kind = params.layout if params.layout != "any" else choose(params.bays, params.seed)
    site = make_site(kind, params.bays, params.standard, params.seed)
    use = Materials(params)
    ageing = _ageing(params)
    base_role = _asphalt(use, ageing)
    cars, car_surfaces, stains = _cars(params, site, use, library)

    layers = _wear(params, site, use)
    layers += _oil_layers(params, None, use, stains)  # type: ignore[arg-type]
    layers += _paving(params, site, use)
    layers += _markings_of(params, site, use)
    layers += _dirt(params, site, use)
    layers += _verge(params, site, use)

    # a site with drives has houses (from the library, or none), else flat-roofed buildings
    if site.drives:
        roofs: dict[str, Document] = {}
        built = _houses(params, site, use, library)
    else:
        built, roofs = _buildings(params, site, use)
    others = [
        *(("kerb", e) for e in _kerbs(site, use)),
        *_planting(params, site, use, library),
        *built,
    ]
    objects: dict[str, Document] = {}
    for number, (name, entry) in enumerate(cars, start=1):
        entry["instance_id"] = number
        objects[name] = entry
    kerbs = len(cars) + 1  # one thing: its pieces meet at corners
    wholes: dict[str, int] = {}
    for number, (name, entry) in enumerate(others, start=kerbs + 1):
        if name == "kerb":
            entry["instance_id"], entry["group"] = kerbs, "kerbs"
        elif name.startswith("building_"):
            entry["instance_id"] = wholes.setdefault(name, number)
        else:
            entry["instance_id"] = number
        key = name
        if name in ("kerb", "house") or name.startswith("building_"):
            key = f"{name}_{number}"
        objects[key] = entry

    x0, y0, x1, y1 = site.extent
    pavement: Document = {
        "type": "layered",
        "base": {
            "material": base_role,
            "brightness": {
                "cv": round(curve(params.condition, 0.06, 0.08, new=0.03), 4),
                "scales_m": [24.0, 6.0, 1.5, 0.3],
            },
        },
        "layers": layers,
        "area": {
            "type": "rectangle",
            "center_m": xy((x0 + x1) / 2, (y0 + y1) / 2),
            "size_m": xy(x1 - x0, y1 - y0),
        },
    }
    surface: Document = {
        "type": "layered",
        "base": _grass.turf(
            use, 0.7, dry=curve(params.condition, 0.25, 0.45, new=0.05),
            thatch=curve(params.condition, 0.05, 0.1),
        ),
        "layers": [
            _grass.noise("soil", use("soil"), curve(params.condition, 0.15, 0.4, new=0.05),
                         [1.5, 0.4, 0.1], softness=0.4),
        ],
    }  # fmt: skip
    extra = {}
    if any(o.get("material") == "island_surface" for o in objects.values()):
        extra["island_surface"] = surface
    materials = {**use.table, "pavement": pavement, **extra, **roofs, **car_surfaces}
    accessible = sum(bay.kind == "accessible" for bay in site.bays)
    text = description(
        [
            f"A {params.standard.upper()} car park of {len(site.bays)} bays ({accessible} "
            f"accessible), layout '{kind}', {len(cars)} occupied, condition "
            f"{params.condition:g}, seed {params.seed}.",
            f"Scene about {x1 - x0:.1f} m by {y1 - y0:.1f} m. "
            "Written by the car_park recipe; edit freely.",
            shapes_note(library),
            *stretch_note(objects, library, params.pixel_m),
        ],
        use,
    )
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": metadata("Car park", text, objects, library),
        "seed": params.seed,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "pavement", "semantic_class": "ground"},
        "materials": materials,
        "objects": objects,
    }
