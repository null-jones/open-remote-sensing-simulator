"""The ground of a site: wear of the asphalt, footways, dirt and the grass around."""

import itertools
import math

import numpy as np

from orss.scene.recipes import _grass
from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    curve,
    mm,
    pick,
    stream,
    xy,
)
from orss.scene.recipes._parking import (
    BROKEN,
    CRACK_AREA,
    CarParkParams,
    crack_fill,
    paint_segment,
    paler_asphalt,
    patch_asphalt,
    wear_ageing,
)
from orss.scene.recipes.parking.boxes import (
    Box,
    box_along,
    inscribed,
    markings_layers,
    near_footprints,
    polygon_area,
)
from orss.scene.recipes.parking.build import STREET_SIDE_M, pieces
from orss.scene.recipes.parking.geometry import (
    Polygon,
    add,
    contains_point,
    left_of,
    overlaps,
    segment_box,
    unit,
)
from orss.scene.recipes.parking.site import DIMS, Aisle, Site


def lane_lines(ways: list[Aisle]) -> list[list[list[float]]]:
    """The middle of each driving lane."""
    out = []
    for way in ways:
        n = left_of(unit(way.a, way.b))
        for side in (0.0,) if way.one_way else (-1.0, 1.0):
            shift = side * way.width_m / 4
            out.append([xy(*add(way.a, n, shift)), xy(*add(way.b, n, shift))])
    return out


def wear_layers(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    c = params.condition
    ageing = wear_ageing(params)
    lot = list(site.aisles)
    ways = [*lot, *site.roads, *([site.street] if site.street else [])]
    lanes = lane_lines(ways)
    layers: list[Document] = []
    tracks = pick(params.tyre_tracks, c, 0.2, 0.3)
    paler = paler_asphalt(use, ageing)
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
        for _ in range(2 + int(polygon_area(site.outline) > 2000)):
            way = lot[int(rng.integers(len(lot)))]
            at = add(way.a, unit(way.a, way.b), math.dist(way.a, way.b) * float(rng.uniform()))
            zones.append({"center_m": xy(*at), "size_m": [9.0, 5.0]})
        inside = 45.0 * len(zones)
        layers.append(
            {"type": "patches", "name": "patches", "material": patch_asphalt(use, ageing),
             "coverage": round(min(0.35, patches * polygon_area(site.outline) / inside), 4),
             "size_m": [0.4, 4.5], "aspect_min": 0.18, "ragged_m": 0.12,
             "rotation_jitter_deg": 3.0, "brightness": {"cv": 0.06, "scales_m": [2.5, 0.8]},
             "seam": {"material": crack_fill(use, ageing), "width_m": 0.02},
             "masks": [near_footprints(zones, distance_m=2.0, fade_m=2.0)]}
        )  # fmt: skip
    length = pick(params.crack_m_per_m2, c, 0.25, 1.0)
    share = params.sealed_share
    if share is None:
        share = 0.5 if c <= 0.5 else round(0.5 - 0.6 * (c - 0.5), 4)
    for name, material, part, width in (
        ("cracks_sealed", use("sealant"), share, 0.03),
        ("cracks", crack_fill(use, ageing), 1.0 - share, curve(c, 0.006, 0.019, new=0.006)),
    ):
        if length * part >= 0.002:
            spacing = 2 * (1 - BROKEN) * CRACK_AREA / (length * part)
            layers.append(
                {"type": "cracks", "name": name, "material": material,
                 "spacing_m": mm(min(spacing, 1000.0)), "width_m": mm(width),
                 "broken": BROKEN, "rotation_deg": 0.0, "jagged_m": 0.02}
            )  # fmt: skip
    fatigue = round(max(0.0, curve(c, 0.0, 0.3)), 4)
    if params.crack_m_per_m2 is None and fatigue > 0:
        layers.append(
            {"type": "cracks", "name": "fatigue", "material": crack_fill(use, ageing),
             "pattern": "block", "spacing_m": 0.3, "width_m": 0.012, "area_fraction": fatigue,
             "masks": [{"type": "near_polyline", "polylines_m": lane_lines(lot), "distance_m": 1.2,
                        "fade_m": 0.4}]}
        )  # fmt: skip
    return layers


def road_side_first(site: Site, drive: Polygon) -> Polygon:
    """A drive's or plot's corners with the road side first: ``(road, back, back, road)``."""

    def off(p: Point) -> float:
        def distance(a: Aisle) -> float:
            t = unit(a.a, a.b)
            s = min(max((p[0] - a.a[0]) * t[0] + (p[1] - a.a[1]) * t[1], 0), math.dist(a.a, a.b))
            return math.dist(p, add(a.a, t, s))

        return min(distance(a) for a in site.aisles)

    a, b, c, d = drive
    return drive if off(a) <= off(b) else (b, a, d, c)


def frontage(site: Site) -> list[Document]:
    """The footway before the houses: along each straight stretch that has drives."""
    stretches: dict[tuple[float, float], list[Polygon]] = {}
    for drive in (road_side_first(site, d) for d in site.drives):
        t = unit(drive[0], drive[3])
        stretches.setdefault((round(t[0], 3), round(t[1], 3)), []).append(drive)
    out = []
    for drives in stretches.values():
        start, t = drives[0][0], unit(drives[0][0], drives[0][3])
        away = unit(drives[0][0], drives[0][1])
        along = [(p[0] - start[0]) * t[0] + (p[1] - start[1]) * t[1] for d in drives for p in d]
        a = add(add(start, t, min(along) - 6.0), away, STREET_SIDE_M / 2)
        b = add(add(start, t, max(along) + 6.0), away, STREET_SIDE_M / 2)
        out.append(box_along(a, b, STREET_SIDE_M).footprint())
    return out


def yard_footprints(site: Site, seed: int) -> list[Document]:
    """The paving round a flat-roofed building, or the terrace and patio of each house."""
    rng = stream(seed, "yards")
    out = []
    if not site.drives:
        for building in site.buildings:
            box = inscribed(building)
            around = 2 * float(rng.uniform(1.5, 4.0))
            out.append(
                Box(box.x, box.y, box.length_m + around, box.width_m + around, box.angle_deg)
                .footprint()
            )  # fmt: skip
        return out
    for plot in site.buildings:
        a, b, _, d = road_side_first(site, plot)
        back = unit(a, b)
        front = box_along(add(a, back, 0.3), add(d, back, 0.3), 2.2)
        out.append(front.footprint())
        along = unit(a, d)
        start = add(add(b, back, -1.8), along, float(rng.uniform(1.0, 4.0)))
        out.append(
            box_along(start, add(start, along, float(rng.uniform(3.0, 6.0))), 3.0).footprint()
        )
    return out


def slab_footprints(site: Site, seed: int) -> list[Document]:
    """The concrete: yards, footpaths to the doors, the footways along the street and the
    drives."""
    slabs = yard_footprints(site, seed)
    slabs += [inscribed(q).footprint() for q in site.paths]
    if site.street is not None:
        n = left_of(unit(site.street.a, site.street.b))
        for side in (-1.0, 1.0):
            shift = side * (site.street.width_m + STREET_SIDE_M) / 2
            a, b = add(site.street.a, n, shift), add(site.street.b, n, shift)
            slabs.append(box_along(a, b, STREET_SIDE_M).footprint())
    return slabs + [inscribed(d).footprint() for d in site.drives] + frontage(site)


def footways(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    """The footways: concrete slabs with their joints, a few of them darker."""
    slabs = slab_footprints(site, params.seed)
    if not slabs:
        return []
    # not on what is driven on
    driven = [
        box_along(w.a, w.b, w.width_m).footprint()
        for w in (*site.roads, *([site.street] if site.street else []))
    ]
    on_lot = {"type": "inside_polygon", "polygon_m": [xy(*p) for p in site.outline]}
    masks = [near_footprints(slabs), {**on_lot, "invert": True}]
    if driven:
        masks.append(near_footprints(driven, invert=True))
    c = params.condition
    layers = [
        _grass.noise(
            "concrete",
            use("concrete"),
            1.0,
            [1.0],
            masks=masks,
            brightness=curve(c, 0.02, 0.04, new=0.015),
        )
    ]
    bays, joints = slab_joints(site, slabs)
    x0, y0, x1, y1 = site.extent

    def in_scene(stroke: Document) -> bool:  # a diagonal street leaves the scene sideways
        return any(x0 < x < x1 and y0 < y < y1 for x, y in (stroke["start_m"], stroke["end_m"]))

    bays, joints = [s for s in bays if in_scene(s)], [s for s in joints if in_scene(s)]
    rng = stream(params.seed, "footway_slabs")
    for name, share, mix in (("slab_darker", 0.2, 0.18), ("slab_dirtier", 0.08, 0.4)):
        chosen = [bay for bay in bays if rng.random() < share]
        layers += markings_layers(name, use.tone(name, "concrete", "grime", mix), chosen, 1.0)
    grime = curve(c, 0.03, 0.15)
    if grime > 0:  # footways age with the lot
        layers.append(
            _grass.noise("footway_grime", use("grime"), grime, [6.0, 1.5], softness=1.0,
                         masks=masks)
        )  # fmt: skip
    moss = curve(c, 0.01, 0.08)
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
    return layers + markings_layers("footway_joints", use("crack"), joints, 0.9)


def slab_joints(site: Site, slabs: list[Document]) -> tuple[list[Document], list[Document]]:
    """``(slabs, joints)`` of every narrow footway, the joints about two metres apart; none on
    the roads."""
    ways = [*site.roads, *([site.street] if site.street else [])]
    driven = [segment_box(w.a, w.b, w.width_m) for w in ways]
    whole: list[Document] = []
    joints: list[Document] = []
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
                joints.append(paint_segment(p, q, 0.025))
                after = add(at, u, min(1.8, length / 2 - float(s)))
                if not any(overlaps(segment_box(at, after, width), d) for d in driven):
                    whole.append(paint_segment(at, after, width))
    return whole, joints


def dirt_layers(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    c = params.condition
    mouths = [
        segment_box(w.a, w.b, w.width_m + 0.4)
        for w in (*site.roads, *([site.street] if site.street else []))
    ]
    kerb = [  # the outline without the road mouths
        [xy(*a), xy(*b)]
        for p, q in itertools.pairwise((*site.outline, site.outline[0]))
        for a, b in pieces(p, q, mouths, 0.25)
    ]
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
        slabs = slab_footprints(site, params.seed)
        off = [near_footprints(slabs, invert=True)] if slabs else None
        layers.append(
            _grass.noise("dirt", use("grime"), field, [2.5, 0.6, 0.2, 0.07], softness=1.0,
                   warp=(0.3, 1.0), masks=off)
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


def off_paving(params: CarParkParams, site: Site) -> list[Document]:
    """The masks of the ground that is not the lot, a road, a footway or a drive."""
    paved = [
        box_along(w.a, w.b, w.width_m).footprint()
        for w in (*site.roads, *([site.street] if site.street else []))
    ]
    if site.street is not None:
        paved.append(
            box_along(
                site.street.a, site.street.b, site.street.width_m + 2 * STREET_SIDE_M
            ).footprint()
        )
    paved += slab_footprints(site, params.seed)
    outside: list[Document] = [
        {"type": "inside_polygon", "polygon_m": [xy(*p) for p in site.outline], "invert": True}
    ]
    if paved:
        outside.append(near_footprints(paved, invert=True))
    return outside


def verge_layers(params: CarParkParams, site: Site, use: Materials) -> list[Document]:
    """Grass off the lot, the roads, the footways and the drives."""
    c = params.condition
    outside = off_paving(params, site)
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


_MOST_LEAVES = 4000
"""Dead leaves named in one scene; a layer takes 5000 places."""


def tree_litter(
    params: CarParkParams, site: Site, use: Materials, crowns: list[tuple[Point, float]]
) -> list[Document]:
    """The ground under the trees, given as ``(place, crown radius)``: shaded grass (the darkest
    measured green; the thin grass spectrum is brighter) where the turf had dry grass, a little
    bare soil and single dead leaves, densest at the trunk and gone before the crown's edge,
    only in the grass. On average it is no brighter at 560 nm than the turf around it
    (tests/scene/recipes/parking/test_review.py)."""
    sizes: dict[int, list[tuple[Point, float]]] = {}
    for place, radius in crowns:  # a mask reaches one distance: crowns of like size share one
        sizes.setdefault(int(radius / 1.25), []).append((place, radius))
    out: list[Document] = []
    leaves: list[list[float]] = []
    rng = stream(params.seed, "tree_leaves")
    grown = [c for c in crowns if not contains_point(site.outline, c[0])]  # in the grass
    wanted = sum(round(3.0 * math.pi * (0.85 * r) ** 2) for _, r in grown)
    per_m2 = 3.0 * min(1.0, _MOST_LEAVES / max(wanted, 1))
    for number, (_, group) in enumerate(sorted(sizes.items()), start=1):
        reach = mm(0.85 * min(radius for _, radius in group))
        near = near_footprints(
            [Box(x, y, 0.02, 0.02, 0.0).footprint() for (x, y), _ in group],
            distance_m=reach,
            fade_m=reach,
        )
        masks = [near, *off_paving(params, site)]
        out.append(
            _grass.noise(f"tree_shade_{number}", use("grass_lush"), 0.8, [0.9, 0.35, 0.12],
                         softness=1.0, masks=masks)
        )  # fmt: skip
        out.append(
            _grass.noise(f"tree_soil_{number}", use("soil"), 0.05, [0.5, 0.2], softness=0.6,
                         masks=masks)
        )  # fmt: skip
        for (x, y), radius in group:
            if ((x, y), radius) not in grown:
                continue
            # radii drawn so that the leaves per area thin out linearly from the trunk
            r = reach * rng.beta(2.0, 2.0, round(per_m2 * math.pi * reach**2))
            a = rng.uniform(0.0, 2 * math.pi, len(r))
            leaves += [xy(x + u, y + v) for u, v in zip(r * np.cos(a), r * np.sin(a), strict=True)]
    if leaves:  # at named places: a density would count leaves over the whole scene
        out.append(
            {"type": "spots", "name": "tree_leaves", "material": use("thatch"),
             "centers_m": leaves, "diameter_m": [0.05, 0.14], "strength": [0.6, 1.0],
             "softness": 0.2, "irregularity": 1.2, "core": 0.0,
             "masks": off_paving(params, site)}
        )  # fmt: skip
    return out
