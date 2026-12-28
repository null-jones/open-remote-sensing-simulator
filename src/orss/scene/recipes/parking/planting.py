"""Kerbs, islands, hedges, trees and street lamps."""

import itertools
import math

import numpy as np

from orss.scene.recipes._common import (
    Document,
    Materials,
    Point,
    mm,
    stream,
)
from orss.scene.recipes._parking import (
    KERB_HEIGHT_M,
    CarParkParams,
    parametric_tree,
)
from orss.scene.recipes._place import matching, mesh_object
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking.boxes import Box, box_along, inscribed, polygon_of
from orss.scene.recipes.parking.build import STREET_SIDE_M, pieces
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Polygon,
    add,
    bounds,
    centre,
    contains_point,
    left_of,
    overlaps,
    rectangle,
    segment_box,
    unit,
)
from orss.scene.recipes.parking.ground import slab_footprints
from orss.scene.recipes.parking.site import Island, Site

KERB_M = 0.15


HEDGE_M = 1.0


MAX_TREES = 16
"""Library trees have up to 0.6 million triangles and the renderer holds 20 million in all:
at most this many are trees (spread over the places that ask for one), the rest shrubs."""


MOST_TREES_LARGE = 90


def kerb_solids(site: Site, use: Materials) -> list[Document]:
    """Kerbs round the lot and along the roads, open where they join."""
    ways = [*site.roads, *([site.street] if site.street else [])]
    boxes = [segment_box(w.a, w.b, w.width_m) for w in ways]
    mouths = [*boxes, *site.drives]
    material = use("concrete")
    out = []

    # nothing past the scene's edge
    x0, y0, x1, y1 = site.extent
    m, far = KERB_M, 2000.0
    beyond = [
        rectangle(-far, -far, x0 + m, far),
        rectangle(x1 - m, -far, far, far),
        rectangle(-far, -far, far, y0 + m),
        rectangle(-far, y1 - m, far, far),
    ]

    def kerb(p: Point, q: Point, blocked: list[Polygon]) -> None:
        for a, b in pieces(p, q, [*blocked, *beyond], 0.25):
            out.append(box_along(a, b, KERB_M).solid(KERB_HEIGHT_M, material, "kerb"))

    for p, q in itertools.pairwise((*site.outline, site.outline[0])):
        t = unit(p, q)
        outward = (t[1], -t[0])
        kerb(add(p, outward, KERB_M / 2), add(q, outward, KERB_M / 2), mouths)
    for i, way in enumerate(ways):
        n = left_of(unit(way.a, way.b))
        others = [b for j, b in enumerate(boxes) if j != i]
        for side in (-1.0, 1.0):
            shift = side * (way.width_m + KERB_M) / 2
            a, b = add(way.a, n, shift), add(way.b, n, shift)
            kerb(a, b, [*others, *site.drives, site.outline])
    return out


def site_planting(
    params: CarParkParams, site: Site, use: Materials, library: AssetLibrary | None
) -> tuple[list[tuple[str, Document]], list[tuple[Point, float]]]:
    """``(objects, crowns)``: islands, hedges, strips with trees and street lamps, and where
    each tree stands with the radius of its crown."""
    rng = stream(params.seed, "planting")
    trees = matching(library, params.pixel_m, "vegetation", "tree")
    broad = len(trees)
    trees += matching(library, params.pixel_m, "vegetation", "conifer")
    # by a car park a broadleaf is four times as likely as a conifer, and its crown is denser
    share = np.array([4.0 if i < broad else 1.0 for i in range(len(trees))])
    # the lightest shrub model (some have fifteen times the triangles of others)
    shrubs = sorted(
        matching(library, params.pixel_m, "vegetation", "shrub"),
        key=lambda a: (a.levels[a.level_for(params.pixel_m)].bytes, a.id),
    )[:1]
    wanted: list[tuple[Point, float, float]] = []
    lamps = matching(library, params.pixel_m, "infrastructure", "street_lamp")
    out: list[tuple[str, Document]] = []
    crowned: list[tuple[Point, float]] = []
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
            model = trees[int(rng.choice(len(trees), p=share / share.sum()))]
            crown = max(model.length_m, model.width_m)
            grown = min(2.0, 2 * radius / crown)
            if not clear(at, crown / 2 * grown):
                return
            put("tree", mesh_object(model, params.pixel_m, use, (at[0], at[1], foot),
                                    float(rng.uniform(0, 360)), "tree", scale=grown))  # fmt: skip
            crowned.append((at, crown / 2 * grown))
        elif params.ball_trees:
            size = mm(min(radius, 3.0))
            if not clear(at, size):
                return
            put("tree", parametric_tree([mm(at[0]), mm(at[1])], size, size + 1.6, use))
            crowned.append((at, size))

    paved = [
        *(polygon_of(f) for f in slab_footprints(site, params.seed)),
        site.outline,
        *site.drives,
        *(segment_box(w.a, w.b, w.width_m + 1.0) for w in site.roads),
    ]
    if site.street is not None:
        paved.append(
            segment_box(site.street.a, site.street.b, site.street.width_m + 2 * STREET_SIDE_M)
        )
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
        x0, y0, x1, y1 = site.extent
        half = width / 2
        if not (x0 + half < at[0] < x1 - half and y0 + half < at[1] < y1 - half):
            return
        model = shrubs[int(rng.integers(len(shrubs)))]
        size = max(model.length_m, model.width_m)
        grown = float(rng.uniform(0.7, 1.0)) * min(1.0, width / size)
        put("shrub", mesh_object(model, params.pixel_m, use, (at[0], at[1], foot),
                                 float(rng.uniform(0, 360)), "shrub", scale=grown))  # fmt: skip

    def lamp(at: Point, foot: float, towards_deg: float) -> None:
        if lamps:
            model = lamps[0]
            # the arms are the longer side of the model
            heading = towards_deg - (0.0 if model.length_m >= model.width_m else 90.0)
            put("lamp", mesh_object(model, params.pixel_m, use, (at[0], at[1], foot),
                                    heading, "pole"))  # fmt: skip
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

    def hedge(box: Box, foot: float) -> None:
        width = min(box.width_m, HEDGE_M)
        u = (math.cos(math.radians(box.angle_deg)), math.sin(math.radians(box.angle_deg)))
        a = add((box.x, box.y), u, -box.length_m / 2)
        if shrubs:
            for s in np.arange(width / 2, box.length_m - width / 4, width * 0.9):
                shrub(add(a, u, float(s)), width * 1.1, foot)
        else:
            low = Box(box.x, box.y, box.length_m, width * 0.8, box.angle_deg)
            put("hedge", low.solid(0.9, use("leaves"), "shrub", foot))

    def planted(box: Box, island: Island, foot: float) -> None:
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

    kerbed = KERB_HEIGHT_M
    for island in site.islands:
        box = inscribed(island.polygon)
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
        if box.length_m > 2 * KERB_M + 0.2 and box.width_m > 2 * KERB_M + 0.2:
            soil = Box(
                box.x, box.y, box.length_m - 2 * KERB_M, box.width_m - 2 * KERB_M, box.angle_deg
            )
            put("island", soil.solid(0.01, "island_surface", "island", kerbed))
        planted(box, island, kerbed + 0.01)

    if site.street is not None:
        t = unit(site.street.a, site.street.b)
        n = left_of(t)
        lamp_rng = stream(params.seed, "lamps")
        spacing = float(lamp_rng.uniform(22.0, 38.0))
        towards = math.degrees(math.atan2(-n[1], -n[0]))
        off = [
            *(segment_box(w.a, w.b, w.width_m + 1.0) for w in site.roads),
            site.outline,
            *site.buildings,
            *site.drives,
            *site.paths,
        ]
        x0, y0, x1, y1 = site.extent
        beside = site.street.width_m / 2 + STREET_SIDE_M - 0.4
        for s in np.arange(
            float(lamp_rng.uniform(0.3, 1.0)) * spacing,
            math.dist(site.street.a, site.street.b),
            spacing,
        ):
            at = add(add(site.street.a, t, float(s)), n, beside)
            inside = x0 + 1.0 < at[0] < x1 - 1.0 and y0 + 1.0 < at[1] < y1 - 1.0
            if inside and not any(contains_point(w, at) for w in off):
                lamp(at, 0.0, towards)
    x0, y0, x1, y1 = site.extent
    left = int((x1 - x0) * (y1 - y0) / 700.0)
    for _ in range(12 * left):
        if left <= 0:
            break
        at = (float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)))
        left -= verge_tree(at, float(rng.uniform(1.5, 5.0)))
    most = MAX_TREES
    if site.zones:  # a large lot: a tree to about 250 m2, up to a limit of the renderer's triangles
        x0, y0, x1, y1 = bounds(site.outline)
        most = min(MOST_TREES_LARGE, max(MAX_TREES, int((x1 - x0) * (y1 - y0) / 250.0)))
    step = max(1.0, len(wanted) / most)
    chosen = {int(k * step) for k in range(min(len(wanted), most))}
    for number, (at, radius, foot) in enumerate(wanted):
        if number in chosen or not shrubs:
            plant_tree(at, radius, foot)
        else:
            shrub(at, 1.6, foot)
    return out, crowned
