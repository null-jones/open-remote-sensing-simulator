"""Buildings as flat-roofed solids.

Heights are ``height``, else ``building:levels`` times a level height, else assumed by the
building value. Terraces (assumed heights that share a wall) get one height. A building drawn
in parts is built from its parts. Every random draw is seeded by the scene seed and the
element id, so a larger rectangle does not change a building that was already in it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from orss.osm.features import Building, Features, Source
from orss.scene.polygon import PolygonError, make_polygon
from orss.scene.spec.surfaces import MAX_LINE_POINTS, MAX_LINES, MAX_STROKES
from orss.services.osm_scene import assumptions, geometry
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport

ROOF_ROLES = {
    "tile": "clay_tile",
    "roof_tiles": "clay_tile",
    "clay": "clay_tile",
    "concrete": "concrete_tile",
    "metal": "metal",
    "bitumen": "bitumen",
    "tar_paper": "bitumen",
    "asphalt": "shingle",
    "eternit": "concrete_tile",
    "gravel": "gravel",
}
WALL_ROLES = {
    "brick": "brick_wall",
    "bricks": "brick_wall",
    "concrete": "concrete_wall",
    "plaster": "concrete_wall",
    "metal": "metal",
    "wood": "timber",
}
_NUDGE_M = 0.01
_TONES = (0.0, 0.02, 0.04, 0.07)
"""Shares of grime mixed evenly into a roof: each building draws one, its tone."""


def element_rng(seed: int, source: Source, what: str) -> np.random.Generator:
    """A generator for one property of one element: the same in every rectangle."""
    words = [
        seed,
        1 if source.kind == "relation" else 0,
        source.id % 2**64,
        source.index or 0,
        int.from_bytes(what.encode()[:8], "little"),
    ]
    return np.random.default_rng(np.random.SeedSequence(words))


def element_key(source: Source) -> str:
    """``w123`` or ``r45_1``, for object ids."""
    key = f"{source.kind[0]}{source.id}".replace("-", "m")
    return key if source.index is None else f"{key}_{source.index}"


@dataclass
class _Solid:
    building: Building
    number: int  # of the polygon in the building
    outline: list[list[float]]
    holes: list[list[list[float]]]
    top_m: float = 0.0
    base_m: float = 0.0
    assumed: bool = False


def _solid_rings(
    outline: list[list[float]], holes: list[list[list[float]]]
) -> tuple[list[list[float]], list[list[list[float]]], str | None] | None:
    """Rings a solid accepts, with what was changed; ``None`` if there are none."""
    try:
        make_polygon(outline, holes)
        return outline, holes, None
    except PolygonError:
        pass
    # Map data lets rings touch; a solid may not. Move the touching corners into their hole.
    others = [outline, *holes]
    moved: list[list[list[float]]] = []
    for k, hole in enumerate(holes, start=1):
        cx, cy = geometry.centroid(hole)
        ring = []
        for point in hole:
            touches = any(
                geometry.distance_to_segment(point, a, b) < 0.001
                for j, other in enumerate(others)
                if j != k
                for a, b in zip(other, [*other[1:], other[0]], strict=True)
            )
            if touches:
                away = math.hypot(cx - point[0], cy - point[1]) or 1.0
                point = [
                    geometry.mm(point[0] + _NUDGE_M * (cx - point[0]) / away),
                    geometry.mm(point[1] + _NUDGE_M * (cy - point[1]) / away),
                ]
            ring.append(point)
        moved.append(ring)
    for kept, change in ((moved, "a touching courtyard corner was moved 1 cm"),
                         ([], "its courtyards were closed")):  # fmt: skip
        try:
            make_polygon(outline, kept)
        except PolygonError:
            continue
        return outline, kept, change
    return None


def _solids(buildings: Sequence[Building], report: BuildReport) -> list[_Solid]:
    found: list[_Solid] = []
    for building in buildings:
        source = building.source
        if source.underground or source.tunnel:
            report.note(f"{source.kind} {source.id}: building under the ground, not built")
            continue
        for number, polygon in enumerate(building.polygons):
            outline = geometry.clean_ring(polygon.outer)
            holes = [r for h in polygon.holes if len(r := geometry.clean_ring(h)) >= 3]
            rings = _solid_rings(outline, holes) if len(outline) >= 3 else None
            if rings is None:
                report.note(
                    f"{source.kind} {source.id}: outline crosses or touches itself, not built"
                )
                continue
            if rings[2]:
                report.note(f"{source.kind} {source.id}: {rings[2]}")
            found.append(_Solid(building, number, rings[0], rings[1]))
    return found


def _without_outlines(solids: list[_Solid], report: BuildReport) -> list[_Solid]:
    """Drop an outline that its ``building:part``s cover (80% of its area or more)."""
    parts = [(s, geometry.centroid(s.outline), geometry.ring_area(s.outline))
             for s in solids if s.building.part]  # fmt: skip
    kept = []
    for solid in solids:
        if not solid.building.part and parts:
            within = [area for _, at, area in parts if geometry.inside(at, solid.outline)]
            if within:
                source = solid.building.source
                if sum(within) >= 0.8 * geometry.ring_area(solid.outline):
                    report.note(f"{source.kind} {source.id}: built from its {len(within)} part(s)")
                    continue
                report.note(
                    f"{source.kind} {source.id}: outline and parts both built (the parts cover "
                    "less than 80% of it)"
                )
        kept.append(solid)
    return kept


def _set_heights(solids: list[_Solid], seed: int, options: BuilderOptions,
                 report: BuildReport) -> list[_Solid]:  # fmt: skip
    for solid in solids:
        b = solid.building
        base = b.min_height_m
        if base is None:
            base = (b.min_level or 0.0) * options.level_height_m
        if b.height_m is not None:
            top = b.height_m
        elif b.levels is not None and b.levels > 0:
            top = b.levels * options.level_height_m
        else:
            value = b.value if b.value in assumptions.BUILDING_HEIGHTS_M else "other"
            if b.source.tags.get("parking") == "multi-storey":
                value = "multi_storey_parking"
            spread = options.height_spread
            share = element_rng(seed, b.source, "height").uniform(-spread, spread)
            top = base + options.building_height(value) * (1 + float(share))
            solid.assumed = True
        solid.base_m, solid.top_m = max(base, 0.0), top
    _one_height_per_terrace(solids)
    built = []
    for solid in solids:
        solid.top_m, solid.base_m = geometry.mm(solid.top_m), geometry.mm(solid.base_m)
        source = solid.building.source
        if solid.top_m - solid.base_m < 0.01 or solid.top_m > 1000:
            report.note(f"{source.kind} {source.id}: height {solid.top_m:g} m not above its base")
            continue
        report.tally("buildings: height", solid.assumed, (source.kind, source.id))
        built.append(solid)
    return built


def _one_height_per_terrace(solids: list[_Solid]) -> None:
    """Assumed heights that share a wall become that of the lowest element id among them."""
    group = list(range(len(solids)))

    def root(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    walls: dict[tuple[geometry.Point, geometry.Point], int] = {}
    for i, solid in enumerate(solids):
        if not solid.assumed or solid.building.part or solid.base_m:
            continue
        for edge in geometry.edges(solid.outline):
            j = walls.setdefault(edge, i)
            group[root(i)] = root(j)
    first: dict[int, _Solid] = {}
    for i, solid in enumerate(solids):
        key = root(i)
        source = solid.building.source
        if key not in first or (source.kind, source.id) < (
            first[key].building.source.kind,
            first[key].building.source.id,
        ):
            first[key] = solid
    for i, solid in enumerate(solids):
        if solid.assumed and not solid.building.part and not solid.base_m:
            solid.top_m = first[root(i)].top_m


def is_large_commercial(building: Building, area_m2: float) -> bool:
    """A roof over LARGE_ROOF_M2 of a building that is commercial, or says only ``yes``."""
    value = building.value
    return area_m2 > assumptions.LARGE_ROOF_M2.value and (
        value in assumptions.COMMERCIAL or value == "yes"
    )


METAL_ROOFS = frozenset(["metal", "metal_light"])
Ring = list[list[float]]


def _seams(outline: Ring, holes: list[Ring]) -> list[dict[str, Any]]:
    """The sheet joints of a metal roof: straight lines across its longest wall."""
    a, b = max(geometry.edges(outline), key=lambda edge: math.dist(*edge))
    length = math.dist(a, b)
    c, s = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    # u runs along the longest wall, v across it
    rings = [[(x * c + y * s, y * c - x * s) for x, y in ring] for ring in (outline, *holes)]
    spacing = assumptions.SEAM_SPACING_M.value
    low, high = min(u for u, _ in rings[0]), max(u for u, _ in rings[0])
    strokes: list[dict[str, Any]] = []
    for k in range(int((high - low) / spacing)):
        u = low + spacing * (k + 0.5)
        crossings = sorted(
            v0 + (v1 - v0) * (u - u0) / (u1 - u0)
            for ring in rings
            for (u0, v0), (u1, v1) in geometry.edges(ring)
            if (u0 <= u) != (u1 <= u)
        )
        for v0, v1 in zip(crossings[::2], crossings[1::2], strict=True):
            if v1 - v0 < 0.5:
                continue
            start, end = (
                [geometry.mm(u * c - v * s), geometry.mm(u * s + v * c)]
                for v in (v0 + 0.1, v1 - 0.1)
            )
            strokes.append(
                {"type": "segment", "start_m": start, "end_m": end,
                 "width_m": assumptions.SEAM_WIDTH_M}
            )  # fmt: skip
    return strokes


def _roofs(use: Materials, outlines: dict[str, list[tuple[Ring, list[Ring]]]]) -> None:
    """A surface for each roof material: nearly even, with grime along the edges of its roofs.
    Tiles and bitumen have a little moss and patchy grime, metal long seams and a weak, smooth
    grime."""
    for role, roofs in outlines.items():
        base = use(role)
        grime = use("grime")
        edges = [[*ring, ring[0]] for ring, _ in roofs]
        metal = role in METAL_ROOFS
        layers: list[dict[str, Any]] = []
        if metal:
            strokes = [stroke for outline, holes in roofs for stroke in _seams(outline, holes)]
            for start in range(0, len(strokes), MAX_STROKES):
                layers.append(
                    {"type": "markings", "name": f"seams_{start // MAX_STROKES + 1}",
                     "material": grime, "wear": 0.3,
                     "strokes": strokes[start : start + MAX_STROKES]}
                )  # fmt: skip
        else:
            layers.append(
                {"type": "noise", "name": "moss", "material": use("moss"), "coverage": 0.008,
                 "scales_m": [2.0, 0.5, 0.15], "softness": 0.6}
            )  # fmt: skip
        for start in range(0, len(edges), MAX_LINES):
            width_m = 0.3 if metal else 0.4
            near = [
                {"type": "near_polyline", "distance_m": width_m, "fade_m": width_m,
                 "polylines_m": edges[start : start + MAX_LINES]}
            ]  # fmt: skip
            name = f"edge_grime_{start // MAX_LINES + 1}"
            if metal:
                layers.append(
                    {"type": "blend", "name": name, "masks": near, "sharpness": 0.0,
                     "blend": [{"material": base, "share": 0.8},
                               {"material": grime, "share": 0.2}]}
                )  # fmt: skip
            else:
                layers.append(
                    {"type": "noise", "name": name, "material": grime, "coverage": 0.25,
                     "scales_m": [1.5, 0.4, 0.1], "softness": 0.9, "masks": near}
                )  # fmt: skip
        use.table[f"roof_{role}"] = {
            "type": "layered",
            "base": {"material": base, "brightness": {"cv": 0.03, "scales_m": [3.0, 0.8, 0.2]}},
            "layers": layers,
        }


def build_objects(
    features: Features, seed: int, options: BuilderOptions, use: Materials, report: BuildReport
) -> tuple[dict[str, Any], dict[str, Source]]:
    """The building objects of a scene by id, and the element each comes from."""
    parking = [
        Building(source=a.source, value="parking", part=False, polygons=a.polygons)
        for a in features.areas
        if a.parking == "multi-storey"
        and (a.source.kind, a.source.id)
        not in {(b.source.kind, b.source.id) for b in features.buildings}
    ]
    solids = _solids([*features.buildings, *parking], report)
    solids = _set_heights(_without_outlines(solids, report), seed, options, report)
    roofs: dict[str, list[tuple[Ring, list[Ring]]]] = {}
    objects: dict[str, Any] = {}
    sources: dict[str, Source] = {}
    for instance, solid in enumerate(solids, start=1):
        building, source = solid.building, solid.building.source
        name = f"building_{element_key(source)}"
        if len(building.polygons) > 1:
            name = f"{name}_p{solid.number}"
        if name in objects:  # a way that is both a building and a part
            name = f"{name}_part"
        tags = source.tags
        role = ROOF_ROLES.get(tags.get("roof:material", ""))
        report.tally("buildings: roof material", role is None, (source.kind, source.id))
        if role is None:
            if is_large_commercial(building, geometry.ring_area(solid.outline)):
                stock = "large_commercial"
            else:
                stock = "flat_stock" if building.value in assumptions.FLAT_STOCK else "house"
            roles, shares = zip(*assumptions.ROOF_MIX[stock], strict=True)
            role = str(element_rng(seed, source, "roof").choice(roles, p=shares))
        wall = WALL_ROLES.get(tags.get("building:material", ""))
        report.tally("buildings: wall material", wall is None, (source.kind, source.id))
        if wall is None:
            industrial = building.value in ("industrial", "warehouse")
            wall = "concrete_wall" if industrial else "brick_wall"
        tone = float(element_rng(seed, source, "tone").choice(_TONES))
        entry: dict[str, Any] = {
            "geometry": {
                "type": "extruded_polygon",
                "outer_m": solid.outline,
                "holes_m": solid.holes,
                "base_m": solid.base_m,
                "top_m": solid.top_m,
            },
            "slots": {"roof": f"roof_{role}", "walls": use(wall)},
            "semantic_class": "building",
            "instance_id": instance,
        }
        if tone:
            entry["dirt"] = {"material": use("grime"), "amount": tone}
        roofs.setdefault(role, []).append((solid.outline[: MAX_LINE_POINTS - 1], solid.holes))
        objects[name] = entry
        sources[name] = source
    _roofs(use, roofs)
    return objects, sources
