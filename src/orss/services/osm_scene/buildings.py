"""Buildings as solids, and with ``buildings: detailed`` as houses with roofs and windows
(:mod:`orss.services.osm_scene.houses`).

Heights are ``height``, else ``building:levels`` times a level height, else assumed by the
building value. Buildings of one kind that share a wall and have no height or levels get one
(terraces). Parts stand in place of the outline they cover; what they leave of it is built at
the outline's height. Every random draw is seeded by the scene seed and the element id (for a
terrace, the lowest id of the group in the whole extract), so a larger rectangle does not
change a building that was already in it.

:func:`prepare_buildings` works out the solids once; :func:`build_objects` writes them, with
simplified outlines if the scene must give up detail.
"""

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from orss.errors import SceneTooLargeError
from orss.osm.features import Building, Features, Source
from orss.osm.model import OsmExtract
from orss.scene.building import opening_count, slot_names
from orss.scene.polygon import PolygonError, make_polygon
from orss.scene.spec.common import MAX_CORNERS, MAX_HOLES
from orss.scene.spec.models import MAX_OBJECTS, ExtrudedPolygon
from orss.scene.spec.surfaces import MAX_LINE_POINTS, MAX_LINES, MAX_STROKES
from orss.services.osm_scene import assumptions, gables, geometry, houses
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport

ROOF_ROLES = {
    "tile": "clay_tile",
    "roof_tiles": "clay_tile",
    "clay": "clay_tile",
    "concrete": "concrete_tile",
    "metal": "metal_light",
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
    "metal": "metal_light",
    "wood": "timber",
}
_NUDGE_M = 0.01
_TONES = (0.0, 0.02, 0.04, 0.07)
"""Shares of grime mixed evenly into a roof: each building draws one, its tone."""
_OPEN = ("roof", "carport")
_HEIGHT_KEYS = ("height", "building:levels", "min_height", "building:min_level")
_COVERED = 0.99
_SAMPLES = 48
_PUNCH_TRIES = 200
ElementKey = tuple[str, int]
Ring = list[list[float]]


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


def height_kind(value: str, tags: Mapping[str, str] | None = None) -> str:
    """The key of an assumed height."""
    if tags is not None and tags.get("parking") == "multi-storey":
        return "multi_storey_parking"
    return value if value in assumptions.BUILDING_HEIGHTS_M else "other"


class _Groups:
    """Union and find over any keys."""

    def __init__(self) -> None:
        self.parent: dict[Any, Any] = {}

    def root(self, key: Any) -> Any:
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a: Any, b: Any) -> None:
        a, b = self.root(a), self.root(b)
        if a != b:  # the lowest stays the root, whatever the order
            self.parent[max(a, b)] = min(a, b)


def terraces_of(extract: OsmExtract) -> dict[ElementKey, ElementKey]:
    """For each building without height or levels, the lowest element id of the buildings of
    its kind that it shares a wall with, directly or through others, in the whole extract."""
    groups = _Groups()
    walls: dict[tuple[str, int, int], ElementKey] = {}

    def add(key: ElementKey, tags: Mapping[str, str], way_ids: Sequence[int]) -> None:
        value = tags.get("building")
        if value in (None, "", "no") or any(k in tags for k in _HEIGHT_KEYS):
            return
        kind = height_kind(str(value), tags)
        groups.root(key)
        for way_id in way_ids:
            way = extract.ways.get(way_id)
            if way is None:
                continue
            for a, b in zip(way.node_ids, way.node_ids[1:], strict=False):
                edge = (kind, min(a, b), max(a, b))
                groups.join(key, walls.setdefault(edge, key))

    for way in extract.ways.values():
        add(("way", way.id), way.tags, [way.id])
    for relation in extract.relations.values():
        outer = [m.ref for m in relation.members if m.kind == "way" and m.role != "inner"]
        add(("relation", relation.id), relation.tags, outer)
    return {key: groups.root(key) for key in list(groups.parent)}


@dataclass
class Solid:
    building: Building
    number: int  # of the polygon in the building
    outline: Ring
    holes: list[Ring]
    top_m: float = 0.0
    base_m: float = 0.0
    assumed: str = ""
    """``height``, ``level height`` or nothing."""
    commercial: bool = False
    """Of a commercial value, or in commercial or industrial land use."""
    gable: gables.Gable | None = None
    roof: houses.Roof | None = None
    """The pitched roof of a detailed house; its ``top_m`` is then the eaves."""
    flat_top_m: float = 0.0
    """``top_m`` of the same building without its gable or roof."""
    stands_with: "Solid | None" = None
    """The solid of the same building whose level, on terrain, this one shares."""

    @property
    def key(self) -> ElementKey:
        return (self.building.source.kind, self.building.source.id)


def _name(source: Source) -> str:
    return f"{source.kind} {source.id}"


def _solid_rings(outline: Ring, holes: list[Ring]) -> tuple[Ring, list[Ring], str | None] | str:
    """Rings a solid accepts, with what was changed; else why there are none."""
    if len(holes) > MAX_HOLES:
        return f"buildings with more than {MAX_HOLES} courtyards, not built"
    if len(outline) + sum(map(len, holes)) > MAX_CORNERS:
        return f"buildings with more than {MAX_CORNERS} corners, not built"
    try:
        make_polygon(outline, holes)
        return outline, holes, None
    except PolygonError:
        pass
    # Map data lets rings touch; a solid may not. Move the touching corners into their hole.
    others = [outline, *holes]
    ends = np.array([e for ring in others for e in zip(ring, [*ring[1:], ring[0]], strict=True)])
    owner = np.repeat(np.arange(len(others)), [len(ring) for ring in others])
    a, d = ends[:, 0], ends[:, 1] - ends[:, 0]
    length = np.maximum((d**2).sum(axis=1), 1e-12)
    moved: list[Ring] = []
    for k, hole in enumerate(holes, start=1):
        cx, cy = geometry.centroid(hole)
        ring = []
        for point in hole:
            t = np.clip(((point - a) * d).sum(axis=1) / length, 0.0, 1.0)
            near = np.hypot(*(a + t[:, None] * d - point).T) < 0.001
            if (near & (owner != k)).any():
                away = math.hypot(cx - point[0], cy - point[1]) or 1.0
                point = [
                    geometry.mm(point[0] + _NUDGE_M * (cx - point[0]) / away),
                    geometry.mm(point[1] + _NUDGE_M * (cy - point[1]) / away),
                ]
            ring.append(point)
        moved.append(ring)
    changes: tuple[tuple[list[Ring], str], ...] = (
        (moved, "buildings with a touching courtyard corner moved 1 cm"),
        ([], "buildings whose courtyards were closed, as they cross"),
    )
    for kept, change in changes:
        try:
            make_polygon(outline, kept)
        except PolygonError:
            continue
        return outline, kept, change
    return "buildings whose outline crosses or touches itself, not built"


def _solids(buildings: Sequence[Building], report: BuildReport) -> list[Solid]:
    found: list[Solid] = []
    for building in buildings:
        source = building.source
        if source.underground or source.tunnel:
            report.group("buildings under the ground, not built", _name(source))
            report.lost("buildings")
            continue
        for number, polygon in enumerate(building.polygons):
            outline = geometry.clean_ring(polygon.outer)
            holes = [r for h in polygon.holes if len(r := geometry.clean_ring(h)) >= 3]
            rings = (
                _solid_rings(outline, holes)
                if len(outline) >= 3
                else "buildings whose outline crosses or touches itself, not built"
            )
            if isinstance(rings, str):
                report.group(rings, _name(source))
                report.lost("buildings")
                continue
            if rings[2]:
                report.group(rings[2], _name(source))
            found.append(Solid(building, number, rings[0], rings[1]))
    return found


def _stated_top(building: Building, base_m: float, level_m: float) -> tuple[float, str] | None:
    if building.height_m is not None:
        return building.height_m, ""
    if building.levels is not None and building.levels > 0:
        return building.levels * level_m, "level height"
    return None


def _set_height(
    solid: Solid,
    seed: int,
    options: BuilderOptions,
    terraces: Mapping[ElementKey, ElementKey],
    inherited: Solid | None = None,
) -> None:
    b = solid.building
    base = b.min_height_m
    if base is None:
        base = (b.min_level or 0.0) * options.level_height_m
    stated = _stated_top(b, base, options.level_height_m)
    if stated:
        top, solid.assumed = stated
    elif inherited is not None:
        top, solid.assumed = inherited.top_m, inherited.assumed
    else:
        kind = height_kind(b.value, b.source.tags)
        first = terraces.get(solid.key, solid.key)
        small = geometry.ring_area(solid.outline) < assumptions.SMALL_M2.value
        if b.value == "yes" and small and first == solid.key and not b.part:
            kind = "shed"
        source = b.source
        if first != solid.key and not base:
            source = replace(source, kind=first[0], id=first[1], index=None)
        spread = options.height_spread
        share = element_rng(seed, source, "height").uniform(-spread, spread)
        top = base + options.building_height(kind) * (1 + float(share))
        solid.assumed = "height"
    if b.value in _OPEN and not b.part and b.min_height_m is None and b.min_level is None:
        base = top - assumptions.SLAB_M
    solid.top_m, solid.base_m = geometry.mm(top), geometry.mm(max(base, 0.0))


def _stands(solid: Solid, report: BuildReport) -> bool:
    source = solid.building.source
    if solid.top_m > 1000:
        report.note(f"{_name(source)}: height {solid.top_m:g} m is above 1000 m, not built")
        report.lost("buildings")
    elif solid.top_m - solid.base_m < 0.01:
        report.note(f"{_name(source)}: height {solid.top_m:g} m not above its base, not built")
        report.lost("buildings")
    else:
        return True
    return False


def _covered_share(outline: Solid, parts: Sequence[Solid]) -> float:
    """The share of the outline's ground under any part, sampled on a grid."""
    x0, y0, x1, y1 = geometry.bounds(outline.outline)
    xs = x0 + (np.arange(_SAMPLES) + 0.5) * (x1 - x0) / _SAMPLES
    ys = y0 + (np.arange(_SAMPLES) + 0.5) * (y1 - y0) / _SAMPLES

    def inside(ring: Ring, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        found = np.zeros(gx.shape, bool)
        for (ax, ay), (bx, by) in zip(ring, [*ring[1:], ring[0]], strict=True):
            if ay != by:
                found ^= ((ay > gy) != (by > gy)) & (gx < ax + (gy - ay) * (bx - ax) / (by - ay))
        return found

    grid_x, grid_y = np.meshgrid(xs, ys)
    ground = inside(outline.outline, grid_x, grid_y)
    for hole in outline.holes:
        ground &= ~inside(hole, grid_x, grid_y)
    covered = np.zeros(grid_x.shape, bool)
    for part in parts:
        box = geometry.bounds(part.outline)
        i = slice(*np.searchsorted(xs, (box[0], box[2])))
        j = slice(*np.searchsorted(ys, (box[1], box[3])))
        covered[j, i] |= inside(part.outline, grid_x[j, i], grid_y[j, i])
    total = int(ground.sum())
    return float((ground & covered).sum()) / total if total else 0.0


def _punch(outline: Solid, parts: Sequence[Solid]) -> bool:
    """Cut the parts out of the outline as courtyards; whether all of them could be."""
    all_cut, tries = True, 0
    for part in sorted(parts, key=lambda p: -geometry.ring_area(p.outline)):
        at = geometry.interior_point(part.outline)
        if any(geometry.inside(at, hole) for hole in outline.holes):
            continue  # stacked on a part already cut out
        tries += 1
        ring = geometry.shrink_ring(part.outline, _NUDGE_M)
        ok = tries <= _PUNCH_TRIES and len(outline.holes) < MAX_HOLES
        if ok:
            try:
                make_polygon(outline.outline, [*outline.holes, ring])
            except PolygonError:
                ok = False
        if ok:
            outline.holes = [*outline.holes, ring]
        else:
            all_cut = False
    return all_cut


def _refuse_at_once(buildings: Sequence[Building]) -> None:
    """Refuse a scene certainly over the object limit, before the costly work on its solids.

    Counted: the parts, and the outlines whose parts' areas together cannot cover them (nine
    tenths, to leave room for the sampled test that drops a covered outline).
    """
    if sum(len(b.polygons) for b in buildings) <= MAX_OBJECTS:
        return
    standing = [b for b in buildings if not (b.source.underground or b.source.tunnel)]
    outlines = [p.outer for b in standing if not b.part for p in b.polygons if len(p.outer) >= 3]
    parts = [p.outer for b in standing if b.part for p in b.polygons if len(p.outer) >= 3]
    grid = geometry.Grid()
    for number, outline in enumerate(outlines):
        grid.add(number, geometry.bounds(outline))
    covered: dict[int, float] = {}
    for part in parts:
        point = geometry.interior_point(part)
        for n in grid.at(point):
            if geometry.inside(point, outlines[n]):
                covered[n] = covered.get(n, 0.0) + geometry.ring_area(part)
                break
    least = len(parts) + sum(
        covered.get(n, 0.0) < 0.9 * geometry.ring_area(outline)
        for n, outline in enumerate(outlines)
    )
    if least > MAX_OBJECTS:
        raise SceneTooLargeError(
            f"at least {least} buildings are above the limit of {MAX_OBJECTS} objects a scene: "
            "use a smaller bbox"
        )


def prepare_buildings(
    features: Features,
    seed: int,
    options: BuilderOptions,
    report: BuildReport,
    terraces: Mapping[ElementKey, ElementKey] | None = None,
    rows: Mapping[ElementKey, ElementKey] | None = None,
) -> list[Solid]:
    """The solids of the buildings, with their heights; ``terraces`` as :func:`terraces_of`
    gives it, else worked out from the walls among the features."""
    present = {(b.source.kind, b.source.id) for b in features.buildings}
    parking = [
        Building(source=a.source, value="parking", part=False, polygons=a.polygons)
        for a in features.areas
        if a.parking == "multi-storey" and (a.source.kind, a.source.id) not in present
    ]
    _refuse_at_once([*features.buildings, *parking])
    solids = _solids([*features.buildings, *parking], report)
    if terraces is None:
        terraces = _terraces_by_walls(solids)
    outlines = [s for s in solids if not s.building.part]
    for solid in outlines:
        _set_height(solid, seed, options, terraces)
    outlines = [s for s in outlines if _stands(s, report)]

    grid = geometry.Grid()
    for number, solid in enumerate(outlines):
        grid.add(number, geometry.bounds(solid.outline))
    within: dict[int, list[Solid]] = {}
    parts: list[Solid] = []
    inherited = 0
    for part in (s for s in solids if s.building.part):
        at = geometry.interior_point(part.outline)
        found = [n for n in grid.at(at) if geometry.inside(at, outlines[n].outline)]
        holder = min(found, key=lambda n: geometry.ring_area(outlines[n].outline), default=None)
        parent = None if holder is None else outlines[holder]
        b = part.building
        _set_height(part, seed, options, terraces, parent)
        if parent is not None and b.height_m is None and not b.levels:
            inherited += 1
        if not _stands(part, report):
            continue
        parts.append(part)
        if holder is not None:
            within.setdefault(holder, []).append(part)
    if inherited:
        report.note(f"{inherited} building part(s) without a height take their outline's")

    kept: list[Solid] = []
    for number, solid in enumerate(outlines):
        own = within.get(number)
        if own:
            source = solid.building.source
            if _covered_share(solid, own) >= _COVERED:
                report.note(f"{_name(source)}: built from its {len(own)} part(s)")
                continue
            report.group(
                "outlines built outside their parts, at the outline's height", _name(source)
            )
            if not _punch(solid, own):
                report.group("outlines overlapping parts that reach beyond them", _name(source))
        kept.append(solid)
    _share_levels(outlines, kept, within)
    built = [*kept, *parts]
    _mark_commercial(features, built)
    if options.pitched_roofs:
        set_roofs = _set_gables if options.buildings == "plain" else _set_roofs
        set_roofs(built, seed, rows or {}, report)
    return built


def _share_levels(
    outlines: Sequence[Solid], kept: Sequence[Solid], within: Mapping[int, list[Solid]]
) -> None:
    """One building, one level: its parts, and what is built of its outline, stand with the
    first of them that reaches the ground and has walls."""
    built = {id(s) for s in kept}
    for number, own in within.items():
        outline = outlines[number]
        members = [*([outline] if id(outline) in built else []), *own]
        base = next(
            (s for s in members if not s.base_m and not _open_sided(s.building)), members[0]
        )
        for solid in members:
            if solid is not base:
                solid.stands_with = base


def _open_sided(building: Building) -> bool:
    return building.value in _OPEN and not building.part


def rows_of(extract: OsmExtract) -> dict[ElementKey, ElementKey]:
    """For each building, the lowest element id of those it shares a wall with, directly or
    through others, in the whole extract."""
    groups = _Groups()
    walls: dict[tuple[int, int], ElementKey] = {}
    for way in extract.ways.values():
        if way.tags.get("building") in (None, "", "no"):
            continue
        groups.root(("way", way.id))
        for a, b in zip(way.node_ids, way.node_ids[1:], strict=False):
            groups.join(("way", way.id), walls.setdefault((min(a, b), max(a, b)), ("way", way.id)))
    return {key: groups.root(key) for key in list(groups.parent)}


def _mark_commercial(features: Features, solids: Sequence[Solid]) -> None:
    lands = [
        p.outer
        for a in features.areas
        if a.category == "land_use" and a.value in ("commercial", "industrial", "retail")
        for p in a.polygons
    ]
    for solid in solids:
        at = geometry.interior_point(solid.outline)
        solid.commercial = solid.building.value in assumptions.METAL_ROOF_VALUES or any(
            geometry.inside(at, ring) for ring in lands
        )


def _party_edges(
    solids: Sequence[Solid],
) -> dict[int, list[tuple[geometry.Point, geometry.Point]]]:
    """For each solid, the edges it shares with another."""
    walls: dict[tuple[geometry.Point, geometry.Point], list[int]] = {}
    for number, solid in enumerate(solids):
        for edge in geometry.edges(solid.outline):
            walls.setdefault(edge, []).append(number)
    party: dict[int, list[tuple[geometry.Point, geometry.Point]]] = {}
    for edge, found in walls.items():
        if len(set(found)) > 1:
            for number in found:
                party.setdefault(number, []).append(edge)
    return party


def _set_roofs(
    solids: Sequence[Solid],
    seed: int,
    rows: Mapping[ElementKey, ElementKey],
    report: BuildReport,
) -> None:
    """A gabled or hipped roof for each house that the map says has one, or says nothing of."""
    party = _party_edges(solids)
    unfit: dict[str, int] = {}
    for number, solid in enumerate(solids):
        b = solid.building
        tags = b.source.tags
        area = geometry.ring_area(solid.outline)
        value = b.value
        if (
            b.part
            or solid.commercial
            or solid.base_m
            or value in _OPEN
            or "roof:levels" in tags
            or b.roof_shape not in (None, "gabled", "hipped")
            or not (value in gables.HOUSE_VALUES or houses.is_house(value, area))
        ):
            continue
        first = rows.get(solid.key, solid.key)
        source = replace(b.source, kind=first[0], id=first[1], index=None)
        roof = houses.plan_roof(
            solid.outline,
            solid.holes,
            party.get(number, []),
            b.roof_shape,
            solid.top_m,
            solid.assumed == "",
            element_rng(seed, source, "row"),
            element_rng(seed, source, "form"),
        )
        if isinstance(roof, str):
            unfit[roof] = unfit.get(roof, 0) + 1
        elif roof is not None:
            solid.roof = roof
            solid.flat_top_m, solid.top_m = solid.top_m, geometry.mm(roof.eave_m)
    if unfit:
        listed = ", ".join(f"{n} {why}" for why, n in sorted(unfit.items()))
        report.assume(f"houses built flat, as a pitched roof does not fit them: {listed}")


def _set_gables(
    solids: Sequence[Solid],
    seed: int,
    rows: Mapping[ElementKey, ElementKey],
    report: BuildReport,
) -> None:
    """A gable for each house whose roof the map does not describe."""
    walls: dict[tuple[geometry.Point, geometry.Point], list[int]] = {}
    for number, solid in enumerate(solids):
        for edge in geometry.edges(solid.outline):
            walls.setdefault(edge, []).append(number)
    party: dict[int, list[tuple[geometry.Point, geometry.Point]]] = {}
    for edge, found in walls.items():
        if len(set(found)) > 1:
            for number in found:
                party.setdefault(number, []).append(edge)
    for number, solid in enumerate(solids):
        b = solid.building
        tags = b.source.tags
        if (
            b.part
            or solid.holes
            or solid.commercial
            or solid.base_m
            or b.value in _OPEN
            or "roof:levels" in tags
            or not gables.house_like(b.value, b.roof_shape, geometry.ring_area(solid.outline))
        ):
            continue
        first = rows.get(solid.key, solid.key)
        source = replace(b.source, kind=first[0], id=first[1], index=None)
        tile, pitch = gables.tile_and_pitch(element_rng(seed, source, "row"))
        gable = gables.fit(solid.outline, party.get(number, []), pitch, tile)
        if gable is None:
            continue
        fitted = gables.heights(gable, solid.top_m, solid.assumed == "")
        if fitted is None:
            continue
        eave, solid.gable = fitted
        solid.flat_top_m, solid.top_m = solid.top_m, geometry.mm(eave)


def _terraces_by_walls(solids: Sequence[Solid]) -> dict[ElementKey, ElementKey]:
    """:func:`terraces_of` from the walls, for features that did not come with their extract."""
    groups = _Groups()
    walls: dict[tuple[str, geometry.Point, geometry.Point], ElementKey] = {}
    for solid in solids:
        b = solid.building
        stated = b.height_m is not None or b.levels or b.min_height_m or b.min_level
        if b.part or stated:
            continue
        kind = height_kind(b.value, b.source.tags)
        for edge in geometry.edges(solid.outline):
            groups.join(solid.key, walls.setdefault((kind, *edge), solid.key))
    return {key: groups.root(key) for key in list(groups.parent)}


def is_large_commercial(building: Building, area_m2: float) -> bool:
    """A roof over LARGE_ROOF_M2 of a building that is commercial, or says only ``yes``."""
    value = building.value
    return area_m2 > assumptions.LARGE_ROOF_M2.value and (
        value in assumptions.COMMERCIAL or value == "yes"
    )


METAL_ROOFS = frozenset(["metal", "metal_light"])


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
                     "material": grime, "wear": 0.1,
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
        even = {"cv": 0.03, "scales_m": [3.0, 0.8, 0.2]}
        surface: dict[str, Any] = {"material": base, "brightness": even}
        if role == "metal_light":  # weathered: paint with mineral dust, evenly mixed
            surface = {
                "scales_m": [1.0, 0.2], "sharpness": 0.0,
                "blend": [{"material": base, "share": 0.65, "brightness": even},
                          {"material": use("aggregate"), "share": 0.35}],
            }  # fmt: skip
        use.table[f"roof_{role}"] = {
            "type": "layered",
            "base": surface,
            "layers": layers,
        }


def _simplified(
    solid: Solid, shared: Set[tuple[float, float]], tolerance_m: float
) -> tuple[Ring, list[Ring]]:
    """The outline and holes with fewer corners, or as they are if that would break them."""

    def ring(points: Ring) -> Ring:
        if len(points) <= 4:
            return points
        closed = geometry.simplify([*points, points[0]], shared, tolerance_m)[:-1]
        return closed if len(closed) >= 3 else points

    outline, holes = ring(solid.outline), [ring(h) for h in solid.holes]
    try:
        make_polygon(outline, holes)
    except PolygonError:
        return solid.outline, solid.holes
    return outline, holes


def _role(value: str, known: Mapping[str, str], key: str, report: BuildReport) -> str | None:
    role = known.get(value.split(":")[0])
    if value and role is None:
        report.unknown(key, value)
    return role


@dataclass(frozen=True)
class Style:
    """How much detail houses get."""

    roads: np.ndarray
    """``(n, 2, 2)`` the segments of the mapped roads, which doors face."""
    parts: bool = True
    openings: bool = True
    pixel_m: float = 0.2
    glass: bool = False
    """Whether the panes are physical glass (``facade.glass``)."""


def _blank_walls(simple: Sequence[tuple[Ring, list[Ring]]]) -> dict[int, set[int]]:
    """For each outline, the edges it shares with another: party walls."""
    walls: dict[tuple[geometry.Point, geometry.Point], set[int]] = {}
    for number, (outline, _) in enumerate(simple):
        for edge in geometry.edges(outline):
            walls.setdefault(edge, set()).add(number)
    found: dict[int, set[int]] = {}
    for number, (outline, _) in enumerate(simple):
        for i, edge in enumerate(geometry.edges(outline)):
            if len(walls[edge]) > 1:
                found.setdefault(number, set()).add(i)
    return found


def _detail(
    entry: dict[str, Any],
    solid: Solid,
    outline: Ring,
    holes: list[Ring],
    blank: set[int],
    seed: int,
    use: Materials,
    style: Style,
    report: BuildReport,
    made: dict[str, int],
    house: bool,
) -> None:
    """Add the roof, facade and parts of a house or garage to its object."""
    source = solid.building.source
    plain = entry["geometry"]
    roof = solid.roof
    found = dict(plain)
    if roof is not None:
        found["roof"] = {
            "form": roof.form,
            "ridge_deg": roof.ridge_deg,
            "rise_m": roof.rise_m,
            "eave_m": houses.EAVE_M,
            "verge_m": houses.VERGE_M,
        }
    garage = solid.building.value in houses.GARAGES
    if style.openings and not solid.base_m:
        front = houses.facade(
            outline,
            holes,
            blank,
            houses.wall_height(solid.top_m, solid.base_m, roof),
            solid.building.levels,
            garage,
            style.roads,
            element_rng(seed, source, "facade"),
        )
        if front is not None:
            found["facade"] = front
    elif not style.openings and blank and roof is not None:
        found["facade"] = {"blank": sorted(blank)}
    if house and style.parts and style.pixel_m < houses.PARTS_PIXEL_M and not holes:
        ridge = roof.ridge_deg if roof else gables.ridge_direction(outline, [])
        top = found.get("roof", {"form": "flat", "ridge_deg": ridge})
        bare = houses.checked({**found, "roof": top})
        added = (
            []
            if bare is None
            else houses.parts(bare, roof, ridge, element_rng(seed, source, "parts"))
        )
        if added:
            found["roof"] = {**top, "parts": added}
    if style.glass:
        roof_window = any(
            p["type"] == "roof_window" for p in found.get("roof", {}).get("parts", [])
        )
        if "facade" in found or roof_window:
            found["facade"] = {**found.get("facade", {}), "glass": True}
    checked = houses.checked(found)
    if checked is None:
        report.group("houses built plain, as their detail does not fit", _name(source))
        if roof is not None:  # back to the flat box of the stated height
            plain["top_m"] = solid.flat_top_m
        return
    entry["geometry"] = checked
    wall = entry["slots"]["walls"]
    for slot in slot_names(ExtrudedPolygon.model_validate(checked)):
        draw = element_rng(seed, source, slot)
        if slot == "windows":
            entry["slots"][slot] = use("window_pane")
        elif slot == "trim":
            entry["slots"][slot] = use("trim")
        elif slot == "doors":
            entry["slots"][slot] = use("metal_light" if garage else str(draw.choice(houses.DOORS)))
        elif slot == "chimneys":
            brick = wall in houses.BRICKS
            entry["slots"][slot] = wall if brick else use(str(draw.choice(houses.BRICKS)))
    windows, doors = opening_count(ExtrudedPolygon.model_validate(checked))
    made["windows"] = made.get("windows", 0) + windows
    made["doors"] = made.get("doors", 0) + doors
    made["houses"] = made.get("houses", 0) + bool(windows or doors)
    made["render"] = made.get("render", 0) + (entry["slots"]["walls"] == "illustrative_render")
    for part in checked.get("roof", {}).get("parts", []):
        made[part["type"]] = made.get(part["type"], 0) + 1


def _say_detail(made: Mapping[str, int], style: Style | None, report: BuildReport) -> None:
    if style is None:
        return
    if made.get("gabled") or made.get("hipped"):
        report.note(
            f"pitched roofs: {made.get('gabled', 0)} gabled, {made.get('hipped', 0)} hipped"
        )
    # roof windows count among the windows
    invented = [
        f"{made[key]} {what}{'' if made[key] == 1 else 's'}"
        for key, what in (("windows", "window"), ("doors", "door"), ("chimney", "chimney"))
        if made.get(key)
    ]
    if invented:
        where = f" on {made['houses']} houses" if made.get("houses") else ""
        report.assume(f"invented{where}: {', '.join(invented)}; none are mapped")
    if made.get("render"):
        report.assume(
            f"painted render on {made['render']} house(s) has a hand-drawn spectrum, not a "
            "measured one"
        )
    if made.get("slate"):
        report.assume(f"{made['slate']} slate roof(s) drawn as slate-grey concrete tile")
    if style.pixel_m >= houses.PARTS_PIXEL_M:
        report.assume("chimneys and roof windows left out, too small for this ground pixel")


def build_objects(
    solids: Sequence[Solid],
    seed: int,
    use: Materials,
    report: BuildReport,
    tolerance_m: float = 0.0,
    shared: Set[tuple[float, float]] = frozenset(),
    style: "Style | None" = None,
) -> tuple[dict[str, Any], dict[str, Source]]:
    """The building objects of a scene by id, and the element each comes from. ``style`` gives
    houses their detail; without it they are plain."""
    roofs: dict[str, list[tuple[Ring, list[Ring]]]] = {}
    objects: dict[str, Any] = {}
    sources: dict[str, Source] = {}
    shaped, gabled = 0, 0
    names: dict[int, str] = {}
    simple = [
        _simplified(s, shared, tolerance_m) if tolerance_m else (s.outline, s.holes) for s in solids
    ]
    blank = _blank_walls(simple) if style else {}
    made: dict[str, int] = {}
    roof_roles = ROOF_ROLES if style is None else {**ROOF_ROLES, "slate": "slate"}
    for instance, solid in enumerate(solids, start=1):
        building, source = solid.building, solid.building.source
        element = (source.kind, source.id)
        report.tally("buildings: height", solid.assumed == "height", element)
        if solid.assumed == "level height" or building.levels:
            report.tally("buildings: level height", solid.assumed == "level height", element)
        name = f"building_{element_key(source)}"
        if len(building.polygons) > 1:
            name = f"{name}_p{solid.number}"
        if name in objects:  # a way that is both a building and a part
            name = f"{name}_part"
        outline, holes = simple[instance - 1]
        tags = source.tags
        report.tally("buildings: roof shape", building.roof_shape is None, element)
        if solid.gable is not None or solid.roof is not None:
            report.tally("buildings: roof pitch", True, element)
            gabled += building.roof_shape is None and solid.gable is not None
        if solid.roof is not None:
            made[solid.roof.form] = made.get(solid.roof.form, 0) + 1
        if (
            solid.gable is None
            and solid.roof is None
            and (
                building.roof_shape not in (None, "flat")
                or "roof:height" in tags
                or "roof:levels" in tags
            )
        ):
            shaped += 1
        role = _role(tags.get("roof:material", ""), roof_roles, "roof:material", report)
        report.tally("buildings: roof material", role is None, element)
        if role is None:
            large = geometry.ring_area(outline) > assumptions.LARGE_ROOF_M2.value
            if solid.gable is not None:
                role = solid.gable.tile
            elif solid.roof is not None:
                role = solid.roof.tile
            else:
                if solid.commercial:
                    stock = "large_commercial"
                elif building.value == "yes":
                    stock = "plain_flat"
                elif building.value in assumptions.FLAT_STOCK:
                    stock = "flat_stock"
                else:
                    stock = "house"
                roles, shares = zip(*assumptions.ROOF_MIX[stock], strict=True)
                role = str(element_rng(seed, source, "roof").choice(roles, p=shares))
                if stock == "plain_flat" and large:
                    role = "gravel"
        if role == "slate":
            made["slate"] = made.get("slate", 0) + 1
        open_sided = _open_sided(building)
        house = (
            style is not None
            and not (building.part or solid.commercial or open_sided)
            and houses.is_house(building.value, geometry.ring_area(outline))
        )
        if open_sided:
            report.group("carports and open roofs built as slabs", _name(source))
            wall_material = use(role)
        else:
            stated = tags.get("building:material", "")
            drawn = element_rng(seed, source, "walls")
            wall = houses.wall_role(stated, drawn) if house else None
            if wall is None:
                wall = _role(stated, WALL_ROLES, "building:material", report)
            report.tally("buildings: wall material", wall is None, element)
            if wall is None and house:
                wall = houses.draw_wall(drawn)
            if wall is None:
                industrial = building.value in ("industrial", "warehouse")
                wall = "concrete_wall" if industrial else "brick_wall"
            wall_material = use(wall)
        tone = float(element_rng(seed, source, "tone").choice(_TONES))
        entry: dict[str, Any] = {
            "geometry": {
                "type": "extruded_polygon",
                "outer_m": outline,
                "holes_m": holes,
                "base_m": solid.base_m,
                "top_m": solid.top_m,
            },
            "slots": {"roof": f"roof_{role}", "walls": wall_material},
            "semantic_class": "building",
            "instance_id": instance,
        }
        if not open_sided and not solid.base_m:
            # on terrain a building stands level, on a plinth down to the lowest ground;
            # flat ground ignores it
            entry["seat"] = "plinth"
        if tone:
            entry["dirt"] = {"material": use("grime"), "amount": tone}
        if style is not None and (house or building.value in houses.GARAGES):
            _detail(entry, solid, outline, holes, blank.get(instance - 1, set()), seed, use,
                    style, report, made, house)  # fmt: skip
        names[id(solid)] = name
        roofs.setdefault(role, []).append((outline[: MAX_LINE_POINTS - 1], holes))
        objects[name] = entry
        sources[name] = source
        if solid.gable is not None:
            entry["group"] = name
            parts = gables.objects(
                solid.gable, solid.top_m, f"roof_{role}", wall_material, entry.get("dirt")
            )
            for suffix, part in parts.items():
                label = f"gable_{element_key(source)}_{solid.number}_{suffix}"
                objects[label] = {
                    **part, "semantic_class": "building", "instance_id": instance, "group": name
                }  # fmt: skip
                sources[label] = source
    for solid in solids:
        if solid.stands_with is not None and id(solid.stands_with) in names:
            entry = objects[names[id(solid)]]
            entry.pop("seat", None)  # it takes the level, and the plinth, of the one named
            entry["level_with"] = names[id(solid.stands_with)]
    if shaped:
        report.note(f"{shaped} mapped roof shape(s) built flat")
    if gabled:
        report.note(f"assumed roofs built as gables: {gabled}, the rest flat")
    _say_detail(made, style, report)
    _roofs(use, roofs)
    return objects, sources
