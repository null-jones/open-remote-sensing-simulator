"""The ground: layers painted by place, bottom first (ADR-0002).

Mapped outlines become ``inside_areas`` masks and lines with a width; nothing is cut. The
order is: base, land use, assumed surroundings (gardens, yards, gaps), parks and gardens (and
other large leisure land), sand and wetland, grass, wood, paved areas, parking, pitches,
playgrounds and tracks, hedge areas, water, pavements, paths, roads, bridges; wear lies
directly above the road it wears. Among
areas of one rank, larger ones lie below.
"""

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from orss.osm.features import Area, Features, Polygon, Road, Source, WaterLine
from orss.scene import paving
from orss.scene.recipes._common import curve
from orss.scene.spec.surfaces import (
    MAX_AREAS,
    MAX_HOLES,
    MAX_MASK_CORNERS,
    MAX_WIDTH_LINES,
)
from orss.services.osm_scene import assumptions, geometry, greenery, hedges, unmapped
from orss.services.osm_scene.buildings import is_large_commercial
from orss.services.osm_scene.footprints import HEDGE_RAGGED_M, Footprints
from orss.services.osm_scene.grass import BRIGHTNESS, MIX, SCALES_M, STOPS, WARP, Swards
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.parking import is_aisle
from orss.services.osm_scene.report import BuildReport

SURFACES = {
    "asphalt": "asphalt",
    "concrete": "concrete",
    "paving_stones": "concrete_paver",
    "paved": "concrete_paver",
    "bricks": "brick_paver",
    "brick": "brick_paver",
    "sett": "cobble",
    "cobblestone": "cobble",
    "unhewn_cobblestone": "cobble",
    "compacted": "gravel",
    "fine_gravel": "gravel",
    "gravel": "gravel",
    "pebblestone": "gravel",
    "ground": "soil",
    "dirt": "soil",
    "earth": "soil",
    "unpaved": "soil",
    "mud": "loam",
    "sand": "sand",
    "grass": "lawn",
    "wood": "timber",
    "metal": "metal_light",
}
FOOT = frozenset(["footway", "path", "pedestrian", "steps", "cycleway", "bridleway", "corridor"])
_BUILT_LAND = frozenset(
    ["residential", "commercial", "retail", "industrial", "education", "institutional"]
)
_EARTH_LAND = frozenset(["farmland", "farmyard", "brownfield", "construction", "greenfield"])
_MIXES: dict[str, tuple[tuple[str, float], ...]] = {
    "gardens": (("concrete_paver", 0.45), ("lawn", 0.35), ("soil", 0.2)),
    "yards": (("concrete_paver", 0.55), ("asphalt", 0.3), ("soil", 0.15)),
    "grass": (("lawn", 0.65), ("pasture", 0.35)),
    "rough": (("pasture", 0.4), ("lawn", 0.3), ("soil", 0.3)),
    "earth": (("soil", 0.55), ("loam", 0.3), ("dry_grass", 0.15)),
    # in leaf season the floor of a wood is shaded and largely green; in winter it is litter
    "floor": (("leaves", 0.75), ("litter", 0.1), ("loam", 0.15)),
    "bare_floor": (("litter", 0.65), ("soil", 0.35)),
    # mostly tiles and grass with a little sand: all dry sand would be the brightest in view
    "playground": (("concrete_paver", 0.65), ("lawn", 0.3), ("sand", 0.05)),
}
_RANKS = {"land_use": 0, "park": 1, "sand": 2, "wetland": 3, "grass": 4, "wood": 5, "paved": 6,
          "parking": 7, "leisure": 8, "hedge": 9}  # fmt: skip
_ON_TOP_LEISURE = ("pitch", "playground", "track")
_CLASSES = {
    "grass": "grass",
    "wood": "woodland",
    "orchard": "grass",
    "paved": "paved",
    "parking": "parking",
    "sand": "sand",
    "wetland": "wetland",
    "leisure": "leisure",
}
_MOST_WOOD_LAYERS = 5
CELL_M = 1.0
KERB_M = 0.12
RIM_M = 0.6
_ASIDE_M = 0.8
"""The raster unmapped ground is worked out on (coarser for very large scenes)."""
CRACK_PIXEL_M = 0.1
"""Cracks are painted only for ground pixels up to this."""
_WETLAND_MIX = (("pasture", 0.45), ("lawn", 0.25), ("litter", 0.15), ("water", 0.15))
ElementKey = tuple[str, int]
Assumes = Callable[[Source], Iterable[str]]
"""Which properties of a layer's content the map does not give."""


@dataclass
class Layers:
    """The layers of the ground, and the elements each draws."""

    use: Materials
    rect_m: tuple[float, float, float, float]
    seed: int = 0
    layers: list[dict[str, Any]] = field(default_factory=list)
    sources: dict[str, list[Source]] = field(default_factory=dict)
    assumed: dict[str, set[str]] = field(default_factory=dict)
    """What is assumed in each layer, by its name."""
    swards: Swards | None = None
    """The grass of mapped areas, each its own field."""
    roles: dict[str, str | None] = field(default_factory=dict)
    """The one material of each layer painted by place, ``None`` for a mix."""
    tolerance_m: float = 0.0
    shared: frozenset[tuple[float, float]] = frozenset()
    """Corners of more than one outline or line: simplification keeps them."""

    def _name(self, name: str) -> str:
        found, n = name, 1
        while any(layer.get("name") == found for layer in self.layers):
            n += 1
            found = f"{name}_{n}"
        return found

    def material(self, role: str, key: str) -> str:
        """The material of ``role`` for the surface called ``key`` (see paving.draw)."""
        return self.use(self.use.variant(self.seed, role, key))

    def paint(self, roles: str | tuple[tuple[str, float], ...], key: str = "") -> dict[str, Any]:
        """The material fields of a noise layer (a role) or a blend layer (a mix). ``key``
        names the surface for the draw of a paving family; a variant is taken as it is."""
        if isinstance(roles, str):
            role = self.use.variant(self.seed, roles, key)
            if paving.family_of(role) == paving.JOINTED and role != paving.JOINTED:
                return {"type": "blend", "coverage": 1, "scales_m": [0.3, 0.1], "sharpness": 0.0,
                        "blend": [{"material": self.use(role), "share": 1 - paving.JOINT_SHARE},
                                  {"material": self.use("grime"),
                                   "share": paving.JOINT_SHARE}]}  # fmt: skip
            return {"type": "noise", "material": self.use(role), "coverage": 1,
                    "scales_m": [1.0]}  # fmt: skip
        # a playground's tiles, grass and sand differ so much that large patches read as
        # clouds: they are mixed finely instead
        even = roles == _MIXES["playground"]
        mottle = {"cv": 0.03 if even else 0.05, "scales_m": [0.7, 0.25, 0.08]}
        return {
            "type": "blend",
            "coverage": 1,
            "scales_m": [0.6, 0.2] if even else [9.0, 2.5, 0.7, 0.22],
            "sharpness": 0.0 if even else 0.55,
            "blend": [
                {"material": self.material(role, key), "share": share, "brightness": mottle}
                for role, share in roles
            ],
        }

    def add(
        self,
        name: str,
        fields: dict[str, Any],
        masks: list[dict[str, Any]],
        semantic_class: str | None = None,
        sources: Sequence[Source] = (),
        assumed: Iterable[str] = (),
        after: str | None = None,
    ) -> str:
        """Add a layer on top, or directly above the layer named ``after``."""
        layer = {**fields, "name": self._name(name), "masks": masks}
        if semantic_class:
            layer["semantic_class"] = semantic_class
        at = len(self.layers)
        if after is not None:
            at = 1 + next(i for i, x in enumerate(self.layers) if x["name"] == after)
        self.layers.insert(at, layer)
        if sources:
            self.sources[layer["name"]] = list(sources)
        if found := set(assumed):
            self.assumed[layer["name"]] = found
        return str(layer["name"])

    def ring(self, points: Sequence[geometry.Point]) -> list[list[float]]:
        ring = geometry.clean_ring(points)
        if self.tolerance_m and len(ring) > 4:
            closed = geometry.simplify([*ring, ring[0]], self.shared, self.tolerance_m)[:-1]
            return closed if len(closed) >= 3 else ring
        return ring

    def line(self, points: Sequence[Sequence[float]]) -> list[list[float]]:
        line = geometry.clean_line(points)
        if self.tolerance_m and len(line) > 2:
            return geometry.simplify(line, self.shared, self.tolerance_m)
        return line

    def rectangle(self) -> dict[str, Any]:
        x0, y0, x1, y1 = self.rect_m
        corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return {"type": "inside_polygon", "polygon_m": corners}

    def areas(
        self,
        name: str,
        roles: str | tuple[tuple[str, float], ...],
        shapes: Iterable[tuple[Source, Sequence[Polygon]]],
        semantic_class: str | None = None,
        extra: dict[str, Any] | None = None,
        assumes: Assumes | None = None,
    ) -> None:
        """One layer (more if a mask is full) over the polygons."""
        swards = self.swards if roles in (_MIXES["grass"], "lawn") else None
        parts: list[tuple[float, float]] = []
        items: list[tuple[Source, dict[str, Any], int]] = []
        for source, polygons in shapes:
            for number, polygon in enumerate(polygons):
                outer = self.ring(polygon.outer)
                if len(outer) < 3:
                    continue
                holes = [r for h in polygon.holes if len(r := self.ring(h)) >= 3]
                size = len(outer) + sum(map(len, holes))
                if swards:
                    parts.append(swards.part(source, number))
                items.append((source, {"outer_m": outer, "holes_m": holes}, size))
        start = 0
        for chunk in _chunks(items, MAX_AREAS):
            areas = [item for _, item, _ in chunk]
            mask = {"type": "inside_areas", "areas": areas}
            sources = [s for s, _, _ in chunk]
            assumed = _union(assumes, sources)
            if swards:
                fields = self._sward_ramp(swards, areas, parts[start : start + len(chunk)])
                assumed |= {"grass state"}
            else:
                fields = _merged(self.paint(roles, name), extra)
            start += len(chunk)
            masks = [mask, self.rectangle()]
            added = self.add(name, fields, masks, semantic_class, sources, assumed)
            self.roles[added] = paving.family_of(roles) if isinstance(roles, str) else None

    def _sward_ramp(
        self, swards: Swards, areas: list[dict[str, Any]], parts: list[tuple[float, float]]
    ) -> dict[str, Any]:
        """One ramp of swards over the areas, each with the part its state takes."""
        spectra = swards.spectra()
        names = [self.use.sward(role, spectra[role]) for role, _, _ in STOPS]
        return {
            "type": "ramp",
            "stops": swards.stops(names),
            "scales_m": list(SCALES_M),
            "mix": MIX,
            "brightness": dict(BRIGHTNESS),
            "warp": dict(WARP),
            "areas": [
                {**area, "from": start, "to": stop}
                for area, (start, stop) in zip(areas, parts, strict=True)
            ],
        }

    def lines(
        self,
        name: str,
        role: str,
        lines: Iterable[tuple[Source, list[list[float]], float]],
        semantic_class: str | None,
        extra: dict[str, Any] | None = None,
        assumes: Assumes | None = None,
    ) -> list[str]:
        items = [
            (source, {"points_m": points, "width_m": geometry.mm(width)}, len(points))
            for source, points, width in lines
            if len(points) >= 2
        ]
        names = []
        for chunk in _chunks(items, MAX_WIDTH_LINES):
            mask = {"type": "inside_areas", "lines": [item for _, item, _ in chunk]}
            sources = [s for s, _, _ in chunk]
            names.append(
                self.add(
                    name,
                    _merged(self.paint(role, name), extra),
                    [mask],
                    semantic_class,
                    sources,
                    _union(assumes, sources),
                )
            )
            self.roles[names[-1]] = paving.family_of(role)
        return names


def _merged(fields: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
    """A blend carries its brightness in each of its materials, not on the layer."""
    extra = dict(extra or {})
    if fields["type"] == "blend":
        extra.pop("brightness", None)
    return {**fields, **extra}


def _union(assumes: Assumes | None, sources: Sequence[Source]) -> set[str]:
    return set().union(*(assumes(s) for s in sources)) if assumes else set()


def _element(source: Source) -> str:
    return f"{source.kind} {source.id}"


def _chunks[S, T](items: Sequence[tuple[S, T, int]], most: int) -> Iterable[list[tuple[S, T, int]]]:
    chunk: list[tuple[S, T, int]] = []
    corners = 0
    for item in items:
        if chunk and (corners + item[2] > MAX_MASK_CORNERS or len(chunk) >= most):
            yield chunk
            chunk, corners = [], 0
        chunk.append(item)
        corners += item[2]
    if chunk:
        yield chunk


# --------------------------------------------------------------------------- what is mapped


def road_kind(road: Road) -> str:
    """The key of the road's width in the table of assumed widths."""
    value = road.value.removesuffix("_link")
    if value == "service" and road.source.tags.get("service") == "parking_aisle":
        return "parking_aisle"
    return value if value in assumptions.ROAD_WIDTHS_M else "other"


def _drawable(width_m: float) -> bool:
    return assumptions.MIN_LINE_M <= width_m <= assumptions.MAX_LINE_M


def road_width(
    road: Road, options: BuilderOptions, report: BuildReport | None = None
) -> tuple[float, bool]:
    """``(width_m, assumed)``. A tagged width or lane count that cannot be drawn is not used."""
    if road.width_m is not None:
        if _drawable(road.width_m):
            return road.width_m, False
        if report:
            report.group("roads with a width out of range, assumed instead", _element(road.source))
    if road.lanes:
        width = road.lanes * options.lane_width_m
        if _drawable(width):
            return width, True
        if report:
            report.group(
                "roads with a lane count out of range, assumed instead", _element(road.source)
            )
    return options.road_width(road_kind(road)), True


def road_material(road: Road) -> tuple[str, bool]:
    """``(role, assumed)``."""
    if role := SURFACES.get((road.surface or "").split(":")[0]):
        return role, False
    kind = road.value.removesuffix("_link")
    default = assumptions.DEFAULT_SURFACE.get(kind, "asphalt")
    return SURFACES[default], True


def _buried(source: Source) -> bool:
    return bool(source.tunnel) or source.underground


def _area_role(area: Area, report: BuildReport) -> str | None:
    value = area.surface or area.source.tags.get("surface", "")
    role = SURFACES.get(value.split(":")[0])
    if value and role is None:
        report.unknown("surface", value)
    return role


def _size(polygons: Sequence[Polygon]) -> float:
    return sum(geometry.ring_area(p.outer) for p in polygons)


@dataclass
class _Group:
    """Areas of one layer."""

    category: str
    key: str
    shapes: list[tuple[Source, Sequence[Polygon]]] = field(default_factory=list)
    assumed: dict[ElementKey, set[str]] = field(default_factory=dict)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)

    def overlaps(self, box: tuple[float, float, float, float]) -> bool:
        return any(
            box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in self.boxes
        )

    def assumed_of(self, source: Source) -> set[str]:
        return self.assumed.get((source.kind, source.id), set())


def _classify(
    area: Area, options: BuilderOptions, report: BuildReport
) -> tuple[str, str, str, set[str]] | None:
    """``(rank, category, role or mix, what is assumed)`` of an area that is drawn."""
    element = (area.source.kind, area.source.id)
    category, name = area.category, _element(area.source)
    if category == "land_use" and area.value == "orchard":
        report.tally("orchard areas: cover mix", True, element)
        return "grass", "orchard", "grass", {"cover mix"}
    if category == "land_use":
        if area.value in _BUILT_LAND:
            if options.unmapped_ground != "auto":
                report.group("built land uses left as the unmapped ground", name)
                return None
            key = "gardens" if area.value == "residential" else "yards"
        elif area.value in _EARTH_LAND:
            key = "earth"
        else:
            report.group(f"land uses not drawn: {area.value[:40]!r}", name)
            report.lost("areas")
            return None
        report.tally("land use areas: surface mix", True, element)
        return category, category, key, {"surface mix"}
    if category in ("grass", "wood", "wetland", "hedge"):
        key = {"grass": "grass", "wood": "floor", "wetland": "=wetland", "hedge": "floor"}[category]
        if category == "wood":
            tags = area.source.tags
            leaf = {"needleleaved": "needle", "mixed": "mixed"}.get(tags.get("leaf_type", ""))
            key = f"{greenery.wood_kind(area.value, tags)}:{leaf or 'broad'}"
        report.tally(f"{category} areas: cover mix", True, element)
        return category, category, key, {"cover mix"}
    if category == "sand":
        return category, category, "=sand", set()
    role = _area_role(area, report)
    if category in ("parking", "paved"):
        report.tally(f"{category} areas: surface", role is None, element)
        default = "asphalt" if category == "parking" else "concrete_paver"
        return category, category, f"={role or default}", set() if role else {"surface"}
    rank = "leisure" if area.value in _ON_TOP_LEISURE else "park"
    if role is None and area.value not in (*_ON_TOP_LEISURE, "garden", "park", "dog_park"):
        report.group(f"leisure areas not drawn: {area.value[:40]!r}", name)
        report.lost("areas")
        return None
    report.tally("leisure areas: surface", role is None, element)
    if role is None:
        default = {"playground": "playground", "track": "=gravel"}.get(area.value, "grass")
        return rank, "leisure", default, {"surface"}
    return rank, "leisure", f"={role}", set()


def _ground_areas(features: Features, out: Layers, report: BuildReport,
                  options: BuilderOptions) -> None:  # fmt: skip
    latitude_deg = features.origin_latitude_deg
    found = []
    for area in features.areas:
        source = area.source
        if _buried(source) or area.parking == "rooftop":
            report.note(f"{source.kind} {source.id}: {area.value} not on the ground, not drawn")
            report.lost("areas")
            continue
        if area.parking == "multi-storey":  # built as a building
            continue
        if classified := _classify(area, options, report):
            found.append((_RANKS[classified[0]], -_size(area.polygons), area, classified))
    found.sort(key=lambda f: (f[0], f[1], f[2].source.kind, f[2].source.id))
    # a scene holds few ground layers: many sorts of wood are planted as fewer
    if len({key for _, _, _, (_, c, key, _) in found if c == "wood"}) > _MOST_WOOD_LAYERS:
        found = [
            (r, n, area, (rank, c, key.split(":")[0] + ":mixed" if c == "wood" else key, a))
            for r, n, area, (rank, c, key, a) in found
        ]
    groups: list[tuple[int, _Group]] = []
    for rank, _, area, (_, category, key, assumed) in found:
        if key.startswith("=") and key[1:] in paving.FAMILIES:
            key = "=" + out.use.variant(out.seed, key[1:], _element(area.source))
        box = geometry.bounds([p for polygon in area.polygons for p in polygon.outer])
        group = None
        if category in ("wood", "orchard"):  # one layer a sort, however the areas overlap
            group = next(
                (g for r, g in groups if r == rank and (g.category, g.key) == (category, key)),
                None,
            )
        for other_rank, candidate in reversed(groups) if group is None else ():
            if other_rank != rank:
                break
            if (candidate.category, candidate.key) == (category, key):
                group = candidate
                break
            if candidate.overlaps(box):
                break  # an area of another kind lies on top: this one goes above that
        if group is None:
            group = _Group(category, key)
            groups.append((rank, group))
        group.shapes.append((area.source, area.polygons))
        group.assumed[(area.source.kind, area.source.id)] = assumed
        group.boxes.append(box)
    for _, group in groups:
        key, name = group.key, group.category
        if name == "wood":
            kind, leaf = key.split(":")
            name = f"wood_{kind}_{leaf}"
            bare = leaf == "broad" and greenery.leaf_off(options.month, latitude_deg)
            key = "rough" if kind == "heath" else "bare_floor" if bare else "floor"
        elif name == "leisure" and all(s.tags.get("leisure") == "garden" for s, _ in group.shapes):
            name = "leisure_garden"
        if key == "=wetland":
            roles: str | tuple[tuple[str, float], ...] = _WETLAND_MIX
        else:
            roles = key[1:] if key.startswith("=") else _MIXES[key]
        out.areas(
            name, roles, group.shapes, _CLASSES.get(group.category),
            assumes=group.assumed_of,
        )  # fmt: skip


def _waterways(
    features: Features, options: BuilderOptions, report: BuildReport
) -> Iterator[tuple[WaterLine, float, bool]]:
    """``(line, drawn width, assumed)`` of the waterways that are drawn."""
    for water in features.water_lines:
        source = water.source
        if _buried(source):
            report.group("waterways in a culvert, not drawn", _element(source))
            report.lost("water features")
            continue
        width = water.width_m
        if width is not None and width < assumptions.MIN_LINE_M:
            report.group("waterways with a width out of range, assumed instead", _element(source))
            width = None
        report.tally("waterways: width", width is None, (source.kind, source.id))
        assumed = width is None
        if width is None:
            kind = water.value if water.value in assumptions.WATER_WIDTHS_M else "other"
            width = options.water_width(kind)
        yield water, width, assumed


def drawn_footprints(features: Features, options: BuilderOptions) -> Footprints:
    """What takes up room on the ground, as it is drawn there: water, roads, paths, pavements
    and mapped hedges. The builder adds the buildings."""
    drawn = Footprints()
    silent = BuildReport()
    for lake in features.water_areas:
        if not _buried(lake.source):
            for polygon in lake.polygons:
                drawn.area("water", polygon.outer, polygon.holes)
    for water, width, _ in _waterways(features, options, silent):
        drawn.line("water", water.line, width)
    for road in features.roads:
        if _buried(road.source):
            continue
        width, _ = road_width(road, options)
        kind = "path" if road.value in FOOT else "road"
        if is_aisle(road, features):
            kind = "aisle"
        drawn.line(kind, road.line, width)
        if not road.source.bridge:
            for _, line, pavement in _pavements(road, width, options, silent):
                drawn.line("pavement", line, pavement)
    for barrier in features.barriers:
        if barrier.kind == "hedge":
            width, _ = hedges.width_of(barrier)
            drawn.line("hedge", barrier.line, width + 2 * HEDGE_RAGGED_M)
    for area in features.areas:
        if area.category == "hedge" and not area.source.underground:
            for polygon in area.polygons:
                drawn.area("hedge", polygon.outer, polygon.holes)
    return drawn


def _water(features: Features, out: Layers, report: BuildReport, options: BuilderOptions) -> None:
    areas = []
    for lake in features.water_areas:
        if _buried(lake.source):
            report.group("water areas under the ground, not drawn", _element(lake.source))
            report.lost("water features")
        else:
            areas.append((lake.source, lake.polygons))
    out.areas("water", "water", areas, "water")
    lines = []
    assumed: set[ElementKey] = set()
    for water, width, width_assumed in _waterways(features, options, report):
        source = water.source
        if width_assumed:
            assumed.add((source.kind, source.id))
        line = out.line(water.line)
        if width <= assumptions.MAX_LINE_M:
            lines.append((source, line, width))
            continue
        # a line can be painted at most MAX_LINE_M wide: lay several side by side
        count = math.ceil(width / (assumptions.MAX_LINE_M - 5))
        report.group(
            f"waterways wider than {assumptions.MAX_LINE_M:g} m drawn as strips", _element(source)
        )
        lines += [
            (source, geometry.offset_line(line, (i + 0.5) * width / count - width / 2),
             width / count + 2)
            for i in range(count)
        ]  # fmt: skip
    out.lines(
        "waterways", "water", lines, "water",
        assumes=lambda s: ["width"] if (s.kind, s.id) in assumed else [],
    )  # fmt: skip


def _pavements(road: Road, width: float, options: BuilderOptions,
               report: BuildReport) -> list[tuple[Source, list[list[float]], float]]:  # fmt: skip
    kind = road.value.removesuffix("_link")
    if road.value in FOOT or kind in ("service", "track", "motorway", "trunk"):
        return []
    tags = road.source.tags
    both = tags.get("sidewalk:both")
    left = tags.get("sidewalk:left") or both
    right = tags.get("sidewalk:right") or both
    whole = tags.get("sidewalk")
    if whole in ("both", "yes"):
        left = right = "yes"
    elif whole == "left":
        left = "yes"
    elif whole == "right":
        right = "yes"
    elif (
        whole is None and left is None and right is None and options.assumed_pavements
        and kind in ("residential", "tertiary", "secondary", "primary", "unclassified")
    ):  # fmt: skip
        left = right = "yes"
        report.tally("streets: pavements", True)
    if any(v not in (None, "no", "separate", "none") for v in (left, right)):
        element = (road.source.kind, road.source.id)
        report.tally("pavements: width", True, element)
        report.tally("pavements: surface", True, element)
    pavement = options.pavement_width_m
    centre = (width + pavement) / 2
    return [
        (road.source, geometry.offset_line(road.line, sign * centre), pavement)
        for value, sign in ((left, 1.0), (right, -1.0))
        if value not in (None, "no", "separate", "none")
    ]


@dataclass
class _Way:
    source: Source
    line: list[list[float]]
    width: float


def _roads(features: Features, out: Layers, report: BuildReport,
           options: BuilderOptions) -> dict[str, list[_Way]]:  # fmt: skip
    """Paint the roads; returns the asphalt vehicle roads by their layer's name, to wear."""
    groups: dict[tuple[int, int, str, str, str], list[_Way]] = {}
    pavements: list[tuple[Source, list[list[float]], float]] = []
    assumed: dict[ElementKey, set[str]] = {}
    runs = _runs(features.roads)
    for road in features.roads:
        source = road.source
        if _buried(source):
            report.group(f"{road.value[:40]!r} ways in a tunnel, not drawn", _element(source))
            report.lost("ways in tunnels")
            continue
        width, width_assumed = road_width(road, options, report)
        role, surface_assumed = road_material(road)
        if road.surface and surface_assumed:
            report.unknown("surface", road.surface)
        report.tally("roads and paths: width", width_assumed, (source.kind, source.id))
        report.tally("roads and paths: surface", surface_assumed, (source.kind, source.id))
        flags = (("width", width_assumed), ("surface", surface_assumed))
        assumed.setdefault((source.kind, source.id), set()).update(n for n, y in flags if y)
        label = "path" if road.value in FOOT else "road"
        level = (source.layer or 0) * 2 + (0 if label == "path" else 1)
        street = source.tags.get("name") or runs[source.kind, source.id]
        drawn = out.use.variant(out.seed, role, street)
        stack = (1 if source.bridge else 0, level, label, role, drawn)
        groups.setdefault(stack, []).append(_Way(source, out.line(road.line), width))
        if not source.bridge:
            pavements += _pavements(road, width, options, report)
    paved: dict[str, list[tuple[Source, list[list[float]], float]]] = {}
    for item in pavements:
        source = item[0]
        role = out.use.variant(
            out.seed, "concrete_paver", source.tags.get("name") or _element(source)
        )
        paved.setdefault(role, []).append(item)
    for role, items in sorted(paved.items()):
        out.lines(
            "pavements", role, items, "pavement",
            assumes=lambda s: ["width", "surface"],
        )  # fmt: skip
    asphalt: dict[tuple[int, int], tuple[str, list[_Way]]] = {}
    for (bridge, level, label, role, drawn), ways in sorted(groups.items()):
        name = f"{'bridge' if bridge else label}_{role}"
        mottle = {"brightness": {"cv": 0.04, "scales_m": [8.0, 2.0, 0.4]}}
        names = out.lines(
            name, drawn, [(w.source, w.line, w.width) for w in ways], label, mottle,
            assumes=lambda s: assumed.get((s.kind, s.id), set()),
        )  # fmt: skip
        if role == "asphalt" and label == "road" and not bridge:
            found = asphalt.get((level, bridge), ("", []))[1]
            asphalt[(level, bridge)] = (names[-1], found + ways)
    return dict(asphalt.values())


def _runs(roads: Sequence[Road]) -> dict[ElementKey, str]:
    """The name under which each way draws its surface: where exactly two ways of one kind and
    surface meet end to end the map has only split a road, and both are the same run."""
    keys = [(r.source.kind, r.source.id) for r in roads]
    first = {key: key for key in keys}

    def root(key: ElementKey) -> ElementKey:
        while first[key] != key:
            first[key] = key = first[first[key]]
        return key

    ends: dict[tuple[str, str, float, float], list[ElementKey]] = {}
    for key, road in zip(keys, roads, strict=True):
        if not road.source.tags.get("name") and len(road.line) >= 2:
            for x, y in (road.line[0], road.line[-1]):
                ends.setdefault((road.value, road.surface or "", x, y), []).append(key)
    for met in ends.values():
        if len(met) == 2:
            a, b = sorted((root(met[0]), root(met[1])))
            first[b] = a
    return {key: "{} {}".format(*root(key)) for key in keys}


def _wear(
    asphalt: dict[str, list[_Way]], out: Layers, options: BuilderOptions, patched: bool = True
) -> None:
    """Patches and cracks on the asphalt, at the amounts of a car park, directly above the
    road they wear. Wheel tracks wait for the asphalt surface functions of WP-1.13j."""
    c = options.wear
    if c == 0:
        return
    for name, region in _wear_regions(asphalt):
        patches = name
        if patched:
            patches = out.add(
                "patches",
                {"type": "patches", "material": out.material("asphalt", "patches"),
                 "coverage": round(curve(c, 0.03, 0.1), 4),
                 "size_m": [0.4, 4.5], "aspect_min": 0.18, "ragged_m": 0.12,
                 "rotation_jitter_deg": 90.0, "strength": [0.3, 0.55],
                 "brightness": {"cv": 0.07, "scales_m": [2.5, 0.8]},
                 "seam": {"material": out.use("crack"), "width_m": 0.02}},
                region,
                assumed=["wear"],
                after=name,
            )  # fmt: skip
        if options.pixel_m > CRACK_PIXEL_M:
            continue  # a crack is a few millimetres to centimetres wide: not seen, and costly
        wanted = curve(c, 0.25, 1.0)
        # One set of cracks, sealed and open together: a second layer costs as much again.
        spacing = min(2 * 0.75 * 0.71 / wanted, 1000.0)
        out.add(
            "cracks",
            {"type": "cracks", "material": out.use("sealant"), "spacing_m": geometry.mm(spacing),
             "width_m": geometry.mm(curve(c, 0.012, 0.025, new=0.008)), "broken": 0.25,
             "jagged_m": 0.02, "rotation_jitter_deg": 90.0},
            region,
            assumed=["wear"],
            after=patches,
        )  # fmt: skip


def _wear_regions(
    asphalt: dict[str, list[_Way]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """``(layer to lie above, masks)``: one wear over all the asphalt of a level, whatever its
    age, split only where one mask would not hold its lines."""
    for name, ways in asphalt.items():
        items = [
            (w, {"points_m": w.line, "width_m": geometry.mm(w.width)}, len(w.line))
            for w in ways
            if len(w.line) >= 2
        ]
        for chunk in _chunks(items, MAX_WIDTH_LINES):
            yield name, [{"type": "inside_areas", "lines": [line for _, line, _ in chunk]}]


def _vegetated(out: Layers, raster: unmapped.Raster) -> unmapped.Bools:
    """The cells whose top mapped layer is one that grows something."""
    green = np.zeros((raster.rows, raster.columns), bool)
    for layer in out.layers:
        name = layer["name"]
        grows = name.split("_")[0] in ("grass", "wood", "leisure", "orchard", "wetland") and (
            out.roles.get(name) not in (*unmapped.PAVING, "gravel", "sand", "soil", "timber")
        )
        for mask in layer["masks"]:
            found = [
                raster.polygon([area["outer_m"], *area.get("holes_m", [])])
                for area in mask.get("areas", [])
            ]
            for line in mask.get("lines", []):
                found += raster.line(line["points_m"], line["width_m"])
            for i, j, cells in found:
                green[i, j][cells] = grows
    return green


def _mapped_crowns(features: Features) -> list[tuple[float, float, float]]:
    """``(x, y, radius_m)`` of the crowns of mapped trees and tree rows."""
    found = [
        (t.position[0], t.position[1], (t.crown_diameter_m or 5.0) / 2) for t in features.trees
    ]
    for row in features.tree_rows:
        for a, b in itertools.pairwise(row.line):
            count = math.ceil(math.dist(a, b) / 7.0)
            found += [
                (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 2.5)
                for t in ((k + 0.5) / count for k in range(count))
            ]
    return found


def _built_land(features: Features) -> list[tuple[str, list[Any]]]:
    return [
        (area.value, [geometry.clean_ring(r) for r in (polygon.outer, *polygon.holes)])
        for area in features.areas
        if area.category == "land_use" and area.value in _BUILT_LAND
        for polygon in area.polygons
        if len(geometry.clean_ring(polygon.outer)) >= 3
    ]


def _unmapped(
    features: Features, out: Layers, report: BuildReport, options: BuilderOptions
) -> greenery.Plan | None:
    """Paint gaps, yards and gardens directly above the land use, under all else that is
    mapped; returns the plan of the greenery, unless it is off."""
    buildings = [b for b in features.buildings if not _buried(b.source)]
    commercial = []
    for building in buildings:
        area = sum(geometry.ring_area(geometry.clean_ring(p.outer)) for p in building.polygons)
        commercial.append(
            building.value in assumptions.COMMERCIAL or is_large_commercial(building, area)
        )
    painted = _painted(out)
    found = unmapped.classify(out.rect_m, CELL_M, painted, buildings, commercial)
    raster = found.raster
    at = 1 + max(
        (i for i, x in enumerate(out.layers) if x["name"].startswith("land_use")), default=-1
    )
    after = out.layers[at - 1]["name"] if at else None
    plan = None
    if options.greenery != "off":
        plan = greenery.plan(
            found, _built_land(features), buildings, commercial, _vegetated(out, raster),
            _mapped_crowns(features), options,
        )  # fmt: skip
    kinds: list[tuple[str, str | tuple[tuple[str, float], ...], list[Any], str | None]]
    if plan is None:
        gardens = raster.outlines(found.gardens, found.hidden)
        kinds = [("garden_ground", _MIXES["gardens"], gardens, None)]
    else:
        kinds = [
            (
                f"garden_ground_{kind}",
                greenery.garden_mix(plan.lawn[kind]),
                raster.outlines(plan.garden & plan.cells(kind), found.hidden),
                None,
            )
            for kind in plan.lawn
        ]
    kinds += [("yard_ground", _MIXES["yards"], raster.outlines(found.yards, found.hidden), "paved")]
    kinds += [
        (f"gap_{role}", role, raster.outlines(cells, found.hidden), "paved")
        for role, cells in found.gaps.items()
    ]
    top = after
    for name, roles, shapes, semantic_class in kinds:
        for part in _batches(shapes):
            areas = [{"outer_m": outer, "holes_m": holes} for outer, holes in part]
            fields = out.paint(roles, name)
            mask = {"type": "inside_areas", "areas": areas}
            if top is None:  # nothing to lie above: the lowest layers
                top = out.add(name, fields, [mask], semantic_class, assumed=["ground cover"])
                out.layers.insert(0, out.layers.pop())
            else:
                top = out.add(
                    name, fields, [mask], semantic_class, assumed=["ground cover"], after=top
                )
    areas_m2 = {
        "paving taken from beside it": sum(int(c.sum()) for c in found.gaps.values()),
        "commercial yard": int(found.yards.sum()),
        "garden": int((found.gardens if plan is None else plan.garden).sum()),
    }
    listed = ", ".join(f"{n * raster.cell_m**2:.0f} m2 {what}" for what, n in areas_m2.items() if n)
    if listed:
        invented = "" if plan is None else "; plants in gardens and streets are assumed"
        report.assume(
            f"unmapped ground is assumed: {listed}; the rest rough grass with bare soil{invented}"
        )
    return plan


def _drop_underlay(out: Layers) -> None:
    """Land use that says nothing of the ground shows only where nothing else was assumed."""
    gone = [
        layer["name"]
        for layer in out.layers
        if layer["name"].startswith("land_use")
        and not any(s.tags.get("landuse") in _EARTH_LAND for s in out.sources[layer["name"]])
    ]
    out.layers[:] = [layer for layer in out.layers if layer["name"] not in gone]
    for name in gone:
        out.sources.pop(name, None)
        out.assumed.pop(name, None)


def _painted(out: Layers) -> list[unmapped.Painted]:
    """The mapped layers in painting order, without land use that says nothing of the ground."""
    return [
        unmapped.Painted(out.roles.get(layer["name"]), mask)
        for layer in out.layers
        for mask in layer["masks"]
        if ("areas" in mask or "lines" in mask)
        # the wear lies on what is already painted: it is not paving of its own
        and not layer["name"].startswith(("patches", "cracks"))
        and not (
            layer["name"].startswith("land_use")
            and not any(s.tags.get("landuse") in _EARTH_LAND for s in out.sources[layer["name"]])
        )
    ]


def _edges(out: Layers, kerbs_by_grass: bool) -> None:
    """Kerbs round ponds and between mapped grass and paving, and darker water at a pond's
    rim."""
    water: list[list[list[float]]] = []
    rims: list[list[list[float]]] = []
    green: list[list[list[float]]] = []
    for layer in out.layers:
        kind = layer["name"].split("_")[0]
        if kind not in ("water", "grass", "leisure"):
            continue
        for mask in layer["masks"]:
            for area in mask.get("areas", []):
                rings = [area["outer_m"], *area.get("holes_m", [])]
                if kind != "water":
                    green.extend(rings)
                    continue
                water.extend(rings)
                # the rim lies on the water side: inside the outline, outside an island
                for n, ring in enumerate(rings):
                    side = (1.0 if _counterclockwise(ring) else -1.0) * (1.0 if n == 0 else -1.0)
                    # once round and a corner more at each end, so every corner is mitred
                    inset = geometry.offset_line([ring[-1], *ring, ring[0]], side * RIM_M / 2)
                    rims.append([*inset[1:-1], inset[1]])
    kerbs = [[*ring, ring[0]] for ring in water]
    if green and kerbs_by_grass:
        raster = unmapped.Raster.over(out.rect_m, CELL_M / 2)
        cover = raster.cover(_painted(out))
        for ring in green:
            kerbs += _beside_paving([*ring, ring[0]], raster, cover)
    _lines(out, "kerbs", out.paint("concrete_paver", "kerbs"), kerbs, KERB_M)
    if rims:
        _lines(out, "water_rim", out.paint("water_edge"), rims, RIM_M, "water")


def _lines(
    out: Layers,
    name: str,
    fields: dict[str, Any],
    lines: list[list[list[float]]],
    width_m: float,
    semantic_class: str | None = None,
) -> None:
    items: list[tuple[None, dict[str, Any], int]] = [
        (None, {"points_m": x, "width_m": width_m}, len(x)) for x in lines if len(x) >= 2
    ]
    for chunk in _chunks(items, MAX_WIDTH_LINES):
        mask = {"type": "inside_areas", "lines": [item for _, item, _ in chunk]}
        out.add(name, fields, [mask], semantic_class, assumed=["edge"])


def _counterclockwise(ring: list[list[float]]) -> bool:
    pairs = zip(ring, [*ring[1:], ring[0]], strict=True)
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in pairs) > 0


def _beside_paving(
    ring: list[list[float]], raster: unmapped.Raster, cover: unmapped.Cover
) -> list[list[list[float]]]:
    """The stretches of a closed outline with paving on one side and mapped ground that is not
    paved on the other."""
    out: list[list[list[float]]] = []
    run: list[list[float]] = []
    for a, b in itertools.pairwise(ring):
        length = math.dist(a, b)
        if not length:
            continue
        nx, ny = -(b[1] - a[1]) / length, (b[0] - a[0]) / length
        count = math.ceil(length / 0.5)
        for k in range(count):
            p, q = (
                [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
                for t in (k / count, (k + 1) / count)
            )
            mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            sides = {
                raster.code(cover, mid[0] + s * nx * _ASIDE_M, mid[1] + s * ny * _ASIDE_M)
                for s in (-1.0, 1.0)
            }
            if sides == {unmapped.PAVED, unmapped.OTHER}:
                if not run:
                    run.append([geometry.mm(p[0]), geometry.mm(p[1])])
                run.append([geometry.mm(q[0]), geometry.mm(q[1])])
            elif run:
                out.append(geometry.simplify(run, frozenset(), 0.05))
                run = []
    if run:
        out.append(geometry.simplify(run, frozenset(), 0.05))
    return [x for x in out if math.dist(x[0], x[-1]) > 1 or len(x) > 2]


def _batches(shapes: Sequence[unmapped.Shape]) -> Iterator[list[unmapped.Shape]]:
    """Shapes in groups that one mask holds."""
    part: list[unmapped.Shape] = []
    corners = 0
    for outer, holes in shapes:
        n = len(outer) + sum(map(len, holes))
        if n > MAX_MASK_CORNERS or len(holes) > MAX_HOLES:
            holes = []  # too ragged to leave them out: what is mapped there paints over
            n = len(outer)
        if part and (len(part) >= MAX_AREAS or corners + n > MAX_MASK_CORNERS):
            yield part
            part, corners = [], 0
        part.append((outer, holes))
        corners += n
    if part:
        yield part


def base_surface(options: BuilderOptions, use: Materials, seed: int = 0) -> dict[str, Any]:
    """What lies where nothing is mapped."""
    mix = {
        "auto": _MIXES["rough"],
        "grass": _MIXES["grass"],
        "soil": _MIXES["earth"],
        "paving": (("concrete_paver", 0.8), ("brick_paver", 0.2)),
    }[options.unmapped_ground]
    mottle = {"cv": 0.1, "scales_m": [0.7, 0.25, 0.08]}
    return {
        "scales_m": [9.0, 2.5, 0.7, 0.22],
        "sharpness": 0.8 if options.unmapped_ground == "auto" else 0.55,
        "blend": [
            {"material": use(use.variant(seed, role, "base")), "share": share, "brightness": mottle}
            for role, share in mix
        ],
    }


def shared_corners(features: Features) -> frozenset[tuple[float, float]]:
    """Corners of more than one outline or line: simplification keeps them."""
    seen: set[tuple[float, float]] = set()
    shared: set[tuple[float, float]] = set()
    outlines: list[list[list[float]]] = []
    areas: list[tuple[Polygon, ...]] = [a.polygons for a in features.areas]
    areas += [w.polygons for w in features.water_areas]
    areas += [b.polygons for b in features.buildings]
    for polygons in areas:
        for polygon in polygons:
            outlines += [geometry.clean_ring(r) for r in (polygon.outer, *polygon.holes)]
    lines = [r.line for r in features.roads] + [w.line for w in features.water_lines]
    outlines += [geometry.clean_line(line) for line in lines]
    for outline in outlines:
        for point in {(p[0], p[1]) for p in outline}:
            (shared if point in seen else seen).add(point)
    return frozenset(shared)


def build_ground(
    features: Features,
    rect_m: tuple[float, float, float, float],
    options: BuilderOptions,
    use: Materials,
    report: BuildReport,
    tolerance_m: float = 0.0,
    shared: frozenset[tuple[float, float]] = frozenset(),
    underlay: bool = True,
    kerbs: bool = True,
    patches: bool = True,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, list[Source]], dict[str, set[str]], greenery.Plan | None]:
    """The ground's layered material, the elements each layer draws, what it assumes, and the
    plan of the greenery still to plant (``None`` where none is)."""
    out = Layers(use, rect_m, seed=seed, tolerance_m=tolerance_m, shared=shared)
    out.swards = Swards(
        seed, features.origin_latitude_deg, options.month, options.climate, options.grass
    )
    use.swards.update(
        lawn=out.swards.patch_spectrum("lawn"), pasture=out.swards.patch_spectrum("pasture")
    )
    base = base_surface(options, use, seed)
    _ground_areas(features, out, report, options)
    if note := out.swards.note():
        report.note(note)
    _water(features, out, report, options)
    _wear(_roads(features, out, report, options), out, options, patches)
    plan = None
    report.note("the terrain is flat: heights of the ground are not read")
    if options.wear and any(
        layer["name"].startswith(("cracks", "patches")) for layer in out.layers
    ):
        report.note("the wear of the roads (patches, cracks) is invented")
    if options.unmapped_ground == "auto":
        plan = _unmapped(features, out, report, options)
        if not underlay:
            _drop_underlay(out)
    _edges(out, kerbs)
    if drawn := sorted({paving.family_of(k) for k in out.use.table if k in paving.SPECTRA}):
        report.note(
            f"surfaces drawn from measured spectra by age, road by road: {', '.join(drawn)}"
        )
    if any(layer["name"].startswith(("kerbs", "water_rim")) for layer in out.layers):
        report.note("kerbs and water rims are assumed")
    x0, y0, x1, y1 = rect_m
    material = {
        "type": "layered",
        "base": base,
        "layers": out.layers,
        "area": {
            "type": "rectangle",
            "center_m": [geometry.mm((x0 + x1) / 2), geometry.mm((y0 + y1) / 2)],
            "size_m": [geometry.mm(math.fabs(x1 - x0)), geometry.mm(math.fabs(y1 - y0))],
        },
    }
    return material, out.sources, out.assumed, plan
