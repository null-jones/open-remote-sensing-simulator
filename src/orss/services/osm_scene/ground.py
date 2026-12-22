"""The ground: layers painted by place, bottom first (ADR-0002).

Mapped outlines become ``inside_areas`` masks and lines with a width; nothing is cut. The
order is: base, land use, sand and wetland, grass, wood, leisure, paved areas, parking,
water, pavements, paths, roads, bridges, wear.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from orss.osm.features import Area, Features, Polygon, Road, Source
from orss.scene.recipes._common import curve
from orss.scene.spec.surfaces import (
    MAX_AREAS,
    MAX_MASK_CORNERS,
    MAX_WIDTH_LINES,
)
from orss.services.osm_scene import assumptions, geometry
from orss.services.osm_scene.buildings import is_large_commercial
from orss.services.osm_scene.materials import Materials
from orss.services.osm_scene.options import BuilderOptions
from orss.services.osm_scene.report import BuildReport

SURFACES = {
    "asphalt": "asphalt",
    "concrete": "concrete",
    "paving_stones": "concrete_paver",
    "paved": "concrete_paver",
    "bricks": "brick_paver",
    "brick": "brick_paver",
    "sett": "brick_paver",
    "cobblestone": "brick_paver",
    "unhewn_cobblestone": "brick_paver",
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
    "metal": "metal",
}
FOOT = frozenset(["footway", "path", "pedestrian", "steps", "cycleway", "bridleway", "corridor"])
_BUILT_LAND = frozenset(
    ["residential", "commercial", "retail", "industrial", "education", "institutional"]
)
_EARTH_LAND = frozenset(["farmland", "farmyard", "brownfield", "construction", "greenfield"])
_MIXES: dict[str, tuple[tuple[str, float], ...]] = {
    "gardens": (("concrete_paver", 0.4), ("lawn", 0.3), ("soil", 0.15), ("brick_paver", 0.15)),
    "yards": (("concrete_paver", 0.55), ("asphalt", 0.25), ("lawn", 0.1), ("soil", 0.1)),
    "grass": (("lawn", 0.55), ("pasture", 0.25), ("dry_grass", 0.12), ("litter", 0.08)),
    "rough": (("pasture", 0.35), ("lawn", 0.25), ("soil", 0.25), ("dry_grass", 0.15)),
    "earth": (("soil", 0.55), ("loam", 0.3), ("dry_grass", 0.15)),
    "floor": (("litter", 0.45), ("loam", 0.3), ("leaves", 0.25)),
}


@dataclass
class Layers:
    """The layers of the ground, and the elements each draws."""

    use: Materials
    rect_m: tuple[float, float, float, float]
    layers: list[dict[str, Any]] = field(default_factory=list)
    sources: dict[str, list[Source]] = field(default_factory=dict)
    tolerance_m: float = 0.0
    shared: frozenset[tuple[float, float]] = frozenset()
    """Corners of more than one outline or line: simplification keeps them."""

    def _name(self, name: str) -> str:
        found, n = name, 1
        while any(layer.get("name") == found for layer in self.layers):
            n += 1
            found = f"{name}_{n}"
        return found

    def paint(self, roles: str | tuple[tuple[str, float], ...]) -> dict[str, Any]:
        """The material fields of a noise layer (a role) or a blend layer (a mix)."""
        if isinstance(roles, str):
            return {"type": "noise", "material": self.use(roles), "coverage": 1,
                    "scales_m": [1.0]}  # fmt: skip
        mottle = {"cv": 0.1, "scales_m": [0.7, 0.25, 0.08]}
        return {
            "type": "blend",
            "coverage": 1,
            "scales_m": [9.0, 2.5, 0.7, 0.22],
            "sharpness": 0.55,
            "blend": [
                {"material": self.use(role), "share": share, "brightness": mottle}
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
    ) -> str:
        layer = {**fields, "name": self._name(name), "masks": masks}
        if semantic_class:
            layer["semantic_class"] = semantic_class
        self.layers.append(layer)
        if sources:
            self.sources[layer["name"]] = list(sources)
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
    ) -> None:
        """One layer (more if a mask is full) over the polygons."""
        items: list[tuple[Source, dict[str, Any], int]] = []
        for source, polygons in shapes:
            for polygon in polygons:
                outer = self.ring(polygon.outer)
                if len(outer) < 3:
                    continue
                holes = [r for h in polygon.holes if len(r := self.ring(h)) >= 3]
                size = len(outer) + sum(map(len, holes))
                items.append((source, {"outer_m": outer, "holes_m": holes}, size))
        for chunk in _chunks(items, MAX_AREAS):
            mask = {"type": "inside_areas", "areas": [item for _, item, _ in chunk]}
            self.add(name, {**self.paint(roles), **(extra or {})}, [mask, self.rectangle()],
                     semantic_class, [s for s, _, _ in chunk])  # fmt: skip

    def lines(
        self,
        name: str,
        role: str,
        lines: Iterable[tuple[Source, list[list[float]], float]],
        semantic_class: str | None,
        extra: dict[str, Any] | None = None,
    ) -> list[str]:
        items = [
            (source, {"points_m": points, "width_m": geometry.mm(width)}, len(points))
            for source, points, width in lines
            if len(points) >= 2
        ]
        names = []
        for chunk in _chunks(items, MAX_WIDTH_LINES):
            mask = {"type": "inside_areas", "lines": [item for _, item, _ in chunk]}
            names.append(
                self.add(
                    name,
                    {**self.paint(role), **(extra or {})},
                    [mask],
                    semantic_class,
                    [s for s, _, _ in chunk],
                )
            )
        return names


def _chunks[T](
    items: Sequence[tuple[Source, T, int]], most: int
) -> Iterable[list[tuple[Source, T, int]]]:
    chunk: list[tuple[Source, T, int]] = []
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


def road_width(road: Road, options: BuilderOptions) -> tuple[float, bool]:
    """``(width_m, assumed)``."""
    if road.width_m is not None:
        return road.width_m, False
    if road.lanes:
        return road.lanes * options.lane_width_m, True
    return options.road_width(road_kind(road)), True


def road_material(road: Road) -> tuple[str, bool]:
    """``(role, assumed)``."""
    if road.surface in SURFACES:
        return SURFACES[road.surface], False
    kind = road.value.removesuffix("_link")
    default = assumptions.DEFAULT_SURFACE.get(kind, "asphalt")
    return SURFACES[default], True


def _buried(source: Source) -> bool:
    return bool(source.tunnel) or source.underground


def _area_role(area: Area) -> str | None:
    return SURFACES.get(area.surface or area.source.tags.get("surface", ""))


def _ground_areas(features: Features, out: Layers, report: BuildReport,
                  options: BuilderOptions) -> None:  # fmt: skip
    by: dict[tuple[str, str], list[tuple[Source, Sequence[Polygon]]]] = {}
    order = ["land_use", "sand", "wetland", "grass", "wood", "leisure", "paved", "parking", "hedge"]
    for area in sorted(features.areas, key=lambda a: order.index(a.category)):
        source = area.source
        if _buried(source) or area.parking in ("multi-storey", "rooftop"):
            report.note(f"{source.kind} {source.id}: {area.value} not on the ground, not drawn")
            continue
        role = _area_role(area)
        if area.category == "land_use":
            if area.value in _BUILT_LAND:
                if options.unmapped_ground != "auto":
                    continue
                key = "gardens" if area.value == "residential" else "yards"
            elif area.value in _EARTH_LAND:
                key = "earth"
            else:
                continue
        elif area.category == "grass":
            key = "grass"
        elif area.category == "wood":
            key = "floor"
        elif area.category == "sand":
            key = "=sand"
        elif area.category == "wetland":
            key = "rough"
        elif area.category == "hedge":
            key = "floor"
        elif area.category == "parking":
            report.tally("parking areas: surface", role is None, (source.kind, source.id))
            key = f"={role or 'asphalt'}"
        elif area.category == "paved":
            report.tally("paved areas: surface", role is None, (source.kind, source.id))
            key = f"={role or 'concrete_paver'}"
        else:  # leisure
            if role is None and area.value not in ("pitch", "playground", "garden", "park",
                                                   "dog_park", "track"):  # fmt: skip
                continue
            default = {"playground": "=sand", "track": "=gravel"}.get(area.value, "grass")
            key = default if role is None else f"={role}"
        by.setdefault((area.category, key), []).append((source, area.polygons))
    classes = {"grass": "grass", "wood": "woodland", "paved": "paved", "parking": "parking",
               "sand": "sand", "wetland": "wetland", "leisure": "leisure"}  # fmt: skip
    for (category, key), shapes in sorted(by.items(), key=lambda kv: order.index(kv[0][0])):
        roles = key[1:] if key.startswith("=") else _MIXES[key]
        out.areas(category, roles, shapes, classes.get(category))


def _water(features: Features, out: Layers, report: BuildReport, options: BuilderOptions) -> None:
    out.areas(
        "water",
        "water",
        [(w.source, w.polygons) for w in features.water_areas if not _buried(w.source)],
        "water",
    )
    lines = []
    for water in features.water_lines:
        if _buried(water.source):
            report.note(f"{water.source.kind} {water.source.id}: water in a culvert, not drawn")
            continue
        report.tally(
            "waterways: width", water.width_m is None, (water.source.kind, water.source.id)
        )
        kind = water.value if water.value in assumptions.WATER_WIDTHS_M else "other"
        width = water.width_m if water.width_m is not None else options.water_width(kind)
        lines.append((water.source, out.line(water.line), width))
    out.lines("waterways", "water", lines, "water")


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
    groups: dict[tuple[int, int, str, str], list[_Way]] = {}
    pavements: list[tuple[Source, list[list[float]], float]] = []
    for road in features.roads:
        source = road.source
        if _buried(source):
            report.note(f"{source.kind} {source.id}: {road.value} in a tunnel, not drawn")
            continue
        width, width_assumed = road_width(road, options)
        role, surface_assumed = road_material(road)
        report.tally("roads and paths: width", width_assumed, (source.kind, source.id))
        report.tally("roads and paths: surface", surface_assumed, (source.kind, source.id))
        label = "path" if road.value in FOOT else "road"
        rank = (1 if source.bridge else 0, 0 if label == "path" else 1)
        stack = (rank[0], (source.layer or 0) * 2 + rank[1], label, role)
        groups.setdefault(stack, []).append(_Way(source, out.line(road.line), width))
        if not source.bridge:
            pavements += _pavements(road, width, options, report)
    out.lines("pavements", "concrete_paver", pavements, "pavement")
    asphalt: dict[str, list[_Way]] = {}
    for (bridge, _, label, role), ways in sorted(groups.items()):
        name = f"{'bridge' if bridge else label}_{role}"
        mottle = {"brightness": {"cv": 0.08, "scales_m": [8.0, 2.0, 0.4]}}
        names = out.lines(name, role, [(w.source, w.line, w.width) for w in ways], label, mottle)
        if role == "asphalt" and label == "road":
            start = 0
            for layer in names:
                count = len(out.sources[layer])
                asphalt[layer] = ways[start : start + count]
                start += count
    return asphalt


def _wear(asphalt: dict[str, list[_Way]], out: Layers, options: BuilderOptions) -> None:
    """Patches and cracks on the asphalt, at the amounts of a car park. Wheel tracks wait for
    the asphalt surface functions of WP-1.13j."""
    c = options.wear
    if c == 0:
        return
    for name in asphalt:
        region = [{"type": "of_layer", "layer": name}]
        out.add(
            "patches",
            {"type": "patches", "material": out.use("asphalt"),
             "coverage": round(curve(c, 0.03, 0.1), 4),
             "size_m": [0.4, 4.5], "aspect_min": 0.18, "ragged_m": 0.12,
             "rotation_jitter_deg": 90.0, "strength": [0.6, 1.0],
             "brightness": {"cv": 0.14, "scales_m": [2.5, 0.8]},
             "seam": {"material": out.use("crack"), "width_m": 0.02}},
            region,
        )  # fmt: skip
        wanted = curve(c, 0.25, 1.0)
        for kind, material, share, width in (
            ("cracks_sealed", "sealant", 0.5, 0.03),
            ("cracks", "crack", 0.5, curve(c, 0.006, 0.019, new=0.006)),
        ):
            spacing = min(2 * 0.75 * 0.71 / (wanted * share), 1000.0)
            out.add(
                kind,
                {"type": "cracks", "material": out.use(material), "spacing_m": geometry.mm(spacing),
                 "width_m": geometry.mm(width), "broken": 0.25, "jagged_m": 0.02,
                 "rotation_jitter_deg": 90.0},
                region,
            )  # fmt: skip


def _aprons(features: Features, out: Layers, report: BuildReport) -> None:
    """Paving on unmapped ground near parking areas and commercial buildings. It lies under
    everything that is mapped, so it shows only where the map says nothing."""
    shapes: list[tuple[Source, Sequence[Polygon]]] = [
        (a.source, a.polygons)
        for a in features.areas
        if a.category == "parking" and not _buried(a.source) and a.parking is None
    ]
    for building in features.buildings:
        area = sum(geometry.ring_area(geometry.clean_ring(p.outer)) for p in building.polygons)
        if building.value in assumptions.COMMERCIAL or is_large_commercial(building, area):
            shapes.append((building.source, building.polygons))
    width = 2 * assumptions.APRON_M.value
    lines = []
    for source, polygons in shapes:
        for polygon in polygons:
            ring = geometry.clean_ring(polygon.outer)
            if len(ring) >= 3:
                lines.append((source, [*ring, ring[0]], width))
    if lines:
        out.lines("aprons", "concrete_paver", lines, "paved")
        report.note(
            f"unmapped ground within {assumptions.APRON_M.value:g} m of {len(shapes)} parking "
            "area(s) and commercial building(s) is assumed paved"
        )


def base_surface(options: BuilderOptions, use: Materials) -> dict[str, Any]:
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
        "sharpness": 0.55,
        "blend": [
            {"material": use(role), "share": share, "brightness": mottle} for role, share in mix
        ],
    }


def _shared_corners(features: Features) -> frozenset[tuple[float, float]]:
    seen: set[tuple[float, float]] = set()
    shared: set[tuple[float, float]] = set()
    outlines: list[list[list[float]]] = []
    areas: list[tuple[Polygon, ...]] = [a.polygons for a in features.areas]
    areas += [w.polygons for w in features.water_areas]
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
) -> tuple[dict[str, Any], dict[str, list[Source]]]:
    """The ground's layered material, and the elements each layer draws."""
    shared = _shared_corners(features) if tolerance_m else frozenset()
    out = Layers(use, rect_m, tolerance_m=tolerance_m, shared=shared)
    base = base_surface(options, use)
    if options.unmapped_ground == "auto":
        _aprons(features, out, report)
    _ground_areas(features, out, report, options)
    _water(features, out, report, options)
    _wear(_roads(features, out, report, options), out, options)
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
    return material, out.sources
