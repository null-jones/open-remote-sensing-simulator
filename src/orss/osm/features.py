"""Buildings, roads, areas, water, trees, barriers and standing things of an extract, in the metres
of a local frame.

:func:`features_from_extract` reads only what tags state. A value that is absent or cannot be
read is ``None``; defaults belong to the scene builder. Nothing is clipped or closed by guess:
a shape that is incomplete or wrong is left out and named in :attr:`Features.skipped`.
"""

from __future__ import annotations

import bisect
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np

from orss.errors import InvalidGeoValueError, OsmLimitError, OutsideProjectionError
from orss.geo import LocalFrame
from orss.osm import limits
from orss.osm._maps import id_key
from orss.osm._rings import Point, Polygon, RingError, WorkBudget, assemble, point_in_ring
from orss.osm._values import parse_count, parse_int, parse_lanes, parse_length_m
from orss.osm.model import LatLon, OsmExtract, OsmNode, OsmRelation, OsmWay

__all__ = [
    "MAX_DISTANCE_M",
    "Area",
    "Barrier",
    "Building",
    "Features",
    "Point",
    "Polygon",
    "Road",
    "Skipped",
    "Source",
    "Standing",
    "Tree",
    "TreeRow",
    "Unreadable",
    "WaterArea",
    "WaterLine",
    "features_from_extract",
]

MAX_DISTANCE_M = 50_000.0
"""A scene reaches at most this far from its origin (ADR-0003, decision 1)."""

_EXAMPLES = 5
_COMPLETE = "query with 'out geom;', or recurse down the relation: '(._;>;); out body;'"
_WOOD = frozenset(("wood", "scrub", "heath"))
_GRASS = frozenset(("grass", "meadow", "village_green"))
_LEISURE = frozenset(("park", "garden", "pitch", "playground"))
_WATERWAYS = frozenset(("river", "stream", "canal", "ditch", "drain"))
_BARRIERS = {
    "hedge": "hedge",
    "wall": "wall",
    "retaining_wall": "wall",
    "city_wall": "wall",
    "fence": "fence",
}
# What stands up in an image and is mapped as a node, as (key, value, kind). The first that
# matches names the node: one node is one thing.
_STANDING = (
    ("man_made", "tower", "tower"),
    ("man_made", "mast", "mast"),
    ("man_made", "water_tower", "water_tower"),
    ("power", "tower", "power_tower"),
    ("power", "pole", "power_pole"),
    ("highway", "street_lamp", "street_lamp"),
    ("highway", "traffic_signals", "traffic_signals"),
    ("highway", "give_way", "sign"),
    ("highway", "stop", "sign"),
    ("amenity", "waste_basket", "waste_basket"),
    ("amenity", "waste_disposal", "waste_container"),
    ("amenity", "bench", "bench"),
    ("amenity", "bicycle_parking", "bicycle_rack"),
    ("emergency", "fire_hydrant", "hydrant"),
    ("barrier", "gate", "gate"),
    ("barrier", "bollard", "bollard"),
)

type _Class = tuple[str, str, str]  # family, category, value


@dataclass(frozen=True, slots=True)
class Source:
    """The element a feature comes from, with what says where it is in the vertical.

    ``underground`` is ``location=underground`` or ``parking=underground``. ``tunnel``,
    ``bridge`` and ``covered`` hold the tag's value, ``None`` when absent or ``no``.
    """

    kind: str
    id: int
    tags: Mapping[str, str]
    layer: int | None = None
    level: str | None = None
    tunnel: str | None = None
    bridge: str | None = None
    covered: str | None = None
    underground: bool = False

    @property
    def name(self) -> str | None:
        return self.tags.get("name")


@dataclass(frozen=True, slots=True)
class Building:
    source: Source
    value: str
    part: bool
    """A ``building:part``."""
    polygons: tuple[Polygon, ...]
    height_m: float | None = None
    min_height_m: float | None = None
    levels: float | None = None
    min_level: float | None = None
    roof_shape: str | None = None


@dataclass(frozen=True, slots=True)
class Road:
    """A road or path as its centre line; ``value`` is the ``highway`` tag. A way with missing
    nodes gives one ``Road`` for each unbroken stretch."""

    source: Source
    value: str
    line: tuple[Point, ...]
    width_m: float | None = None
    lanes: int | None = None
    surface: str | None = None


@dataclass(frozen=True, slots=True)
class Area:
    """``category`` is ``parking``, ``paved``, ``grass``, ``wood``, ``leisure`` or
    ``land_use``; ``value`` is the value of the tag that says so."""

    source: Source
    category: str
    value: str
    polygons: tuple[Polygon, ...]
    surface: str | None = None


@dataclass(frozen=True, slots=True)
class WaterArea:
    source: Source
    value: str
    polygons: tuple[Polygon, ...]


@dataclass(frozen=True, slots=True)
class WaterLine:
    source: Source
    value: str
    line: tuple[Point, ...]
    width_m: float | None = None


@dataclass(frozen=True, slots=True)
class Tree:
    source: Source
    position: Point
    height_m: float | None = None
    crown_diameter_m: float | None = None


@dataclass(frozen=True, slots=True)
class TreeRow:
    source: Source
    line: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class Barrier:
    """A hedge, wall or fence along its line. ``kind`` is ``hedge``, ``wall`` or ``fence``;
    ``value`` is the ``barrier`` tag. A hedge mapped as an area is an :class:`Area` instead."""

    source: Source
    kind: str
    value: str
    line: tuple[Point, ...]
    height_m: float | None = None
    width_m: float | None = None


@dataclass(frozen=True, slots=True)
class Standing:
    """A thing that stands up at a point: a tower, pole, lamp, signal, sign, bin, bench, gate...

    ``value`` says which sort, from ``tower:type`` or ``traffic_sign`` where there is one.
    ``on_road`` is true when the node is part of a ``highway`` way: signals and signs are often
    mapped on the road's centre line, not where their post stands.
    """

    source: Source
    kind: str
    value: str
    position: Point
    height_m: float | None = None
    on_road: bool = False


@dataclass(frozen=True, slots=True)
class Skipped:
    """A feature (or, for a line, a stretch of it) that could not be built.

    ``missing`` counts member ways of a relation, or node positions of a way, that the extract
    does not give; ``present_length_m`` is the length of the outline that is there.
    """

    kind: str
    id: int
    what: str
    name: str | None
    reason: str
    missing: int = 0
    present_length_m: float = 0.0

    def __str__(self) -> str:
        named = f" {self.name!r}" if self.name else ""
        return f"{self.kind} {self.id}{named} ({self.what!r}): {self.reason}"


@dataclass(frozen=True, slots=True)
class Unreadable:
    """Values of one tag that could not be read, with a few examples as (id, value)."""

    key: str
    count: int
    examples: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class Features:
    """What an extract holds for a scene, ordered by element (ways, then relations)."""

    buildings: tuple[Building, ...]
    roads: tuple[Road, ...]
    areas: tuple[Area, ...]
    water_areas: tuple[WaterArea, ...]
    water_lines: tuple[WaterLine, ...]
    trees: tuple[Tree, ...]
    tree_rows: tuple[TreeRow, ...]
    barriers: tuple[Barrier, ...]
    standing: tuple[Standing, ...]
    skipped: tuple[Skipped, ...]
    unreadable: tuple[Unreadable, ...]
    role_disagreements: tuple[int, ...]
    """Relations in which a ring's member roles contradict its place; the geometry is used."""
    origin_latitude_deg: float
    origin_longitude_deg: float
    timestamp: datetime | None
    attribution: str
    licence: str
    licence_url: str

    def report(self) -> tuple[str, ...]:
        """One line for each thing left out or not read; empty if there is nothing."""
        lines = [str(s) for s in self.skipped]
        for found in self.unreadable:
            examples = ", ".join(f"{i}: {v[:40]!r}" for i, v in found.examples)
            lines.append(f"{found.count} value(s) of {found.key} not read ({examples})")
        if self.role_disagreements:
            lines.append(
                f"{len(self.role_disagreements)} multipolygon(s) have roles that contradict "
                f"the geometry, which was used (first: relation {self.role_disagreements[0]})"
            )
        return tuple(lines)


# ---------------------------------------------------------------------- what a thing is


def _set(tags: Mapping[str, str], key: str) -> str | None:
    value = tags.get(key)
    return None if value in (None, "", "no") else value


def _classify(tags: Mapping[str, str], *, closed: bool) -> list[_Class]:
    """What the tags say an element is, as ``(family, category, value)``. ``closed`` is true
    for a closed way and a multipolygon."""
    found: list[_Class] = []
    building, part = _set(tags, "building"), _set(tags, "building:part")
    if building:
        found.append(("building", "building", building))
    if part:
        found.append(("building", "part", part))
    if highway := _set(tags, "highway"):
        if closed and (tags.get("area") == "yes" or tags.get("place") == "square"):
            found.append(("area", "paved", highway))
        else:  # a closed highway, a roundabout say, is still a line
            found.append(("road", "road", highway))
    elif tags.get("place") == "square" and closed:
        found.append(("area", "paved", "square"))
    if surfaced := _set(tags, "area:highway"):
        found.append(("area", "paved", surfaced))
    if tags.get("amenity") == "parking" and not building:
        found.append(("area", "parking", "parking"))
    natural, landuse = tags.get("natural", ""), tags.get("landuse", "")
    waterway, leisure = tags.get("waterway", ""), tags.get("leisure", "")
    if natural == "water":
        found.append(("water_area", "water", tags.get("water", "water")))
    elif landuse in ("reservoir", "basin"):
        found.append(("water_area", "water", landuse))
    elif waterway in ("riverbank", "dock"):
        found.append(("water_area", "water", waterway))
    elif waterway in _WATERWAYS:
        found.append(("water_line", "water", waterway))
    if landuse in _GRASS or natural == "grassland":
        found.append(("area", "grass", landuse if landuse in _GRASS else natural))
    elif landuse == "forest" or natural in _WOOD:
        found.append(("area", "wood", natural if natural in _WOOD else landuse))
    elif _set(tags, "landuse") and landuse not in ("reservoir", "basin"):
        found.append(("area", "land_use", landuse))
    if leisure in _LEISURE:
        found.append(("area", "leisure", leisure))
    if natural == "tree_row":
        found.append(("tree_row", "tree_row", natural))
    barrier = tags.get("barrier", "")
    if kind := _BARRIERS.get(barrier):
        if kind == "hedge" and closed and tags.get("area") == "yes":
            found.append(("area", "hedge", barrier))
        else:
            found.append(("barrier", kind, barrier))
    return found


_LINES = frozenset(("road", "water_line", "tree_row", "barrier"))


def _standing(tags: Mapping[str, str]) -> tuple[str, str] | None:
    """``(kind, value)`` of a node that is a standing thing."""
    for key, value, kind in _STANDING:
        if tags.get(key) == value:
            if kind == "tower" or kind == "mast":
                return kind, tags.get("tower:type", value)
            if kind == "sign":
                return kind, tags.get("traffic_sign", value)
            return kind, value
    if sign := _set(tags, "traffic_sign"):
        return "sign", sign
    return None


# ---------------------------------------------------------------------- collecting


@dataclass(slots=True)
class _Path:
    """The positions of one way, as the extract gives them."""

    positions: tuple[LatLon | None, ...]
    node_ids: tuple[int, ...]
    role: str = ""
    start: int = 0
    """Where its known positions start in the projected arrays."""


@dataclass(slots=True)
class _Item:
    kind: str
    id: int
    tags: Mapping[str, str]
    classes: list[_Class]
    paths: list[_Path]
    missing_members: int = 0


def _way_path(extract: OsmExtract, way: OsmWay, role: str = "") -> _Path:
    return _Path(extract.way_positions(way.id), way.node_ids, role)


def _closed(path: _Path) -> bool:
    if path.node_ids:
        return len(path.node_ids) > 2 and path.node_ids[0] == path.node_ids[-1]
    points = path.positions
    return len(points) > 2 and points[0] is not None and points[0] == points[-1]


@dataclass(slots=True)
class _Count:
    positions: int = 0

    def add(self, path: _Path) -> _Path:
        self.positions += len(path.positions)
        if self.positions > limits.MAX_FEATURE_POSITIONS:
            raise OsmLimitError(
                f"the features have more than {limits.MAX_FEATURE_POSITIONS} positions "
                "(orss.osm.limits.MAX_FEATURE_POSITIONS); cut the area into smaller files"
            )
        return path


def _multipolygon(extract: OsmExtract, relation: OsmRelation, count: _Count) -> _Item:
    classes = _classify(relation.tags, closed=True)
    if not classes:  # old style: the tags are on the outer ways, all alike
        outer = [
            [c for c in _classify(way.tags, closed=True) if c[0] != "barrier"]
            for member in relation.members
            if member.kind == "way" and member.role != "inner"
            if (way := extract.ways.get(member.ref)) is not None
        ]
        if outer and all(c == outer[0] for c in outer):
            classes = outer[0]
    classes = [c for c in classes if c[0] not in _LINES]
    if not classes:
        return _Item("relation", relation.id, relation.tags, [], [])
    paths: list[_Path] = []
    missing = 0
    for member in relation.members:
        if member.kind != "way":
            continue
        positions = extract.member_positions(member)
        held = extract.ways.get(member.ref)
        node_ids = held.node_ids if held is not None else ()
        missing += not positions or None in positions
        paths.append(count.add(_Path(positions, node_ids, member.role)))
    return _Item("relation", relation.id, relation.tags, classes, paths, missing)


def _collect(extract: OsmExtract) -> list[_Item]:
    """The elements that are features."""
    relations = []
    count = _Count()
    for relation in sorted(extract.relations.values(), key=lambda r: r.id):
        if relation.tags.get("type") != "multipolygon":
            continue
        item = _multipolygon(extract, relation, count)
        if item.classes:
            relations.append(item)
    ways = []
    for way in sorted(extract.ways.values(), key=lambda w: w.id):
        if not way.tags:
            continue
        path = _way_path(extract, way)
        classes = _classify(way.tags, closed=_closed(path))
        if classes:
            ways.append(_Item("way", way.id, way.tags, classes, [count.add(path)]))
    return ways + relations


# ---------------------------------------------------------------------- building them


def _too_far(detail: str) -> OsmLimitError:
    return OsmLimitError(
        f"positions lie more than {MAX_DISTANCE_M / 1000:.0f} km from the origin "
        f"({detail}); put the origin inside the area, or cut the extract"
    )


class _Builder:
    def __init__(self, extract: OsmExtract, frame: LocalFrame) -> None:
        self.extract = extract
        self.frame = frame
        self.budget = WorkBudget(limits.MAX_SEGMENT_TESTS)
        self.x: list[float] = []
        self.y: list[float] = []
        self.skipped: list[Skipped] = []
        self.unreadable: dict[str, list[tuple[int, str]]] = {}
        self.unread_count: dict[str, int] = {}
        self.roles: list[int] = []
        self.drawn: dict[bytes, set[tuple[str, str]]] = {}
        self.out: dict[str, list[object]] = {
            k: []
            for k in (
                "buildings",
                "roads",
                "areas",
                "water_areas",
                "water_lines",
                "trees",
                "tree_rows",
                "barriers",
                "standing",
            )
        }

    # ------------------------------------------------------------ projection

    def project(self, items: Sequence[_Item], nodes: Sequence[OsmNode]) -> None:
        """All positions in one call, and none further than :data:`MAX_DISTANCE_M`."""
        latitudes: list[float] = []
        longitudes: list[float] = []
        owners: list[tuple[int, str, int]] = []  # where an element's positions start
        for item in items:
            owners.append((len(latitudes), item.kind, item.id))
            for path in item.paths:
                path.start = len(latitudes)
                for point in path.positions:
                    if point is not None:
                        latitudes.append(point.lat_deg)
                        longitudes.append(point.lon_deg)
        self.first_node = len(latitudes)
        for node in nodes:
            owners.append((len(latitudes), "node", node.id))
            latitudes.append(node.lat_deg)
            longitudes.append(node.lon_deg)
        if not latitudes:
            return
        try:
            x, y = self.frame.to_local(np.array(latitudes), np.array(longitudes))
        except OutsideProjectionError:
            raise _too_far("some are a large part of the Earth away") from None
        distance = np.hypot(x, y).reshape(-1)
        worst = int(np.argmax(distance))
        if not distance[worst] <= MAX_DISTANCE_M:
            _, kind, element_id = owners[bisect.bisect_right(owners, worst, key=lambda o: o[0]) - 1]
            raise _too_far(f"{kind} {element_id}: {distance[worst] / 1000:.0f} km")
        self.x, self.y = np.ravel(x).tolist(), np.ravel(y).tolist()

    def points(self, path: _Path) -> list[Point | None]:
        at = path.start
        found: list[Point | None] = []
        for position in path.positions:
            if position is None:
                found.append(None)
            else:
                found.append((self.x[at], self.y[at]))
                at += 1
        return found

    # ------------------------------------------------------------ values

    def read[T](self, source: Source, key: str, parse: Callable[[str], T | None]) -> T | None:
        value = source.tags.get(key)
        if value is None:
            return None
        found = parse(value)
        if found is None:
            self.unread_count[key] = self.unread_count.get(key, 0) + 1
            examples = self.unreadable.setdefault(key, [])
            if len(examples) < _EXAMPLES:
                examples.append((source.id, value))
        return found

    def source(self, item_kind: str, element_id: int, tags: Mapping[str, str]) -> Source:
        source = Source(item_kind, element_id, tags)
        return replace(
            source,
            layer=self.read(source, "layer", parse_int),
            level=tags.get("level"),
            tunnel=_set(tags, "tunnel"),
            bridge=_set(tags, "bridge"),
            covered=_set(tags, "covered"),
            underground="underground" in (tags.get("location"), tags.get("parking")),
        )

    def skip(
        self, item: _Item, what: str, reason: str, *, missing: int = 0, length_m: float = 0.0
    ) -> None:
        name = item.tags.get("name")
        self.skipped.append(Skipped(item.kind, item.id, what, name, reason, missing, length_m))

    # ------------------------------------------------------------ shapes

    def stretches(self, item: _Item) -> tuple[list[tuple[Point, ...]], int, float]:
        """The unbroken runs of a way's positions, how many are missing, and their length."""
        runs: list[tuple[Point, ...]] = []
        missing = 0
        length = 0.0
        for path in item.paths:
            run: list[Point] = []
            for point in [*self.points(path), None]:
                if point is not None:
                    if run:
                        length += math.dist(run[-1], point)
                    run.append(point)
                    continue
                if len(run) > 1:
                    runs.append(tuple(run))
                run = []
            missing += sum(p is None for p in path.positions)
        return runs, missing, length

    def polygons(self, item: _Item, what: str) -> tuple[Polygon, ...] | None:
        _, missing, length = self.stretches(item)
        if item.kind == "relation":
            if not item.paths:
                self.skip(item, what, "the relation has no way members")
                return None
            if item.missing_members:
                reason = (
                    f"incomplete: {item.missing_members} of {len(item.paths)} member way(s) "
                    f"are missing or incomplete, {length:.0f} m of outline is there; {_COMPLETE}"
                )
                self.skip(item, what, reason, missing=item.missing_members, length_m=length)
                return None
        else:
            path = item.paths[0]
            if missing or not path.positions:
                reason = f"incomplete: {missing} node position(s) are missing; {_COMPLETE}"
                self.skip(item, what, reason, missing=missing, length_m=length)
                return None
            if not _closed(path):
                self.skip(item, what, "the way is not closed", length_m=length)
                return None
        # Join by node id; by position when a way has none (member geometry).
        by_id = all(path.node_ids for path in item.paths)
        position: dict[bytes, Point] = {}
        paths: list[tuple[list[bytes], str]] = []
        for path in item.paths:
            points = self.points(path)
            if by_id:
                keys = [id_key(i) for i in path.node_ids]
            else:
                keys = [
                    struct.pack("<qq", round(p.lat_deg * 1e7), round(p.lon_deg * 1e7))
                    for p in path.positions
                    if p is not None
                ]
            position.update((k, p) for k, p in zip(keys, points, strict=True) if p is not None)
            paths.append((keys, path.role))
        try:
            polygons, wrong = assemble(paths, position, self.budget)
        except RingError as exc:
            self.skip(item, what, str(exc), length_m=length)
            return None
        if wrong and item.kind == "relation" and item.id not in self.roles:
            self.roles.append(item.id)
        return tuple(polygons)

    def build(self, item: _Item) -> None:
        source = self.source(item.kind, item.id, item.tags)
        tags = item.tags
        surface = tags.get("surface")
        shape: tuple[Polygon, ...] | None = None
        shape_tried = False
        for family, category, value in item.classes:
            if item.kind == "way" and (family, category) in self.drawn.get(id_key(item.id), ()):
                continue  # this way is the outline of a multipolygon that says the same
            what = f"{category}={value}" if family != "building" else f"building={value}"
            if family in _LINES:
                self.line(item, source, family, value, what)
                continue
            if not shape_tried:
                shape, shape_tried = self.polygons(item, what), True
            if shape is None:
                continue
            if family == "building":
                self.out["buildings"].append(
                    Building(
                        source,
                        value,
                        category == "part",
                        shape,
                        self.read(source, "height", parse_length_m),
                        self.read(source, "min_height", parse_length_m),
                        self.read(source, "building:levels", parse_count),
                        self.read(source, "building:min_level", parse_count),
                        tags.get("roof:shape"),
                    )
                )
            elif family == "water_area":
                self.out["water_areas"].append(WaterArea(source, value, shape))
            else:
                self.out["areas"].append(Area(source, category, value, shape, surface))
            if item.kind == "relation":
                self.claim(item.id, family, category)

    def claim(self, relation_id: int, family: str, category: str) -> None:
        for member in self.extract.relations[relation_id].members:
            if member.kind == "way" and member.role != "inner":
                self.drawn.setdefault(id_key(member.ref), set()).add((family, category))

    def line(self, item: _Item, source: Source, family: str, value: str, what: str) -> None:
        runs, missing, length = self.stretches(item)
        if missing:
            reason = f"{missing} node position(s) are missing; {len(runs)} stretch(es) kept"
            self.skip(item, what, reason, missing=missing, length_m=length)
        elif not runs:
            self.skip(item, what, "fewer than two points")
        for run in runs:
            if family == "road":
                self.out["roads"].append(
                    Road(
                        source,
                        value,
                        run,
                        self.read(source, "width", parse_length_m),
                        self.read(source, "lanes", parse_lanes),
                        source.tags.get("surface"),
                    )
                )
            elif family == "water_line":
                width = self.read(source, "width", parse_length_m)
                self.out["water_lines"].append(WaterLine(source, value, run, width))
            elif family == "barrier":
                self.out["barriers"].append(
                    Barrier(
                        source,
                        _BARRIERS[value],
                        value,
                        run,
                        self.read(source, "height", parse_length_m),
                        self.read(source, "width", parse_length_m),
                    )
                )
            else:
                self.out["tree_rows"].append(TreeRow(source, run))


# ---------------------------------------------------------------------- selection


def _on_road(extract: OsmExtract, nodes: Sequence[OsmNode]) -> set[bytes]:
    """Which of ``nodes`` are part of a ``highway`` way."""
    wanted = {id_key(node.id) for node in nodes}
    found: set[bytes] = set()
    if wanted:
        for way in extract.ways.values():
            if "highway" in way.tags:
                found.update(wanted.intersection(map(id_key, way.node_ids)))
    return found


def _segment_touches(a: Point, b: Point, box: tuple[float, float, float, float]) -> bool:
    """Liang-Barsky: whether any part of the segment is in the box."""
    low, high = 0.0, 1.0
    for axis in (0, 1):
        start, step = a[axis], b[axis] - a[axis]
        near, far = box[axis], box[axis + 2]
        if step == 0.0:
            if not near <= start <= far:
                return False
            continue
        first, second = sorted(((near - start) / step, (far - start) / step))
        low, high = max(low, first), min(high, second)
    return low <= high


def _touches(feature: object, box: tuple[float, float, float, float]) -> bool:
    if isinstance(feature, Tree | Standing):
        return _segment_touches(feature.position, feature.position, box)
    if isinstance(feature, Road | WaterLine | TreeRow | Barrier):
        return any(
            _segment_touches(a, b, box)
            for a, b in zip(feature.line, feature.line[1:], strict=False)
        )
    assert isinstance(feature, Building | Area | WaterArea)  # noqa: S101
    for polygon in feature.polygons:
        rings = (polygon.outer, *polygon.holes)
        if any(
            _segment_touches(a, b, box)
            for ring in rings
            for a, b in zip(ring, (*ring[1:], ring[0]), strict=True)
        ):
            return True
        # No edge in the box: it is wholly inside or wholly outside the polygon.
        if point_in_ring(box[:2], polygon.outer) and not any(
            point_in_ring(box[:2], hole) for hole in polygon.holes
        ):
            return True
    return False


def features_from_extract(
    extract: OsmExtract,
    frame: LocalFrame,
    *,
    select_m: tuple[float, float, float, float] | None = None,
) -> Features:
    """The features of ``extract`` in the metres of ``frame``.

    Args:
        extract: a read extract.
        frame: the scene's local frame; x east and y north of its origin, in metres.
        select_m: ``(min_x, min_y, max_x, max_y)``; only features that touch this rectangle
            are returned, whole and unaltered.

    Raises:
        OsmLimitError: a feature lies beyond :data:`MAX_DISTANCE_M` from the origin, or the
            areas are beyond the limits of :mod:`orss.osm.limits`.
    """
    builder = _Builder(extract, frame)
    if select_m is not None:
        min_x, min_y, max_x, max_y = select_m
        if not (min_x <= max_x and min_y <= max_y):
            raise InvalidGeoValueError("select_m", "must be (min_x, min_y, max_x, max_y)")
    items = _collect(extract)
    points: list[tuple[OsmNode, tuple[str, str] | None]] = []  # None: a tree
    for node in sorted(extract.nodes.values(), key=lambda n: n.id):
        if node.tags.get("natural") == "tree":
            points.append((node, None))
        elif node.tags and (stands := _standing(node.tags)) is not None:
            points.append((node, stands))
    builder.project(items, [node for node, _ in points])
    # Relations first, so that a way drawn through one is not drawn again.
    for item in sorted(items, key=lambda i: i.kind != "relation"):
        builder.build(item)
    on_road = _on_road(extract, [node for node, what in points if what is not None])
    for offset, (node, what) in enumerate(points):
        at = builder.first_node + offset
        source = builder.source("node", node.id, node.tags)
        position = (builder.x[at], builder.y[at])
        height = builder.read(source, "height", parse_length_m)
        if what is None:
            crown = builder.read(source, "diameter_crown", parse_length_m)
            builder.out["trees"].append(Tree(source, position, height, crown))
        else:
            on_line = id_key(node.id) in on_road
            builder.out["standing"].append(Standing(source, *what, position, height, on_line))

    def order(feature: object) -> tuple[bool, int]:
        source: Source = feature.source  # type: ignore[attr-defined]
        return source.kind == "relation", source.id

    result: dict[str, tuple[object, ...]] = {}
    for key, found in builder.out.items():
        chosen = found if select_m is None else [f for f in found if _touches(f, select_m)]
        result[key] = tuple(sorted(chosen, key=order))
    return Features(
        **result,  # type: ignore[arg-type]
        skipped=tuple(sorted(builder.skipped, key=lambda s: (s.kind == "relation", s.id))),
        unreadable=tuple(
            Unreadable(key, builder.unread_count[key], tuple(examples))
            for key, examples in sorted(builder.unreadable.items())
        ),
        role_disagreements=tuple(sorted(builder.roles)),
        origin_latitude_deg=frame.origin_latitude_deg,
        origin_longitude_deg=frame.origin_longitude_deg,
        timestamp=extract.timestamp,
        attribution=extract.attribution,
        licence=extract.licence,
        licence_url=extract.licence_url,
    )
