"""Buildings, roads, areas, water, trees, barriers and standing things of an extract, in the metres
of a local frame.

:func:`features_from_extract` reads only what tags state. A value that is absent or cannot be
read is ``None``; defaults belong to the scene builder. Nothing is clipped or closed by guess:
a shape that is incomplete or wrong is left out and named in :attr:`Features.skipped`.
"""

from __future__ import annotations

import itertools
import math
import struct
from collections import ChainMap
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
    "Note",
    "Point",
    "Polygon",
    "Road",
    "Skipped",
    "Source",
    "Standing",
    "Tree",
    "TreeRow",
    "Unreadable",
    "Unused",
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
_SAND = frozenset(("sand", "beach"))
# highway, building and building:part values for things that are not there (or not yet).
_NOT_THERE = frozenset(
    (
        "proposed",
        "planned",
        "construction",
        "razed",
        "demolished",
        "dismantled",
        "abandoned",
        "disused",
    )
)
_HIGHWAY_PLACES = frozenset(("services", "rest_area", "platform"))  # areas when closed
# An element with one of these tags that became no feature is counted, under the first it has.
_PHYSICAL_KEYS = (
    "building",
    "building:part",
    "highway",
    "railway",
    "aeroway",
    "landuse",
    "natural",
    "landcover",
    "leisure",
    "amenity",
    "man_made",
    "power",
    "barrier",
    "waterway",
    "area:highway",
    "playground",
    "tourism",
    "historic",
    "surface",
)
# Tags of an outer way that change what is built; a disagreement about one is reported.
_SHAPING_KEYS = frozenset(
    (
        *_PHYSICAL_KEYS,
        "height",
        "min_height",
        "building:levels",
        "building:min_level",
        "roof:shape",
        "layer",
        "location",
        "parking",
        "tunnel",
        "bridge",
        "covered",
        "water",
        "width",
    )
)
_MAX_HEIGHT_M = 1000.0
"""Tallest building, mast or tower."""
_MAX_TREE_HEIGHT_M = 150.0
_MAX_CROWN_M = 80.0
_MAX_ROAD_WIDTH_M = 200.0
_MAX_BARRIER_M = 50.0
_MAX_WATER_WIDTH_M = 10_000.0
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
    index: int | None = None
    """Which outer ring of a multipolygon this is, when its outer rings differ and each makes a
    feature of its own; else ``None``. ``(kind, id, index)`` is unique among one category."""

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
    parking: str | None = None
    """``multi-storey`` or ``rooftop``: parking that is not on the ground."""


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
    """Values of one tag that could not be read, one for each element, with a few examples as
    (kind, id, value)."""

    key: str
    count: int
    examples: tuple[tuple[str, int, str], ...]


@dataclass(frozen=True, slots=True)
class Note:
    """Something that was built otherwise than the file says it, or a value that contradicts
    another."""

    kind: str
    id: int
    text: str

    def __str__(self) -> str:
        return f"{self.kind} {self.id}: {self.text}"


@dataclass(frozen=True, slots=True)
class Unused:
    """Elements with a tag for something physical that became no feature, with the first."""

    tag: str
    count: int
    kind: str
    id: int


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
    notes: tuple[Note, ...]
    unused: tuple[Unused, ...]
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
        lines += [str(n) for n in self.notes]
        lines += [
            f"{u.count} element(s) with {u.tag[:80]!r} not used (first: {u.kind} {u.id})"
            for u in self.unused
        ]
        if self.role_disagreements:
            lines.append(
                f"{len(self.role_disagreements)} multipolygon(s) have roles that contradict "
                f"the geometry, which was used (first: relation {self.role_disagreements[0]})"
            )
        for found in self.unreadable:
            examples = ", ".join(f"{k} {i}: {v[:40]!r}" for k, i, v in found.examples)
            lines.append(f"{found.count} value(s) of {found.key} not read ({examples})")
        return tuple(lines)


# ---------------------------------------------------------------------- what a thing is


def _set(tags: Mapping[str, str], key: str) -> str | None:
    value = tags.get(key)
    return None if value in (None, "", "no") else value


def _classify(tags: Mapping[str, str], *, closed: bool, relation: bool = False) -> list[_Class]:
    """What the tags say an element is, as ``(family, category, value)``, ground before what
    lies on it. ``closed`` is true for a closed way and a multipolygon (``relation``)."""
    found: list[_Class] = []
    building, part = _set(tags, "building"), _set(tags, "building:part")
    if building and building not in _NOT_THERE:
        found.append(("building", "building", building))
    elif part and part not in _NOT_THERE:  # both on one element are one solid
        found.append(("building", "part", part))
    highway = _set(tags, "highway")
    if highway and highway not in _NOT_THERE and highway != "elevator":
        paved = relation or tags.get("area") == "yes" or tags.get("place") == "square"
        if closed and (paved or highway in _HIGHWAY_PLACES):
            found.append(("area", "paved", highway))
        elif highway not in _HIGHWAY_PLACES:  # a closed highway, a roundabout say, is a line
            found.append(("road", "road", highway))
    elif not highway and tags.get("place") == "square" and closed:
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
    elif leisure == "swimming_pool":
        found.append(("water_area", "water", leisure))
    elif waterway in ("riverbank", "dock") or (
        waterway == "canal" and closed and tags.get("area") == "yes"
    ):
        found.append(("water_area", "water", waterway))
    elif waterway in _WATERWAYS:
        found.append(("water_line", "water", waterway))
    found.extend(_ground(natural, landuse, tags.get("landcover", "")))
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


def _ground(natural: str, landuse: str, landcover: str) -> list[_Class]:
    """Kinds of ground: what ``landuse`` says first, then ``natural``, then ``landcover``."""
    found: dict[str, str] = {}  # category to value, in order
    if landuse in _GRASS:
        found["grass"] = landuse
    elif landuse == "forest":
        found["wood"] = landuse
    elif landuse not in ("", "no", "reservoir", "basin"):
        found["land_use"] = landuse
    if natural == "grassland":
        found.setdefault("grass", natural)
    elif natural in _WOOD:
        found.setdefault("wood", natural)
    elif natural in _SAND:
        found["sand"] = natural
    elif natural == "wetland":
        found["wetland"] = natural
    if landcover == "grass":
        found.setdefault("grass", landcover)
    elif landcover == "trees":
        found.setdefault("wood", landcover)
    elif landcover not in ("", "no"):
        found.setdefault("land_use", landcover)
    return [("area", category, value) for category, value in found.items()]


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
    way_id: int = 0
    start: int = 0
    """Where its known positions start in the projected arrays."""


@dataclass(slots=True)
class _Item:
    kind: str
    id: int
    tags: Mapping[str, str]
    classes: list[_Class]
    """Empty for a multipolygon whose tags are on its outer ways."""
    paths: list[_Path]
    missing_members: int = 0
    what: str = ""


def _way_path(extract: OsmExtract, way: OsmWay, role: str = "") -> _Path:
    return _Path(extract.way_positions(way.id), way.node_ids, role, way.id)


def _closed(path: _Path) -> bool:
    if path.node_ids:
        return len(path.node_ids) > 2 and path.node_ids[0] == path.node_ids[-1]
    points = path.positions
    return len(points) > 2 and points[0] is not None and points[0] == points[-1]


@dataclass(frozen=True, slots=True)
class _Shape:
    """One feature a multipolygon makes."""

    polygons: tuple[Polygon, ...]
    classes: Sequence[_Class]
    tags: Mapping[str, str]
    index: int | None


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


def _name_of(classes: Sequence[_Class]) -> str:
    family, category, value = classes[0]
    return f"building={value}" if family == "building" else f"{category}={value}"


def _surfaces(tags: Mapping[str, str], *, relation: bool = False) -> list[_Class]:
    """The classes that an outline can have: neither lines nor barriers."""
    found = _classify(tags, closed=True, relation=relation)
    return [c for c in found if c[0] not in _LINES]


def _of_the_area(tags: Mapping[str, str]) -> Mapping[str, str]:
    """The tags of an outer way that are about the area: not those of a barrier along it."""
    if tags.get("barrier") not in _BARRIERS:
        return tags
    return {k: v for k, v in tags.items() if k not in ("barrier", "height", "width")}


def _multipolygon(extract: OsmExtract, relation: OsmRelation, count: _Count) -> _Item | None:
    classes = _surfaces(relation.tags, relation=True)
    candidates = classes
    if not classes:  # old style: the tags are on the outer ways
        candidates = [
            found
            for member in relation.members
            if member.kind == "way" and member.role != "inner"
            if (way := extract.ways.get(member.ref)) is not None
            for found in _surfaces(way.tags)
        ]
    if not candidates:
        return None
    paths: list[_Path] = []
    missing = 0
    for member in relation.members:
        if member.kind != "way":
            continue
        positions = extract.member_positions(member)
        held = extract.ways.get(member.ref)
        node_ids = held.node_ids if held is not None else ()
        missing += not positions or None in positions
        paths.append(count.add(_Path(positions, node_ids, member.role, member.ref)))
    what = _name_of(candidates)
    return _Item("relation", relation.id, relation.tags, classes, paths, missing, what)


def _collect(extract: OsmExtract) -> list[_Item]:
    """The elements that may be features."""
    relations = []
    count = _Count()
    for relation in sorted(extract.relations.values(), key=lambda r: r.id):
        if relation.tags.get("type") != "multipolygon":
            continue
        if (item := _multipolygon(extract, relation, count)) is not None:
            relations.append(item)
    ways = []
    for way in sorted(extract.ways.values(), key=lambda w: w.id):
        if not way.tags:
            continue
        path = _way_path(extract, way)
        classes = _classify(way.tags, closed=_closed(path))
        if classes:
            item = _Item("way", way.id, way.tags, classes, [count.add(path)])
            item.what = _name_of(classes)
            ways.append(item)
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
        self.unreadable: dict[tuple[str, str, int], str] = {}  # (key, kind, id): value
        self.notes: dict[Note, None] = {}  # in order, each once
        self.roles: set[int] = set()
        self.used: set[tuple[str, int]] = set()
        self.boxes: dict[tuple[str, int], tuple[float, float, float, float]] = {}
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

    def project(
        self, items: Sequence[_Item], nodes: Sequence[OsmNode]
    ) -> tuple[list[_Item], list[bool]]:
        """All positions in one call. Returns the items, and whether each node is kept: those
        further than :data:`MAX_DISTANCE_M` from the origin are left out and named, and only if
        nothing is nearer is the extract refused."""
        latitudes: list[float] = []
        longitudes: list[float] = []
        spans: list[tuple[int, int]] = []
        for item in items:
            start = len(latitudes)
            for path in item.paths:
                path.start = len(latitudes)
                for point in path.positions:
                    if point is not None:
                        latitudes.append(point.lat_deg)
                        longitudes.append(point.lon_deg)
            spans.append((start, len(latitudes)))
        self.first_node = len(latitudes)
        for node in nodes:
            spans.append((len(latitudes), len(latitudes) + 1))
            latitudes.append(node.lat_deg)
            longitudes.append(node.lon_deg)
        if not latitudes:
            return list(items), []
        x, y, distance = self._to_local(np.array(latitudes), np.array(longitudes))
        self.x, self.y = x.tolist(), y.tolist()
        far = ~(distance <= MAX_DISTANCE_M)
        names = [(i.kind, i.id, i.what) for i in items]
        names += [("node", n.id, "point") for n in nodes]
        kept: list[bool] = []
        placed = 0
        first_far = ""
        for (kind, element_id, what), (start, stop) in zip(names, spans, strict=True):
            beyond = bool(far[start:stop].any())
            kept.append(not beyond)
            if start == stop:
                continue
            if beyond:
                km = float(distance[start:stop].max()) / 1000.0
                first_far = first_far or f"{kind} {element_id}: {km:.0f} km"
                reason = f"lies more than {MAX_DISTANCE_M / 1000:.0f} km from the origin"
                name = items[len(kept) - 1].tags.get("name") if len(kept) <= len(items) else None
                self.skipped.append(Skipped(kind, element_id, what, name, reason))
                self.boxes[kind, element_id] = (math.inf, math.inf, -math.inf, -math.inf)
            else:
                placed += 1
                xs, ys = self.x[start:stop], self.y[start:stop]
                self.boxes[kind, element_id] = (min(xs), min(ys), max(xs), max(ys))
        if first_far and not placed:
            raise _too_far(first_far)
        nodes_kept = kept[len(items) :]
        return [item for item, ok in zip(items, kept, strict=False) if ok], nodes_kept

    def _to_local(
        self, latitude: np.ndarray, longitude: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Metres east and north, and the distance. What is more than a degree of arc away is
        not projected (the projection may not reach it): its distance is along a sphere."""
        lat0 = math.radians(self.frame.origin_latitude_deg)
        lat = np.radians(latitude)
        dlon = np.radians(longitude - self.frame.origin_longitude_deg)
        cosine = math.sin(lat0) * np.sin(lat) + math.cos(lat0) * np.cos(lat) * np.cos(dlon)
        arc = np.arccos(np.clip(cosine, -1.0, 1.0))
        near = arc <= math.radians(1.0)
        try:
            x, y = self.frame.to_local(
                np.where(near, latitude, self.frame.origin_latitude_deg),
                np.where(near, longitude, self.frame.origin_longitude_deg),
            )
        except OutsideProjectionError:  # the origin itself cannot be projected from
            raise _too_far("some are a large part of the Earth away") from None
        x, y = np.ravel(x), np.ravel(y)
        return x, y, np.where(near, np.hypot(x, y), arc * 6_371_000.0)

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
            self.unreadable[key, source.kind, source.id] = value
        return found

    def length(
        self, source: Source, key: str, max_m: float, *, allow_zero: bool = False
    ) -> float | None:
        return self.read(
            source, key, lambda v: parse_length_m(v, max_m=max_m, allow_zero=allow_zero)
        )

    def note(self, kind: str, element_id: int, text: str) -> None:
        self.notes[Note(kind, element_id, text)] = None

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
        self.used.add((item.kind, item.id))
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
            if missing == len(path.positions):
                reason = f"no node position is given (a 'center' extract?); {_COMPLETE}"
                self.skip(item, what, reason, missing=missing)
                return None
            if missing:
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
            polygons, wrong, repairs = assemble(paths, position, self.budget)
        except RingError as exc:
            self.skip(item, what, str(exc), length_m=length)
            return None
        for repair in repairs:
            self.note(item.kind, item.id, repair)
        if wrong and item.kind == "relation":
            self.roles.add(item.id)
        return tuple(polygons)

    def outer_ways(self, item: _Item, shape: tuple[Polygon, ...]) -> list[list[OsmWay]]:
        """For each polygon, the member ways that run along its outer ring, whatever their
        roles say."""
        edges = {
            frozenset(pair): number
            for number, polygon in enumerate(shape)
            for pair in zip(polygon.outer, (*polygon.outer[1:], polygon.outer[0]), strict=True)
        }
        found: list[dict[int, OsmWay]] = [{} for _ in shape]
        for path in item.paths:
            way = self.extract.ways.get(path.way_id)
            if way is None:
                continue
            points = [p for p in self.points(path) if p is not None]
            for pair in itertools.pairwise(points):
                if (number := edges.get(frozenset(pair))) is not None:
                    found[number][way.id] = way
        return [list(ways.values()) for ways in found]

    def from_outer_ways(self, item: _Item, shape: tuple[Polygon, ...]) -> list[_Shape]:
        """What a multipolygon makes. The tags of an outer way belong to the polygon whose
        outer ring it is on. One shape of all polygons if they are and say the same; else one
        for each."""
        rings = self.outer_ways(item, shape)
        said = [[_surfaces(way.tags) for way in ways] for ways in rings]
        agreed: list[_Class] = item.classes  # empty: the old style, the ways say what it is
        if not agreed:
            all_said = [c for ring in said for c in ring if c]
            if not all_said:
                return []
            if all(c == all_said[0] for c in all_said):
                agreed = all_said[0]
        parts: list[tuple[int, list[_Class], list[OsmWay]]] = []
        for number, (ways, classes) in enumerate(zip(rings, said, strict=True)):
            own = item.classes
            if not own:
                here = [c for c in classes if c]
                if any(c != here[0] for c in here[1:]):
                    text = "outer ways of one ring say different things; that ring is not built"
                    self.note("relation", item.id, text)
                    continue
                own = here[0] if here else agreed
                if not own:
                    text = "an outer ring says nothing and the others differ; it is not built"
                    self.note("relation", item.id, text)
                    continue
            parts.append((number, own, self.same_things(own, ways)))
        extras = [self.extra_tags(item, same) for _, _, same in parts]
        kinds = [
            (own, {k: v for k, v in extra.items() if k in _SHAPING_KEYS})
            for (_, own, _), extra in zip(parts, extras, strict=True)
        ]
        if len(parts) == len(shape) and all(kind == kinds[0] for kind in kinds):
            every = {way.id: way for _, _, same in parts for way in same}
            extra = self.extra_tags(item, list(every.values()))
            return [_Shape(shape, parts[0][1], ChainMap(extra, dict(item.tags)), None)]
        for (_, _, same), extra in zip(parts, extras, strict=True):
            self.note_differences(item, same, extra)
        return [
            _Shape((shape[number],), own, ChainMap(extra, dict(item.tags)), number)
            if len(shape) > 1
            else _Shape(shape, own, ChainMap(extra, dict(item.tags)), None)
            for (number, own, _), extra in zip(parts, extras, strict=True)
        ]

    def same_things(self, own: Sequence[_Class], ways: Sequence[OsmWay]) -> list[OsmWay]:
        """The ways that say they are ``own``, or nothing. What they share with it is not
        drawn again."""
        same: list[OsmWay] = []
        for way in ways:
            theirs = _surfaces(way.tags)
            shared = [
                (family, category)
                for family, category, value in own
                if any(
                    (f, c) == (family, category)
                    and (v == value or (family == "building" and "yes" in (v, value)))
                    for f, c, v in theirs
                )
            ]
            if shared:
                self.drawn.setdefault(id_key(way.id), set()).update(shared)
                self.used.add(("way", way.id))
            if shared or not theirs:
                same.append(way)
        return same

    def extra_tags(self, item: _Item, ways: Sequence[OsmWay]) -> dict[str, str]:
        """What ``ways`` say, all alike, that the relation does not. Notes what they
        contradict."""
        said: dict[str, dict[str, None]] = {}  # of each key, the values in order
        for way in ways:
            for key, value in _of_the_area(way.tags).items():
                if key != "type":
                    said.setdefault(key, {})[value] = None
        extra: dict[str, str] = {}
        for key, found in said.items():
            values = list(found)
            if key in item.tags:
                if key in _SHAPING_KEYS and values != [item.tags[key]]:
                    text = f"an outer way says {key}={values[0][:40]!r}; the relation's is used"
                    self.note("relation", item.id, text)
            elif len(values) == 1:
                extra[key] = values[0]
        return extra

    def note_differences(
        self, item: _Item, ways: Sequence[OsmWay], extra: Mapping[str, str]
    ) -> None:
        """Keys that the ways of one ring do not agree on, which are therefore not used."""
        for key in _SHAPING_KEYS.difference(extra, item.tags):
            if len({t[key] for way in ways if key in (t := _of_the_area(way.tags))}) > 1:
                self.note("relation", item.id, f"outer ways differ in {key}, which is not used")

    def build(self, item: _Item) -> None:
        if item.kind == "relation":
            shape = self.polygons(item, item.what)
            if shape is None:
                return
            made = self.from_outer_ways(item, shape)
            if made and any(m.kind == "relation" for m in self.extract.relations[item.id].members):
                text = "member relations are not read: the area they cover is built as the rest"
                self.note("relation", item.id, text)
            for part in made:
                self.used.add((item.kind, item.id))
                source = self.source(item.kind, item.id, part.tags)
                source = replace(source, index=part.index)
                for family, category, value in part.classes:
                    self.area(source, family, category, value, part.polygons)
            return
        source = self.source(item.kind, item.id, item.tags)
        way_shape: tuple[Polygon, ...] | None = None
        shape_tried = False
        for family, category, value in item.classes:
            if (family, category) in self.drawn.get(id_key(item.id), ()):
                continue  # this way is the outline of a multipolygon that says the same
            what = f"building={value}" if family == "building" else f"{category}={value}"
            if family in _LINES:
                self.line(item, source, family, value, what)
                continue
            if not shape_tried:
                way_shape, shape_tried = self.polygons(item, what), True
            if way_shape is None:
                continue
            self.used.add((item.kind, item.id))
            self.area(source, family, category, value, way_shape)

    def area(
        self,
        source: Source,
        family: str,
        category: str,
        value: str,
        shape: tuple[Polygon, ...],
    ) -> None:
        if family == "building":
            self.building(source, value, category == "part", shape)
        elif family == "water_area":
            self.out["water_areas"].append(WaterArea(source, value, shape))
        else:
            parking = source.tags.get("parking")
            if category != "parking" or parking not in ("multi-storey", "rooftop"):
                parking = None
            surface = source.tags.get("surface")
            self.out["areas"].append(Area(source, category, value, shape, surface, parking))

    def building(self, source: Source, value: str, part: bool, shape: tuple[Polygon, ...]) -> None:
        height = self.length(source, "height", _MAX_HEIGHT_M)
        floor = self.length(source, "min_height", _MAX_HEIGHT_M, allow_zero=True)
        if height is not None and floor is not None and floor >= height:
            text = f"min_height ({floor:g} m) is not below height ({height:g} m)"
            self.note(source.kind, source.id, text)
        self.out["buildings"].append(
            Building(
                source,
                value,
                part,
                shape,
                height,
                floor,
                self.read(source, "building:levels", parse_count),
                self.read(source, "building:min_level", lambda v: parse_count(v, allow_zero=True)),
                source.tags.get("roof:shape"),
            )
        )

    def line(self, item: _Item, source: Source, family: str, value: str, what: str) -> None:
        runs, missing, length = self.stretches(item)
        points = sum(len(run) for run in runs)
        runs = [run for run in runs if any(p != run[0] for p in run)]
        if missing:
            reason = f"{missing} node position(s) are missing; {len(runs)} stretch(es) kept"
            self.skip(item, what, reason, missing=missing, length_m=length)
        elif not runs:
            self.skip(item, what, "the line has no length" if points else "fewer than two points")
        for run in runs:
            self.used.add((item.kind, item.id))
            if family == "road":
                self.out["roads"].append(
                    Road(
                        source,
                        value,
                        run,
                        self.length(source, "width", _MAX_ROAD_WIDTH_M),
                        self.read(source, "lanes", parse_lanes),
                        source.tags.get("surface"),
                    )
                )
            elif family == "water_line":
                width = self.length(source, "width", _MAX_WATER_WIDTH_M)
                self.out["water_lines"].append(WaterLine(source, value, run, width))
            elif family == "barrier":
                self.out["barriers"].append(
                    Barrier(
                        source,
                        _BARRIERS[value],
                        value,
                        run,
                        self.length(source, "height", _MAX_BARRIER_M),
                        self.length(source, "width", _MAX_BARRIER_M),
                    )
                )
            else:
                self.out["tree_rows"].append(TreeRow(source, run))

    def unused(self) -> dict[tuple[str, str], list[int]]:
        """``(tag, kind)`` of the elements with a physical tag that became no feature."""
        found: dict[tuple[str, str], list[int]] = {}
        elements: tuple[tuple[str, Mapping[int, OsmNode | OsmWay | OsmRelation]], ...] = (
            ("node", self.extract.nodes),
            ("way", self.extract.ways),
            ("relation", self.extract.relations),
        )
        for kind, held in elements:
            for element_id in sorted(held):
                tags = held[element_id].tags
                if not tags or (kind, element_id) in self.used:
                    continue
                for key in _PHYSICAL_KEYS:
                    if value := _set(tags, key):
                        found.setdefault((f"{key}={value}", kind), []).append(element_id)
                        break
        return found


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


def _overlaps(
    one: tuple[float, float, float, float] | None, box: tuple[float, float, float, float]
) -> bool:
    """Whether the bounding box of an element reaches ``box``; unknown places count."""
    if one is None:
        return True
    return one[0] <= box[2] and one[2] >= box[0] and one[1] <= box[3] and one[3] >= box[1]


def features_from_extract(
    extract: OsmExtract,
    frame: LocalFrame,
    *,
    select_m: tuple[float, float, float, float] | None = None,
    max_area_edges: int | None = None,
) -> Features:
    """The features of ``extract`` in the metres of ``frame``.

    Args:
        extract: a read extract.
        frame: the scene's local frame; x east and y north of its origin, in metres.
        select_m: ``(min_x, min_y, max_x, max_y)``; only features that touch this rectangle
            are returned, whole and unaltered, and what is reported is what lies near it.
        max_area_edges: edges all the areas together may have; default
            :data:`orss.osm.limits.MAX_AREA_EDGES`.

    Raises:
        OsmLimitError: every feature lies beyond :data:`MAX_DISTANCE_M` from the origin, or the
            areas are beyond the limits of :mod:`orss.osm.limits`.
    """
    builder = _Builder(extract, frame)
    if max_area_edges is not None:
        builder.budget = WorkBudget(limits.MAX_SEGMENT_TESTS, max_area_edges)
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
    items, kept = builder.project(items, [node for node, _ in points])
    # Relations first, so that a way drawn through one is not drawn again.
    for item in sorted(items, key=lambda i: i.kind != "relation"):
        builder.build(item)
    on_road = _on_road(extract, [node for node, what in points if what is not None])
    for offset, ((node, what), near) in enumerate(zip(points, kept, strict=True)):
        builder.used.add(("node", node.id))
        if not near:
            continue
        at = builder.first_node + offset
        source = builder.source("node", node.id, node.tags)
        position = (builder.x[at], builder.y[at])
        if what is None:
            height = builder.length(source, "height", _MAX_TREE_HEIGHT_M)
            crown = builder.length(source, "diameter_crown", _MAX_CROWN_M)
            builder.out["trees"].append(Tree(source, position, height, crown))
        else:
            height = builder.length(source, "height", _MAX_HEIGHT_M)
            on_line = id_key(node.id) in on_road
            builder.out["standing"].append(Standing(source, *what, position, height, on_line))

    def order(feature: object) -> tuple[bool, int, int]:
        source: Source = feature.source  # type: ignore[attr-defined]
        return source.kind == "relation", source.id, source.index or 0

    result: dict[str, tuple[object, ...]] = {}
    for key, found in builder.out.items():
        chosen = found if select_m is None else [f for f in found if _touches(f, select_m)]
        result[key] = tuple(sorted(chosen, key=order))
    return _result(builder, result, select_m)


def _box_of(builder: _Builder, kind: str, element_id: int) -> tuple[float, ...] | None:
    if (found := builder.boxes.get((kind, element_id))) is not None:
        return found
    if kind == "node":
        node = builder.extract.nodes[element_id]
        lat, lon = node.lat_deg, node.lon_deg
        positions = [LatLon(lat, lon)]
    elif kind == "way":
        positions = [p for p in builder.extract.way_positions(element_id) if p is not None]
    else:
        positions = []
    if not positions:
        return None
    x, y, _ = builder._to_local(
        np.array([p.lat_deg for p in positions]), np.array([p.lon_deg for p in positions])
    )
    return (float(x.min()), float(y.min()), float(x.max()), float(y.max()))


def _result(
    builder: _Builder,
    result: Mapping[str, tuple[object, ...]],
    select_m: tuple[float, float, float, float] | None,
) -> Features:
    def chosen(kind: str, element_id: int) -> bool:
        if select_m is None:
            return True
        box = _box_of(builder, kind, element_id)
        return _overlaps(None if box is None else (box[0], box[1], box[2], box[3]), select_m)

    unreadable: dict[str, list[tuple[str, int, str]]] = {}
    for (key, kind, element_id), value in builder.unreadable.items():
        if chosen(kind, element_id):
            unreadable.setdefault(key, []).append((kind, element_id, value))
    unused = []
    for (tag, kind), ids in sorted(builder.unused().items()):
        if here := [i for i in ids if chosen(kind, i)]:
            unused.append(Unused(tag, len(here), kind, here[0]))
    skipped = (s for s in builder.skipped if chosen(s.kind, s.id))
    extract = builder.extract
    return Features(
        **result,  # type: ignore[arg-type]
        skipped=tuple(sorted(skipped, key=lambda s: (s.kind == "relation", s.id))),
        unreadable=tuple(
            Unreadable(key, len(found), tuple(found[:_EXAMPLES]))
            for key, found in sorted(unreadable.items())
        ),
        notes=tuple(n for n in builder.notes if chosen(n.kind, n.id)),
        unused=tuple(unused),
        role_disagreements=tuple(sorted(i for i in builder.roles if chosen("relation", i))),
        origin_latitude_deg=builder.frame.origin_latitude_deg,
        origin_longitude_deg=builder.frame.origin_longitude_deg,
        timestamp=extract.timestamp,
        attribution=extract.attribution,
        licence=extract.licence,
        licence_url=extract.licence_url,
    )
