"""Collects elements from either parser, checks them and builds the :class:`OsmExtract`."""

from __future__ import annotations

import math
from collections.abc import Callable, Container, Mapping
from dataclasses import replace
from datetime import UTC, datetime

from orss.errors import OsmFormatError, OsmLimitError
from orss.osm import limits
from orss.osm._maps import NO_TAGS, IdMap, Tags, id_key
from orss.osm.model import (
    GeoBounds,
    LatLon,
    MemberKind,
    OsmExtract,
    OsmMember,
    OsmNode,
    OsmRelation,
    OsmWay,
)

__all__ = ["MEMBER_KINDS", "Builder", "MemberData", "short"]

MEMBER_KINDS: dict[str, MemberKind] = {"node": "node", "way": "way", "relation": "relation"}
_MIN_ID, _MAX_ID = -(2**63), 2**63 - 1
_SAME_POSITION_DEG = 5e-8
"""Half the 1e-7 degree resolution of OSM: two writings of one position differ by less."""

type MemberData = tuple[MemberKind, int, str, tuple[LatLon | None, ...]]


def _close(a: LatLon, b: LatLon) -> bool:
    lon = abs(a.lon_deg - b.lon_deg)
    lon = min(lon, 360.0 - lon)  # +180 and -180 are one meridian
    return max(abs(a.lat_deg - b.lat_deg), lon) <= _SAME_POSITION_DEG


def short(value: object) -> str:
    """``value`` for an error message: quoted, escaped and cut."""
    text = repr(value[:81] if isinstance(value, str | bytes) else value)
    return text if len(text) <= 80 else text[:79] + "\u2026"


class Builder:
    """``where`` names the current place in the file; the parser sets it."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.where: Callable[[], str] = lambda: ""
        self.bounds: list[GeoBounds] = []
        self.timestamp: datetime | None = None
        self.generator: str | None = None
        self.notices: list[str] = []
        # Every dictionary keyed by an id uses its bytes: see orss.osm._maps.
        self._nodes: dict[bytes, OsmNode] = {}
        self._ways: dict[bytes, OsmWay] = {}
        self._relations: dict[bytes, OsmRelation] = {}
        self._deleted: dict[MemberKind, set[bytes]] = {k: set() for k in MEMBER_KINDS.values()}
        self._stubs: dict[MemberKind, dict[bytes, Mapping[str, str]]] = {
            k: {} for k in MEMBER_KINDS.values()
        }
        self._geometry: dict[bytes, tuple[int, LatLon]] = {}
        self._versions: dict[MemberKind, dict[bytes, int]] = {k: {} for k in MEMBER_KINDS.values()}
        self._merged = 0
        self._elements = 0
        self._references = 0
        self._tags = 0
        self._strings: dict[str, str] = {}
        self._characters = 0

    # ---------------------------------------------------------------- errors

    def fail(self, problem: str) -> OsmFormatError:
        return OsmFormatError(f"{self.name}: {self.where()}: {problem}")

    def over(self, what: str, name: str, bound: int) -> OsmLimitError:
        return OsmLimitError(
            f"{self.name}: {self.where()}: more than {bound} {what} (orss.osm.limits.{name}); "
            "cut the area into smaller files"
        )

    # ---------------------------------------------------------------- values

    def element_id(self, value: int) -> int:
        if not _MIN_ID <= value <= _MAX_ID:
            raise self.fail(f"id {short(value)} does not fit a signed 64-bit integer")
        return value

    def position(self, lat: float, lon: float) -> LatLon:
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise self.fail(f"coordinate ({lat}, {lon}) is not finite")
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise self.fail(
                f"coordinate ({lat}, {lon}) is out of range: latitude -90 to 90, "
                "longitude -180 to 180 degrees"
            )
        return LatLon(lat, lon)

    def text(self, value: str) -> str:
        if len(value) > limits.MAX_TEXT_CHARS:
            raise self.over("characters in one text", "MAX_TEXT_CHARS", limits.MAX_TEXT_CHARS)
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise self.fail(f"text {short(value)} is not valid Unicode") from None
        held = self._strings.get(value)
        if held is None:
            self._characters += len(value)
            if self._characters > limits.MAX_TOTAL_TEXT_CHARS:
                bound = limits.MAX_TOTAL_TEXT_CHARS
                raise self.over("characters of distinct text", "MAX_TOTAL_TEXT_CHARS", bound)
            held = self._strings[value] = value
        return held

    def tag(self, tags: dict[str, str], key: str, value: str) -> None:
        """Add one tag to the element being read."""
        if key in tags:
            raise self.fail(f"tag key {short(key)} appears twice")
        if len(tags) >= limits.MAX_TAGS_PER_ELEMENT:
            bound = limits.MAX_TAGS_PER_ELEMENT
            raise self.over("tags on one element", "MAX_TAGS_PER_ELEMENT", bound)
        self._tags += 1
        if self._tags > limits.MAX_TOTAL_TAGS:
            raise self.over("tags", "MAX_TOTAL_TAGS", limits.MAX_TOTAL_TAGS)
        tags[self.text(key)] = self.text(value)

    def reference(self) -> None:
        """Count one node reference, member or geometry point."""
        self._references += 1
        if self._references > limits.MAX_REFERENCES:
            raise self.over("references", "MAX_REFERENCES", limits.MAX_REFERENCES)

    def set_timestamp(self, value: str) -> None:
        if not value:
            return
        try:
            when = datetime.fromisoformat(value) if len(value) <= 40 else None
            if when is not None and when.tzinfo is not None:
                self.timestamp = when.astimezone(UTC)
                return
        except (ValueError, OverflowError):  # OverflowError: the offset leaves the calendar
            pass
        raise self.fail(f"extract time {short(value)} is not like 2024-01-31T12:00:00Z")

    def add_notice(self, value: str) -> None:
        if len(self.notices) < 8 and value:
            self.notices.append(self.text(" ".join(value.split())))

    def add_bounds(self, south: float, west: float, north: float, east: float) -> None:
        low, high = self.position(south, west), self.position(north, east)
        if low.lat_deg > high.lat_deg:  # west > east is a box across the antimeridian
            raise self.fail("bounds have a minimum latitude above the maximum")
        if len(self.bounds) >= limits.MAX_BOUNDS:
            raise self.over("bounds", "MAX_BOUNDS", limits.MAX_BOUNDS)
        self.bounds.append(GeoBounds(*low, *high))

    # ---------------------------------------------------------------- elements

    def count_element(self) -> None:
        self._elements += 1
        if self._elements > limits.MAX_ELEMENTS:
            raise self.over("elements", "MAX_ELEMENTS", limits.MAX_ELEMENTS)

    # An id may appear more than once: Overpass prints it again for each set that holds it
    # ("out body; >; out skel qt;"). Copies that agree are merged. What one copy leaves out
    # (tags, references, members, centre, geometry, position) is taken from the other; only
    # two stated values that differ contradict each other, and deleted against not deleted.

    def _differ(self, kind: MemberKind, element_id: int, what: str) -> OsmFormatError:
        return self.fail(f"{kind} id {element_id} appears twice and the copies disagree: {what}")

    def _same_version(
        self, kind: MemberKind, key: bytes, element_id: int, version: int | None
    ) -> None:
        """Copies that both state a version must state the same one: otherwise one may give the
        shape of an old state and the other the tags of a new one. Versions are not kept."""
        if version is None:
            return
        held = self._versions[kind].setdefault(key, version)
        if held != version:
            what = (
                f"version {held} and version {version}, so they show different states of the "
                "data; export it again in one query"
            )
            raise self._differ(kind, element_id, what)

    def _not_deleted(self, kind: MemberKind, key: bytes, element_id: int) -> None:
        if key in self._deleted[kind]:
            raise self._differ(kind, element_id, "one is deleted and the other is not")

    def _tags_of(
        self, kind: MemberKind, element_id: int, a: Mapping[str, str], b: Mapping[str, str]
    ) -> Mapping[str, str]:
        if a and b and a != b:
            keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            raise self._differ(kind, element_id, f"tag {short(keys[0])} differs")
        return a or b

    def _center_of(
        self, kind: MemberKind, element_id: int, a: LatLon | None, b: LatLon | None
    ) -> LatLon | None:
        if a is not None and b is not None and not _close(a, b):
            raise self._differ(kind, element_id, f"centre {tuple(a)} and {tuple(b)}")
        return a or b

    def _points_of(
        self,
        kind: MemberKind,
        element_id: int,
        what: str,
        a: tuple[LatLon | None, ...],
        b: tuple[LatLon | None, ...],
    ) -> tuple[LatLon | None, ...]:
        if not a or not b:
            return a or b
        pairs = list(zip(a, b, strict=False))
        if len(a) != len(b) or any(
            p is not None and q is not None and not _close(p, q) for p, q in pairs
        ):
            raise self._differ(kind, element_id, f"{what} differs")
        return tuple(p or q for p, q in pairs)

    def deleted(self, kind: MemberKind, element_id: int) -> None:
        key = id_key(element_id)
        held: dict[MemberKind, Container[bytes]] = {
            "node": self._nodes,
            "way": self._ways,
            "relation": self._relations,
        }
        if key in held[kind] or key in self._stubs[kind]:
            raise self._differ(kind, element_id, "one is deleted and the other is not")
        if key in self._deleted[kind]:
            self._merged += 1
        self._deleted[kind].add(key)

    def node(
        self,
        element_id: int,
        position: LatLon | None,
        tags: dict[str, str],
        version: int | None = None,
    ) -> None:
        key = id_key(element_id)
        self._not_deleted("node", key, element_id)
        self._same_version("node", key, element_id, version)
        new: Mapping[str, str] = Tags(tags) if tags else NO_TAGS
        old = self._nodes.get(key)
        stub = self._stubs["node"].get(key)
        if old is not None:
            self._merged += 1
            held = LatLon(old.lat_deg, old.lon_deg)
            if position is not None and not _close(held, position):
                what = f"position {tuple(held)} and {tuple(position)}"
                raise self._differ("node", element_id, what)
            new = self._tags_of("node", element_id, old.tags, new)
            self._nodes[key] = OsmNode(element_id, held.lat_deg, held.lon_deg, new)
            return
        if stub is not None:
            self._merged += 1
            new = self._tags_of("node", element_id, stub, new)
        if position is None:
            self._stubs["node"][key] = new
            return
        self._stubs["node"].pop(key, None)
        self._nodes[key] = OsmNode(element_id, position.lat_deg, position.lon_deg, new)

    def geometry_node(self, element_id: int, position: LatLon) -> None:
        """A node position given inside another element (``out geom``)."""
        known = self._geometry.setdefault(id_key(element_id), (element_id, position))[1]
        self._same(element_id, known, position)

    def _same(self, node_id: int, a: LatLon, b: LatLon) -> None:
        if not _close(a, b):
            raise OsmFormatError(
                f"{self.name}: node {node_id} is given two positions, {tuple(a)} and "
                f"{tuple(b)}, by different elements: the file contradicts itself, so export "
                "it again in one query"
            )

    def way(
        self,
        element_id: int,
        node_ids: list[int],
        geometry: list[LatLon | None],
        tags: dict[str, str],
        center: LatLon | None,
        version: int | None = None,
    ) -> None:
        """``geometry`` is empty, or one point for each node, or (no ``node_ids``) the only
        positions the file gives."""
        key = id_key(element_id)
        self._not_deleted("way", key, element_id)
        self._same_version("way", key, element_id, version)
        points = tuple(geometry) if any(p is not None for p in geometry) else ()
        refs = tuple(node_ids)
        old = self._ways.get(key)
        empty = not (refs or points or tags) and center is None
        if old is not None or key in self._stubs["way"]:
            self._merged += 1
            if empty:
                return
        if empty:
            self._stubs["way"][key] = NO_TAGS
            return
        self._stubs["way"].pop(key, None)
        proxy: Mapping[str, str] = Tags(tags) if tags else NO_TAGS
        if old is not None:
            if refs and old.node_ids and refs != old.node_ids:
                raise self._differ("way", element_id, "node references differ")
            refs = old.node_ids or refs
            points = self._points_of("way", element_id, "geometry", old.geometry, points)
            proxy = self._tags_of("way", element_id, old.tags, proxy)
            center = self._center_of("way", element_id, old.center, center)
        if refs and points:  # positions belong to the nodes
            if len(points) != len(refs):
                what = f"{len(points)} points against {len(refs)} node references"
                raise self._differ("way", element_id, what)
            for node_id, point in zip(refs, points, strict=True):
                if point is not None:
                    self.geometry_node(node_id, point)
            points = ()
        self._ways[key] = OsmWay(element_id, refs, proxy, center, points)

    def relation(
        self,
        element_id: int,
        members: list[MemberData],
        tags: dict[str, str],
        center: LatLon | None,
        version: int | None = None,
    ) -> None:
        key = id_key(element_id)
        self._not_deleted("relation", key, element_id)
        self._same_version("relation", key, element_id, version)
        old = self._relations.get(key)
        empty = not (members or tags) and center is None
        if old is not None or key in self._stubs["relation"]:
            self._merged += 1
            if empty:
                return
        if empty:
            self._stubs["relation"][key] = NO_TAGS
            return
        self._stubs["relation"].pop(key, None)
        # A member wholly outside "out geom(bbox)" has only empty points: the same as none.
        built = tuple(
            OsmMember(kind, ref, role, points if any(p is not None for p in points) else ())
            for kind, ref, role, points in members
        )
        proxy: Mapping[str, str] = Tags(tags) if tags else NO_TAGS
        if old is not None:
            built = self._members_of(element_id, old.members, built)
            proxy = self._tags_of("relation", element_id, old.tags, proxy)
            center = self._center_of("relation", element_id, old.center, center)
        self._relations[key] = OsmRelation(element_id, built, proxy, center)

    def _members_of(
        self, element_id: int, a: tuple[OsmMember, ...], b: tuple[OsmMember, ...]
    ) -> tuple[OsmMember, ...]:
        if not a or not b:
            return a or b

        def names(members: tuple[OsmMember, ...]) -> list[tuple[str, int, str]]:
            return [(m.kind, m.ref, m.role) for m in members]

        if names(a) != names(b):
            raise self._differ("relation", element_id, "members differ")
        merged = []
        for x, y in zip(a, b, strict=True):
            what = f"geometry of member {x.kind} {x.ref}"
            points = self._points_of("relation", element_id, what, x.geometry, y.geometry)
            merged.append(replace(x, geometry=points))
        return tuple(merged)

    # ---------------------------------------------------------------- finish

    def _resolve_member_geometry(self) -> None:
        """Way members of a way held with its nodes give node positions; the copy on the
        member goes. A way held without node ids cannot take them, so the member keeps it."""
        for key, relation in self._relations.items():
            members = list(relation.members)
            changed = False
            for index, member in enumerate(members):
                way = self._ways.get(id_key(member.ref)) if member.geometry else None
                if way is None or not way.node_ids:
                    continue
                if len(member.geometry) != len(way.node_ids):
                    raise OsmFormatError(
                        f"{self.name}: relation {relation.id} gives {len(member.geometry)} "
                        f"points for way {way.id}, which has {len(way.node_ids)} nodes"
                    )
                for node_id, point in zip(way.node_ids, member.geometry, strict=True):
                    if point is not None:
                        self.geometry_node(node_id, point)
                members[index] = replace(member, geometry=())
                changed = True
            if changed:
                self._relations[key] = replace(relation, members=tuple(members))

    def finish(self) -> OsmExtract:
        self._resolve_member_geometry()
        for key, (node_id, point) in self._geometry.items():
            node = self._nodes.get(key)
            if node is not None:
                self._same(node_id, LatLon(node.lat_deg, node.lon_deg), point)
            elif key not in self._deleted["node"]:
                tags = self._stubs["node"].pop(key, NO_TAGS)
                self._nodes[key] = OsmNode(node_id, point.lat_deg, point.lon_deg, tags)
        self._geometry.clear()
        self._versions.clear()

        missing_nodes: dict[bytes, int] = {}
        incomplete_ways = []
        for way in self._ways.values():
            absent = False
            for node_id in way.node_ids:
                key = id_key(node_id)
                if key not in self._nodes:
                    missing_nodes[key] = node_id
                    absent = True
            unplaced = not way.node_ids and (not way.geometry or None in way.geometry)
            if absent or unplaced:
                incomplete_ways.append(way.id)

        held: dict[MemberKind, Container[bytes]] = {
            "node": self._nodes,
            "way": self._ways,
            "relation": self._relations,
        }
        missing_members = 0
        incomplete_relations = []
        for relation in self._relations.values():
            count = sum(
                1
                for m in relation.members
                if id_key(m.ref) not in held[m.kind] and (not m.geometry or None in m.geometry)
            )
            if count or not relation.members:
                incomplete_relations.append(relation.id)
                missing_members += count

        return OsmExtract(
            nodes=IdMap(self._nodes),
            ways=IdMap(self._ways),
            relations=IdMap(self._relations),
            declared_bounds=tuple(self.bounds),
            timestamp=self.timestamp,
            generator=self.generator,
            notice="; ".join(self.notices) or None,
            skipped_deleted=sum(map(len, self._deleted.values())),
            skipped_stubs=sum(map(len, self._stubs.values())),
            merged_duplicates=self._merged,
            missing_node_ids=tuple(sorted(missing_nodes.values())),
            incomplete_way_ids=tuple(sorted(incomplete_ways)),
            missing_member_count=missing_members,
            incomplete_relation_ids=tuple(sorted(incomplete_relations)),
        )
