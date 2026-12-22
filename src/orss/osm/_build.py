"""Collects elements from either parser, checks them and builds the :class:`OsmExtract`."""

from __future__ import annotations

import math
from collections.abc import Callable, Container
from datetime import UTC, datetime
from types import MappingProxyType

from orss.errors import OsmFormatError, OsmLimitError
from orss.osm import limits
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
_NO_TAGS: MappingProxyType[str, str] = MappingProxyType({})
_MAX_ID = 2**63 - 1
_SAME_POSITION_DEG = 5e-8
"""Half the 1e-7 degree resolution of OSM: two writings of one position differ by less."""

type MemberData = tuple[MemberKind, int, str, tuple[LatLon | None, ...]]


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
        self.notice: str | None = None
        self._nodes: dict[int, OsmNode] = {}
        self._ways: dict[int, OsmWay] = {}
        self._relations: dict[int, OsmRelation] = {}
        self._skipped: dict[str, set[int]] = {kind: set() for kind in MEMBER_KINDS}
        self._geometry: dict[int, LatLon] = {}
        self._deleted = 0
        self._stubs = 0
        self._elements = 0
        self._references = 0
        self._tags = 0
        self._strings: dict[str, str] = {}

    # ---------------------------------------------------------------- errors

    def fail(self, problem: str) -> OsmFormatError:
        return OsmFormatError(f"{self.name}: {self.where()}: {problem}")

    def over(self, what: str, name: str, bound: int) -> OsmLimitError:
        return OsmLimitError(
            f"{self.name}: {self.where()}: more than {bound} {what} (orss.osm.limits.{name})"
        )

    # ---------------------------------------------------------------- values

    def element_id(self, value: int) -> int:
        if not -_MAX_ID <= value <= _MAX_ID:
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
        return self._strings.setdefault(value, value)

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
        except ValueError:
            when = None
        if when is None or when.tzinfo is None:
            raise self.fail(f"extract time {short(value)} is not like 2024-01-31T12:00:00Z")
        self.timestamp = when.astimezone(UTC)

    def add_bounds(self, south: float, west: float, north: float, east: float) -> None:
        low, high = self.position(south, west), self.position(north, east)
        if low.lat_deg > high.lat_deg or low.lon_deg > high.lon_deg:
            raise self.fail("bounds have a minimum above the maximum")
        if len(self.bounds) >= limits.MAX_BOUNDS:
            raise self.over("bounds", "MAX_BOUNDS", limits.MAX_BOUNDS)
        self.bounds.append(GeoBounds(*low, *high))

    # ---------------------------------------------------------------- elements

    def count_element(self) -> None:
        self._elements += 1
        if self._elements > limits.MAX_ELEMENTS:
            raise self.over("elements", "MAX_ELEMENTS", limits.MAX_ELEMENTS)

    def _claim(self, kind: MemberKind, element_id: int) -> None:
        held: dict[MemberKind, Container[int]] = {
            "node": self._nodes,
            "way": self._ways,
            "relation": self._relations,
        }
        if element_id in held[kind] or element_id in self._skipped[kind]:
            raise self.fail(
                f"{kind} id {element_id} appears twice (in Overpass, combine the sets first: "
                "'(._;>;); out body;' prints each element once)"
            )

    def deleted(self, kind: MemberKind, element_id: int) -> None:
        self._claim(kind, element_id)
        self._skipped[kind].add(element_id)
        self._deleted += 1

    def node(self, element_id: int, position: LatLon | None, tags: dict[str, str]) -> None:
        self._claim("node", element_id)
        if position is None:
            self._skipped["node"].add(element_id)
            self._stubs += 1
            return
        proxy = MappingProxyType(tags) if tags else _NO_TAGS
        self._nodes[element_id] = OsmNode(element_id, position.lat_deg, position.lon_deg, proxy)

    def geometry_node(self, element_id: int, position: LatLon) -> None:
        """A node position given inside another element (``out geom``)."""
        known = self._geometry.setdefault(element_id, position)
        self._same(element_id, known, position)

    def _same(self, node_id: int, a: LatLon, b: LatLon) -> None:
        if max(abs(a.lat_deg - b.lat_deg), abs(a.lon_deg - b.lon_deg)) > _SAME_POSITION_DEG:
            raise OsmFormatError(
                f"{self.name}: node {node_id} is given two positions, {tuple(a)} and {tuple(b)}"
            )

    def way(
        self,
        element_id: int,
        node_ids: list[int],
        geometry: list[LatLon | None],
        tags: dict[str, str],
        center: LatLon | None,
    ) -> None:
        self._claim("way", element_id)
        for node_id, point in zip(node_ids, geometry, strict=False):
            if point is not None:
                self.geometry_node(node_id, point)
        if not node_ids and not tags:
            self._skipped["way"].add(element_id)
            self._stubs += 1
            return
        proxy = MappingProxyType(tags) if tags else _NO_TAGS
        self._ways[element_id] = OsmWay(element_id, tuple(node_ids), proxy, center)

    def relation(
        self,
        element_id: int,
        members: list[MemberData],
        tags: dict[str, str],
        center: LatLon | None,
    ) -> None:
        self._claim("relation", element_id)
        if not members and not tags:
            self._skipped["relation"].add(element_id)
            self._stubs += 1
            return
        proxy = MappingProxyType(tags) if tags else _NO_TAGS
        built = tuple(OsmMember(*m) for m in members)
        self._relations[element_id] = OsmRelation(element_id, built, proxy, center)

    # ---------------------------------------------------------------- finish

    def _resolve_member_geometry(self) -> None:
        """Way members of a held way give node positions; the copy on the member goes."""
        for relation_id, relation in self._relations.items():
            members = list(relation.members)
            changed = False
            for index, member in enumerate(members):
                way = self._ways.get(member.ref) if member.geometry else None
                if way is None:
                    continue
                if len(member.geometry) != len(way.node_ids):
                    raise OsmFormatError(
                        f"{self.name}: relation {relation_id} gives {len(member.geometry)} "
                        f"points for way {way.id}, which has {len(way.node_ids)} nodes"
                    )
                for node_id, point in zip(way.node_ids, member.geometry, strict=True):
                    if point is not None:
                        self.geometry_node(node_id, point)
                members[index] = OsmMember(member.kind, member.ref, member.role)
                changed = True
            if changed:
                self._relations[relation_id] = OsmRelation(
                    relation_id, tuple(members), relation.tags, relation.center
                )

    def finish(self) -> OsmExtract:
        self._resolve_member_geometry()
        for node_id, point in self._geometry.items():
            node = self._nodes.get(node_id)
            if node is not None:
                self._same(node_id, LatLon(node.lat_deg, node.lon_deg), point)
            elif node_id not in self._skipped["node"]:
                self._nodes[node_id] = OsmNode(node_id, point.lat_deg, point.lon_deg, _NO_TAGS)
        self._geometry.clear()

        missing_nodes: set[int] = set()
        incomplete_ways = []
        for way in self._ways.values():
            absent = [i for i in way.node_ids if i not in self._nodes]
            if absent or not way.node_ids:
                incomplete_ways.append(way.id)
                missing_nodes.update(absent)

        held: dict[MemberKind, Container[int]] = {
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
                if m.ref not in held[m.kind] and (not m.geometry or None in m.geometry)
            )
            if count or not relation.members:
                incomplete_relations.append(relation.id)
                missing_members += count

        return OsmExtract(
            nodes=MappingProxyType(self._nodes),
            ways=MappingProxyType(self._ways),
            relations=MappingProxyType(self._relations),
            declared_bounds=tuple(self.bounds),
            timestamp=self.timestamp,
            generator=self.generator,
            notice=self.notice,
            skipped_deleted=self._deleted,
            skipped_stubs=self._stubs,
            missing_node_ids=frozenset(missing_nodes),
            incomplete_way_ids=tuple(sorted(incomplete_ways)),
            missing_member_count=missing_members,
            incomplete_relation_ids=tuple(sorted(incomplete_relations)),
        )
