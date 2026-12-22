"""The in-memory form of an OpenStreetMap extract: immutable, whatever file it came from.

Coordinates are WGS 84 degrees exactly as the file writes them (nothing is projected or
rounded). Element history (version, changeset, user) is not kept.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, NamedTuple

__all__ = [
    "ATTRIBUTION",
    "LICENCE",
    "LICENCE_URL",
    "GeoBounds",
    "LatLon",
    "MemberKind",
    "OsmExtract",
    "OsmMember",
    "OsmNode",
    "OsmRelation",
    "OsmWay",
]

ATTRIBUTION = "\u00a9 OpenStreetMap contributors"
"""Attribution that goes with OpenStreetMap data."""
LICENCE = "ODbL 1.0"
"""Licence of OpenStreetMap data."""
LICENCE_URL = "https://opendatacommons.org/licenses/odbl/1-0/"
"""Text of the licence."""

MemberKind = Literal["node", "way", "relation"]


class LatLon(NamedTuple):
    """A WGS 84 position in degrees."""

    lat_deg: float
    lon_deg: float


class GeoBounds(NamedTuple):
    """A latitude and longitude box in degrees. A declared box with ``min_lon_deg`` above
    ``max_lon_deg`` crosses the antimeridian."""

    min_lat_deg: float
    min_lon_deg: float
    max_lat_deg: float
    max_lon_deg: float


@dataclass(frozen=True, slots=True)
class OsmNode:
    """A point. ``id`` may be negative (objects not yet uploaded by an editor)."""

    id: int
    lat_deg: float
    lon_deg: float
    tags: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class OsmWay:
    """An ordered list of node ids, which may repeat (a closed way) and may name nodes the
    extract does not hold. ``center`` is set only if the file gives one (``out center``).

    ``geometry`` is non-empty only when the file gives points but no node ids (``out ids
    geom``, ``out tags geom``); ``node_ids`` is then empty. ``None`` marks a point left out.
    """

    id: int
    node_ids: tuple[int, ...]
    tags: Mapping[str, str]
    center: LatLon | None = None
    geometry: tuple[LatLon | None, ...] = ()


@dataclass(frozen=True, slots=True)
class OsmMember:
    """One member of a relation.

    ``geometry`` is non-empty only for a way member whose points the file gives
    (``out geom``) and which the extract does not hold as a way with node ids; ``None`` marks
    a point left out. Use :meth:`OsmExtract.member_positions` to read either place.
    """

    kind: MemberKind
    ref: int
    role: str
    geometry: tuple[LatLon | None, ...] = ()


@dataclass(frozen=True, slots=True)
class OsmRelation:
    """An ordered list of members, which may include relations (nesting and cycles are kept
    as written; nothing is expanded)."""

    id: int
    members: tuple[OsmMember, ...]
    tags: Mapping[str, str]
    center: LatLon | None = None


@dataclass(frozen=True, slots=True)
class OsmExtract:
    """A saved extract. The mappings are read-only, keyed by element id and safe against ids
    chosen to collide; a ``dict`` or ``set`` built from the ids of an untrusted file is not.

    Attributes:
        declared_bounds: the boxes the file itself declares (often none for Overpass).
        timestamp: when the data was current (Overpass ``timestamp_osm_base``), in UTC.
        generator: the program that wrote the file.
        notice: the copyright note the file carries, if any.
        skipped_deleted: elements marked deleted (``visible="false"`` or ``action="delete"``).
        skipped_stubs: elements with nothing in them: a node without a position, or a way or
            relation with no references and no tags.
        merged_duplicates: copies of an element already read (same id, agreeing content) that
            were merged into it.
        missing_node_ids: ids that ways refer to but the extract does not hold, ascending.
        incomplete_way_ids: ways with a missing node, or with neither node ids nor complete
            geometry, ascending.
        missing_member_count: relation members that are neither held nor given as complete
            geometry.
        incomplete_relation_ids: relations with such a member (direct members only) or with
            no members, ascending.
    """

    nodes: Mapping[int, OsmNode]
    ways: Mapping[int, OsmWay]
    relations: Mapping[int, OsmRelation]
    declared_bounds: tuple[GeoBounds, ...] = ()
    timestamp: datetime | None = None
    generator: str | None = None
    notice: str | None = None
    skipped_deleted: int = 0
    skipped_stubs: int = 0
    merged_duplicates: int = 0
    missing_node_ids: tuple[int, ...] = ()
    incomplete_way_ids: tuple[int, ...] = ()
    missing_member_count: int = 0
    incomplete_relation_ids: tuple[int, ...] = ()
    attribution: str = field(default=ATTRIBUTION)
    licence: str = field(default=LICENCE)
    licence_url: str = field(default=LICENCE_URL)

    def way_positions(self, way_id: int) -> tuple[LatLon | None, ...]:
        """The positions along a held way, ``None`` where one is missing."""
        way = self.ways[way_id]
        if not way.node_ids:
            return way.geometry
        found = (self.nodes.get(i) for i in way.node_ids)
        return tuple(None if n is None else LatLon(n.lat_deg, n.lon_deg) for n in found)

    def member_positions(self, member: OsmMember) -> tuple[LatLon | None, ...]:
        """The positions of a way or node member, wherever the file put them: on the member,
        or on the held element. Empty for a relation member or one that is not there."""
        if member.geometry:
            return member.geometry
        if member.kind == "way" and member.ref in self.ways:
            return self.way_positions(member.ref)
        if member.kind == "node" and (node := self.nodes.get(member.ref)) is not None:
            return (LatLon(node.lat_deg, node.lon_deg),)
        return ()

    def bounds(self) -> GeoBounds | None:
        """The box around every position held (nodes, way and member geometry); ``None`` if
        there is none. Longitudes are not wrapped at the antimeridian."""
        points = [LatLon(n.lat_deg, n.lon_deg) for n in self.nodes.values()]
        for way in self.ways.values():
            points.extend(p for p in way.geometry if p is not None)
        for relation in self.relations.values():
            for member in relation.members:
                points.extend(p for p in member.geometry if p is not None)
        if not points:
            return None
        lats = [p.lat_deg for p in points]
        lons = [p.lon_deg for p in points]
        return GeoBounds(min(lats), min(lons), max(lats), max(lons))

    def report(self) -> tuple[str, ...]:
        """One sentence for each thing left out, missing or merged; empty if there is none."""
        lines = []
        if self.incomplete_way_ids:
            lines.append(
                f"{len(self.incomplete_way_ids)} way(s) are incomplete "
                f"({len(self.missing_node_ids)} referenced node(s) are not in the extract)"
            )
        if self.incomplete_relation_ids:
            lines.append(
                f"{len(self.incomplete_relation_ids)} relation(s) are incomplete: "
                f"{self.missing_member_count} member(s) are not in the extract"
            )
        if self.skipped_deleted:
            lines.append(f"{self.skipped_deleted} deleted element(s) were left out")
        if self.skipped_stubs:
            lines.append(f"{self.skipped_stubs} element(s) without any content were left out")
        if self.merged_duplicates:
            lines.append(f"{self.merged_duplicates} repeated element(s) were merged")
        return tuple(lines)
