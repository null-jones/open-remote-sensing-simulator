"""The part of a map that a box can see (WP-2.10c7a).

:func:`orss.services.osm_scene.builder.select_features` puts together every area of an extract
before it chooses those that touch the box, and counts all their edges against the limit of
one box. Of a map of a whole town that refuses every box. :func:`near_box` leaves out what lies
away from the box before that.
"""

import dataclasses
from collections.abc import Iterable

from orss.geo.frames import LocalFrame
from orss.osm._maps import IdMap, id_key
from orss.osm.model import GeoBounds, OsmExtract, OsmRelation, OsmWay

__all__ = ["MARGIN_M", "near_box"]

MARGIN_M = 500.0
"""Kept round the box: far more than the half width of the widest line, which may reach in."""

_Span = tuple[float, float, float, float]  # south, west, north, east


def _span(points: Iterable[tuple[float, float]]) -> _Span | None:
    found = list(points)
    if not found:
        return None
    latitudes, longitudes = zip(*found, strict=True)
    return min(latitudes), min(longitudes), max(latitudes), max(longitudes)


def _way_points(extract: OsmExtract, way: OsmWay) -> Iterable[tuple[float, float]]:
    for node_id in way.node_ids:
        if (node := extract.nodes.get(node_id)) is not None:
            yield node.lat_deg, node.lon_deg
    yield from ((p.lat_deg, p.lon_deg) for p in way.geometry if p is not None)


def _relation_points(extract: OsmExtract, relation: OsmRelation) -> Iterable[tuple[float, float]]:
    for member in relation.members:
        yield from ((p.lat_deg, p.lon_deg) for p in member.geometry if p is not None)
        if member.kind == "way" and (way := extract.ways.get(member.ref)) is not None:
            yield from _way_points(extract, way)


def near_box(extract: OsmExtract, bbox: tuple[float, float, float, float]) -> OsmExtract:
    """``extract`` without what lies more than about :data:`MARGIN_M` from ``bbox``
    ``(south, west, north, east)``, degrees. A way or relation that comes near is kept whole,
    with everything it is made of. The extract still says it covers what it did."""
    south, west, north, east = bbox
    frame = LocalFrame((south + north) / 2, (west + east) / 2)
    reach = max(north - south, east - west) / 2
    latitude_per_m = float(frame.from_local(0.0, MARGIN_M)[0]) - frame.origin_latitude_deg
    longitude_per_m = float(frame.from_local(MARGIN_M, 0.0)[1]) - frame.origin_longitude_deg
    low_lat, high_lat = south - latitude_per_m, north + latitude_per_m
    low_lon, high_lon = west - longitude_per_m, east + longitude_per_m
    if not reach < 1.0:  # not a box of a place; the builder says what is wrong with it
        return extract

    def near(span: _Span | None) -> bool:
        return span is not None and not (
            span[2] < low_lat or span[0] > high_lat or span[3] < low_lon or span[1] > high_lon
        )

    # Ids come from the file and may be chosen to collide in a dict: keyed by their bytes.
    relations = {
        id_key(relation.id): relation
        for relation in extract.relations.values()
        if near(_span(_relation_points(extract, relation)))
    }
    ways = {
        id_key(way.id): way
        for way in extract.ways.values()
        if near(_span(_way_points(extract, way)))
    }
    for relation in relations.values():
        for member in relation.members:
            if member.kind == "way" and (way := extract.ways.get(member.ref)) is not None:
                ways[id_key(member.ref)] = way
    nodes = {
        id_key(node.id): node
        for node in extract.nodes.values()
        if node.tags and near((node.lat_deg, node.lon_deg, node.lat_deg, node.lon_deg))
    }
    for way in ways.values():
        for node_id in way.node_ids:
            if (held := extract.nodes.get(node_id)) is not None:
                nodes[id_key(node_id)] = held
    covers = extract.declared_bounds
    if not covers and (bounds := extract.bounds()) is not None:
        covers = (GeoBounds(*bounds),)
    return dataclasses.replace(
        extract,
        nodes=IdMap(nodes),
        ways=IdMap(ways),
        relations=IdMap(relations),
        declared_bounds=covers,
    )
