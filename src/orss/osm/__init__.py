"""Reading saved OpenStreetMap extracts (PBF, OSM XML and Overpass JSON) into one typed,
immutable form, with the attribution and licence notice carried along.

Files are untrusted: DTDs are refused and every size is limited (:mod:`orss.osm.limits`).
Nothing is downloaded and nothing is projected here. See ``docs/osm.md``.
"""

from orss.osm.model import (
    ATTRIBUTION,
    LICENCE,
    LICENCE_URL,
    GeoBounds,
    LatLon,
    OsmExtract,
    OsmMember,
    OsmNode,
    OsmRelation,
    OsmWay,
)
from orss.osm.read import parse_osm, read_osm

__all__ = [
    "ATTRIBUTION",
    "LICENCE",
    "LICENCE_URL",
    "GeoBounds",
    "LatLon",
    "OsmExtract",
    "OsmMember",
    "OsmNode",
    "OsmRelation",
    "OsmWay",
    "parse_osm",
    "read_osm",
]
