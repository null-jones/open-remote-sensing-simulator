"""Reading saved OpenStreetMap extracts (PBF, OSM XML and Overpass JSON) into one typed,
immutable form, with the attribution and licence notice carried along, and turning an extract
into the features of a scene in local metres (:func:`features_from_extract`).

Files are untrusted: DTDs are refused and every size is limited (:mod:`orss.osm.limits`).
Nothing is downloaded. See ``docs/guides/osm.md``.
"""

from orss.osm.features import (
    Area,
    Barrier,
    Building,
    Features,
    Polygon,
    Road,
    Skipped,
    Source,
    Standing,
    Tree,
    TreeRow,
    Unreadable,
    WaterArea,
    WaterLine,
    features_from_extract,
)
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
    "Area",
    "Barrier",
    "Building",
    "Features",
    "GeoBounds",
    "LatLon",
    "OsmExtract",
    "OsmMember",
    "OsmNode",
    "OsmRelation",
    "OsmWay",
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
    "parse_osm",
    "read_osm",
]
