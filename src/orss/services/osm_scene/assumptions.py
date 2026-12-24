"""Every value the builder assumes where the map gives none: one table, each with its basis.

Widths and heights can be changed by the builder's options without changing code.
"""

from typing import NamedTuple

from orss._site import doc_url


class Assumed(NamedTuple):
    value: float
    basis: str


_A = "assumed"
_LANE = "Europe's minimum lane is 2.5 to 3.25 m, https://en.wikipedia.org/wiki/Lane"
_LEVELS = "https://wiki.openstreetmap.org/wiki/Key:building:levels gives about 3 m a level"
_AISLE = doc_url("science/research/surface-variation.md") + ", section 3"

LANE_WIDTH_M = Assumed(3.0, _LANE)
LEVEL_HEIGHT_M = Assumed(3.0, _LEVELS)
PAVEMENT_WIDTH_M = Assumed(1.8, _A)
GAP_M = Assumed(
    15.0, "assumed: a narrower gap between paving and a building takes the paving beside it"
)
YARD_M = Assumed(15.0, "assumed: unmapped ground this near a commercial building is a yard")
GARDEN_M = Assumed(12.0, "assumed: unmapped ground this near another building is a garden")
SMALL_M2 = Assumed(40.0, "assumed: a smaller plain building=yes with no height is a shed")
LARGE_ROOF_M2 = Assumed(1000.0, "assumed: a larger flat roof of a commercial building is light")
SEAM_SPACING_M = Assumed(1.0, "assumed: the cover width of profiled metal roof sheets")
SEAM_WIDTH_M = 0.1
SLAB_M = 0.25
"""Thickness of a carport or open roof."""
MIN_LINE_M = 0.2
MAX_LINE_M = 200.0
"""The widths a line of the ground can be painted at."""
HEIGHT_SPREAD = Assumed(0.15, "assumed: each assumed height is drawn within this share of it")

ROAD_WIDTHS_M: dict[str, Assumed] = {
    "motorway": Assumed(7.5, _A),
    "trunk": Assumed(7.5, _A),
    "primary": Assumed(7.0, _A),
    "secondary": Assumed(7.0, _A),
    "tertiary": Assumed(6.0, _A),
    "residential": Assumed(5.5, _A),
    "unclassified": Assumed(5.5, _A),
    "living_street": Assumed(5.0, _A),
    "service": Assumed(4.0, _A),
    "parking_aisle": Assumed(6.0, _AISLE),
    "pedestrian": Assumed(6.0, _A),
    "track": Assumed(3.0, _A),
    "cycleway": Assumed(2.5, _A),
    "footway": Assumed(2.0, _A),
    "path": Assumed(2.0, _A),
    "steps": Assumed(2.0, _A),
    "bridleway": Assumed(2.0, _A),
    "other": Assumed(5.0, _A),
}

WATER_WIDTHS_M: dict[str, Assumed] = {
    "river": Assumed(10.0, _A),
    "canal": Assumed(8.0, _A),
    "stream": Assumed(2.0, _A),
    "ditch": Assumed(1.5, _A),
    "drain": Assumed(1.5, _A),
    "other": Assumed(2.0, _A),
}

BUILDING_HEIGHTS_M: dict[str, Assumed] = {
    "house": Assumed(6.0, _A),
    "detached": Assumed(6.0, _A),
    "semidetached_house": Assumed(6.0, _A),
    "terrace": Assumed(6.0, _A),
    "residential": Assumed(6.0, _A),
    "apartments": Assumed(12.0, _A),
    "industrial": Assumed(8.0, _A),
    "warehouse": Assumed(8.0, _A),
    "retail": Assumed(8.0, _A),
    "commercial": Assumed(8.0, _A),
    "shed": Assumed(3.0, _A),
    "garage": Assumed(3.0, _A),
    "garages": Assumed(3.0, _A),
    "multi_storey_parking": Assumed(9.0, _A),
    "roof": Assumed(3.0, _A),
    "carport": Assumed(2.5, _A),
    "other": Assumed(6.0, _A),
}

# The surface of a road or path where the map gives none.
DEFAULT_SURFACE: dict[str, str] = {
    "footway": "paving_stones",
    "pedestrian": "paving_stones",
    "steps": "paving_stones",
    "path": "ground",
    "track": "ground",
    "bridleway": "ground",
    "other": "asphalt",
}

# Roof materials where the map gives none, with their share; a building draws one.
ROOF_MIX: dict[str, tuple[tuple[str, float], ...]] = {
    "house": (("clay_tile", 0.7), ("concrete_tile", 0.3)),
    "flat_stock": (("bitumen", 0.8), ("concrete_tile", 0.2)),
    "large_commercial": (("metal_light", 1.0),),
    "plain_flat": (("bitumen", 0.6), ("gravel", 0.4)),
}
METAL_ROOF_VALUES = frozenset(["retail", "industrial", "commercial", "warehouse", "supermarket"])
"""Buildings with a light metal roof; so are those in commercial or industrial land use."""
COMMERCIAL = frozenset(["retail", "industrial", "commercial", "warehouse", "supermarket"])
"""Building values taken as commercial use; so is ``yes`` on a roof over LARGE_ROOF_M2."""
FLAT_STOCK = frozenset(
    [
        "apartments",
        "industrial",
        "warehouse",
        "retail",
        "commercial",
        "office",
        "school",
        "hospital",
        "shed",
        "garage",
        "garages",
        "roof",
        "service",
    ]
)
