"""WP-2.10c7a (tests named wp210c7a): only what a box can see is put together."""

import pytest
from tests.services.place.small_map import ORIGIN, Map

from orss.errors import OsmLimitError
from orss.osm import limits as osm_limits
from orss.osm import parse_osm
from orss.osm._maps import IdMap
from orss.services.osm_scene.builder import select_features
from orss.services.place_crop import near_box
from orss.services.place_map import PlaceBox


def town() -> Map:
    """A house in the middle, a lake that surrounds it from far off, and a row of houses
    3 km to the east."""
    place = Map()
    place.box(-5, -5, 5, 5, building="house")
    place.box(-2000, -2000, 2000, 2000, natural="water")
    for k in range(50):
        place.box(3000 + 20 * k, 0, 3010 + 20 * k, 10, building="house")
    place.node(4000, 0, natural="tree")
    return place


def test_wp210c7a_criterion1_what_lies_far_from_the_box_does_not_count_against_it() -> None:
    extract = parse_osm(town().xml(), name="town")
    bbox = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1]).bbox()
    with pytest.raises(OsmLimitError):
        select_features(extract, bbox, max_area_edges=100)
    cut = near_box(extract, bbox)
    assert len(cut.ways) == 2
    assert cut.bounds() is not None
    assert cut.declared_bounds[0] == extract.bounds()
    whole = select_features(extract, bbox)
    near = select_features(cut, bbox, max_area_edges=100)
    assert near.features.buildings == whole.features.buildings
    assert near.features.water_areas == whole.features.water_areas
    assert near.rect_m == whole.rect_m
    assert osm_limits.MAX_BOX_AREA_EDGES > 100


def test_wp210c7a_criterion1_ids_from_the_file_are_not_keys_of_a_plain_dict() -> None:
    extract = parse_osm(town().xml(), name="town")
    bbox = PlaceBox(latitude_deg=ORIGIN[0], longitude_deg=ORIGIN[1]).bbox()
    cut = near_box(extract, bbox)
    # ids chosen to collide in a dict make reading quadratic: see orss.osm._maps
    for found in (cut.nodes, cut.ways, cut.relations):
        assert isinstance(found, IdMap)
