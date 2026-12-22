"""The builder on a real extract, which is not in the repository (``ORSS_OSM_EXTRACT``).

No value of any particular extract is written here: the rectangle is taken about the middle of
its nodes.
"""

import os
import statistics
from pathlib import Path

import pytest

from orss.osm import read_osm
from orss.services.osm_scene import scene_from_extract
from orss.services.specs.documents import check_data

pytestmark = pytest.mark.external

if not os.environ.get("ORSS_OSM_EXTRACT"):
    pytest.skip("ORSS_OSM_EXTRACT is not set", allow_module_level=True)

_HALF_DEG = 0.002


def test_a_real_extract_gives_a_valid_scene_with_its_record() -> None:
    extract = read_osm(Path(os.environ["ORSS_OSM_EXTRACT"]))
    # where most nodes are: the bounds are stretched by long ways that leave the extract's area
    lat = statistics.median(node.lat_deg for node in extract.nodes.values())
    lon = statistics.median(node.lon_deg for node in extract.nodes.values())
    bbox = (lat - _HALF_DEG, lon - _HALF_DEG, lat + _HALF_DEG, lon + _HALF_DEG)
    built = scene_from_extract(extract, bbox, 1)
    result = check_data(built.document, "scene")
    assert [i for i in result.issues if i.severity == "error"] == []
    assert built.document["objects"], "no buildings in the middle of this extract"
    assert set(built.document["provenance"]["objects"]) == set(built.document["objects"])
    assert any("assumed" in line for line in built.report)
    assert scene_from_extract(extract, bbox, 1).document == built.document
