"""The reader on a real Overpass XML extract, which is not in the repository.

Set ``ORSS_OSM_EXTRACT`` to an ``.xml`` file saved from Overpass with tags and coordinates
(for example ``out body; >; out skel qt;``). The expected values are counted from the raw text
with regular expressions, so no value of any particular extract is written here.
"""

import html
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from orss.geo import LocalFrame
from orss.osm import features_from_extract, read_osm
from orss.scene.surface import InsideAreas

pytestmark = pytest.mark.external

if not os.environ.get("ORSS_OSM_EXTRACT"):
    pytest.skip("ORSS_OSM_EXTRACT is not set", allow_module_level=True)

_ELEMENT = re.compile(r"<(node|way|relation) id=\"(-?\d+)\"([^<>]*?)(?:/>|>(.*?)</\1>)", re.DOTALL)
_ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')


def test_a_real_extract_equals_an_independent_count_of_its_text() -> None:
    path = Path(os.environ["ORSS_OSM_EXTRACT"])
    text = path.read_text(encoding="utf-8")
    printed = 0
    positions: dict[int, tuple[float, float]] = {}
    refs: dict[int, tuple[int, ...]] = {}
    members: dict[int, tuple[tuple[str, int, str], ...]] = {}
    tags: dict[tuple[str, int], dict[str, str]] = {}
    for kind, raw_id, attributes, body in _ELEMENT.findall(text):
        printed += 1
        element_id = int(raw_id)
        own = tags.setdefault((kind, element_id), {})
        own.update(
            (html.unescape(k), html.unescape(v))
            for k, v in re.findall(r'<tag k="([^"]*)" v="([^"]*)"', body)
        )
        if kind == "node":
            found = dict(_ATTRIBUTE.findall(attributes))
            positions[element_id] = (float(found["lat"]), float(found["lon"]))
        elif kind == "way":
            refs[element_id] = tuple(int(r) for r in re.findall(r'<nd ref="(-?\d+)"', body))
        else:
            members[element_id] = tuple(
                (t, int(r), html.unescape(role))
                for t, r, role in re.findall(
                    r'<member type="(\w+)" ref="(-?\d+)" role="([^"]*)"', body
                )
            )
    assert positions, "the file has no nodes: not the kind of extract this test expects"
    assert refs, "the file has no ways: not the kind of extract this test expects"

    extract = read_osm(path)

    assert {i: (n.lat_deg, n.lon_deg) for i, n in extract.nodes.items()} == positions
    assert {i: w.node_ids for i, w in extract.ways.items()} == refs
    assert {
        i: tuple((m.kind, m.ref, m.role) for m in r.members) for i, r in extract.relations.items()
    } == members
    held = {"node": extract.nodes, "way": extract.ways, "relation": extract.relations}
    assert {(k, i): dict(e.tags) for k, d in held.items() for i, e in d.items()} == tags
    assert extract.merged_duplicates == printed - len(tags)
    assert (extract.skipped_deleted, extract.skipped_stubs) == (0, 0)

    used = {r for way in refs.values() for r in way}
    assert extract.missing_node_ids == tuple(sorted(used - set(positions)))
    known = {"node": set(positions), "way": set(refs), "relation": set(members)}
    assert extract.missing_member_count == sum(
        ref not in known[kind] for found in members.values() for kind, ref, _ in found
    )

    stamp = re.search(r'osm_base="([^"]+)"', text)
    assert extract.timestamp == (datetime.fromisoformat(stamp.group(1)) if stamp else None)
    generator = re.search(r'<osm [^>]*generator="([^"]+)"', text)
    assert extract.generator == (html.unescape(generator.group(1)) if generator else None)


def test_features_of_a_real_extract_equal_an_independent_count_of_its_text() -> None:
    path = Path(os.environ["ORSS_OSM_EXTRACT"])
    ways: dict[int, dict[str, str]] = {}
    closed: set[int] = set()
    areas: dict[int, tuple[dict[str, str], set[int]]] = {}  # multipolygons and outer ways
    for kind, raw_id, _, body in _ELEMENT.findall(path.read_text(encoding="utf-8")):
        tags = dict(re.findall(r'<tag k="([^"]*)" v="([^"]*)"', body))
        if kind == "way":
            refs = re.findall(r'<nd ref="(-?\d+)"', body)
            if tags:
                ways[int(raw_id)] = tags
            if len(refs) > 2 and refs[0] == refs[-1]:
                closed.add(int(raw_id))
        elif kind == "relation" and tags.get("type") == "multipolygon":
            outer = re.findall(r'<member type="way" ref="(-?\d+)" role="(?:outer)?"', body)
            areas[int(raw_id)] = (tags, {int(r) for r in outer})

    def wanted(is_it: Callable[[dict[str, str]], bool]) -> set[tuple[str, int]]:
        relations = {i for i, (tags, _) in areas.items() if is_it(tags)}
        drawn = {w for i in relations for w in areas[i][1]}
        return {("relation", i) for i in relations} | {
            ("way", i) for i, tags in ways.items() if is_it(tags) and i not in drawn
        }

    extract = read_osm(path)
    box = extract.bounds()
    assert box is not None
    frame = LocalFrame(
        (box.min_lat_deg + box.max_lat_deg) / 2, (box.min_lon_deg + box.max_lon_deg) / 2
    )
    features = features_from_extract(extract, frame)
    left_out = {(s.kind, s.id) for s in features.skipped}

    buildings = wanted(lambda t: t.get("building", "no") != "no")
    assert {(b.source.kind, b.source.id) for b in features.buildings} == buildings - left_out

    highways = {
        i
        for i, t in ways.items()
        if t.get("highway") and not (i in closed and t.get("area") == "yes")
    }
    assert {r.source.id for r in features.roads} == highways - {i for _, i in left_out}

    parking = wanted(lambda t: t.get("amenity") == "parking" and "building" not in t)
    parking = {(k, i) for k, i in parking if k == "relation" or i in closed}
    found = {(a.source.kind, a.source.id) for a in features.areas if a.category == "parking"}
    assert found == parking - left_out
    barriers = {i for i, t in ways.items() if t.get("barrier") in ("hedge", "wall", "fence")}
    assert {b.source.id for b in features.barriers} == barriers - {i for _, i in left_out}

    assert buildings
    assert highways


def test_a_point_on_the_side_two_real_areas_share_is_in_exactly_one() -> None:
    extract = read_osm(Path(os.environ["ORSS_OSM_EXTRACT"]))
    box = extract.bounds()
    assert box is not None
    frame = LocalFrame(
        (box.min_lat_deg + box.max_lat_deg) / 2, (box.min_lon_deg + box.max_lon_deg) / 2
    )
    features = features_from_extract(extract, frame)
    sides: dict[frozenset[tuple[float, float]], list[tuple[int, int]]] = {}
    shapes = [p for a in (*features.areas, *features.water_areas) for p in a.polygons]
    for number, polygon in enumerate(shapes):
        for i, (a, b) in enumerate(
            zip(polygon.outer, (*polygon.outer[1:], polygon.outer[0]), strict=True)
        ):
            sides.setdefault(frozenset((a, b)), []).append((number, i))
    shared = [(side, found) for side, found in sides.items() if len(found) == 2]
    assert shared, "the extract has no two areas with a side in common"
    checked = 0
    for side, ((first, _), (second, _)) in shared:
        a, b = (np.array(p) for p in side)
        along = (b - a) / np.linalg.norm(b - a)
        across = np.array([-along[1], along[0]])
        pair = [InsideAreas([(shapes[k].outer, shapes[k].holes)]) for k in (first, second)]
        for t in np.linspace(0.05, 0.95, 19):
            on = a + t * (b - a)
            near = np.array([on + 0.01 * across, on - 0.01 * across])
            beside = sum(mask.evaluate(near) for mask in pair)
            if not np.array_equal(beside, [1, 1]):
                continue  # the two overlap there, or something else lies on one side
            assert sum(mask.evaluate([on])[0] for mask in pair) == 1
            checked += 1
    assert checked > 0
