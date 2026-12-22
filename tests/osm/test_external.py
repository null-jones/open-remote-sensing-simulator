"""The reader on a real Overpass XML extract, which is not in the repository.

Set ``ORSS_OSM_EXTRACT`` to an ``.xml`` file saved from Overpass with tags and coordinates
(for example ``out body; >; out skel qt;``). The expected values are counted from the raw text
with regular expressions, so no value of any particular extract is written here.
"""

import html
import os
import re
from datetime import datetime
from pathlib import Path

import pytest

from orss.osm import read_osm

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
