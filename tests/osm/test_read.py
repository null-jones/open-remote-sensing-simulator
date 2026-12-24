"""WP-2.10a-1: OSM XML and Overpass JSON. Every fixture is made up."""

import json
import math
import os
import pickle
import sys
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import pytest

from orss.errors import (
    OsmError,
    OsmFileError,
    OsmFormatError,
    OsmIncompleteError,
    OsmLimitError,
)
from orss.osm import (
    ATTRIBUTION,
    LICENCE,
    LICENCE_URL,
    GeoBounds,
    LatLon,
    OsmExtract,
    OsmMember,
    limits,
    parse_osm,
    read_osm,
)

XML = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="hand">
  <note>Data from nowhere. ODbL.</note>
  <meta osm_base="2024-01-31T12:00:00Z"/>
  <bounds minlat="10.0" minlon="20.0" maxlat="10.001" maxlon="20.001"/>
  <node id="1" lat="10.0000001" lon="20.0000002" version="3" user="x" uid="5"/>
  <node id="2" lat="10.0001" lon="20.0"/>
  <node id="-3" lat="10.0001" lon="20.0001">
    <tag k="name" v="Caf\u00e9 &amp; &lt;B&#228;cker&gt; &quot;\U0001f33b&quot;"/>
    <tag k="\u540d\u524d" v=""/>
  </node>
  <node id="4" visible="false" version="2"/>
  <node id="5" version="1"/>
  <way id="10">
    <nd ref="1"/><nd ref="2"/><nd ref="-3"/><nd ref="1"/>
    <tag k="building" v="yes"/>
  </way>
  <way id="-11"><nd ref="2"/><nd ref="-3"/></way>
  <way id="12" visible="false"><nd ref="1"/></way>
  <way id="13" version="4"/>
  <relation id="100">
    <member type="way" ref="10" role="outer"/>
    <member type="way" ref="-11" role=""/>
    <member type="node" ref="-3" role="entrance"/>
    <tag k="type" v="multipolygon"/>
  </relation>
  <relation id="-101">
    <member type="relation" ref="100" role="part"/>
    <member type="relation" ref="-101" role="self"/>
  </relation>
  <relation id="102" action="delete"><member type="way" ref="10" role=""/></relation>
</osm>
"""


def _document() -> dict:  # type: ignore[type-arg]
    return {
        "version": 0.6,
        "generator": "hand",
        "osm3s": {
            "timestamp_osm_base": "2024-01-31T12:00:00Z",
            "copyright": "Data from nowhere. ODbL.",
        },
        "bounds": {"minlat": 10.0, "minlon": 20.0, "maxlat": 10.001, "maxlon": 20.001},
        "elements": [
            {"type": "node", "id": 1, "lat": 10.0000001, "lon": 20.0000002, "uid": 5},
            {"type": "node", "id": 2, "lat": 10.0001, "lon": 20},
            {
                "type": "node",
                "id": -3,
                "lat": 10.0001,
                "lon": 20.0001,
                "tags": {"name": 'Caf\u00e9 & <B\u00e4cker> "\U0001f33b"', "\u540d\u524d": ""},
            },
            {"type": "node", "id": 4, "visible": False, "version": 2},
            {"type": "node", "id": 5, "version": 1},
            {"type": "way", "id": 10, "nodes": [1, 2, -3, 1], "tags": {"building": "yes"}},
            {"type": "way", "id": -11, "nodes": [2, -3]},
            {"type": "way", "id": 12, "visible": False, "nodes": [1]},
            {"type": "way", "id": 13, "version": 4},
            {
                "type": "relation",
                "id": 100,
                "members": [
                    {"type": "way", "ref": 10, "role": "outer"},
                    {"type": "way", "ref": -11, "role": ""},
                    {"type": "node", "ref": -3, "role": "entrance"},
                ],
                "tags": {"type": "multipolygon"},
            },
            {
                "type": "relation",
                "id": -101,
                "members": [
                    {"type": "relation", "ref": 100, "role": "part"},
                    {"type": "relation", "ref": -101, "role": "self"},
                ],
            },
            {"type": "relation", "id": 102, "action": "delete"},
        ],
    }


def _json(document: object, *, ascii_only: bool = False) -> bytes:
    return json.dumps(document, ensure_ascii=ascii_only, indent=1).encode()


def _xml(body: str) -> bytes:
    return f'<osm version="0.6">{body}</osm>'.encode()


def _elements(*elements: object) -> bytes:
    return _json({"elements": list(elements)})


# ---------------------------------------------------------------- criterion 1


@pytest.mark.parametrize("ascii_only", [False, True])
def test_criterion_1_xml_and_json_of_one_area_are_equal(ascii_only: bool) -> None:
    a = parse_osm(XML.encode())
    b = parse_osm(_json(_document(), ascii_only=ascii_only))
    assert a == b
    assert sorted(a.nodes) == [-3, 1, 2]
    assert sorted(a.ways) == [-11, 10]
    assert sorted(a.relations) == [-101, 100]
    assert a.ways[10].node_ids == (1, 2, -3, 1)
    assert a.nodes[-3].tags["name"] == 'Caf\u00e9 & <B\u00e4cker> "\U0001f33b"'
    assert a.nodes[-3].tags["\u540d\u524d"] == ""
    assert a.relations[100].members == (
        OsmMember("way", 10, "outer"),
        OsmMember("way", -11, ""),
        OsmMember("node", -3, "entrance"),
    )
    assert [m.kind for m in a.relations[-101].members] == ["relation", "relation"]
    assert a.skipped_deleted == 3
    assert a.skipped_stubs == 2
    assert a.incomplete_way_ids == ()
    assert a.incomplete_relation_ids == ()
    assert a.declared_bounds == (GeoBounds(10.0, 20.0, 10.001, 20.001),)
    assert a.bounds() == GeoBounds(10.0000001, 20.0, 10.0001, 20.0001)
    assert a.timestamp == datetime(2024, 1, 31, 12, tzinfo=UTC)
    assert a.generator == "hand"
    assert a.notice == "Data from nowhere. ODbL."
    assert (a.attribution, a.licence, a.licence_url) == (ATTRIBUTION, LICENCE, LICENCE_URL)
    assert ATTRIBUTION == "\u00a9 OpenStreetMap contributors"
    assert LICENCE == "ODbL 1.0"


def test_criterion_1_the_extract_cannot_be_changed() -> None:
    extract = parse_osm(XML.encode())
    with pytest.raises(AttributeError):
        extract.generator = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        extract.nodes[9] = extract.nodes[1]  # type: ignore[index]
    with pytest.raises(TypeError):
        extract.nodes[-3].tags["a"] = "b"  # type: ignore[index]
    with pytest.raises(TypeError):
        extract.nodes[1].tags["a"] = "b"  # type: ignore[index]


GEOM_XML = """<osm>
 <way id="10"><bounds minlat="1" minlon="2" maxlat="3" maxlon="4"/>
  <nd ref="1" lat="1.0" lon="2.0"/><nd ref="2" lat="3.0" lon="4.0"/><nd ref="3"/>
 </way>
 <relation id="7">
  <member type="way" ref="10" role="outer">
   <nd lat="1.0" lon="2.0"/><nd lat="3.0" lon="4.0"/><nd/>
  </member>
  <member type="way" ref="11" role="inner">
   <nd lat="1.5" lon="2.5"/><nd lat="5.0" lon="6.0"/>
  </member>
  <member type="way" ref="12" role="inner"><nd lat="1.5" lon="2.5"/><nd/></member>
  <member type="node" ref="9" role="label" lat="2.0" lon="3.0"/>
 </relation>
</osm>"""

_P = {"lat": 1.0, "lon": 2.0}
_Q = {"lat": 3.0, "lon": 4.0}
_R = {"lat": 1.5, "lon": 2.5}
GEOM_JSON = [
    {
        "type": "way",
        "id": 10,
        "bounds": {"minlat": 1, "minlon": 2, "maxlat": 3, "maxlon": 4},
        "nodes": [1, 2, 3],
        "geometry": [_P, _Q, None],
    },
    {
        "type": "relation",
        "id": 7,
        "members": [
            {"type": "way", "ref": 10, "role": "outer", "geometry": [_P, _Q, None]},
            {"type": "way", "ref": 11, "role": "inner", "geometry": [_R, {"lat": 5, "lon": 6}]},
            {"type": "way", "ref": 12, "role": "inner", "geometry": [_R, None]},
            {"type": "node", "ref": 9, "role": "label", "lat": 2.0, "lon": 3.0},
        ],
    },
]


def test_criterion_1_out_geom_is_equal_in_both_and_keeps_what_the_file_gives() -> None:
    extract = parse_osm(GEOM_XML.encode())
    assert extract == parse_osm(_elements(*GEOM_JSON))
    assert sorted(extract.nodes) == [1, 2, 9]
    assert extract.way_positions(10) == (LatLon(1, 2), LatLon(3, 4), None)
    outer, inner, partial, label = extract.relations[7].members
    assert outer.geometry == ()  # the way is held, so its points are on its nodes
    assert inner.geometry == (LatLon(1.5, 2.5), LatLon(5, 6))
    assert partial.geometry == (LatLon(1.5, 2.5), None)
    assert label == OsmMember("node", 9, "label")
    assert extract.missing_member_count == 1  # way 12: a point is left out
    assert extract.bounds() == GeoBounds(1.0, 2.0, 5.0, 6.0)


def test_criterion_1_member_geometry_positions_the_nodes_of_a_held_way() -> None:
    extract = parse_osm(
        _elements(
            {"type": "way", "id": 1, "nodes": [1, 2]},
            {
                "type": "relation",
                "id": 2,
                "members": [{"type": "way", "ref": 1, "geometry": [_P, _Q]}],
            },
        )
    )
    assert extract.way_positions(1) == (LatLon(1, 2), LatLon(3, 4))
    assert extract.incomplete_way_ids == ()


def test_criterion_1_out_center_is_equal_in_both() -> None:
    xml = _xml(
        '<node id="1" lat="1" lon="2"/>'
        '<way id="2"><center lat="1.5" lon="2.5"/><nd ref="1"/></way>'
        '<relation id="3"><center lat="3" lon="4"/><member type="way" ref="2"/></relation>'
    )
    document = _elements(
        {"type": "node", "id": 1, "lat": 1, "lon": 2},
        {"type": "way", "id": 2, "center": _R, "nodes": [1]},
        {
            "type": "relation",
            "id": 3,
            "center": _Q,
            "members": [{"type": "way", "ref": 2, "role": ""}],
        },
    )
    extract = parse_osm(xml)
    assert extract == parse_osm(document)
    assert extract.ways[2].center == LatLon(1.5, 2.5)
    assert extract.relations[3].center == LatLon(3, 4)


def test_criterion_1_osmosis_bound_and_utf8_bom_are_read(tmp_path: Path) -> None:
    xml = b"\xef\xbb\xbf" + _xml('<bound box="1,2,3,4" origin="x"/>')
    assert parse_osm(xml).declared_bounds == (GeoBounds(1, 2, 3, 4),)
    path = tmp_path / "a.json"
    path.write_bytes(b"\xef\xbb\xbf" + _elements())
    assert read_osm(path) == parse_osm(_elements())
    assert read_osm(path).bounds() is None
    assert read_osm(str(path)).report() == ()


# ---------------------------------------------------------------- criterion 2


def test_criterion_2_missing_nodes_and_members_are_kept_counted_and_reported() -> None:
    xml = _xml(
        '<node id="1" lat="1" lon="2"/>'
        '<way id="10"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="2"/></way>'
        '<way id="11"><tag k="highway" v="path"/></way>'
        '<relation id="20"><member type="way" ref="99" role="outer"/>'
        '<member type="node" ref="98"/><member type="relation" ref="97"/>'
        '<member type="way" ref="10"/></relation>'
        '<relation id="21"><tag k="type" v="x"/></relation>'
    )
    document = _elements(
        {"type": "node", "id": 1, "lat": 1, "lon": 2},
        {"type": "way", "id": 10, "nodes": [1, 2, 3, 2]},
        {"type": "way", "id": 11, "tags": {"highway": "path"}},
        {
            "type": "relation",
            "id": 20,
            "members": [
                {"type": "way", "ref": 99, "role": "outer"},
                {"type": "node", "ref": 98, "role": ""},
                {"type": "relation", "ref": 97, "role": ""},
                {"type": "way", "ref": 10, "role": ""},
            ],
        },
        {"type": "relation", "id": 21, "tags": {"type": "x"}},
    )
    extract = parse_osm(xml)
    assert extract == parse_osm(document)
    assert extract.ways[10].node_ids == (1, 2, 3, 2)
    assert extract.way_positions(10) == (LatLon(1, 2), None, None, None)
    assert [m.ref for m in extract.relations[20].members] == [99, 98, 97, 10]
    assert extract.missing_node_ids == (2, 3)
    assert extract.incomplete_way_ids == (10, 11)
    assert extract.missing_member_count == 3
    assert extract.incomplete_relation_ids == (20, 21)
    assert extract.report() == (
        "2 way(s) are incomplete (2 referenced node(s) are not in the extract)",
        "2 relation(s) are incomplete: 3 member(s) are not in the extract",
    )


def test_criterion_2_left_out_elements_are_reported() -> None:
    assert parse_osm(XML.encode()).report() == (
        "3 deleted element(s) were left out",
        "2 element(s) without any content were left out",
    )


# ---------------------------------------------------------------- repeated elements

# What "out body; >; out skel qt;" prints: the sets with tags, then their parts again bare.
_BODY = [
    {"type": "node", "id": 1, "lat": 1.0, "lon": 2.0, "tags": {"amenity": "bench"}},
    {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "path"}},
    {
        "type": "relation",
        "id": 20,
        "members": [{"type": "way", "ref": 10, "role": "outer"}],
        "tags": {"type": "multipolygon"},
    },
]
_SKEL = [
    {"type": "node", "id": 1, "lat": 1.0, "lon": 2.0},
    {"type": "node", "id": 2, "lat": 3.0, "lon": 4.0},
    {"type": "way", "id": 10, "nodes": [1, 2]},
    {"type": "relation", "id": 20, "members": [{"type": "way", "ref": 10, "role": "outer"}]},
]
_BODY_XML = (
    '<node id="1" lat="1.0" lon="2.0"><tag k="amenity" v="bench"/></node>'
    '<way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="path"/></way>'
    '<relation id="20"><member type="way" ref="10" role="outer"/>'
    '<tag k="type" v="multipolygon"/></relation>'
)
_SKEL_XML = (
    '<node id="1" lat="1.0" lon="2.0"/><node id="2" lat="3.0" lon="4.0"/>'
    '<way id="10"><nd ref="1"/><nd ref="2"/></way>'
    '<relation id="20"><member type="way" ref="10" role="outer"/></relation>'
)


@pytest.mark.parametrize("skel_first", [False, True])
def test_repeated_elements_of_the_overpass_idiom_are_merged(skel_first: bool) -> None:
    xml = [_BODY_XML, _SKEL_XML]
    items = [_BODY, _SKEL]
    if skel_first:
        xml.reverse()
        items.reverse()
    a = parse_osm(_xml("".join(xml)))
    b = parse_osm(_elements(*items[0], *items[1]))
    assert a == b
    assert a.merged_duplicates == 3
    assert sorted(a.nodes) == [1, 2]
    assert a.nodes[1].tags == {"amenity": "bench"}
    assert a.ways[10].tags == {"highway": "path"}
    assert a.ways[10].node_ids == (1, 2)
    assert a.relations[20].tags == {"type": "multipolygon"}
    assert a.report() == ("3 repeated element(s) were merged",)


def test_repeated_elements_fill_in_what_a_copy_leaves_out() -> None:
    extract = parse_osm(
        _elements(
            {"type": "node", "id": 1},  # nothing at all
            {"type": "node", "id": 1, "lat": 1, "lon": 2},
            {"type": "node", "id": 1},
            {"type": "node", "id": 3, "tags": {"a": "b"}},  # tags only
            {"type": "node", "id": 3, "lat": 1, "lon": 2},
            {"type": "way", "id": 5},
            {"type": "way", "id": 5, "nodes": [1], "center": _P},
            {"type": "way", "id": 5, "nodes": [1], "tags": {"a": "b"}},
            {"type": "way", "id": 5},
            {"type": "way", "id": 6},
            {"type": "way", "id": 6},
            {"type": "relation", "id": 7},
            {"type": "relation", "id": 7},
            {"type": "relation", "id": 7, "members": [{"type": "way", "ref": 8}]},
            {
                "type": "relation",
                "id": 7,
                "members": [{"type": "way", "ref": 8, "geometry": [_P, None]}],
            },
            {
                "type": "relation",
                "id": 7,
                "members": [{"type": "way", "ref": 8, "geometry": [None, _Q]}],
            },
            {"type": "relation", "id": 7},
            {"type": "node", "id": 9, "visible": False},
            {"type": "node", "id": 9, "visible": False},
            {"type": "way", "id": 11, "nodes": [12], "geometry": [_Q]},
            {"type": "node", "id": 12, "tags": {"c": "d"}},
            {"type": "way", "id": 13, "tags": {"a": "b"}},  # "out tags", then the rest
            {"type": "way", "id": 13, "nodes": [12]},
            {"type": "way", "id": 14, "geometry": [_P, None]},  # "out ids geom", then "skel"
            {"type": "way", "id": 14, "nodes": [30, 31]},
            {"type": "way", "id": 15, "geometry": [_P, None]},
            {"type": "way", "id": 15, "geometry": [None, _Q]},
            {"type": "relation", "id": 16, "tags": {"a": "b"}},
            {"type": "relation", "id": 16, "members": [{"type": "way", "ref": 8}]},
        )
    )
    assert extract.ways[13].node_ids == (12,)
    assert extract.way_positions(14) == (LatLon(1, 2), None)
    assert extract.ways[14].geometry == ()
    assert extract.ways[15].geometry == (LatLon(1, 2), LatLon(3, 4))
    assert extract.relations[16].members == (OsmMember("way", 8, ""),)
    assert extract.nodes[3].tags == {"a": "b"}
    assert extract.nodes[12].tags == {"c": "d"}  # tags from the stub, position from geometry
    assert extract.ways[5].center == LatLon(1, 2)
    assert extract.ways[5].tags == {"a": "b"}
    assert extract.relations[7].members[0].geometry == (LatLon(1, 2), LatLon(3, 4))
    assert extract.skipped_stubs == 1  # way 6
    assert extract.skipped_deleted == 1
    assert extract.merged_duplicates == 17


def _n(**fields: object) -> dict:  # type: ignore[type-arg]
    return {"type": "node", "id": 1, "lat": 1, "lon": 2, **fields}


def _w(**fields: object) -> dict:  # type: ignore[type-arg]
    return {"type": "way", "id": 1, "nodes": [1, 2], **fields}


def _r(*members: object, **fields: object) -> dict:  # type: ignore[type-arg]
    default = [{"type": "way", "ref": 1, "role": "outer"}]
    return {"type": "relation", "id": 1, "members": list(members) or default, **fields}


def _m(**fields: object) -> dict:  # type: ignore[type-arg]
    return {"type": "way", "ref": 1, "role": "outer", **fields}


CONTRADICTIONS = {
    "node_position": (_n(), _n(lat=1.001), r"node id 1 .*disagree: position"),
    "node_tags": (_n(tags={"a": "1"}), _n(tags={"a": "2"}), "node id 1 .*tag 'a' differs"),
    "node_tag_keys": (_n(tags={"a": "1"}), _n(tags={"b": "1"}), "tag 'a' differs"),
    "node_deleted_after": (_n(), _n(visible=False), "node id 1 .*deleted"),
    "node_deleted_before": (_n(visible=False), _n(), "node id 1 .*deleted"),
    "stub_deleted": ({"type": "node", "id": 1}, _n(visible=False), "deleted"),
    "way_refs": (_w(), _w(nodes=[2, 1]), "way id 1 .*node references differ"),
    "way_tags": (_w(tags={"a": "1"}), _w(tags={"a": "2"}), "way id 1 .*tag 'a'"),
    "way_center": (_w(center=_P), _w(center=_Q), "way id 1 .*centre"),
    "way_deleted": (_w(), _w(visible=False), "way id 1 .*deleted"),
    "way_geometry": (
        _w(geometry=[_P, _Q]),
        _w(geometry=[_P, _R]),
        "node 2 is given two positions",
    ),
    "member_ref": (_r(), _r(_m(ref=2)), "relation id 1 .*members differ"),
    "member_role": (_r(), _r(_m(role="inner")), "members differ"),
    "member_order": (_r(_m(), _m(ref=2)), _r(_m(ref=2), _m()), "members differ"),
    "member_geometry": (
        _r(_m(geometry=[_P])),
        _r(_m(geometry=[_Q])),
        "geometry of member way 1 differs",
    ),
    "member_geometry_length": (
        _r(_m(geometry=[_P])),
        _r(_m(geometry=[_P, _Q])),
        "geometry of member",
    ),
    "relation_tags": (_r(tags={"a": "1"}), _r(tags={"a": "2"}), "relation id 1 .*tag 'a'"),
    "relation_center": (_r(center=_P), _r(center=_Q), "centre"),
    "relation_deleted": (_r(visible=False), _r(), "relation id 1 .*deleted"),
}


def _as_xml(element: dict) -> str:  # type: ignore[type-arg]
    def point(p: dict) -> str:  # type: ignore[type-arg]
        return f'lat="{p["lat"]}" lon="{p["lon"]}"'

    kind = element["type"]
    attributes = f'id="{element["id"]}"'
    if "lat" in element:
        attributes += " " + point(element)
    if element.get("visible") is False:
        attributes += ' visible="false"'
    body = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in element.get("tags", {}).items())
    if "center" in element:
        body += f"<center {point(element['center'])}/>"
    geometry = element.get("geometry", [])
    for index, ref in enumerate(element.get("nodes", [])):
        where = point(geometry[index]) if geometry else ""
        body += f'<nd ref="{ref}" {where}/>'
    for member in element.get("members", []):
        points = "".join(f"<nd {point(p)}/>" for p in member.get("geometry", []))
        body += (
            f'<member type="{member["type"]}" ref="{member["ref"]}" role="{member["role"]}">'
            f"{points}</member>"
        )
    return f"<{kind} {attributes}>{body}</{kind}>"


@pytest.mark.parametrize("fmt", ["xml", "json"])
@pytest.mark.parametrize("name", sorted(CONTRADICTIONS))
def test_repeated_elements_that_contradict_are_refused(name: str, fmt: str) -> None:
    first, second, message = CONTRADICTIONS[name]
    as_xml = fmt == "xml"
    data = _xml(_as_xml(first) + _as_xml(second)) if as_xml else _elements(first, second)
    with pytest.raises(OsmFormatError, match=message):
        parse_osm(data)


# ---------------------------------------------------------------- criterion 3

NODE = '<node id="1" lat="1" lon="2"/>'
DTD_BOMB = (
    '<?xml version="1.0"?><!DOCTYPE osm [<!ENTITY a "aaaaaaaaaa">'
    '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]><osm><node id="1" lat="1" lon="2">'
    '<tag k="a" v="&b;"/></node></osm>'
)
EXTERNAL = (
    '<?xml version="1.0"?><!DOCTYPE osm [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
    "<osm><note>&x;</note></osm>"
)


def _node_json(**fields: object) -> bytes:
    return _elements({"type": "node", "id": 1, "lat": 1, "lon": 2, **fields})


def _raw(element: str) -> bytes:
    return f'{{"elements": [\n{element}\n]}}'.encode()


REFUSED: dict[str, tuple[bytes, str]] = {
    "entity_bomb": (DTD_BOMB.encode(), r"line 1.*DTD"),
    "external_entity": (EXTERNAL.encode(), "DTD"),
    "external_dtd": (b'<!DOCTYPE osm SYSTEM "http://x.invalid/a.dtd"><osm/>', "DTD"),
    "html_page": (b"<!DOCTYPE html><html></html>", "DTD"),
    "undefined_entity": (_xml("<note>&x;</note>"), "undefined entity"),
    "wrong_root": (b"<osmChange/>", "root element is <osmChange>"),
    "unknown_element": (_xml("<area id='1'/>"), "<area> is not an OSM element"),
    "nested": (
        _xml('<way id="1"><nd ref="1"><nd ref="2"/></nd></way>'),
        "not expected inside <nd>",
    ),
    "deep": (b"<osm>" + b"<node>" * 100_000, "no 'id'|not expected"),
    "wrong_child": (_xml('<node id="1" lat="1" lon="2"><nd ref="1"/></node>'), "inside <node>"),
    "deleted_bad_child": (_xml('<way id="1" visible="false"><x/></way>'), "inside <way>"),
    "truncated_xml": (_xml(NODE)[:-12], "truncated"),
    "truncated_tag": (b'<osm><node id="1" la', "truncated"),
    "no_root": (b"<?xml version='1.0'?>", "truncated"),
    "latin1": (b'<?xml version="1.0" encoding="ISO-8859-1"?><osm/>', "encoding 'ISO-8859-1'"),
    "bad_utf8_xml": (b"<osm><note>\xff</note></osm>", "not well-formed UTF-8"),
    "utf16": ("<osm/>".encode("utf-16"), "UTF-16"),
    "utf16_no_bom": ("<osm/>".encode("utf-16-le"), "UTF-16"),
    "gzip": (b"\x1f\x8b\x08rest", "compressed"),
    "empty": (b"", "is empty"),
    "other_text": (b"id,lat,lon", "is not PBF"),
    "duplicate_tag": (
        _xml('<way id="1"><tag k="a" v="1"/><tag k="a" v="2"/></way>'),
        "tag key 'a' appears twice",
    ),
    "duplicate_attribute": (_xml('<node id="1" id="2"/>'), "duplicate attribute"),
    "no_id": (_xml('<node lat="1" lon="2"/>'), "no 'id'"),
    "fraction_id": (_xml('<node id="1.5"/>'), "not a 64-bit integer"),
    "huge_id": (_xml(f'<node id="{"9" * 5000}"/>'), "not a 64-bit integer"),
    "id_over_64_bit": (_xml('<node id="9999999999999999999"/>'), "64-bit"),
    "lat_range": (_xml('<node id="1" lat="90.5" lon="0"/>'), r"line 1.*node 1.*out of range"),
    "lon_range": (_xml('<node id="1" lat="0" lon="-180.0001"/>'), "out of range"),
    "nan": (_xml('<node id="1" lat="NaN" lon="0"/>'), "not a finite decimal"),
    "inf": (_xml('<node id="1" lat="0" lon="inf"/>'), "not a finite decimal"),
    "overflow": (_xml('<node id="1" lat="1e999" lon="0"/>'), "not finite"),
    "underscore": (_xml('<node id="1" lat="1_0" lon="0"/>'), "not a finite decimal"),
    "long_number": (_xml(f'<node id="1" lat="1.{"0" * 100}" lon="0"/>'), "not a finite"),
    "half_position": (_xml('<node id="1" lat="1"/>'), "only one of lat and lon"),
    "bounds_order": (
        _xml('<bounds minlat="2" minlon="0" maxlat="1" maxlon="1"/>'),
        "minimum latitude above",
    ),
    "bound_box": (_xml('<bound box="1,2"/>'), "four numbers"),
    "member_type": (_xml('<relation id="1"><member type="x" ref="1"/></relation>'), "type 'x'"),
    "node_member_points": (
        _xml('<relation id="1"><member type="node" ref="1"><nd/></member></relation>'),
        "only a way member",
    ),
    "bad_time": (_xml('<meta osm_base="yesterday"/>'), "extract time"),
    "local_time": (_xml('<meta osm_base="2024-01-01T00:00:00"/>'), "extract time"),
    "xml_remark": (
        _xml(NODE + "<remark> runtime error: Query timed out </remark>"),
        "Query timed out.*incomplete",
    ),
    "two_positions": (
        _xml(NODE + '<way id="2"><nd ref="1" lat="1.001" lon="2"/></way>'),
        "node 1 is given two positions",
    ),
    "two_geometry_positions": (
        _xml('<way id="2"><nd ref="1" lat="1" lon="2"/><nd ref="1" lat="3" lon="2"/></way>'),
        "two positions",
    ),
    "member_points_count": (
        _xml(
            '<way id="1"><nd ref="1"/></way><relation id="2">'
            '<member type="way" ref="1"><nd lat="1" lon="2"/><nd/></member></relation>'
        ),
        "2 points for way 1",
    ),
    "truncated_json": (_node_json()[:-20], "truncated"),
    "truncated_json_string": (b'{"elements": [{"type": "no', "truncated"),
    "truncated_json_header": (b'{"generator": "Overp', "truncated"),
    "truncated_after_elements": (b'{"elements": []', "truncated"),
    "json_trailing": (_elements() + b"{}", "after the document"),
    "json_no_elements": (b'{"version": 0.6}', "no 'elements'"),
    "json_empty_object": (b"{}", "no 'elements'"),
    "json_key_type": (b"{1: 2}", "key in quotes"),
    "json_colon": (b'{"elements" []}', "expected :"),
    "json_no_value": (b'{"version": ,}', "expected a value"),
    "json_syntax": (_raw('{"type": "node",, }'), r"line 2.*elements\[0\].*not valid JSON"),
    "json_utf8": (_raw('{"type": "node", "x": "?"}').replace(b"?", b"\xff"), "not valid UTF-8"),
    "json_surrogate": (
        _raw('{"type": "node", "id": 1, "lat": 1, "lon": 1, "tags": {"a": "\\ud800"}}'),
        "not valid Unicode",
    ),
    "json_duplicate_key": (_raw('{"type": "node", "id": 1, "id": 2}'), "duplicate JSON key 'id'"),
    "json_duplicate_top_key": (b'{"elements": [], "elements": []}', "duplicate JSON key"),
    "json_duplicate_tag": (
        _raw('{"type": "way", "id": 1, "tags": {"a": "1", "a": "2"}}'),
        "duplicate JSON key 'a'",
    ),
    "json_nan": (_raw('{"type": "node", "id": 1, "lat": NaN, "lon": 0}'), "NaN is not a finite"),
    "json_infinity": (_raw('{"type": "node", "id": 1, "lat": Infinity, "lon": 0}'), "finite"),
    "json_overflow": (_raw('{"type": "node", "id": 1, "lat": 1e999, "lon": 0}'), "not finite"),
    "json_huge_int": (_raw(f'{{"type": "node", "id": {"9" * 10000}}}'), "too long"),
    "json_long_float": (_raw(f'{{"type": "node", "lat": 1.{"0" * 100}}}'), "too long"),
    "json_huge_coordinate": (_node_json(lat=10**30), "out of range"),
    "json_id_over_64_bit": (_node_json(id=2**70), "64-bit"),
    "json_string_id": (_node_json(id="1"), "'id' must be an integer"),
    "json_bool_id": (_node_json(id=True), "'id' must be an integer"),
    "json_string_lat": (_node_json(lat="1"), "needs numbers"),
    "json_range": (_node_json(lat=91), r"node 1\).*out of range"),
    "json_element_type": (_elements({"type": "area", "id": 1}), "element type 'area'"),
    "json_element_shape": (_raw("5"), "must be an object"),
    "json_tags_shape": (_node_json(tags=[1]), "'tags' must be an object"),
    "json_tag_value": (_node_json(tags={"a": 1}), "tag 'a' must be a string"),
    "json_nodes_shape": (_elements({"type": "way", "id": 1, "nodes": 3}), "must be an array"),
    "json_member_shape": (_elements({"type": "relation", "id": 1, "members": [1]}), "a member"),
    "json_member_type": (
        _elements({"type": "relation", "id": 1, "members": [{"type": "x", "ref": 1}]}),
        "member type",
    ),
    "json_role": (
        _elements({"type": "relation", "id": 1, "members": [{"type": "way", "ref": 1, "role": 2}]}),
        "'role'",
    ),
    "json_node_member_geometry": (
        _elements(
            {"type": "relation", "id": 1, "members": [{"type": "node", "ref": 1, "geometry": []}]}
        ),
        "only a way member",
    ),
    "json_geometry_length": (
        _elements({"type": "way", "id": 1, "nodes": [1, 2], "geometry": [None]}),
        "1 points but 'nodes' has 2",
    ),
    "json_geometry_point": (
        _elements({"type": "way", "id": 1, "nodes": [1], "geometry": [1]}),
        "object or null",
    ),
    "json_bounds": (b'{"bounds": {"minlat": 1}, "elements": []}', "'bounds' needs"),
    "json_time": (b'{"osm3s": {"timestamp_osm_base": 1}, "elements": []}', "timestamp"),
    "json_deep": (_raw('{"a": ' + "[" * 100_000), "levels of nesting"),
    "json_deep_header": (b'{"x": ' + b"[" * 100_000, "levels of nesting"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_criterion_3_hostile_and_broken_files_are_refused_with_the_place(name: str) -> None:
    data, message = REFUSED[name]
    with pytest.raises(OsmError, match=message) as caught:
        parse_osm(data, name="f")
    assert str(caught.value).startswith("f: ")
    assert len(str(caught.value)) < 500


@pytest.mark.parametrize("remark", ['runtime error: Query timed out in "query"', "anything"])
@pytest.mark.parametrize("position", ["before", "after"])
def test_criterion_3_an_overpass_remark_is_not_a_complete_extract(
    remark: str, position: str
) -> None:
    node = [{"type": "node", "id": 1, "lat": 1, "lon": 2}]
    pairs = [("elements", node), ("remark", remark)]
    if position == "before":
        pairs.reverse()
    with pytest.raises(OsmIncompleteError, match="incomplete"):
        parse_osm(_json(dict(pairs)))


def _way(nodes: int) -> bytes:
    return _xml('<way id="1">' + '<nd ref="1"/>' * nodes + "</way>")


def _relation(members: int) -> bytes:
    return _xml('<relation id="1">' + '<member type="way" ref="1"/>' * members + "</relation>")


def _tagged(tags: int) -> bytes:
    return _xml('<way id="1">' + "".join(f'<tag k="k{i}" v=""/>' for i in range(tags)) + "</way>")


def _two_nodes() -> bytes:
    return _xml(NODE + '<node id="2" lat="1" lon="2"/>')


OVER: dict[str, tuple[str, int, list[bytes]]] = {
    "elements": (
        "MAX_ELEMENTS",
        1,
        [_two_nodes(), _elements(*[{"type": "node", "id": i} for i in range(2)])],
    ),
    "way_nodes": (
        "MAX_WAY_NODES",
        2,
        [_way(3), _elements({"type": "way", "id": 1, "nodes": [1, 2, 3]})],
    ),
    "members": (
        "MAX_RELATION_MEMBERS",
        1,
        [
            _relation(2),
            _elements({"type": "relation", "id": 1, "members": [{"type": "way", "ref": 1}] * 2}),
        ],
    ),
    "references": (
        "MAX_REFERENCES",
        2,
        [_way(3), _elements({"type": "way", "id": 1, "nodes": [1, 2, 3]})],
    ),
    "tags_each": (
        "MAX_TAGS_PER_ELEMENT",
        1,
        [_tagged(2), _node_json(tags={"a": "", "b": ""})],
    ),
    "tags_total": ("MAX_TOTAL_TAGS", 1, [_tagged(2), _node_json(tags={"a": "", "b": ""})]),
    "text": (
        "MAX_TEXT_CHARS",
        4,
        [
            _xml('<way id="1"><tag k="a" v="12345"/></way>'),
            _xml("<note>12345</note>"),
            _node_json(tags={"a": "12345"}),
        ],
    ),
    "file": ("MAX_FILE_BYTES", 20, [_two_nodes(), _node_json()]),
    "attributes": ("MAX_XML_ATTRIBUTES", 2, [_xml(NODE)]),
    "attribute_names": ("MAX_XML_ATTRIBUTE_NAMES", 3, [_xml(NODE)]),
    "element_bytes": ("MAX_JSON_ELEMENT_BYTES", 20, [_node_json()]),
    "bounds": ("MAX_BOUNDS", 1, [_xml('<bound box="1,2,3,4"/>' * 2)]),
    "json_keys": ("MAX_JSON_KEYS", 1, [b'{"version": 0.6, "elements": []}']),
    "header_bytes": (
        "MAX_JSON_HEADER_BYTES",
        12,
        [b'{"generator": "a long generator", "elements": []}'],
    ),
}


@pytest.mark.parametrize("name", sorted(OVER))
def test_criterion_3_each_limit_is_refused_by_name(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    constant, bound, files = OVER[name]
    for data in files:
        parse_osm(data)  # accepted under the real limits
    monkeypatch.setattr(limits, constant, bound)
    for data in files:
        with pytest.raises(OsmLimitError, match=constant):
            parse_osm(data)


def test_criterion_3_one_endless_tag_is_refused_before_the_parser_holds_it() -> None:
    attributes = b" ".join(b'a%d="x"' % i for i in range(30_000))
    with pytest.raises(OsmLimitError, match="MAX_XML_TOKEN_BYTES"):
        parse_osm(b"<osm><node " + attributes + b"/></osm>")
    with pytest.raises(OsmLimitError, match="MAX_XML_TOKEN_BYTES"):
        parse_osm(b'<osm><node id="' + b"1" * 400_000)
    spread = _xml("<note>x</note>" * 20_000)  # long file, short runs
    assert parse_osm(spread).nodes == {}


def test_criterion_3_oversized_and_unreadable_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(OsmFileError, match=r"'none\.osm': cannot be read"):
        read_osm(tmp_path / "none.osm")
    with pytest.raises(OsmFileError):
        read_osm(tmp_path)
    path = tmp_path / "a.osm"
    path.write_bytes(_xml(NODE))
    assert isinstance(read_osm(path), OsmExtract)
    monkeypatch.setattr(limits, "MAX_FILE_BYTES", 10)
    with pytest.raises(OsmLimitError, match="MAX_FILE_BYTES"):
        read_osm(path)


def test_criterion_3_errors_are_format_errors_with_line_and_column() -> None:
    with pytest.raises(OsmFormatError, match=r"line 3, column 3 \(node 2\): coordinate"):
        parse_osm(b'<osm>\n  <node id="1"/>\n  <node id="2" lat="99" lon="0"/>\n</osm>')
    first, second = b'{"type":"node","id":1}', b'{"type":"node","id":2,"lat":99,"lon":0}'
    with pytest.raises(OsmFormatError, match=r"line 3, column 1 \(elements\[1\], node 2\)"):
        parse_osm(b'{"elements": [\n' + first + b",\n" + second + b"]}")


# ---------------------------------------------------------------- criterion 5


@pytest.mark.parametrize(
    "text", ["51.5007292", "-0.1246254", "179.9999999", "-89.9999999", "0.0000001", "1e-7", "+.5"]
)
def test_criterion_5_coordinates_equal_the_decimal_in_the_file(text: str) -> None:
    expected = float(text)
    xml = parse_osm(_xml(f'<node id="1" lat="0" lon="{text}"/>'))
    assert math.isclose(xml.nodes[1].lon_deg, expected, rel_tol=0, abs_tol=1e-8)
    json_text = "0.5" if text == "+.5" else text  # JSON has no "+" and no bare "."
    other = parse_osm(_raw(f'{{"type": "node", "id": 1, "lat": 0, "lon": {json_text}}}'))
    assert other.nodes[1].lon_deg == xml.nodes[1].lon_deg


# ---------------------------------------------------------------- review of 5a41b97


@pytest.mark.parametrize(
    "document",
    [
        b'{"a":"' + b"\\n" * 2**20 + b'","elements":[]}',
        b'{"' + b"\\n" * 2**20 + b'":1,"elements":[]}',
        b'{"elements":[{"type":"node","x":"' + b"\\n" * 2**20 + b'"}]}',
        b'{"elements":[{"x":"' + b"\\n" * 2**20,  # never closed
    ],
    ids=["header", "key", "element", "unterminated"],
)
def test_review_a_string_of_escapes_is_limited_before_it_costs_memory(
    document: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(limits, "MAX_JSON_ELEMENT_BYTES", 64 * 1024)
    tracemalloc.start()
    try:
        with pytest.raises(OsmLimitError, match="MAX_JSON_"):
            parse_osm(document)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The reader holds no copy of the data; a backtracking pattern took 60 times the file.
    assert peak < len(document) // 4


@pytest.mark.parametrize("verb", ["ids", "tags"])
def test_review_ways_with_points_but_no_node_ids_are_read(verb: str) -> None:
    tags = '<tag k="a" v="b"/>' if verb == "tags" else ""
    xml = parse_osm(
        _xml(f'<way id="1"><nd lat="1.0" lon="2.0"/><nd/><nd lat="3.0" lon="4.0"/>{tags}</way>')
    )
    way = {"type": "way", "id": 1, "geometry": [_P, None, _Q]}
    if verb == "tags":
        way["tags"] = {"a": "b"}
    assert xml == parse_osm(_elements(way))
    assert xml.ways[1].node_ids == ()
    assert xml.way_positions(1) == (LatLon(1, 2), None, LatLon(3, 4))
    assert xml.incomplete_way_ids == (1,)
    assert xml.bounds() == GeoBounds(1, 2, 3, 4)
    with pytest.raises(OsmFormatError, match="some <nd>"):
        parse_osm(_xml('<way id="1"><nd ref="1"/><nd lat="1" lon="2"/></way>'))


def test_review_member_geometry_stays_when_the_way_has_no_node_ids() -> None:
    extract = parse_osm(
        _elements(
            {"type": "way", "id": 1, "tags": {"a": "b"}},
            {
                "type": "relation",
                "id": 2,
                "members": [{"type": "way", "ref": 1, "geometry": [_P, _Q]}],
            },
        )
    )
    member = extract.relations[2].members[0]
    assert member.geometry == (LatLon(1, 2), LatLon(3, 4))
    assert extract.member_positions(member) == member.geometry
    assert extract.missing_member_count == 0


def test_review_member_positions_reads_either_place() -> None:
    extract = parse_osm(
        _elements(
            {"type": "node", "id": 1, "lat": 1, "lon": 2},
            {"type": "way", "id": 1, "nodes": [1, 9]},
            {
                "type": "relation",
                "id": 3,
                "members": [
                    {"type": "way", "ref": 1},
                    {"type": "node", "ref": 1},
                    {"type": "way", "ref": 7},
                    {"type": "relation", "ref": 3},
                ],
            },
        )
    )
    found = [extract.member_positions(m) for m in extract.relations[3].members]
    assert found == [(LatLon(1, 2), None), (LatLon(1, 2),), (), ()]


@pytest.mark.parametrize("seed", [0, 1])
def test_review_ids_are_not_hashed_as_integers(seed: int) -> None:
    """Ids that are all equal modulo a large power of two, or modulo Python's integer hash
    modulus, share a slot in an int-keyed dict. The held keys are bytes."""
    modulus = 2**61 - 1
    ids = [seed + 1 + k * modulus for k in range(4)]  # all hash equal as ints
    assert len({hash(i) for i in ids}) == 1
    extract = parse_osm(_elements(*[{"type": "node", "id": i, "lat": 1, "lon": 2} for i in ids]))
    assert sorted(extract.nodes) == ids
    held = extract.nodes._held  # type: ignore[attr-defined]
    assert len({hash(key) for key in held}) == len(ids)


def test_review_lookups_of_absent_or_unusable_ids_raise_key_error() -> None:
    nodes = parse_osm(_xml(NODE)).nodes
    for bad in (2, 2**70, "1", None):
        with pytest.raises(KeyError):
            nodes[bad]  # type: ignore[index]
    assert 1 in nodes
    assert nodes == {1: nodes[1]}
    assert nodes.get(2) is None


def test_review_an_extract_can_be_pickled() -> None:
    extract = parse_osm(XML.encode())
    again = pickle.loads(pickle.dumps(extract))  # noqa: S301 - our own bytes
    assert again == extract
    assert again.nodes[-3].tags == extract.nodes[-3].tags
    assert repr(extract.nodes[1].tags) == "Tags({})"


def test_review_an_extreme_extract_time_is_a_format_error() -> None:
    with pytest.raises(OsmFormatError, match="extract time"):
        parse_osm(_xml('<meta osm_base="9999-12-31T23:59:59-01:00"/>'))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows opens no folder as a file")
def test_review_a_directory_leaks_no_descriptor(tmp_path: Path) -> None:
    before = os.open(tmp_path, os.O_RDONLY)
    os.close(before)
    for _ in range(3):
        with pytest.raises(OsmFileError, match="not a regular file"):
            read_osm(tmp_path)
    after = os.open(tmp_path, os.O_RDONLY)
    os.close(after)
    assert after == before  # the lowest free descriptor is the same one


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_review_fifos_special_files_and_unusable_names_are_refused(tmp_path: Path) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for path in (fifo, Path(os.devnull)):
        with pytest.raises(OsmFileError, match="not a regular file"):
            read_osm(path)
    with pytest.raises(OsmFileError, match="file name"):
        read_osm("a\0b.osm")


def test_review_points_wholly_outside_the_box_are_no_geometry() -> None:
    xml = parse_osm(
        _xml('<relation id="1"><member type="way" ref="2"><nd/><nd/></member></relation>')
    )
    member = {"type": "way", "ref": 2, "role": "", "geometry": [None, None]}
    assert xml == parse_osm(_elements({"type": "relation", "id": 1, "members": [member]}))
    assert xml.relations[1].members[0].geometry == ()
    assert xml.missing_member_count == 1


def test_review_the_notice_of_an_osm_org_export_is_kept() -> None:
    words = {"copyright": "C", "attribution": "A", "license": "L"}
    xml = parse_osm(b'<osm copyright="C" attribution="A" license="L"/>')
    assert xml.notice == "C; A; L"
    assert parse_osm(_json({**words, "elements": []})).notice == "C; A; L"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b'{"type": "FeatureCollection", "features": []}', "GeoJSON"),
        (b'{"features": [], "type": "FeatureCollection"}', "GeoJSON"),
        (b'{"elements": [{"type": "count", "id": 0}]}', "out count"),
        (b'<osm><count id="0"/></osm>', "out count"),
    ],
)
def test_review_files_of_other_kinds_are_named(data: bytes, message: str) -> None:
    with pytest.raises(OsmFormatError, match=message):
        parse_osm(data)


def test_review_one_fixture_with_everything_at_the_edges() -> None:
    low, high = -(2**63), 2**63 - 1
    xml = (
        '<?xml version="1.0" encoding="utf8"?>'
        '<osm timestamp="2020-01-01T00:00:00Z">'
        '<meta osm_base="2024-01-31T14:00:00+02:00"/>'
        '<bounds minlat="-90" minlon="179" maxlat="90" maxlon="-179"/>'
        '<bounds minlat="0" minlon="0" maxlat="1" maxlon="1"/>'
        f'<node id="{low}" lat="-90" lon="-180"/><node id="{high}" lat="90" lon="180"/>'
        '<node id="5" lat="0" lon="180"/><node id="5" lat="0" lon="-180"/>'
        '<node id="6"><tag k="a" v="b"/></node>'
        '<node id="7" visible="false"/>'
        f'<way id="30"><nd ref="{low}"/><nd ref="6" lat="1" lon="2"/><nd ref="88"/></way>'
        '<way id="31"><nd ref="7" lat="1" lon="2"/><nd ref="77"/></way>'
        '<way id="3"><nd ref="99"/></way>'
        '<way id="4"><center lat="1" lon="2"/></way>'
        '<relation id="40"><center lat="5" lon="6"/>'
        '<member type="way" ref="30" role="r"><nd lat="-90" lon="-180"/>'
        '<nd lat="1" lon="2"/><nd/></member><tag k="type" v="x"/></relation>'
        "</osm>"
    )
    extract = parse_osm(xml.encode())
    assert extract.timestamp == datetime(2024, 1, 31, 12, tzinfo=UTC)
    assert extract.declared_bounds == (GeoBounds(-90, 179, 90, -179), GeoBounds(0, 0, 1, 1))
    assert extract.nodes[low].lat_deg == -90
    assert extract.nodes[high].lon_deg == 180
    assert extract.merged_duplicates == 1
    assert extract.nodes[6].tags == {"a": "b"}  # position from the way, tags from the node
    assert 7 not in extract.nodes  # deleted stays deleted
    assert extract.skipped_deleted == 1
    assert extract.ways[4].center == LatLon(1, 2)  # an element with only a centre is kept
    assert extract.incomplete_way_ids == (3, 4, 30, 31)
    relation = extract.relations[40]
    assert relation.tags == {"type": "x"}
    assert relation.center == LatLon(5, 6)
    assert relation.members[0].geometry == ()


@pytest.mark.parametrize("kind", ["node", "way", "relation"])
def test_review_an_id_cannot_return_after_a_deleted_element(kind: str) -> None:
    live = {"node": _n(), "way": _w(), "relation": _r()}[kind]
    gone = {"type": kind, "id": 1, "visible": False}
    with pytest.raises(OsmFormatError, match="deleted"):
        parse_osm(_elements(gone, live))


def test_review_positions_a_resolution_step_apart_are_two_positions() -> None:
    with pytest.raises(OsmFormatError, match="position"):
        parse_osm(_elements(_n(), _n(lat=1.0000001)))


@pytest.mark.parametrize("fmt", ["xml", "json"])
@pytest.mark.parametrize("kind", ["node", "way", "relation"])
def test_review_copies_of_different_versions_are_refused(kind: str, fmt: str) -> None:
    element = {"node": _n(), "way": _w(), "relation": _r()}[kind]

    def data(*versions: int | None) -> bytes:
        copies = [{**element, **({} if v is None else {"version": v})} for v in versions]
        if fmt == "json":
            return _elements(*copies)
        xml = []
        for copy in copies:
            text = _as_xml(copy)
            if "version" in copy:
                text = text.replace(' id="1"', f' id="1" version="{copy["version"]}"', 1)
            xml.append(text)
        return _xml("".join(xml))

    assert parse_osm(data(3, 3)).merged_duplicates == 1
    assert parse_osm(data(3, None)) == parse_osm(data(None, 4))  # versions are not kept
    with pytest.raises(OsmFormatError, match=f"{kind} id 1 .*version 3 and version 4"):
        parse_osm(data(3, None, 4))
