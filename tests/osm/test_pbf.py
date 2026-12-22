"""WP-2.10a-2: OSM PBF. Fixtures are built here from the published format
(https://wiki.openstreetmap.org/wiki/PBF_Format); no file comes from anywhere else.

``HAND_WRITTEN`` is typed byte by byte against ``fileformat.proto`` and ``osmformat.proto``,
so that the reader is not only checked against the writer below. Neither is a check against a
file from real software; that is still open.
"""

import contextlib
import os
import tracemalloc
import zlib
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from xml.etree import ElementTree

import pytest

from orss.errors import OsmError, OsmFormatError, OsmLimitError
from orss.osm import LatLon, limits, parse_osm, read_osm

# ---------------------------------------------------------------- hand-written bytes

HAND_WRITTEN = bytes.fromhex(
    # --- int32 length of the BlobHeader, big-endian
    "0000000d"
    # BlobHeader { 1 type: "OSMHeader"; 3 datasize: 30 }
    "0a09"
    "4f534d486561646572"
    "181e"
    # Blob { 1 raw: 28 bytes }
    "0a1c"
    # HeaderBlock { 4 required_features: "OsmSchema-V0.6"; 4 required_features: "DenseNodes" }
    "220e"
    "4f736d536368656d612d56302e36"
    "220a"
    "44656e73654e6f646573"
    # --- BlobHeader { 1 type: "OSMData"; 3 datasize: 88 }
    "0000000b"
    "0a07"
    "4f534d44617461"
    "1858"
    # Blob { 1 raw: 86 bytes } holding one PrimitiveBlock
    "0a56"
    # 1 stringtable { 1 s: ""; 1 s: "highway"; 1 s: "path" }
    "0a11"
    "0a00"
    "0a07"
    "68696768776179"
    "0a04"
    "70617468"
    # 2 primitivegroup { 2 dense: DenseNodes, 21 bytes }
    "1217"
    "1215"
    "0a02"
    "0a04"  # 1 id: deltas +5, +2 (zigzag 10, 4): ids 5, 7
    "4202"
    "0204"  # 8 lat: deltas +1, +2: 1 and 3 units
    "4a05"
    "ffb38913"
    "03"  # 9 lon: deltas -20000000, -2
    "5204"
    "01020000"  # 10 keys_vals: node 5 highway=path, end; node 7 none
    # 2 primitivegroup { 3 ways: Way { 1 id: 9 } }
    "120f"
    "1a0d"
    "0809"
    "120101"  # 2 keys: [1]
    "1a0102"  # 3 vals: [2]
    "4203"
    "0a0403"  # 8 refs: deltas +5, +2, -2: 5, 7, 5
    # 2 primitivegroup { 4 relations: Relation { 1 id: 3 } }
    "120d"
    "220b"
    "0803"
    "420100"  # 8 roles_sid: [0], the empty string
    "4a0112"  # 9 memids: +9
    "520101"  # 10 types: [WAY = 1]
    "880164"  # 17 granularity: 100 (nanodegrees)
    "980180"
    "94ebdc03"  # 19 lat_offset: 1000000000 (1 degree)
)

HAND_XML = """<osm>
 <node id="5" lat="1.0000001" lon="-2.0"><tag k="highway" v="path"/></node>
 <node id="7" lat="1.0000003" lon="-2.0000002"/>
 <way id="9"><nd ref="5"/><nd ref="7"/><nd ref="5"/><tag k="highway" v="path"/></way>
 <relation id="3"><member type="way" ref="9" role=""/></relation>
</osm>"""


def test_hand_written_bytes_equal_the_xml() -> None:
    extract = parse_osm(HAND_WRITTEN)
    assert extract == parse_osm(HAND_XML.encode())
    assert (extract.nodes[7].lat_deg, extract.nodes[7].lon_deg) == (1.0000003, -2.0000002)


# ---------------------------------------------------------------- a minimal writer


def varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def zig(value: int) -> int:
    return (value << 1) ^ (value >> 63)


def num(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def raw(field: int, payload: bytes) -> bytes:
    return varint(field << 3 | 2) + varint(len(payload)) + payload


def packed(field: int, values: list[int]) -> bytes:
    return raw(field, b"".join(map(varint, values)))


def delta(field: int, values: list[int]) -> bytes:
    steps = [b - a for a, b in zip([0, *values], values, strict=False)]
    return packed(field, [zig(s) for s in steps])


def blob(kind: bytes, content: bytes, *, compress: bool = True) -> bytes:
    body = num(2, len(content)) + raw(3, zlib.compress(content)) if compress else raw(1, content)
    header = raw(1, kind) + num(3, len(body))
    return len(header).to_bytes(4, "big") + header + body


def header_block(*extra: bytes, features: tuple[str, ...] = ()) -> bytes:
    named = features or ("OsmSchema-V0.6", "DenseNodes")
    return b"".join(raw(4, f.encode()) for f in named) + b"".join(extra)


def data_block(strings: list[str], *groups: bytes, **scale: int) -> bytes:
    fields = {"granularity": 17, "lat_offset": 19, "lon_offset": 20}
    table = b"".join(raw(1, s.encode()) for s in ["", *strings])
    body = raw(1, table) + b"".join(raw(2, g) for g in groups)
    return body + b"".join(num(fields[k], v) for k, v in scale.items())


def dense(
    ids: list[int], lats: list[int], lons: list[int], tags: list[int], *extra: bytes
) -> bytes:
    body = delta(1, ids) + delta(8, lats) + delta(9, lons) + packed(10, tags)
    return raw(2, body + b"".join(extra))


def node(element_id: int, lat: int, lon: int, *extra: bytes) -> bytes:
    body = num(1, zig(element_id)) + num(8, zig(lat)) + num(9, zig(lon))
    return raw(1, body + b"".join(extra))


def way(element_id: int, refs: list[int], *extra: bytes) -> bytes:
    return raw(3, num(1, element_id) + delta(8, refs) + b"".join(extra))


def relation(element_id: int, members: list[tuple[int, int, int]], *extra: bytes) -> bytes:
    """Members are (kind, ref, role string index)."""
    body = num(1, element_id) + packed(8, [m[2] for m in members])
    body += delta(9, [m[1] for m in members]) + packed(10, [m[0] for m in members])
    return raw(4, body + b"".join(extra))


def tags(*pairs: tuple[int, int]) -> bytes:
    return packed(2, [k for k, _ in pairs]) + packed(3, [v for _, v in pairs])


INVISIBLE = raw(4, num(1, 2) + num(6, 0))


def pbf(*blocks: bytes, header: bytes | None = None, compress: bool = True) -> bytes:
    head = header_block() if header is None else header
    out = blob(b"OSMHeader", head, compress=compress)
    return out + b"".join(blob(b"OSMData", b, compress=compress) for b in blocks)


# ---------------------------------------------------------------- equality with XML

XML = """<osm generator="hand">
 <meta osm_base="2024-01-31T12:00:00Z"/>
 <bounds minlat="-10.5" minlon="-20.25" maxlat="10.001" maxlon="20.001"/>
 <node id="1" lat="10.0000001" lon="20.0000002"/>
 <node id="2" lat="-10.0001" lon="-20.0"/>
 <node id="-3" lat="10.0001" lon="20.0001">
  <tag k="name" v="Caf\u00e9 &amp; &lt;B\u00e4cker&gt; \U0001f33b"/><tag k="\u540d\u524d" v=""/>
 </node>
 <node id="4" visible="false"/>
 <node id="6" lat="51.5007292" lon="-0.1246254"/>
 <way id="10">
  <nd ref="1"/><nd ref="2"/><nd ref="-3"/><nd ref="1"/><tag k="building" v="yes"/>
 </way>
 <way id="-11"><nd ref="2"/><nd ref="99"/></way>
 <way id="12" visible="false"/>
 <relation id="100">
  <member type="way" ref="10" role="outer"/><member type="way" ref="-11" role=""/>
  <member type="node" ref="-3" role="entrance"/><tag k="type" v="multipolygon"/>
 </relation>
 <relation id="-101">
  <member type="relation" ref="100" role="part"/><member type="relation" ref="-101" role="self"/>
 </relation>
</osm>"""

_STRINGS = [
    "name",
    "Caf\u00e9 & <B\u00e4cker> \U0001f33b",
    "\u540d\u524d",
    "building",
    "yes",
    "outer",
    "entrance",
    "type",
    "multipolygon",
    "part",
    "self",
]
_S = {s: i for i, s in enumerate(["", *_STRINGS])}


def _fixture(*, compress: bool = True, plain_nodes: bool = False) -> bytes:
    seconds = int(datetime(2024, 1, 31, 12, tzinfo=UTC).timestamp())
    box = num(1, zig(-20_250_000_000)) + num(2, zig(20_001_000_000))
    box += num(3, zig(10_001_000_000)) + num(4, zig(-10_500_000_000))
    header = header_block(raw(1, box), raw(16, b"hand"), num(32, seconds))
    name = (_S["name"], _S["Caf\u00e9 & <B\u00e4cker> \U0001f33b"])
    empty = (_S["\u540d\u524d"], 0)
    ids = [1, 2, -3, 4]
    lats = [100_000_001, -100_001_000, 100_001_000, 0]
    lons = [200_000_002, -200_000_000, 200_001_000, 0]
    if plain_nodes:
        nodes = b"".join(
            [
                node(1, lats[0], lons[0]),
                node(2, lats[1], lons[1]),
                node(-3, lats[2], lons[2], tags(name, empty)),
                node(4, 0, 0, INVISIBLE),
            ]
        )
    else:
        # In keys_vals a key of 0 ends a node's tags; an empty value may be string 0.
        flat = [0, 0, *name, *empty, 0, 0]
        nodes = dense(ids, lats, lons, flat, raw(5, packed(6, [1, 1, 1, 0])))
    first = data_block(_STRINGS, nodes)
    # A block with its own scale: 1000 nanodegrees, and offsets that are not multiples of it.
    other = data_block(
        [],
        node(6, 1_500_729, -124_625),
        granularity=1000,
        lat_offset=50_000_000_200,
        lon_offset=-400,
    )
    ways = data_block(
        _STRINGS,
        way(10, [1, 2, -3, 1], tags((_S["building"], _S["yes"])))
        + way(-11, [2, 99])
        + way(12, [], INVISIBLE),
        relation(
            100,
            [(1, 10, _S["outer"]), (1, -11, 0), (0, -3, _S["entrance"])],
            tags((_S["type"], _S["multipolygon"])),
        )
        + relation(-101, [(2, 100, _S["part"]), (2, -101, _S["self"])]),
    )
    return pbf(first, other, ways, header=header, compress=compress)


@pytest.mark.parametrize("plain_nodes", [False, True])
@pytest.mark.parametrize("compress", [False, True])
def test_pbf_equals_the_xml_of_the_same_area(compress: bool, plain_nodes: bool) -> None:
    extract = parse_osm(_fixture(compress=compress, plain_nodes=plain_nodes))
    assert extract == parse_osm(XML.encode())
    # Exactly the float of the decimal text, through granularity 1000 and both offsets.
    assert (extract.nodes[6].lat_deg, extract.nodes[6].lon_deg) == (51.5007292, -0.1246254)
    assert extract.skipped_deleted == 2
    assert extract.missing_node_ids == (99,)


def test_pbf_is_read_from_a_file_and_unknown_blocks_and_fields_are_skipped(
    tmp_path: Path,
) -> None:
    data = blob(b"OSMHeader", header_block(num(99, 1), varint(98 << 3 | 1) + b"\0" * 8))
    data += blob(b"Other", b"anything")
    data += blob(b"OSMData", data_block([], node(1, 0, 0)) + varint(97 << 3 | 5) + b"\0" * 4)
    path = tmp_path / "a.osm.pbf"
    path.write_bytes(data)
    assert list(read_osm(path).nodes) == [1]


def test_locations_on_ways_give_the_node_positions() -> None:
    header = header_block(raw(5, b"LocationsOnWays"))
    located = delta(9, [10_000_000, 30_000_000]) + delta(10, [20_000_000, 40_000_000])
    extract = parse_osm(pbf(data_block([], way(5, [1, 2], located)), header=header))
    assert extract.way_positions(5) == (LatLon(1, 2), LatLon(3, 4))
    assert extract.incomplete_way_ids == ()


def test_dense_nodes_without_tags_and_repeated_elements() -> None:
    group = dense([1, 2], [0, 0], [0, 0], [])
    extract = parse_osm(pbf(data_block([], group), data_block([], group)))
    assert sorted(extract.nodes) == [1, 2]
    assert extract.merged_duplicates == 2
    with pytest.raises(OsmFormatError, match=r"block 3 at byte \d+, node 1.*position"):
        parse_osm(pbf(data_block([], group), data_block([], node(1, 5, 0))))


def _versioned(version: int) -> bytes:
    return raw(4, num(1, version))


@pytest.mark.parametrize("kind", ["node", "dense", "way", "relation"])
def test_pbf_copies_of_different_versions_are_refused(kind: str) -> None:
    def data(*versions: int) -> bytes:
        def one(v: int) -> bytes:
            if kind == "dense":
                return dense([1], [0], [0], [], raw(5, packed(1, [v])))
            if kind == "node":
                return node(1, 0, 0, _versioned(v))
            if kind == "way":
                return way(1, [2], _versioned(v))
            return relation(1, [(0, 2, 0)], _versioned(v))

        return pbf(*[data_block([], one(v)) for v in versions])

    assert parse_osm(data(3, 3)).merged_duplicates == 1
    assert parse_osm(data(3, -1)).merged_duplicates == 1  # -1: no version
    with pytest.raises(OsmFormatError, match="version 3 and version 4"):
        parse_osm(data(3, 4))


# ---------------------------------------------------------------- review of 8b138e6


def test_a_packed_field_in_several_pieces_is_joined() -> None:
    """S1: deltas run on across the pieces, and a number given unpacked joins them."""
    refs = delta(8, [5, 6]) + packed(8, [zig(1)]) + num(8, zig(1))
    keys = num(2, 1) + packed(2, [3]) + packed(3, [2]) + num(3, 4)
    split = raw(3, num(1, 1) + refs + keys)
    member = raw(4, num(1, 2) + num(8, 1) + packed(8, [1]) + num(9, zig(1)) + packed(9, [zig(1)])
                 + num(10, 0) + packed(10, [1]))  # fmt: skip
    # one group of dense nodes in two DenseNodes messages' worth of columns
    columns = delta(1, [1, 2]) + num(1, zig(1)) + num(8, 0) + packed(8, [0, 0])
    columns += packed(9, [0, 0]) + num(9, 0)
    extract = parse_osm(pbf(data_block(["a", "b", "c", "d"], split, member, raw(2, columns))))
    assert extract.ways[1].node_ids == (5, 6, 7, 8)
    assert dict(extract.ways[1].tags) == {"a": "b", "c": "d"}
    assert [(m.kind, m.ref, m.role) for m in extract.relations[2].members] == [
        ("node", 1, "a"),
        ("way", 2, "a"),
    ]
    assert sorted(extract.nodes) == [1, 2, 3]


def test_empty_info_columns_are_absent_ones() -> None:
    info = raw(5, raw(1, b"") + raw(6, b""))
    assert sorted(parse_osm(pbf(data_block([], dense([1], [0], [0], [], info)))).nodes) == [1]


def test_fields_of_every_wire_type_are_skipped() -> None:
    unknown = (
        num(90, 1)
        + varint(91 << 3 | 1)
        + b"\x07" * 8
        + varint(92 << 3 | 5)
        + b"\x07" * 4
        + raw(93, b"text")
        + varint(94 << 3 | 3)
        + num(1, 2)
        + varint(95 << 3 | 3)
        + varint(95 << 3 | 4)
        + varint(94 << 3 | 4)
    )
    extract = parse_osm(pbf(data_block([], node(1, 2, 3, unknown)) + unknown))
    assert sorted(extract.nodes) == [1]


def test_each_block_has_its_own_string_table() -> None:
    def one(i: int) -> bytes:
        return node(i, 0, 0, tags((1, 2)))

    extract = parse_osm(pbf(data_block(["a", "b"], one(1)), data_block(["c", "d"], one(2))))
    assert [dict(extract.nodes[i].tags) for i in (1, 2)] == [{"a": "b"}, {"c": "d"}]


def test_offsets_may_be_negative_and_each_coordinate_has_its_own_range() -> None:
    block = data_block([], node(1, 0, 0), lat_offset=-1_000_000_000, lon_offset=120_000_000_000)
    found = parse_osm(pbf(block)).nodes[1]
    assert (found.lat_deg, found.lon_deg) == (-1.0, 120.0)
    for offsets in ({"lat_offset": 91_000_000_000}, {"lon_offset": 181_000_000_000}):
        with pytest.raises(OsmFormatError, match="out of range"):
            parse_osm(pbf(data_block([], node(1, 0, 0), **offsets)))


def test_an_undefined_way_location_is_a_missing_node() -> None:
    """libosmium writes 2147483647 for a location it does not have."""
    header = header_block(raw(5, b"LocationsOnWays"))
    located = delta(9, [10, 2**31 - 1]) + delta(10, [20, 2**31 - 1])
    extract = parse_osm(pbf(data_block([], way(5, [1, 2], located)), header=header))
    assert extract.missing_node_ids == (2,)
    assert sorted(extract.nodes) == [1]


def test_way_locations_count_as_references(monkeypatch: pytest.MonkeyPatch) -> None:
    located = delta(9, [1, 2]) + delta(10, [1, 2])
    data = pbf(data_block([], way(5, [1, 2], located)))
    monkeypatch.setattr(limits, "MAX_REFERENCES", 4)
    parse_osm(data)
    monkeypatch.setattr(limits, "MAX_REFERENCES", 3)
    with pytest.raises(OsmLimitError, match="MAX_REFERENCES"):
        parse_osm(data)


def test_a_block_is_never_inflated_beyond_its_stated_size() -> None:
    bomb = zlib.compress(bytes(64 * 2**20), 9)
    data = _raw_blob(num(2, 100) + raw(3, bomb))
    tracemalloc.start()
    try:
        with pytest.raises(OsmFormatError, match="stated 100 bytes"):
            parse_osm(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * 2**20


def test_an_error_between_dense_nodes_blames_no_node() -> None:
    cut = raw(1, b"\x02\x80") + raw(8, b"\0\0") + raw(9, b"\0\0")
    with pytest.raises(OsmFormatError, match="cut short") as caught:
        parse_osm(_data(raw(2, cut)))
    assert "node 1" not in str(caught.value)


_LONG = "é" * 40
_TWO_TAGS = node(1, 0, 0, tags((1, 1), (2, 2)))
_WAY = way(1, [1, 2, 3])
_MEMBERS = raw(4, num(1, 1) + packed(8, [0, 0]) + delta(9, [1, 2]) + packed(10, [0, 0]))
_BLOCK = data_block(["a", "b"], node(1, 0, 0), node(2, 0, 0))
_ONE = pbf(_BLOCK, compress=False)


def test_a_deleted_relation_an_unpacked_long_number_and_no_header() -> None:
    gone = raw(4, num(1, 9) + raw(4, num(6, 0)))
    extract = parse_osm(pbf(data_block([], gone, way(1, [], num(8, zig(300))))))
    assert extract.skipped_deleted == 1
    assert extract.ways[1].node_ids == (300,)
    with pytest.raises(OsmFormatError, match="no OSMHeader"):
        parse_osm(blob(b"Other", b""))


def test_a_file_that_grows_after_it_was_measured_is_still_limited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "area.osm.pbf"
    path.write_bytes(pbf(data_block([])))
    real = os.fstat

    def smaller(fd: int) -> os.stat_result:
        found = list(real(fd))
        found[6] = 1  # st_size
        return os.stat_result(found)

    monkeypatch.setattr(os, "fstat", smaller)
    monkeypatch.setattr(limits, "MAX_FILE_BYTES", 40)
    with pytest.raises(OsmLimitError, match="MAX_FILE_BYTES"):
        read_osm(path)


def test_a_group_entry_of_another_kind_is_skipped() -> None:
    changeset = raw(5, num(1, 7))
    assert sorted(parse_osm(pbf(data_block([], changeset, node(1, 0, 0)))).nodes) == [1]


# limit: (a file, the value at which it is just accepted)
BOUNDARIES: dict[str, tuple[bytes, int]] = {
    "MAX_FILE_BYTES": (_ONE, len(_ONE)),
    "MAX_ELEMENTS": (pbf(_BLOCK), 2),
    "MAX_REFERENCES": (pbf(data_block([], _WAY)), 3),
    "MAX_WAY_NODES": (pbf(data_block([], _WAY)), 3),
    "MAX_RELATION_MEMBERS": (pbf(data_block([], _MEMBERS)), 2),
    "MAX_TOTAL_TAGS": (pbf(data_block(["a", "b"], _TWO_TAGS)), 2),
    "MAX_TAGS_PER_ELEMENT": (pbf(data_block(["a", "b"], _TWO_TAGS)), 2),
    "MAX_TEXT_CHARS": (pbf(data_block([_LONG], node(1, 0, 0, tags((1, 1))))), 40),
    "MAX_TOTAL_TEXT_CHARS": (
        pbf(data_block(["ab", "cde"], _TWO_TAGS)),
        len("OsmSchema-V0.6DenseNodesabcde"),  # the header's strings count too
    ),
    "MAX_PBF_STRINGS": (pbf(data_block(["a", "b"])), 3),  # with the empty string
    "MAX_PBF_BLOB_BYTES": (
        pbf(data_block(["x" * 200]), compress=False),
        len(raw(1, data_block(["x" * 200]))),  # the blob as stored
    ),
    "MAX_PBF_DATA_BYTES": (pbf(_BLOCK), len(header_block()) + len(_BLOCK)),
}


@pytest.mark.parametrize("name", sorted(BOUNDARIES))
def test_each_limit_is_accepted_at_its_boundary_and_refused_beyond(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, needed = BOUNDARIES[name]
    monkeypatch.setattr(limits, name, needed)
    parse_osm(data)
    monkeypatch.setattr(limits, name, needed - 1)
    with pytest.raises(OsmLimitError, match=name):
        parse_osm(data)


@pytest.mark.parametrize("name", ["MAX_PBF_HEADER_BYTES", "MAX_PBF_FIELDS"])
def test_header_and_work_limits_at_their_boundaries(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = pbf(data_block([], dense([1], [0], [0], [])))

    def reads(value: int) -> bool:
        monkeypatch.setattr(limits, name, value)
        try:
            parse_osm(data)
        except OsmLimitError:
            return False
        return True

    needed = next(n for n in range(1, 1000) if reads(n))
    monkeypatch.setattr(limits, name, needed - 1)
    with pytest.raises(OsmLimitError, match=name):
        parse_osm(data)
    if name == "MAX_PBF_FIELDS":
        assert needed > 32 + 4  # a block and an entry at least


def test_empty_entries_cost_work_and_are_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    """B1: a group of empty dense node messages."""
    monkeypatch.setattr(limits, "MAX_PBF_FIELDS", 10_000)
    with pytest.raises(OsmLimitError, match="MAX_PBF_FIELDS"):
        parse_osm(pbf(data_block([], b"\x12\x00" * 5000)))


# ---------------------------------------------------------------- hostile and broken

GOOD = pbf(data_block(["a"], node(1, 0, 0, tags((1, 1)))))
_HEAD = pbf()


def _data(*groups: bytes, strings: tuple[str, ...] = ("a",)) -> bytes:
    return pbf(data_block(list(strings), *groups))


def _raw_blob(body: bytes, kind: bytes = b"OSMData") -> bytes:
    header = raw(1, kind) + num(3, len(body))
    return _HEAD + len(header).to_bytes(4, "big") + header + body


def _head_only(header: bytes) -> bytes:
    return blob(b"OSMHeader", header)


REFUSED: dict[str, tuple[bytes, str]] = {
    "cut_length": (_HEAD + b"\0\0", "truncated"),
    "cut_header": (_HEAD + b"\0\0\0\x20ab", "truncated"),
    "cut_blob": (GOOD[:-4], "truncated"),
    "no_header": (blob(b"OSMData", data_block([])) + _HEAD, "before the header"),
    "second_header": (_HEAD + _HEAD, "second header"),
    "feature": (
        _head_only(header_block(features=("OsmSchema-V0.6", "Sorted-Magic"))),
        "requires 'Sorted-Magic'",
    ),
    "history": (
        _head_only(header_block(features=("OsmSchema-V0.6", "HistoricalInformation"))),
        "requires 'HistoricalInformation'",
    ),
    "lzma": (_raw_blob(num(2, 4) + raw(4, b"xxxx")), "lzma"),
    "zstd": (_raw_blob(num(2, 4) + raw(7, b"xxxx")), "zstd"),
    "no_data": (_raw_blob(num(2, 4)), "exactly one"),
    "two_data": (_raw_blob(raw(1, b"") + raw(3, b"")), "exactly one"),
    "bad_zlib": (_raw_blob(num(2, 4) + raw(3, b"nonsense")), "bad zlib"),
    "short_zlib": (_raw_blob(num(2, 9) + raw(3, zlib.compress(b"ab"))), "stated 9 bytes"),
    "bomb": (_raw_blob(num(2, 9) + raw(3, zlib.compress(bytes(10**6)))), "stated 9 bytes"),
    "cut_zlib": (_raw_blob(num(2, 100) + raw(3, zlib.compress(bytes(100))[:-4])), "inflate"),
    "after_zlib": (_raw_blob(num(2, 2) + raw(3, zlib.compress(b"ab") + b"x")), "inflate"),
    "long_varint": (_raw_blob(raw(1, b"\xff" * 11)), "longer than 64 bits"),
    "varint_over_64": (_raw_blob(raw(1, b"\xff" * 9 + b"\x7f")), "longer than 64 bits"),
    "cut_varint": (_raw_blob(raw(1, b"\xff")), "cut short"),
    "overlong_field": (_raw_blob(raw(1, b"\x0a\x7f")), "longer than the message"),
    "wire_type": (_raw_blob(raw(1, b"\x0e")), "wire type 6"),
    "table_shape": (_raw_blob(raw(1, num(1, 1))), "string table"),
    "group_shape": (_raw_blob(raw(1, num(2, 1))), "primitive group is not"),
    "entry_shape": (_data(num(1, 1)), "entry is not"),
    "granularity": (pbf(data_block([], granularity=0)), "granularity"),
    "bad_utf8": (
        pbf(raw(1, raw(1, b"") + raw(1, b"\xff")) + raw(2, node(1, 0, 0, tags((1, 1))))),
        "UTF-8",
    ),
    "string_index": (_data(node(1, 0, 0, tags((1, 7)))), "string 7"),
    "more_keys": (_data(node(1, 0, 0, packed(2, [1]))), "more tag keys"),
    "more_values": (_data(node(1, 0, 0, packed(3, [1]))), "more tag values"),
    "duplicate_tag": (_data(node(1, 0, 0, tags((1, 1), (1, 1)))), "appears twice"),
    "lat_range": (_data(node(1, 900_000_001, 0)), r"node 1: .*out of range"),
    "huge_coordinate": (_data(node(1, 2**62, 0)), "out of range"),
    "huge_id": (_data(dense([2**62, 2**63], [0, 0], [0, 0], [])), "64-bit"),
    "no_id": (_data(raw(1, num(8, 0) + num(9, 0))), r"field 1 \(id\) is missing"),
    "no_lat": (_data(raw(1, num(1, 2) + num(9, 0))), r"field 8 \(lat\) is missing"),
    "fixed64_refs": (
        _data(raw(3, num(1, 1) + varint(8 << 3 | 1) + b"\x02" * 8)),
        "field 8 has a fixed width",
    ),
    "fixed32_refs": (
        _data(raw(3, num(1, 1) + varint(8 << 3 | 5) + b"\x02" * 4)),
        "field 8 has a fixed width",
    ),
    "fixed_id": (_data(raw(1, varint(1 << 3 | 5) + b"\x02" * 4)), "field 1 has a fixed width"),
    "fixed_string": (
        _raw_blob(raw(1, raw(1, varint(1 << 3 | 5) + b"abcd"))),
        "field 1 has a fixed width",
    ),
    "type_as_number": (pbf() + (4).to_bytes(4, "big") + num(1, 2) + num(3, 0), "not bytes"),
    "open_group": (_raw_blob(raw(1, varint(1 << 3 | 3))), "does not end"),
    "stray_group_end": (_raw_blob(raw(1, varint(1 << 3 | 4))), "did not start"),
    "deep_groups": (_raw_blob(raw(1, varint(1 << 3 | 3) * 9)), "too deeply"),
    "no_type": (pbf() + (2).to_bytes(4, "big") + num(3, 0), "block's type"),
    "raw_size": (_raw_blob(num(2, 7) + raw(1, b"")), "raw_size is not"),
    "bzip2": (_raw_blob(num(2, 4) + raw(5, b"xxxx")), "bzip2"),
    "lz4": (_raw_blob(num(2, 4) + raw(6, b"xxxx")), "lz4"),
    "two_features": (
        _head_only(header_block(features=("Magic-1", "Magic-2"))),
        "'Magic-1', 'Magic-2'",
    ),
    "cut_first_block": (pbf()[:3], "truncated"),
    "data_first": (blob(b"OSMData", data_block([])), "before the header"),
    "dense_short": (_data(dense([1, 2], [0], [0, 0], [])), "fewer coordinates"),
    "dense_long": (_data(dense([1], [0, 0], [0], [])), "different lengths"),
    "dense_tags_short": (_data(dense([1], [0], [0], [1])), "end early"),
    "dense_tags_long": (_data(dense([1], [0], [0], [0, 1])), "different lengths"),
    "dense_visible": (
        _data(dense([1, 2], [0, 0], [0, 0], [], raw(5, packed(6, [1])))),
        "fewer 'visible'",
    ),
    "way_locations_short": (_data(way(1, [1, 2], delta(9, [0]), delta(10, [0]))), "fewer node"),
    "way_locations_long": (
        _data(way(1, [1], delta(9, [0, 0]), delta(10, [0, 0]))),
        "more node locations",
    ),
    "dense_versions": (
        _data(dense([1, 2], [0, 0], [0, 0], [], raw(5, packed(1, [1])))),
        "fewer versions",
    ),
    "member_type": (_data(relation(1, [(3, 1, 0)])), "member type 3"),
    "member_short": (_data(raw(4, num(1, 1) + delta(9, [1]))), "fewer member roles"),
    "member_long": (_data(raw(4, num(1, 1) + packed(8, [0]))), "more member roles"),
    "time": (_head_only(header_block(num(32, 2**62))), "not a date"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_hostile_and_broken_pbf_is_refused_with_the_block(name: str) -> None:
    data, message = REFUSED[name]
    with pytest.raises(OsmError, match=message) as caught:
        parse_osm(data, name="f")
    assert str(caught.value).startswith("f: block ")
    assert len(str(caught.value)) < 500


_TWO_TAGS = tags((1, 1), (2, 2))
OVER = {
    "file": ("MAX_FILE_BYTES", 20, GOOD),
    "header": ("MAX_PBF_HEADER_BYTES", 5, GOOD),
    "blob": ("MAX_PBF_BLOB_BYTES", 10, GOOD),
    "inflated": ("MAX_PBF_BLOB_BYTES", 2000, pbf(data_block(["x" * 100] * 100))),
    "data": ("MAX_PBF_DATA_BYTES", 40, GOOD),
    "data_raw": ("MAX_PBF_DATA_BYTES", 20, pbf(compress=False)),
    "strings": ("MAX_PBF_STRINGS", 1, GOOD),
    "text": ("MAX_TEXT_CHARS", 20, _data(node(1, 0, 0, tags((1, 1))), strings=("a" * 90,))),
    "elements": ("MAX_ELEMENTS", 1, _data(node(1, 0, 0) + node(2, 0, 0))),
    "way_nodes": ("MAX_WAY_NODES", 1, _data(way(1, [1, 2]))),
    "members": ("MAX_RELATION_MEMBERS", 1, _data(relation(1, [(0, 1, 0), (0, 2, 0)]))),
    "references": ("MAX_REFERENCES", 1, _data(way(1, [1, 2]))),
    "tags": ("MAX_TAGS_PER_ELEMENT", 1, _data(node(1, 0, 0, _TWO_TAGS), strings=("a", "b"))),
}


@pytest.mark.parametrize("name", sorted(OVER))
def test_each_pbf_limit_is_refused_by_name(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    constant, bound, data = OVER[name]
    parse_osm(data)
    monkeypatch.setattr(limits, constant, bound)
    with pytest.raises(OsmLimitError, match=constant):
        parse_osm(data)


def test_damaged_bytes_never_escape_as_another_exception() -> None:
    data = _fixture(compress=False)
    for at in range(len(data)):
        for byte in (0x00, 0xFF, data[at] ^ 0x01):
            with contextlib.suppress(OsmError):
                parse_osm(data[:at] + bytes([byte]) + data[at + 1 :])
        with contextlib.suppress(OsmError):
            parse_osm(data[:at])


# ---------------------------------------------------------------- a real extract


def _write_as_pbf(xml: bytes) -> bytes:
    """Every printed element of an XML extract, in file order, through the writer above.

    The XML is read with ElementTree, not with the reader under test; coordinates go from
    their decimal text to units of 100 nanodegrees exactly.
    """
    root = ElementTree.fromstring(xml)  # noqa: S314 - the developer's own extract
    elements = [e for e in root if e.tag in ("node", "way", "relation")]

    def units(value: str) -> int:
        scaled = Decimal(value) * 10_000_000
        assert scaled == int(scaled), "more than seven decimals"
        return int(scaled)

    def block(run: Iterable[ElementTree.Element]) -> bytes:
        strings: dict[str, int] = {"": 0}

        def sid(value: str) -> int:
            return strings.setdefault(value, len(strings))

        out = []
        for element in run:
            found = element.findall("tag")
            own = tags(*[(sid(t.attrib["k"]), sid(t.attrib["v"])) for t in found])
            element_id = int(element.attrib["id"])
            if element.tag == "node":
                lat, lon = units(element.attrib["lat"]), units(element.attrib["lon"])
                out.append(node(element_id, lat, lon, own))
            elif element.tag == "way":
                refs = [int(n.attrib["ref"]) for n in element.findall("nd")]
                out.append(way(element_id, refs, own))
            else:
                kinds = ("node", "way", "relation")
                members = [
                    (kinds.index(m.attrib["type"]), int(m.attrib["ref"]), sid(m.attrib["role"]))
                    for m in element.findall("member")
                ]
                out.append(relation(element_id, members, own))
        return data_block(list(strings)[1:], b"".join(out))

    blocks = []
    for _, run in groupby(elements, key=lambda e: e.tag):
        same = list(run)
        blocks.extend(block(same[i : i + 8000]) for i in range(0, len(same), 8000))
    meta = root.find("meta")
    extra = [raw(16, root.attrib["generator"].encode())] if "generator" in root.attrib else []
    if meta is not None:
        extra.append(num(32, int(datetime.fromisoformat(meta.attrib["osm_base"]).timestamp())))
    return pbf(*blocks, header=header_block(*extra))


@pytest.mark.external
@pytest.mark.skipif(not os.environ.get("ORSS_OSM_EXTRACT"), reason="ORSS_OSM_EXTRACT is not set")
def test_a_real_extract_written_as_pbf_reads_back_equal_to_its_xml() -> None:
    xml = Path(os.environ["ORSS_OSM_EXTRACT"]).read_bytes()
    expected = parse_osm(xml)
    found = parse_osm(_write_as_pbf(xml))
    assert found == replace(expected, notice=None)  # PBF has no place for the note
