"""OSM PBF, read block by block: the protobuf wire format and ``zlib``, nothing else.

A file is a sequence of ``[4-byte big-endian length][BlobHeader][Blob]``. The first blob is the
``OSMHeader``; each ``OSMData`` blob is one ``PrimitiveBlock``. Messages and field numbers are
those of ``fileformat.proto`` and ``osmformat.proto``
(https://wiki.openstreetmap.org/wiki/PBF_Format and https://github.com/openstreetmap/OSM-binary).
Blobs may be stored raw or with zlib. The optional feature ``LocationsOnWays`` is used: its
locations give the positions of a way's nodes.

Repeated numbers are read one at a time, never expanded into a list first, so every limit is
checked before the memory it guards is used. Fields are counted against
:data:`~orss.osm.limits.MAX_PBF_FIELDS`, which bounds the time a small file can ask for.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import IO

from orss.errors import OsmFormatError, OsmLimitError
from orss.osm import limits
from orss.osm._build import MEMBER_KINDS, Builder, MemberData, short
from orss.osm.model import LatLon, MemberKind

__all__ = ["looks_like_pbf", "parse_pbf"]

_FEATURES = frozenset(("OsmSchema-V0.6", "DenseNodes"))
_KINDS = tuple(MEMBER_KINDS.values())  # in the order of Relation.MemberType
_UNDEFINED = 2**31 - 1
"""The coordinate libosmium writes for a node whose position it does not have."""
_MAX_GROUP_DEPTH = 8
_ENTRY_WORK, _BLOCK_WORK = 4, 32
_UNREAD_DATA = {4: "lzma", 5: "bzip2", 6: "lz4", 7: "zstd"}
_NANO = 1_000_000_000

type _Value = int | memoryview


def looks_like_pbf(head: bytes) -> bool:
    """Whether a file starts as PBF does: a length under 64 KiB and then a field of the block
    header. A file cut short or with a wrong first block is still recognised, to be named."""
    return head[:2] == b"\0\0" and (len(head) < 5 or head[4] in (0x0A, 0x12, 0x18))


class _Pbf:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder
        self.block = 0
        self.offset = 0
        self.work = 0
        self.unused = 0
        self.groups = 0
        self.element = ""
        self.strings: list[memoryview] = []
        self.decoded: dict[int, str] = {}
        self.granularity = 100
        self.lat_offset = 0
        self.lon_offset = 0
        builder.where = self.where

    def where(self) -> str:
        inside = f", {self.element}" if self.element else ""
        return f"block {self.block} at byte {self.offset}{inside}"

    def fail(self, problem: str) -> OsmFormatError:
        return self.builder.fail(problem)

    # ---------------------------------------------------------------- wire format

    def varint(self, data: memoryview, at: int) -> tuple[int, int]:
        result = shift = 0
        while True:
            if at >= len(data):
                raise self.fail("a number is cut short")
            byte = data[at]
            at += 1
            result |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
            if shift > 63:
                raise self.fail("a number is longer than 64 bits")
        if result >> 64:
            raise self.fail("a number is longer than 64 bits")
        return result, at

    def spend(self, work: int) -> None:
        self.work += work
        if self.work > limits.MAX_PBF_FIELDS:
            bound = limits.MAX_PBF_FIELDS
            raise self.builder.over("units of decoding work", "MAX_PBF_FIELDS", bound)

    def useless(self) -> None:
        """Count a field that carries nothing."""
        self.unused += 1
        if self.unused > limits.MAX_PBF_UNUSED_FIELDS:
            bound = limits.MAX_PBF_UNUSED_FIELDS
            raise self.builder.over("fields that carry nothing", "MAX_PBF_UNUSED_FIELDS", bound)

    def fields(self, data: memoryview, known: tuple[int, ...]) -> Iterator[tuple[int, _Value]]:
        """``(field number, value)``: an ``int`` for a number, a view for bytes.

        OSM uses no fixed-width or group fields. Unknown ones are skipped; a field in ``known``
        that arrives with a fixed width is refused, or it would be read as something else."""
        at = 0
        groups: list[int] = []  # open (deprecated) groups
        while at < len(data):
            self.spend(1)
            key, at = self.varint(data, at)
            number, wire = key >> 3, key & 7
            if wire == 0:
                start = at
                value, at = self.varint(data, at)
                if at - start > 5:
                    self.spend(1)  # a long number takes longer to decode
                if not groups:
                    yield number, value
                else:
                    self.useless()
                continue
            if wire == 3:
                if len(groups) >= _MAX_GROUP_DEPTH:
                    raise self.fail("groups are nested too deeply")
                self.useless()
                groups.append(number)
                continue
            if wire == 4:
                if not groups or groups.pop() != number:
                    raise self.fail("a group ends that did not start")
                self.useless()
                continue
            if wire == 2:
                size, at = self.varint(data, at)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise self.fail(f"wire type {wire} is not protobuf")
            if size > len(data) - at:
                raise self.fail("a field is longer than the message that holds it")
            if wire != 2 and number in known and not groups:
                raise self.fail(f"field {number} has a fixed width, which OSM PBF does not use")
            if wire == 2 and not groups:
                yield number, data[at : at + size]
            else:
                self.useless()
            at += size
        if groups:
            raise self.fail("a group does not end")

    def message(
        self, data: memoryview, *numbers: int, joined: tuple[int, ...] = ()
    ) -> dict[int, _Value]:
        """The wanted fields of a message. Of a repeated scalar the last one wins. The fields
        in ``joined``, packed columns and embedded messages, are concatenated as protobuf
        requires; a number given unpacked joins its packed column."""
        found: dict[int, _Value] = {}
        longer: dict[int, bytearray] = {}
        for number, value in self.fields(data, (*numbers, *joined)):
            if number not in joined and (number not in numbers or number in found):
                self.useless()
            if number in joined:
                if isinstance(value, int):
                    value = memoryview(_varint_bytes(value))
                first = found.setdefault(number, value)
                if first is not value:
                    if number not in longer:
                        assert isinstance(first, memoryview)  # noqa: S101
                        longer[number] = bytearray(first)
                    longer[number] += value
            elif number in numbers:
                found[number] = value
        for number, whole in longer.items():
            found[number] = memoryview(whole)
        return found

    def number(
        self, found: dict[int, _Value], field: int, name: str, default: int | None = None
    ) -> int:
        value = found.get(field, default)
        if not isinstance(value, int):
            raise self.fail(f"field {field} ({name}) is missing or is not a number")
        return value

    def view(self, found: dict[int, _Value], field: int, name: str) -> memoryview:
        value = found.get(field, memoryview(b""))
        if not isinstance(value, memoryview):
            raise self.fail(f"field {field} ({name}) is not packed or is not bytes")
        return value

    def packed(self, data: memoryview) -> Iterator[int]:
        at = 0
        while at < len(data):
            value, at = self.varint(data, at)
            yield value

    def deltas(self, data: memoryview) -> Iterator[int]:
        """A packed ``sint64`` column stored as differences."""
        total = 0
        for value in self.packed(data):
            total += _zigzag(value)
            yield total

    # ---------------------------------------------------------------- strings

    def text(self, raw: memoryview) -> str:
        """A string of the file, checked against the limit on characters."""
        if len(raw) > 4 * limits.MAX_TEXT_CHARS:  # before decoding it
            bound = limits.MAX_TEXT_CHARS
            raise self.builder.over("characters in one text", "MAX_TEXT_CHARS", bound)
        try:
            return self.builder.text(str(raw, "utf-8"))
        except UnicodeDecodeError:
            raise self.fail("text is not valid UTF-8") from None

    def string(self, index: int) -> str:
        found = self.decoded.get(index)
        if found is None:
            if not 0 <= index < len(self.strings):
                raise self.fail(f"string {index} is not in the block's string table")
            found = self.decoded[index] = self.text(self.strings[index])
        return found

    # ---------------------------------------------------------------- blocks

    def header(self, data: memoryview) -> None:
        unsupported: list[str] = []
        seen: set[int] = set()
        for number, value in self.fields(data, (1, 4, 16, 32)):
            if number not in (1, 4, 16, 32) or (number != 4 and number in seen):
                self.useless()
            seen.add(number)
            if number == 32 and isinstance(value, int):
                self.timestamp(_signed(value))
            elif not isinstance(value, memoryview):
                continue
            elif number == 4:
                feature = self.text(value)
                if feature not in _FEATURES and len(unsupported) < 8:
                    unsupported.append(short(feature))
            elif number == 16:
                self.builder.generator = self.text(value)
            elif number == 1:
                box = self.message(value, 1, 2, 3, 4)
                sides = ("left", "right", "top", "bottom")
                # HeaderBBox is always in nanodegrees, whatever the blocks' granularity.
                left, right, top, bottom = (
                    _zigzag(self.number(box, n, side)) / _NANO for n, side in enumerate(sides, 1)
                )
                self.builder.add_bounds(bottom, left, top, right)
        if unsupported:
            raise self.fail(
                f"the file requires {', '.join(unsupported)}, which is not read; read are "
                f"{', '.join(sorted(_FEATURES))}"
            )

    def timestamp(self, seconds: int) -> None:
        if not 0 <= seconds < 2**35:  # to the year 3058
            raise self.fail(f"replication time {seconds} s is not a date")
        if seconds:
            self.builder.timestamp = datetime.fromtimestamp(seconds, UTC)

    def data(self, data: memoryview) -> None:
        """One ``PrimitiveBlock``. The string table and scales may follow the groups."""
        self.spend(_BLOCK_WORK)
        self.strings, self.decoded = [], {}
        scale: dict[int, _Value] = {}
        seen: set[int] = set()
        for number, value in self.fields(data, (1, 2, 17, 19, 20)):
            if number not in (1, 2, 17, 19, 20) or (number != 2 and number in seen):
                self.useless()
            seen.add(number)
            if number == 1:
                if not isinstance(value, memoryview):
                    raise self.fail("the string table is not a message")
                for entry, raw in self.fields(value, (1,)):
                    if entry != 1:
                        self.useless()
                    elif isinstance(raw, memoryview):
                        if len(self.strings) >= limits.MAX_PBF_STRINGS:
                            bound = limits.MAX_PBF_STRINGS
                            raise self.builder.over(
                                "strings in one block", "MAX_PBF_STRINGS", bound
                            )
                        self.strings.append(raw)
            elif number in (17, 19, 20):
                scale[number] = value
        self.granularity = _signed(self.number(scale, 17, "granularity", 100))
        self.lat_offset = _signed(self.number(scale, 19, "lat_offset", 0))
        self.lon_offset = _signed(self.number(scale, 20, "lon_offset", 0))
        if self.granularity < 1:
            raise self.fail(f"granularity {self.granularity} is not positive")
        for number, group in self.fields(data, (2,)):
            if number != 2:
                continue
            if not isinstance(group, memoryview):
                raise self.fail("a primitive group is not a message")
            self.groups += 1
            if self.groups > limits.MAX_PBF_GROUPS:
                bound = limits.MAX_PBF_GROUPS
                raise self.builder.over("primitive groups", "MAX_PBF_GROUPS", bound)
            for kind, item in self.fields(group, (1, 2, 3, 4)):
                if not isinstance(item, memoryview):
                    raise self.fail("a primitive group entry is not a message")
                self.spend(_ENTRY_WORK)
                if kind == 1:
                    self.node(item)
                elif kind == 2:
                    self.dense(item)
                elif kind == 3:
                    self.way(item)
                elif kind == 4:
                    self.relation(item)
                else:
                    self.useless()
                self.element = ""

    # ---------------------------------------------------------------- elements

    def position(self, lat: int, lon: int) -> LatLon:
        # Integer nanodegrees, divided once: the float nearest the decimal, as from XML text.
        nano_lat = self.lat_offset + self.granularity * lat
        nano_lon = self.lon_offset + self.granularity * lon
        return self.builder.position(nano_lat / _NANO, nano_lon / _NANO)

    def tags(self, found: dict[int, _Value]) -> dict[str, str]:
        tags: dict[str, str] = {}
        keys = self.packed(self.view(found, 2, "keys"))
        values = self.packed(self.view(found, 3, "vals"))
        for key in keys:
            value = next(values, None)
            if value is None:
                raise self.fail("there are more tag keys than values")
            self.builder.tag(tags, self.string(key), self.string(value))
        if next(values, None) is not None:
            raise self.fail("there are more tag values than keys")
        return tags

    def info(self, found: dict[int, _Value]) -> tuple[bool, int | None]:
        """``(visible, version)`` from the element's ``Info``; no version is stored as -1."""
        info = self.message(self.view(found, 4, "info"), 1, 6)
        version = _signed(self.number(info, 1, "version", (1 << 64) - 1))
        return self.number(info, 6, "visible", 1) != 0, None if version < 0 else version

    def identify(self, kind: MemberKind, element_id: int) -> int:
        self.element = ""
        self.builder.count_element()
        element_id = self.builder.element_id(element_id)
        self.element = f"{kind} {element_id}"
        return element_id

    def node(self, data: memoryview) -> None:
        found = self.message(data, 1, 8, 9, joined=(2, 3, 4))
        element_id = self.identify("node", _zigzag(self.number(found, 1, "id")))
        visible, version = self.info(found)
        if not visible:
            self.builder.deleted("node", element_id)
            return
        lat = _zigzag(self.number(found, 8, "lat"))
        lon = _zigzag(self.number(found, 9, "lon"))
        self.builder.node(element_id, self.position(lat, lon), self.tags(found), version)

    def dense(self, data: memoryview) -> None:
        found = self.message(data, joined=(1, 5, 8, 9, 10))
        info = self.message(self.view(found, 5, "denseinfo"), joined=(1, 6))
        versions = self.packed(self.view(info, 1, "version"))  # DenseInfo: not delta coded
        visible = self.packed(self.view(info, 6, "visible"))
        lats = self.deltas(self.view(found, 8, "lat"))
        lons = self.deltas(self.view(found, 9, "lon"))
        keys_values = self.view(found, 10, "keys_vals")
        stream = self.packed(keys_values)
        for raw_id in self.deltas(self.view(found, 1, "id")):
            element_id = self.identify("node", raw_id)
            lat, lon = next(lats, None), next(lons, None)
            if lat is None or lon is None:
                raise self.fail("there are fewer coordinates than ids")
            shown = next(visible, None)
            if shown is None and info.get(6):  # an empty column is an absent one
                raise self.fail("there are fewer 'visible' flags than ids")
            version = next(versions, None)
            if version is None and info.get(1):
                raise self.fail("there are fewer versions than ids")
            if version is not None and _signed(version) < 0:
                version = None
            tags: dict[str, str] = {}
            while keys_values:  # empty: no node of the block has tags
                key = next(stream, None)
                if key == 0:
                    break
                value = next(stream, None)
                if key is None or value is None:
                    raise self.fail("the tags of the dense nodes end early")
                self.builder.tag(tags, self.string(key), self.string(value))
            if shown == 0:
                self.builder.deleted("node", element_id)
            else:
                self.builder.node(element_id, self.position(lat, lon), tags, version)
            self.element = ""  # an error in the next id is not this node's
        if any(next(rest, None) is not None for rest in (lats, lons, visible, versions, stream)):
            raise self.fail("the columns of the dense nodes have different lengths")

    def way(self, data: memoryview) -> None:
        found = self.message(data, 1, joined=(2, 3, 4, 8, 9, 10))
        element_id = self.identify("way", _signed(self.number(found, 1, "id")))
        visible, version = self.info(found)
        if not visible:
            self.builder.deleted("way", element_id)
            return
        node_ids: list[int] = []
        for ref in self.deltas(self.view(found, 8, "refs")):
            self.builder.reference()
            if len(node_ids) >= limits.MAX_WAY_NODES:
                bound = limits.MAX_WAY_NODES
                raise self.builder.over("nodes in one way", "MAX_WAY_NODES", bound)
            node_ids.append(self.builder.element_id(ref))
        geometry: list[LatLon | None] = []  # LocationsOnWays
        lats = self.deltas(self.view(found, 9, "lat"))
        lons = self.deltas(self.view(found, 10, "lon"))
        for lat, lon in zip(lats, lons, strict=False):
            self.builder.reference()
            if len(geometry) >= len(node_ids):
                raise self.fail("there are more node locations than node references")
            missing = _UNDEFINED in (lat, lon)
            geometry.append(None if missing else self.position(lat, lon))
        if (9 in found or 10 in found) and len(geometry) != len(node_ids):
            raise self.fail("there are fewer node locations than node references")
        self.builder.way(element_id, node_ids, geometry, self.tags(found), None, version)

    def relation(self, data: memoryview) -> None:
        found = self.message(data, 1, joined=(2, 3, 4, 8, 9, 10))
        element_id = self.identify("relation", _signed(self.number(found, 1, "id")))
        visible, version = self.info(found)
        if not visible:
            self.builder.deleted("relation", element_id)
            return
        roles = self.packed(self.view(found, 8, "roles_sid"))
        kinds = self.packed(self.view(found, 10, "types"))
        members: list[MemberData] = []
        for ref in self.deltas(self.view(found, 9, "memids")):
            self.builder.reference()
            if len(members) >= limits.MAX_RELATION_MEMBERS:
                bound = limits.MAX_RELATION_MEMBERS
                raise self.builder.over("members in one relation", "MAX_RELATION_MEMBERS", bound)
            role, kind = next(roles, None), next(kinds, None)
            if role is None or kind is None:
                raise self.fail("there are fewer member roles or types than member ids")
            if kind >= len(_KINDS):
                raise self.fail(f"member type {kind} is not node (0), way (1) or relation (2)")
            ref = self.builder.element_id(ref)
            members.append((_KINDS[kind], ref, self.string(role), ()))
        if next(roles, None) is not None or next(kinds, None) is not None:
            raise self.fail("there are more member roles or types than member ids")
        self.builder.relation(element_id, members, self.tags(found), None, version)


def _varint_bytes(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _zigzag(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def _signed(value: int) -> int:
    """An ``int32`` or ``int64`` as the wire holds it (two's complement, 64 bits)."""
    return value - (1 << 64) if value >= 1 << 63 else value


# ---------------------------------------------------------------------- file


class _Blobs:
    """The file's blobs, with their sizes checked before they are read or inflated."""

    def __init__(self, stream: IO[bytes], reader: _Pbf) -> None:
        self.stream = stream
        self.reader = reader
        self.read_bytes = 0
        self.data_bytes = 0

    def read(self, size: int) -> memoryview:
        self.read_bytes += size
        if self.read_bytes > limits.MAX_FILE_BYTES:
            raise self.reader.builder.over("bytes", "MAX_FILE_BYTES", limits.MAX_FILE_BYTES)
        data = self.stream.read(size)
        if len(data) != size:
            raise self.reader.fail("the file ends inside a block (truncated)")
        return memoryview(data)

    def __iter__(self) -> Iterator[tuple[bytes, memoryview]]:
        reader = self.reader
        while True:
            first = self.stream.read(4)
            offset = self.read_bytes
            self.read_bytes += len(first)
            if not first:
                return
            reader.block += 1
            reader.offset = offset
            if len(first) != 4:
                raise reader.fail("the file ends inside a block (truncated)")
            size = int.from_bytes(first, "big")
            if size > limits.MAX_PBF_HEADER_BYTES:
                raise OsmLimitError(
                    f"{reader.builder.name}: {reader.where()}: a block header of {size} bytes "
                    f"is over {limits.MAX_PBF_HEADER_BYTES} (orss.osm.limits.MAX_PBF_HEADER_BYTES)"
                )
            header = reader.message(self.read(size), 1, 3)
            if 1 not in header:
                raise reader.fail("a block header does not give the block's type")
            kind = bytes(reader.view(header, 1, "type")[:40])
            length = reader.number(header, 3, "datasize")
            if length > limits.MAX_PBF_BLOB_BYTES:
                bound = limits.MAX_PBF_BLOB_BYTES
                raise reader.builder.over("bytes in one block", "MAX_PBF_BLOB_BYTES", bound)
            yield kind, self.read(length)

    def content(self, blob: memoryview) -> memoryview:
        reader = self.reader
        found = reader.message(blob, 1, 2, 3, *_UNREAD_DATA)
        for field, name in _UNREAD_DATA.items():
            if field in found:
                raise reader.fail(
                    f"the block is compressed with {name}, which is not read; "
                    "rewrite the file with zlib"
                )
        if (1 in found) == (3 in found):
            raise reader.fail("the block does not hold exactly one of raw and zlib data")
        if 1 in found:
            data = reader.view(found, 1, "raw")
            if 2 in found and reader.number(found, 2, "raw_size") != len(data):
                raise reader.fail("raw_size is not the size of the block")
            self.count(len(data))
            return data
        size = reader.number(found, 2, "raw_size")
        if size > limits.MAX_PBF_BLOB_BYTES:
            bound = limits.MAX_PBF_BLOB_BYTES
            raise reader.builder.over("bytes in one block", "MAX_PBF_BLOB_BYTES", bound)
        self.count(size)
        inflater = zlib.decompressobj()
        try:  # at most one byte beyond the stated size is ever produced
            inflated = inflater.decompress(reader.view(found, 3, "zlib_data"), size + 1)
        except zlib.error as exc:
            raise reader.fail(f"bad zlib data: {exc}") from None
        if len(inflated) != size or not inflater.eof or inflater.unused_data:
            raise reader.fail(f"the zlib data does not inflate to the stated {size} bytes")
        return memoryview(inflated)

    def count(self, size: int) -> None:
        self.data_bytes += size
        if self.data_bytes > limits.MAX_PBF_DATA_BYTES:
            bound = limits.MAX_PBF_DATA_BYTES
            raise self.reader.builder.over("uncompressed bytes", "MAX_PBF_DATA_BYTES", bound)


def parse_pbf(stream: IO[bytes], builder: Builder) -> None:
    """Read OSM PBF from ``stream`` into ``builder``."""
    reader = _Pbf(builder)
    blobs = _Blobs(stream, reader)
    headed = False
    for kind, blob in blobs:
        if kind == b"OSMHeader":
            if headed:
                raise reader.fail("a second header: join files with a tool that reads PBF")
            headed = True
            reader.header(blobs.content(blob))
        elif kind == b"OSMData":
            if not headed:
                raise reader.fail("data comes before the header")
            reader.data(blobs.content(blob))
        # Other block types are skipped, as the format asks.
    if not headed:
        raise reader.fail("there is no OSMHeader block")
