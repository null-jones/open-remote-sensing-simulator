"""Overpass JSON (``[out:json]``; ``out body``, ``geom`` and ``center``).

The file stays as bytes and each entry of ``elements`` is found by its brackets, then parsed
and discarded on its own, so memory does not grow with a second copy of the whole document.
"""

from __future__ import annotations

import json
import re
from typing import Any

from orss.errors import OsmError, OsmFormatError, OsmIncompleteError
from orss.osm import limits
from orss.osm._build import MEMBER_KINDS, Builder, MemberData, short
from orss.osm.model import LatLon

__all__ = ["parse_json"]

# Possessive repeats: a repeated group that may backtrack keeps state for every escape, some
# 60 bytes of memory per byte of a hostile string.
_STRING = rb'"[^"\\]*+(?:\\.[^"\\]*+)*+"'
_STRING_AT = re.compile(_STRING, re.DOTALL)
_STRUCTURE = re.compile(_STRING + rb'|[\[\]{}]|"', re.DOTALL)
_SCALAR_AT = re.compile(rb"[^,:\[\]{}\s\"]+")
_SPACE_AT = re.compile(rb"[ \t\r\n]*")


_GEOJSON = (
    "this is GeoJSON, not OSM data; export the raw OSM data instead (Overpass "
    "'[out:json]' or '.osm')"
)


class _Reader:
    def __init__(self, data: bytes, builder: Builder) -> None:
        self.data = data
        self.builder = builder
        self.at = 3 if data.startswith(b"\xef\xbb\xbf") else 0
        self.start = self.at
        self.label = ""
        builder.where = self.where

    def where(self) -> str:
        line = self.data.count(b"\n", 0, self.start) + 1
        column = self.start - self.data.rfind(b"\n", 0, self.start)
        inside = f" ({self.label})" if self.label else ""
        return f"line {line}, column {column}{inside}"

    def truncated(self) -> OsmFormatError:
        self.start = len(self.data)
        return self.builder.fail("the file ends inside the document (truncated)")

    def peek(self) -> bytes:
        match = _SPACE_AT.match(self.data, self.at)
        assert match is not None  # noqa: S101 - the pattern matches the empty string
        self.at = self.start = match.end()
        if self.at >= len(self.data):
            raise self.truncated()
        return self.data[self.at : self.at + 1]

    def expect(self, *allowed: bytes) -> bytes:
        found = self.peek()
        if found not in allowed:
            wanted = " or ".join(a.decode() for a in allowed)
            raise self.builder.fail(f"expected {wanted}, found {short(found)}")
        self.at += 1
        return found

    def _end_of_value(self, limit: int, name: str) -> int:
        first = self.peek()
        start = self.at
        # Nothing is scanned beyond the limit: one byte more shows that it was passed.
        stop = min(len(self.data), start + limit + 1)

        def cut() -> OsmError:
            if stop - start > limit:
                return self.builder.over("bytes in one value", name, limit)
            return self.truncated()

        if first not in (b"{", b"["):
            pattern = _STRING_AT if first == b'"' else _SCALAR_AT
            match = pattern.match(self.data, start, stop)
            if match is None:
                if first == b'"':
                    raise cut()
                raise self.builder.fail(f"expected a value, found {short(first)}")
            if match.end() - start > limit:
                raise self.builder.over("bytes in one value", name, limit)
            return match.end()
        depth = 0
        for match in _STRUCTURE.finditer(self.data, start, stop):
            token = match.group()
            if token in (b"{", b"["):
                depth += 1
                if depth > limits.MAX_JSON_ELEMENT_DEPTH:
                    bound = limits.MAX_JSON_ELEMENT_DEPTH
                    raise self.builder.over("levels of nesting", "MAX_JSON_ELEMENT_DEPTH", bound)
            elif token in (b"}", b"]"):
                depth -= 1
                if depth == 0:
                    if match.end() - start > limit:
                        break
                    return match.end()
            elif token == b'"':  # a quote that does not close before the end
                break
        raise cut()

    def value(self, limit: int, name: str) -> Any:
        """Parse the next value, at most ``limit`` bytes of it."""
        end = self._end_of_value(limit, name)
        start, self.at = self.at, end
        try:
            return json.loads(
                self.data[start:end].decode("utf-8"),
                object_pairs_hook=self._object,
                parse_constant=self._constant,
                parse_int=self._int,
                parse_float=self._float,
            )
        except UnicodeDecodeError as exc:
            self.start = start + exc.start
            raise self.builder.fail("not valid UTF-8") from None
        except json.JSONDecodeError as exc:
            self.start = start + len(exc.doc[: exc.pos].encode())
            raise self.builder.fail(f"not valid JSON: {exc.msg}") from None

    def _object(self, pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            seen: set[str] = set()
            for key, _ in pairs:
                if key in seen:
                    raise self.builder.fail(f"duplicate JSON key {short(key)}")
                seen.add(key)
        return result

    def _constant(self, text: str) -> Any:
        raise self.builder.fail(f"{text} is not a finite number")

    def _int(self, text: str) -> int:
        if len(text) > limits.MAX_NUMBER_CHARS:
            raise self.builder.fail(f"number {short(text)} is too long")
        return int(text)

    def _float(self, text: str) -> float:
        if len(text) > limits.MAX_NUMBER_CHARS:
            raise self.builder.fail(f"number {short(text)} is too long")
        return float(text)


# ---------------------------------------------------------------------- elements


def _integer(value: Any, what: str, builder: Builder) -> int:
    if type(value) is not int:
        raise builder.fail(f"{what} must be an integer, got {short(value)}")
    return builder.element_id(value)


def _list(value: Any, what: str, builder: Builder) -> list[Any]:
    if not isinstance(value, list):
        raise builder.fail(f"{what} must be an array, got {short(value)}")
    return value


def _position(source: dict[str, Any], what: str, builder: Builder) -> LatLon | None:
    if "lat" not in source and "lon" not in source:
        return None
    lat, lon = source.get("lat"), source.get("lon")
    if type(lat) not in (int, float) or type(lon) not in (int, float):
        raise builder.fail(f"{what} needs numbers 'lat' and 'lon', got {short((lat, lon))}")
    assert lat is not None  # noqa: S101
    assert lon is not None  # noqa: S101
    try:
        return builder.position(float(lat), float(lon))
    except OverflowError:
        raise builder.fail(f"{what} coordinate is out of range") from None


def _point(value: Any, what: str, builder: Builder) -> LatLon | None:
    """One entry of a ``geometry`` array, or a ``center``."""
    builder.reference()
    if value is None:
        return None
    if not isinstance(value, dict):
        raise builder.fail(f"{what} must be an object or null, got {short(value)}")
    return _position(value, what, builder)


def _members(value: Any, builder: Builder) -> list[MemberData]:
    entries = _list(value, "'members'", builder)
    if len(entries) > limits.MAX_RELATION_MEMBERS:
        bound = limits.MAX_RELATION_MEMBERS
        raise builder.over("members in one relation", "MAX_RELATION_MEMBERS", bound)
    members: list[MemberData] = []
    for entry in entries:
        builder.reference()
        if not isinstance(entry, dict):
            raise builder.fail(f"a member must be an object, got {short(entry)}")
        type_ = entry.get("type")
        if not isinstance(type_, str) or type_ not in MEMBER_KINDS:
            raise builder.fail(f"member type {short(type_)} is not node, way or relation")
        ref = _integer(entry.get("ref"), "member 'ref'", builder)
        role = entry.get("role", "")
        if not isinstance(role, str):
            raise builder.fail(f"member 'role' must be a string, got {short(role)}")
        points: tuple[LatLon | None, ...] = ()
        if "geometry" in entry:
            if type_ != "way":
                raise builder.fail("only a way member can hold 'geometry'")
            geometry = _list(entry["geometry"], "member 'geometry'", builder)
            points = tuple(_point(p, "a geometry point", builder) for p in geometry)
        if type_ == "node":
            position = _position(entry, "a node member", builder)
            if position is not None:
                builder.geometry_node(ref, position)
        members.append((MEMBER_KINDS[type_], ref, builder.text(role), points))
    return members


def _element(item: Any, reader: _Reader) -> None:
    builder = reader.builder
    if not isinstance(item, dict):
        raise builder.fail(f"an element must be an object, got {short(item)}")
    type_ = item.get("type")
    if type_ == "count":
        raise builder.fail(
            "an 'out count' reply holds no map data; query with 'out body' or 'out geom'"
        )
    if not isinstance(type_, str) or type_ not in MEMBER_KINDS:
        raise builder.fail(f"element type {short(type_)} is not node, way or relation")
    kind = MEMBER_KINDS[type_]
    element_id = _integer(item.get("id"), "'id'", builder)
    reader.label += f", {kind} {element_id}"
    if item.get("visible") is False or item.get("action") == "delete":
        builder.deleted(kind, element_id)
        return
    version = None
    if "version" in item:
        version = _integer(item["version"], "'version'", builder)
    tags: dict[str, str] = {}
    if "tags" in item:
        if not isinstance(item["tags"], dict):
            raise builder.fail("'tags' must be an object")
        for key, value in item["tags"].items():
            if not isinstance(value, str):
                raise builder.fail(f"tag {short(key)} must be a string, got {short(value)}")
            builder.tag(tags, key, value)
    if kind == "node":
        builder.node(element_id, _position(item, "a node", builder), tags, version)
        return
    center = None
    if "center" in item:
        center = _point(item["center"], "'center'", builder)
    if kind == "relation":
        members = _members(item.get("members", []), builder)
        builder.relation(element_id, members, tags, center, version)
        return
    refs = _list(item.get("nodes", []), "'nodes'", builder)
    if len(refs) > limits.MAX_WAY_NODES:
        raise builder.over("nodes in one way", "MAX_WAY_NODES", limits.MAX_WAY_NODES)
    node_ids = []
    for ref in refs:
        builder.reference()
        node_ids.append(_integer(ref, "a node reference", builder))
    geometry: list[LatLon | None] = []
    if "geometry" in item:
        points = _list(item["geometry"], "'geometry'", builder)
        if "nodes" in item and len(points) != len(node_ids):
            raise builder.fail(
                f"'geometry' has {len(points)} points but 'nodes' has {len(node_ids)}"
            )
        geometry = [_point(p, "a geometry point", builder) for p in points]
    builder.way(element_id, node_ids, geometry, tags, center, version)


# ---------------------------------------------------------------------- document


def _elements(reader: _Reader) -> None:
    reader.expect(b"[")
    if reader.peek() == b"]":
        reader.at += 1
        return
    index = 0
    while True:
        reader.peek()
        reader.label = f"elements[{index}]"
        reader.builder.count_element()
        item = reader.value(limits.MAX_JSON_ELEMENT_BYTES, "MAX_JSON_ELEMENT_BYTES")
        _element(item, reader)
        reader.label = ""
        index += 1
        if reader.expect(b",", b"]") == b"]":
            return


def _header(key: str, value: Any, builder: Builder) -> None:
    if key == "remark":
        raise OsmIncompleteError(
            f"{builder.name}: {builder.where()}: the server reports {short(value)}; the "
            "extract is incomplete, so run the query again (a smaller area, or a larger "
            "timeout or maxsize)"
        )
    if key == "generator" and isinstance(value, str):
        builder.generator = builder.text(value)
    elif key == "type" and value == "FeatureCollection":
        raise builder.fail(_GEOJSON)
    elif key in ("copyright", "attribution", "license") and isinstance(value, str):
        builder.add_notice(value)
    elif key == "osm3s" and isinstance(value, dict):
        stamp = value.get("timestamp_osm_base", "")
        if not isinstance(stamp, str):
            raise builder.fail("'timestamp_osm_base' must be a string")
        builder.set_timestamp(stamp)
        notice = value.get("copyright")
        if isinstance(notice, str):
            builder.add_notice(notice)
    elif key == "bounds":
        keys = ("minlat", "minlon", "maxlat", "maxlon")
        numbers = [value.get(k) for k in keys] if isinstance(value, dict) else []
        if len(numbers) != 4 or any(type(n) not in (int, float) for n in numbers):
            raise builder.fail("'bounds' needs numbers minlat, minlon, maxlat and maxlon")
        builder.add_bounds(*(float(n) for n in numbers if n is not None))


def parse_json(data: bytes, builder: Builder) -> None:
    """Read an Overpass JSON document into ``builder``."""
    reader = _Reader(data, builder)
    reader.expect(b"{")
    keys: set[str] = set()
    if reader.peek() == b"}":
        reader.at += 1
    else:
        while True:
            if reader.peek() != b'"':
                raise builder.fail("expected a key in quotes")
            key = reader.value(limits.MAX_JSON_HEADER_BYTES, "MAX_JSON_HEADER_BYTES")
            if key in keys:
                raise builder.fail(f"duplicate JSON key {short(key)}")
            if len(keys) >= limits.MAX_JSON_KEYS:
                bound = limits.MAX_JSON_KEYS
                raise builder.over("top-level keys", "MAX_JSON_KEYS", bound)
            keys.add(key)
            reader.expect(b":")
            if key == "features":
                raise builder.fail(_GEOJSON)
            if key == "elements":
                _elements(reader)
            else:
                reader.peek()
                value = reader.value(limits.MAX_JSON_HEADER_BYTES, "MAX_JSON_HEADER_BYTES")
                _header(key, value, builder)
            if reader.expect(b",", b"}") == b"}":
                break
    rest = _SPACE_AT.match(data, reader.at)
    assert rest is not None  # noqa: S101
    if rest.end() != len(data):
        reader.start = rest.end()
        raise builder.fail("unexpected data after the document")
    if "elements" not in keys:
        raise builder.fail("there is no 'elements' array: not an Overpass JSON reply")
