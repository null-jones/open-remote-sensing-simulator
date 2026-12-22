"""OSM XML, read incrementally with expat.

Accepted: ``<osm>`` as written by the OSM API, editors and Overpass (``out body``, ``geom``,
``center``). Any document type declaration is refused, so no entity can be declared.
"""

from __future__ import annotations

import re
from typing import IO, Any
from xml.parsers import expat

from orss.errors import OsmFormatError, OsmIncompleteError, OsmLimitError
from orss.osm import limits
from orss.osm._build import MEMBER_KINDS, Builder, MemberData, short
from orss.osm.model import LatLon

__all__ = ["parse_xml"]

_CHUNK = 64 * 1024
_INTEGER = re.compile(r"-?[0-9]{1,19}")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_ELEMENTS = frozenset(("node", "way", "relation"))


class _Element:
    """The node, way or relation now open."""

    def __init__(self, kind: str, element_id: int, deleted: bool) -> None:
        self.kind = kind
        self.id = element_id
        self.deleted = deleted
        self.version: int | None = None
        self.position: LatLon | None = None
        self.center: LatLon | None = None
        self.tags: dict[str, str] = {}
        self.node_ids: list[int] = []
        self.geometry: list[LatLon | None] = []
        self.has_geometry = False
        self.members: list[MemberData] = []


class _Handler:
    def __init__(self, builder: Builder, parser: Any) -> None:
        self.builder = builder
        self.parser = parser
        self.stack: list[str] = []
        self.element: _Element | None = None
        self.member: tuple[str, int, str] | None = None
        self.member_points: list[LatLon | None] = []
        self.text: list[str] | None = None
        self.text_length = 0
        self.attribute_names: set[str] = set()

    def where(self) -> str:
        line, column = self.parser.CurrentLineNumber, self.parser.CurrentColumnNumber
        element = self.element
        inside = f" ({element.kind} {element.id})" if element else ""
        return f"line {line}, column {column + 1}{inside}"

    # ---------------------------------------------------------------- attributes

    def _attribute(self, attributes: dict[str, str], key: str, tag: str) -> str:
        value = attributes.get(key)
        if value is None:
            raise self.builder.fail(f"<{tag}> has no {key!r} attribute")
        return value

    def _id(self, attributes: dict[str, str], key: str, tag: str) -> int:
        value = self._attribute(attributes, key, tag)
        if not _INTEGER.fullmatch(value):
            raise self.builder.fail(f"<{tag}> {key}={short(value)} is not a 64-bit integer")
        return self.builder.element_id(int(value))

    def _number(self, text: str) -> float:
        text = text.strip()
        if len(text) > limits.MAX_NUMBER_CHARS or not _DECIMAL.fullmatch(text):
            raise self.builder.fail(f"{short(text)} is not a finite decimal number")
        return float(text)

    def _position(self, attributes: dict[str, str], tag: str) -> LatLon | None:
        lat, lon = attributes.get("lat"), attributes.get("lon")
        if lat is None and lon is None:
            return None
        if lat is None or lon is None:
            raise self.builder.fail(f"<{tag}> has only one of lat and lon")
        return self.builder.position(self._number(lat), self._number(lon))

    # ---------------------------------------------------------------- events

    def declaration(self, version: str, encoding: str | None, standalone: int) -> None:
        if encoding is not None and encoding.lower() not in ("utf-8", "utf8", "us-ascii"):
            raise self.builder.fail(f"encoding {short(encoding)} is not supported; use UTF-8")

    def doctype(self, *args: object) -> None:
        raise self.builder.fail(
            "a document type declaration (DTD) is not allowed; OSM XML has none (an HTML "
            "error page saved as .osm starts this way)"
        )

    def start(self, tag: str, attributes: dict[str, str]) -> None:
        if len(attributes) > limits.MAX_XML_ATTRIBUTES:
            bound = limits.MAX_XML_ATTRIBUTES
            raise self.builder.over("attributes on one element", "MAX_XML_ATTRIBUTES", bound)
        self.attribute_names.update(attributes)
        if len(self.attribute_names) > limits.MAX_XML_ATTRIBUTE_NAMES:
            bound = limits.MAX_XML_ATTRIBUTE_NAMES
            raise self.builder.over("attribute names", "MAX_XML_ATTRIBUTE_NAMES", bound)
        parent = self.stack[-1] if self.stack else None
        if parent is None:
            self._root(tag, attributes)
        elif parent == "osm":
            self._top(tag, attributes)
        elif parent in _ELEMENTS:
            self._child(tag, attributes)
        elif parent == "member" and tag == "nd":
            self.builder.reference()
            self.member_points.append(self._position(attributes, tag))
        else:
            raise self.builder.fail(f"<{short(tag)[1:-1]}> is not expected inside <{parent}>")
        self.stack.append(tag)

    def _root(self, tag: str, attributes: dict[str, str]) -> None:
        if tag != "osm":
            raise self.builder.fail(f"the root element is <{short(tag)[1:-1]}>, not <osm>")
        if "generator" in attributes:
            self.builder.generator = self.builder.text(attributes["generator"])
        for key in ("copyright", "attribution", "license"):
            self.builder.add_notice(attributes.get(key, ""))
        self.builder.set_timestamp(attributes.get("timestamp", ""))  # planet files

    def _top(self, tag: str, attributes: dict[str, str]) -> None:
        if tag in _ELEMENTS:
            self.builder.count_element()
            deleted = attributes.get("visible") == "false" or attributes.get("action") == "delete"
            element = _Element(tag, self._id(attributes, "id", tag), deleted)
            self.element = element
            if "version" in attributes:
                element.version = self._id(attributes, "version", tag)
            if tag == "node" and not deleted:
                element.position = self._position(attributes, tag)
        elif tag == "bounds":
            keys = ("minlat", "minlon", "maxlat", "maxlon")
            south, west, north, east = (
                self._number(self._attribute(attributes, k, tag)) for k in keys
            )
            self.builder.add_bounds(south, west, north, east)
        elif tag == "bound":  # Osmosis: box="south,west,north,east"
            parts = self._attribute(attributes, "box", tag).split(",")
            if len(parts) != 4:
                raise self.builder.fail("<bound> box does not have four numbers")
            south, west, north, east = (self._number(p) for p in parts)
            self.builder.add_bounds(south, west, north, east)
        elif tag == "meta":
            self.builder.set_timestamp(attributes.get("osm_base", ""))
        elif tag in ("note", "remark", "error"):
            self.text, self.text_length = [], 0
        elif tag == "count":
            raise self.builder.fail(
                "an 'out count' reply holds no map data; query with 'out body' or 'out geom'"
            )
        else:
            raise self.builder.fail(f"<{short(tag)[1:-1]}> is not an OSM element ORSS reads")

    def _child(self, tag: str, attributes: dict[str, str]) -> None:
        element = self.element
        assert element is not None  # noqa: S101 - the stack says an element is open
        builder = self.builder
        kind = element.kind
        if element.deleted:
            if tag not in ("tag", "nd", "member", "center", "bounds"):
                raise builder.fail(f"<{short(tag)[1:-1]}> is not expected inside <{kind}>")
        elif tag == "tag":
            key = self._attribute(attributes, "k", tag)
            builder.tag(element.tags, key, self._attribute(attributes, "v", tag))
        elif tag == "nd" and kind == "way":
            builder.reference()
            if len(element.geometry) >= limits.MAX_WAY_NODES:
                raise builder.over("nodes in one way", "MAX_WAY_NODES", limits.MAX_WAY_NODES)
            if "ref" in attributes:  # "out ids geom" and "out tags geom" give points only
                element.node_ids.append(self._id(attributes, "ref", tag))
            element.geometry.append(self._position(attributes, tag))
        elif tag == "member" and kind == "relation":
            self._member(element, attributes)
        elif tag == "center" and kind != "node":
            element.center = self._position(attributes, tag)
        elif tag != "bounds" or kind == "node":  # derived per-element bounds are not kept
            raise builder.fail(f"<{short(tag)[1:-1]}> is not expected inside <{kind}>")

    def _member(self, element: _Element, attributes: dict[str, str]) -> None:
        builder = self.builder
        builder.reference()
        if len(element.members) >= limits.MAX_RELATION_MEMBERS:
            bound = limits.MAX_RELATION_MEMBERS
            raise builder.over("members in one relation", "MAX_RELATION_MEMBERS", bound)
        type_ = self._attribute(attributes, "type", "member")
        if type_ not in MEMBER_KINDS:
            raise builder.fail(f"member type {short(type_)} is not node, way or relation")
        ref = self._id(attributes, "ref", "member")
        role = builder.text(attributes.get("role", ""))
        self.member = (type_, ref, role)
        self.member_points = []
        if type_ == "node":
            position = self._position(attributes, "member")
            if position is not None:
                builder.geometry_node(ref, position)

    def end(self, tag: str) -> None:
        self.stack.pop()
        element = self.element
        if tag == "member" and self.member is not None:
            assert element is not None  # noqa: S101
            type_, ref, role = self.member
            points = tuple(self.member_points)
            if points and type_ != "way":
                raise self.builder.fail("only a way member can hold <nd> points")
            element.members.append((MEMBER_KINDS[type_], ref, role, points))
            self.member = None
        elif tag in _ELEMENTS and len(self.stack) == 1 and element is not None:
            self._close(element)
            self.element = None
        elif tag in ("note", "remark", "error") and self.text is not None:
            text = " ".join("".join(self.text).split())
            self.text = None
            if tag == "note":
                self.builder.add_notice(text)
            else:
                raise OsmIncompleteError(
                    f"{self.builder.name}: {self.where()}: the server reports {short(text)}; "
                    "the extract is incomplete, so run the query again (a smaller area, or a "
                    "larger timeout or maxsize)"
                )

    def _close(self, element: _Element) -> None:
        kind = MEMBER_KINDS[element.kind]
        if element.deleted:
            self.builder.deleted(kind, element.id)
        elif kind == "node":
            self.builder.node(element.id, element.position, element.tags, element.version)
        elif kind == "way":
            if element.node_ids and len(element.node_ids) != len(element.geometry):
                raise self.builder.fail("some <nd> of the way have a 'ref' and some do not")
            self.builder.way(
                element.id,
                element.node_ids,
                element.geometry,
                element.tags,
                element.center,
                element.version,
            )
        else:
            self.builder.relation(
                element.id, element.members, element.tags, element.center, element.version
            )

    def characters(self, data: str) -> None:
        if self.text is not None:
            self.text_length += len(data)
            if self.text_length > limits.MAX_TEXT_CHARS:
                bound = limits.MAX_TEXT_CHARS
                raise self.builder.over("characters in one text", "MAX_TEXT_CHARS", bound)
            self.text.append(data)


def parse_xml(stream: IO[bytes], builder: Builder) -> None:
    """Read OSM XML from ``stream`` into ``builder``."""
    parser = expat.ParserCreate()
    handler = _Handler(builder, parser)
    builder.where = handler.where
    parser.XmlDeclHandler = handler.declaration
    parser.StartDoctypeDeclHandler = handler.doctype
    parser.EntityDeclHandler = handler.doctype
    parser.ExternalEntityRefHandler = handler.doctype  # type: ignore[assignment]
    parser.StartElementHandler = handler.start
    parser.EndElementHandler = handler.end
    parser.CharacterDataHandler = handler.characters
    total = 0
    run = 0  # bytes since the last "<"
    try:
        while chunk := stream.read(_CHUNK):
            total += len(chunk)
            if total > limits.MAX_FILE_BYTES:
                bound = limits.MAX_FILE_BYTES
                raise builder.over("bytes", "MAX_FILE_BYTES", bound)
            first = chunk.find(b"<")
            if run + (len(chunk) if first < 0 else first) > limits.MAX_XML_TOKEN_BYTES:
                raise OsmLimitError(
                    f"{builder.name}: near byte {total - len(chunk)}: more than "
                    f"{limits.MAX_XML_TOKEN_BYTES} bytes without '<' "
                    "(orss.osm.limits.MAX_XML_TOKEN_BYTES)"
                )
            run = run + len(chunk) if first < 0 else len(chunk) - chunk.rfind(b"<")
            parser.Parse(chunk, False)
        parser.Parse(b"", True)
    except expat.ExpatError as exc:
        reason = expat.ErrorString(exc.code)
        cut = reason in ("no element found", "unclosed token", "partial character")
        hint = " (the file looks truncated)" if cut else ""
        raise OsmFormatError(
            f"{builder.name}: line {exc.lineno}, column {exc.offset + 1}: not well-formed "
            f"UTF-8 XML: {reason}{hint}"
        ) from None
