"""Safe YAML and JSON reading, and canonical dumping, for spec documents.

Reading
    Text is bounded before it is parsed (:data:`MAX_DOCUMENT_BYTES`) and its
    nesting is bounded before any recursive step (:data:`MAX_DEPTH`). YAML is read
    with the YAML 1.2 core schema on top of PyYAML's safe parser, so there are no
    "implicit type surprises": ``no``, ``on`` and ``yes`` stay strings, ``1e3`` is
    the number 1000.0, ``012`` is the integer 12, and timestamps stay strings for
    the models to parse. Anchors, aliases, merge keys and tags (other than
    ``!!str``) are rejected, as are duplicate keys, non-scalar keys and integers
    with more than :data:`MAX_INT_DIGITS` digits. JSON gets the same duplicate-key,
    size, depth and integer checks. Every failure is a
    :class:`~orss.errors.SpecLoadError` carrying structured issues.

Dumping
    :func:`to_plain` gives the canonical plain form of a model: fields in model
    order, fields equal to their defaults left out. :func:`dump_yaml` and
    :func:`dump_json` write it deterministically with no anchors; floats are
    written with :func:`repr`, so they read back exactly.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import yaml
from pydantic import BaseModel

from orss.errors import SpecLoadError
from orss.services.specs.codes import IssueCode
from orss.services.specs.issues import Issue, json_pointer

__all__ = [
    "MAX_DEPTH",
    "MAX_DOCUMENT_BYTES",
    "MAX_INT_DIGITS",
    "ParsedText",
    "check_structure",
    "dump_json",
    "dump_yaml",
    "parse_json",
    "parse_yaml",
    "to_plain",
]

MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
"""Largest document accepted, in bytes of UTF-8 (4 MiB)."""

MAX_DEPTH = 32
"""Deepest nesting of mappings and lists accepted (the top-level mapping is depth 1)."""

MAX_INT_DIGITS = 30
"""Most digits in an integer literal."""

MAX_NODES = 2_000_000
"""Most values (scalars, lists and mappings) in a document given as Python data."""


@dataclass(frozen=True, slots=True)
class ParsedText:
    """Plain data read from text, plus the 1-based line of each path when known (YAML)."""

    data: object
    lines: Mapping[str, int] = field(default_factory=dict)


def _fail(
    code: IssueCode, message: str, *, path: str = "", line: int | None = None, document: str = ""
) -> SpecLoadError:
    return SpecLoadError([Issue(document, path, code, message, None, line)])


def _as_text(source: str | bytes, document: str) -> str:
    size = (
        len(source) if isinstance(source, bytes) else len(source.encode("utf-8", "surrogatepass"))
    )
    if size > MAX_DOCUMENT_BYTES:
        raise _fail(
            IssueCode.TOO_LARGE,
            f"document is {size} bytes; at most {MAX_DOCUMENT_BYTES} bytes are accepted",
            document=document,
        )
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _fail(
                IssueCode.SYNTAX_ERROR,
                f"document must be UTF-8 text; byte {exc.start} is not valid UTF-8",
                document=document,
            ) from None
    return source.removeprefix("\ufeff")


def _too_deep(line: int | None, document: str) -> SpecLoadError:
    return _fail(
        IssueCode.TOO_DEEP,
        f"document nests mappings and lists more than {MAX_DEPTH} levels deep",
        line=line,
        document=document,
    )


def _check_int_literal(text: str, path: str, line: int | None, document: str) -> int:
    digits = text.lstrip("+-")
    if len(digits) > MAX_INT_DIGITS:
        raise _fail(
            IssueCode.NUMBER_TOO_LONG,
            f"integer has {len(digits)} digits; at most {MAX_INT_DIGITS} are accepted",
            path=path,
            line=line,
            document=document,
        )
    return int(text, 10)


# --------------------------------------------------------------------------- YAML

_STR = "tag:yaml.org,2002:str"
_INT = "tag:yaml.org,2002:int"
_FLOAT = "tag:yaml.org,2002:float"
_BOOL = "tag:yaml.org,2002:bool"
_NULL = "tag:yaml.org,2002:null"
_SEQ = "tag:yaml.org,2002:seq"
_MAP = "tag:yaml.org,2002:map"

_CORE_RESOLVERS: tuple[tuple[str, str, str], ...] = (
    (_NULL, r"^(?:~|null|Null|NULL|)$", "~nN"),
    (_BOOL, r"^(?:true|True|TRUE|false|False|FALSE)$", "tTfF"),
    (_INT, r"^[-+]?[0-9]+$", "-+0123456789"),
    (
        _FLOAT,
        r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$",
        "-+0123456789.",
    ),
)


# libyaml's parser is about ten times faster than PyYAML's pure-Python one; both apply the
# Python resolvers below, so the result is the same. Only syntax-error wording may differ.
_SafeLoaderBase: type[yaml.SafeLoader] = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _CoreLoader(_SafeLoaderBase):  # type: ignore[valid-type,misc]
    """A safe YAML loader with the YAML 1.2 core schema's implicit types."""

    yaml_implicit_resolvers: dict[str, list[tuple[str, re.Pattern[str]]]] = {}  # noqa: RUF012


for _tag, _pattern, _first in _CORE_RESOLVERS:
    _CoreLoader.add_implicit_resolver(
        _tag, re.compile(_pattern), [*_first, ""] if _tag == _NULL else list(_first)
    )


def _line(node_or_event: Any) -> int | None:
    mark = getattr(node_or_event, "start_mark", None)
    return None if mark is None else int(mark.line) + 1


def _prepass(text: str, document: str) -> None:
    """Walk parser events: bound depth and reject anchors, aliases and tags before composing."""
    depth = 0
    for event in yaml.parse(text, Loader=_CoreLoader):
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None) is not None:
            raise _fail(
                IssueCode.ALIAS_NOT_ALLOWED,
                "YAML anchors (&name) and aliases (*name) are not supported; "
                "write each value out in full",
                line=_line(event),
                document=document,
            )
        tag = getattr(event, "tag", None)
        if tag is not None and (tag != _STR or isinstance(event, yaml.CollectionStartEvent)):
            raise _fail(
                IssueCode.TAG_NOT_ALLOWED,
                f"YAML tag {tag!r} is not supported; only plain values (and !!str) are allowed",
                line=_line(event),
                document=document,
            )
        if isinstance(event, yaml.CollectionStartEvent):
            depth += 1
            if depth > MAX_DEPTH:
                raise _too_deep(_line(event), document)
        elif isinstance(event, yaml.CollectionEndEvent):
            depth -= 1


_SPECIAL_FLOATS = {
    ".inf": float("inf"),
    "+.inf": float("inf"),
    "-.inf": float("-inf"),
    ".nan": float("nan"),
}


def _scalar(node: yaml.ScalarNode, path: list[str | int], document: str) -> object:
    value: str = node.value
    if node.tag == _STR:
        return value
    if node.tag == _NULL:
        return None
    if node.tag == _BOOL:
        return value.lower() == "true"
    if node.tag == _INT:
        return _check_int_literal(value, json_pointer(path), _line(node), document)
    if node.tag == _FLOAT:
        special = _SPECIAL_FLOATS.get(value.lower())
        return special if special is not None else float(value)
    raise _fail(  # pragma: no cover - the prepass rejects every other tag
        IssueCode.TAG_NOT_ALLOWED,
        f"YAML tag {node.tag!r} is not supported",
        line=_line(node),
        document=document,
    )


def _construct(
    node: yaml.Node, path: list[str | int], lines: dict[str, int], document: str
) -> object:
    """Turn a composed node into plain data (depth already bounded by the prepass)."""
    if isinstance(node, yaml.ScalarNode):
        return _scalar(node, path, document)
    if isinstance(node, yaml.SequenceNode):
        items: list[object] = []
        for index, child in enumerate(node.value):
            child_path = [*path, index]
            lines.setdefault(json_pointer(child_path), _line(child) or 0)
            items.append(_construct(child, child_path, lines, document))
        return items
    if isinstance(node, yaml.MappingNode):
        mapping: dict[str, object] = {}
        first_line: dict[str, int | None] = {}
        for key_node, value_node in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                raise _fail(
                    IssueCode.INVALID_KEY,
                    "mapping keys must be plain names, not lists or mappings",
                    path=json_pointer(path),
                    line=_line(key_node),
                    document=document,
                )
            key = str(key_node.value)
            child_path = [*path, key]
            pointer = json_pointer(child_path)
            if key in mapping:
                raise _fail(
                    IssueCode.DUPLICATE_KEY,
                    f"key {key!r} appears twice in the same mapping (lines {first_line[key]} and "
                    f"{_line(key_node)}); each key may appear only once",
                    path=pointer,
                    line=_line(key_node),
                    document=document,
                )
            first_line[key] = _line(key_node)
            lines[pointer] = _line(key_node) or 0
            mapping[key] = _construct(value_node, child_path, lines, document)
        return mapping
    raise TypeError(f"unexpected YAML node {node!r}")  # pragma: no cover


def parse_yaml(source: str | bytes, *, document: str = "") -> ParsedText:
    """Read one YAML document into plain data, safely. Raises :class:`SpecLoadError`.

    ``document`` names the document kind in any issue raised.
    """
    text = _as_text(source, document)
    try:
        _prepass(text, document)
        node = yaml.compose(text, Loader=_CoreLoader)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark or exc.context_mark
        line = None if mark is None else mark.line + 1
        where = "" if mark is None else f"line {mark.line + 1}, column {mark.column + 1}: "
        problem = exc.problem or exc.context or "invalid YAML"
        if "nesting depth" in problem:  # libyaml's own limit, met while scanning ahead
            raise _too_deep(line, document) from None
        if "expected a single document" in str(exc):
            raise _fail(
                IssueCode.NOT_A_DOCUMENT,
                f"{where}the text holds more than one YAML document; give exactly one",
                line=line,
                document=document,
            ) from None
        raise _fail(
            IssueCode.SYNTAX_ERROR, f"{where}{problem}", line=line, document=document
        ) from None
    except yaml.YAMLError as exc:
        raise _fail(IssueCode.SYNTAX_ERROR, f"invalid YAML: {exc}", document=document) from None
    if node is None:
        raise _fail(
            IssueCode.NOT_A_DOCUMENT, "the document is empty; expected a mapping", document=document
        )
    lines: dict[str, int] = {"": _line(node) or 1}
    data = _construct(node, [], lines, document)
    return ParsedText(data, lines)


class _CanonicalDumper(yaml.SafeDumper):
    """Safe dumper: never writes anchors; quotes anything a YAML 1.1 or 1.2 reader would retype."""

    def ignore_aliases(self, data: object) -> bool:
        return True


for _tag, _pattern, _first in _CORE_RESOLVERS:
    _CanonicalDumper.add_implicit_resolver(
        _tag, re.compile(_pattern), [*_first, ""] if _tag == _NULL else list(_first)
    )


def _represent_list(dumper: yaml.SafeDumper, data: list[object]) -> yaml.SequenceNode:
    flow = bool(data) and all(not isinstance(item, dict | list) for item in data)
    return dumper.represent_sequence(_SEQ, data, flow_style=flow)


_CanonicalDumper.add_representer(list, _represent_list)


def dump_yaml(plain: object) -> str:
    """Write plain data (from :func:`to_plain`) as canonical YAML."""
    return yaml.dump(
        plain,
        Dumper=_CanonicalDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=100,
        indent=2,
    )


# --------------------------------------------------------------------------- JSON

_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)
_JSON_BRACKET = re.compile(r"[\[\]{}]")


def _json_depth_check(text: str, document: str) -> None:
    depth = 0
    for match in _JSON_BRACKET.finditer(_JSON_STRING.sub('""', text)):
        if match.group() in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise _too_deep(None, document)
        else:
            depth -= 1


def parse_json(source: str | bytes, *, document: str = "") -> ParsedText:
    """Read one JSON document into plain data, safely. Raises :class:`SpecLoadError`.

    NaN and Infinity literals are read as floats so that the models can report
    them at their path.
    """
    text = _as_text(source, document)
    _json_depth_check(text, document)
    duplicates: list[tuple[int, str]] = []

    def pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                duplicates.append((id(result), key))
            result[key] = value
        return result

    def parse_int(literal: str) -> int:
        return _check_int_literal(literal, "", None, document)

    try:
        data = json.loads(text, object_pairs_hook=pairs_hook, parse_int=parse_int)
    except json.JSONDecodeError as exc:
        raise _fail(
            IssueCode.SYNTAX_ERROR,
            f"line {exc.lineno}, column {exc.colno}: {exc.msg}",
            line=exc.lineno,
            document=document,
        ) from None
    if duplicates:
        owner, key = duplicates[0]
        path = _find_container(data, owner) or []
        raise _fail(
            IssueCode.DUPLICATE_KEY,
            f"key {key!r} appears twice in the same object; each key may appear only once",
            path=json_pointer([*path, key]),
            document=document,
        )
    return ParsedText(data)


def _find_container(data: object, target: int) -> list[str | int] | None:
    """Path of the container whose ``id`` is ``target`` (iterative; depth already bounded)."""
    stack: list[tuple[object, list[str | int]]] = [(data, [])]
    while stack:
        node, path = stack.pop()
        if id(node) == target:
            return path
        if isinstance(node, dict):
            stack.extend((v, [*path, k]) for k, v in node.items())
        elif isinstance(node, list):
            stack.extend((v, [*path, i]) for i, v in enumerate(node))
    return None  # pragma: no cover - the duplicate's owner is always in the tree


def dump_json(plain: object) -> str:
    """Write plain data (from :func:`to_plain`) as canonical JSON: 2-space indent, final newline."""
    return json.dumps(plain, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


# --------------------------------------------------------------------------- Python data


def check_structure(data: object, *, document: str = "") -> list[Issue]:
    """Check plain Python data for depth, size and key types before validation.

    Data from YAML or JSON text already passed these checks; this covers data
    handed over directly (for example by the MCP server). Iterative, so it is safe
    for any depth.
    """
    stack: list[tuple[object, int, list[str | int]]] = [(data, 1, [])]
    nodes = 0
    while stack:
        node, depth, path = stack.pop()
        nodes += 1
        if nodes > MAX_NODES:
            return [
                Issue(
                    document, "", IssueCode.TOO_LARGE, f"document has more than {MAX_NODES} values"
                )
            ]
        if isinstance(node, dict | list | tuple) and depth > MAX_DEPTH:
            return [
                Issue(
                    document,
                    json_pointer(path),
                    IssueCode.TOO_DEEP,
                    f"document nests mappings and lists more than {MAX_DEPTH} levels deep",
                )
            ]
        if isinstance(node, dict):
            for key, value in node.items():
                if not isinstance(key, str):
                    return [
                        Issue(
                            document,
                            json_pointer(path),
                            IssueCode.INVALID_KEY,
                            f"mapping keys must be strings; got {type(key).__name__} {key!r:.80}",
                        )
                    ]
                stack.append((value, depth + 1, [*path, key]))
        elif isinstance(node, list | tuple):
            stack.extend((value, depth + 1, [*path, i]) for i, value in enumerate(node))
    return []


def to_plain(spec: BaseModel) -> dict[str, Any]:
    """The canonical plain form of a spec: JSON types, model field order, defaults omitted."""
    return spec.model_dump(mode="json", exclude_defaults=True)
