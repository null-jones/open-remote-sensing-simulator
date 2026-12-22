"""Safe YAML and JSON reading, and canonical dumping, for spec documents.

Reading
    Text is bounded before it is parsed: at most :data:`MAX_DOCUMENT_BYTES`, and
    a single linear pre-scan bounds nesting (:data:`MAX_DEPTH`) and the number of
    values (:data:`MAX_NODES`) before any recursive or allocating step. YAML is
    read with PyYAML's safe parser (libyaml when installed) and the YAML 1.2 core
    schema's ``null``, ``bool`` and ``float`` forms with *decimal* integers only:
    ``no``, ``on`` and ``yes`` stay strings, ``1e3`` is the number 1000.0, ``012``
    is the integer 12, and ``0x10``, ``0o17``, ``1_000`` and timestamps stay
    strings (the safe direction; the models then reject or parse them). Anchors,
    aliases, merge keys and tags other than ``!!str`` on a scalar are rejected,
    as are duplicate keys, non-scalar keys, integers with more than
    :data:`MAX_INT_DIGITS` digits and unpaired UTF-16 surrogates. JSON gets the
    same checks. Every failure is a :class:`~orss.errors.SpecLoadError` carrying
    structured issues.

Dumping
    :func:`to_plain` gives the canonical plain form of a model: fields in model
    order, fields equal to their defaults left out. :func:`dump_yaml` and
    :func:`dump_json` write it deterministically with no anchors; floats are
    written with :func:`repr`, so they read back exactly.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import yaml
from pydantic import BaseModel

from orss.errors import SpecLoadError
from orss.specs.base import MAX_INT_DIGITS
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue, json_pointer

__all__ = [
    "MAX_DEPTH",
    "MAX_DOCUMENT_BYTES",
    "MAX_INT_DIGITS",
    "MAX_NODES",
    "ParsedText",
    "check_structure",
    "dump_json",
    "dump_yaml",
    "dump_yaml_by_entry",
    "parse_json",
    "parse_yaml",
    "to_plain",
]

MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
"""Largest document accepted, in bytes of UTF-8 (4 MiB)."""

MAX_DEPTH = 32
"""Deepest nesting of mappings and lists accepted (the top-level mapping is depth 1)."""

MAX_NODES = 200_000
"""Most values (scalars, lists and mappings) in one document."""

_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_INT_LIMIT = 10**MAX_INT_DIGITS


@dataclass(frozen=True, slots=True)
class ParsedText:
    """Plain data read from text, plus the 1-based line of each path when known (YAML)."""

    data: object
    lines: Mapping[str, int] = field(default_factory=dict)


def _fail(
    code: IssueCode, message: str, *, path: str = "", line: int | None = None, document: str = ""
) -> SpecLoadError:
    return SpecLoadError([Issue(document, path, code, message, None, line)])


_TOO_MANY_NODES = (
    f"document has more than {MAX_NODES} values (each corner [x, y] of an outline counts as "
    "three, and a scene may have at most 60000 corners over all its extruded polygons); split "
    "it, simplify outlines or use fewer, larger entries"
)


def _too_large_nodes(document: str, line: int | None = None) -> SpecLoadError:
    return _fail(
        IssueCode.TOO_LARGE,
        _TOO_MANY_NODES,
        line=line,
        document=document,
    )


def _too_deep(line: int | None, document: str, path: str = "") -> SpecLoadError:
    return _fail(
        IssueCode.TOO_DEEP,
        f"document nests mappings and lists more than {MAX_DEPTH} levels deep",
        path=path,
        line=line,
        document=document,
    )


def _surrogate_error(document: str, path: str = "", line: int | None = None) -> SpecLoadError:
    return _fail(
        IssueCode.INVALID_UNICODE,
        "text contains an unpaired UTF-16 surrogate (U+D800 to U+DFFF), which is not a character",
        path=path,
        line=line,
        document=document,
    )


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
    match = _SURROGATE_RE.search(source)
    if match is not None:
        raise _surrogate_error(document, line=source.count("\n", 0, match.start()) + 1)
    return source.removeprefix("\ufeff")


def _check_int(text: str, path: str, line: int | None, document: str) -> int:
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


def _check_string(value: str, path: str, line: int | None, document: str) -> str:
    if _SURROGATE_RE.search(value) is not None:
        raise _surrogate_error(document, path, line)
    return value


# --------------------------------------------------------------------------- YAML

_STR = "tag:yaml.org,2002:str"
_INT = "tag:yaml.org,2002:int"
_FLOAT = "tag:yaml.org,2002:float"
_BOOL = "tag:yaml.org,2002:bool"
_NULL = "tag:yaml.org,2002:null"
_SEQ = "tag:yaml.org,2002:seq"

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


def _first_chars(tag: str, first: str) -> list[str | None]:
    return [*first, ""] if tag == _NULL else list(first)


# libyaml's parser is about ten times faster than PyYAML's pure-Python one; both apply the
# Python resolvers below, so the result is the same. Only syntax-error wording may differ.
_LoaderBase: type[yaml.SafeLoader] = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_DumperBase: type[yaml.SafeDumper] = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


class _CoreLoader(_LoaderBase):  # type: ignore[valid-type,misc]
    """A safe YAML loader with the core schema's implicit types and decimal integers."""

    yaml_implicit_resolvers: dict[str, list[tuple[str, re.Pattern[str]]]] = {}  # noqa: RUF012


for _tag, _pattern, _first in _CORE_RESOLVERS:
    _CoreLoader.add_implicit_resolver(_tag, re.compile(_pattern), _first_chars(_tag, _first))


def _line(node_or_event: Any) -> int | None:
    mark = getattr(node_or_event, "start_mark", None)
    return None if mark is None else int(mark.line) + 1


def _prepass(text: str, document: str) -> None:
    """Walk parser events once: bound depth and value count; reject anchors, aliases, tags."""
    depth = 0
    nodes = 0
    # One entry per open collection: [is_mapping, next_node_is_a_key]. Keys are not values.
    open_collections: list[list[bool]] = []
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
                f"YAML tag {tag[:80]!r} is not supported; only plain values (and !!str on a "
                "scalar) are allowed",
                line=_line(event),
                document=document,
            )
        if isinstance(event, yaml.ScalarEvent | yaml.CollectionStartEvent):
            is_key = False
            if open_collections and open_collections[-1][0]:
                is_key = open_collections[-1][1]
                open_collections[-1][1] = not is_key
            if not is_key:
                nodes += 1
                if nodes > MAX_NODES:
                    raise _too_large_nodes(document, _line(event))
        if isinstance(event, yaml.CollectionStartEvent):
            depth += 1
            if depth > MAX_DEPTH:
                raise _too_deep(_line(event), document)
            open_collections.append([isinstance(event, yaml.MappingStartEvent), True])
        elif isinstance(event, yaml.CollectionEndEvent):
            depth -= 1
            open_collections.pop()


_SPECIAL_FLOATS = {
    ".inf": float("inf"),
    "+.inf": float("inf"),
    "-.inf": float("-inf"),
    ".nan": float("nan"),
}


def _scalar(node: yaml.ScalarNode, path: list[str | int], document: str) -> object:
    value: str = node.value
    if node.tag == _STR:
        return _check_string(value, json_pointer(path), _line(node), document)
    if node.tag == _NULL:
        return None
    if node.tag == _BOOL:
        return value.lower() == "true"
    if node.tag == _INT:
        return _check_int(value, json_pointer(path), _line(node), document)
    if node.tag == _FLOAT:
        special = _SPECIAL_FLOATS.get(value.lower())
        return special if special is not None else float(value)
    raise _fail(  # pragma: no cover - the prepass rejects every other tag
        IssueCode.TAG_NOT_ALLOWED, f"YAML tag {node.tag!r} is not supported", document=document
    )


def _construct(
    node: yaml.Node, path: list[str | int], lines: dict[str, int], document: str
) -> object:
    """Turn a composed node into plain data (depth and size already bounded by the prepass)."""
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
            key = _check_string(str(key_node.value), json_pointer(path), _line(key_node), document)
            child_path = [*path, key]
            pointer = json_pointer(child_path)
            if key in mapping:
                raise _fail(
                    IssueCode.DUPLICATE_KEY,
                    f"key {key[:80]!r} appears twice in the same mapping (lines {first_line[key]} "
                    f"and {_line(key_node)}); each key may appear only once",
                    path=pointer,
                    line=_line(key_node),
                    document=document,
                )
            first_line[key] = _line(key_node)
            lines[pointer] = _line(key_node) or 0
            mapping[key] = _construct(value_node, child_path, lines, document)
        return mapping
    raise TypeError(f"unexpected YAML node {node!r}")  # pragma: no cover


def parse_yaml(
    source: str | bytes,
    *,
    document: str = "",
    composed: Callable[[str, yaml.Node], None] | None = None,
) -> ParsedText:
    """Read one YAML document into plain data, safely. Raises :class:`SpecLoadError`.

    ``composed`` is called with the text as read and its node tree once the document has been
    accepted, for whoever needs the marks of the nodes."""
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
        if "invalid Unicode character escape" in problem:  # libyaml: an escaped surrogate
            raise _surrogate_error(document, line=line) from None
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
        raise _fail(
            IssueCode.SYNTAX_ERROR, f"invalid YAML: {exc}"[:300], document=document
        ) from None
    if node is None:
        raise _fail(
            IssueCode.NOT_A_DOCUMENT, "the document is empty; expected a mapping", document=document
        )
    lines: dict[str, int] = {"": _line(node) or 1}
    data = _construct(node, [], lines, document)
    if composed is not None:
        composed(text, node)
    return ParsedText(data, lines)


class _CanonicalDumper(_DumperBase):  # type: ignore[valid-type,misc]
    """Safe dumper: never writes anchors; quotes anything a YAML 1.1 or 1.2 reader would retype."""

    def ignore_aliases(self, data: object) -> bool:
        return True


for _tag, _pattern, _first in _CORE_RESOLVERS:
    _CanonicalDumper.add_implicit_resolver(_tag, re.compile(_pattern), _first_chars(_tag, _first))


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


def dump_yaml_by_entry(
    plain: Mapping[str, object],
    sections: Sequence[str],
    written: Callable[[bytes], str | None],
    keep: Callable[[bytes, str], None],
) -> str:
    """:func:`dump_yaml` of a mapping, the same text, put together from its parts.

    Each top-level key is written by itself, and each entry of the mappings named in
    ``sections`` by itself, under its section's key so that it stands at the column it has in
    the whole document. ``written`` and ``keep`` remember the text of an entry under its
    value written as JSON (which keeps types, key order and every float apart, and says
    nothing about which objects are shared), so that only entries that changed are written
    again.

    A block mapping is written entry after entry, each starting a line, and the emitter carries
    nothing from one to the next, except the ``...`` it may add after a document: should a part
    have one, the whole mapping is written at once.
    """
    parts: list[str] = []
    for key, value in plain.items():
        if key not in sections or not isinstance(value, dict) or not value:
            part = dump_yaml({key: value})
            if part.endswith("\n...\n"):
                return dump_yaml(plain)
            parts.append(part)
            continue
        head = f"{key}:\n"
        parts.append(head)
        for name, entry in value.items():
            token = json.dumps((key, name, entry)).encode()
            found = written(token)
            if found is None:
                part = dump_yaml({key: {name: entry}})
                if not part.startswith(head) or part.endswith("\n...\n"):
                    return dump_yaml(plain)
                found = part[len(head) :]
                keep(token, found)
            parts.append(found)
    return "".join(parts)


# --------------------------------------------------------------------------- JSON

# One token per match: a complete or unterminated string (possessive, so never backtracks), or
# a structural character. Every string start matches to its end, so the scan is linear.
_JSON_TOKEN = re.compile(r'"(?:[^"\\]++|\\.)*+(?:"|\\?\Z)|[\[\]{},]', re.DOTALL)


def _json_prescan(text: str, document: str) -> None:
    """Bound nesting depth and value count in one linear pass, before parsing.

    Values are counted as the YAML pre-pass counts them: every scalar, list and mapping once.
    With one value per comma plus one for the first value of each non-empty container (and the
    root), an empty container adds nothing beyond itself.
    """
    depth = 0
    nodes = 1
    opened_at = -1  # end of the last opening bracket, or -1 if the previous token was not one
    for match in _JSON_TOKEN.finditer(text):
        char = match.group()[0]
        if opened_at >= 0 and not (char in "]}" and not text[opened_at : match.start()].strip()):
            nodes += 1  # the container just opened is not empty: count it
        opened_at = -1
        if char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise _too_deep(None, document)
            opened_at = match.end()
        elif char in "]}":
            depth -= 1
        elif char == ",":
            nodes += 1
        if nodes > MAX_NODES:
            raise _too_large_nodes(document)


def parse_json(source: str | bytes, *, document: str = "") -> ParsedText:
    """Read one JSON document into plain data, safely. Raises :class:`SpecLoadError`.

    NaN and Infinity literals are read as floats so that the models can report
    them at their path.
    """
    text = _as_text(source, document)
    _json_prescan(text, document)
    duplicates: list[tuple[int, str]] = []

    def pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                duplicates.append((id(result), key))
            result[key] = value
        return result

    def parse_int(literal: str) -> int:
        return _check_int(literal, "", None, document)

    try:
        data = json.loads(text, object_pairs_hook=pairs_hook, parse_int=parse_int)
    except json.JSONDecodeError as exc:
        raise _fail(
            IssueCode.SYNTAX_ERROR,
            f"line {exc.lineno}, column {exc.colno}: {exc.msg}",
            line=exc.lineno,
            document=document,
        ) from None
    except RecursionError:  # pragma: no cover - the prescan bounds depth far below the limit
        raise _too_deep(None, document) from None
    if duplicates:
        owner, key = duplicates[0]
        path = _find_container(data, owner) or []
        raise _fail(
            IssueCode.DUPLICATE_KEY,
            f"key {key[:80]!r} appears twice in the same object; each key may appear only once",
            path=json_pointer([*path, key]),
            document=document,
        )
    problems = check_structure(data, document=document)
    if problems:
        raise SpecLoadError(problems)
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
    """Check plain data for depth, size, key types, huge integers and unpaired surrogates.

    Iterative, so it is safe for any depth; it stops at the first problem.
    """
    stack: list[tuple[object, int, list[str | int]]] = [(data, 1, [])]
    nodes = 0

    def issue(code: IssueCode, path: list[str | int], message: str) -> list[Issue]:
        return [Issue(document, json_pointer(path), code, message)]

    while stack:
        node, depth, path = stack.pop()
        nodes += 1
        if nodes > MAX_NODES:
            return issue(IssueCode.TOO_LARGE, [], _TOO_MANY_NODES)
        if isinstance(node, str):
            if _SURROGATE_RE.search(node) is not None:
                return issue(
                    IssueCode.INVALID_UNICODE, path, "text contains an unpaired UTF-16 surrogate"
                )
        elif isinstance(node, int) and not isinstance(node, bool):
            if abs(node) >= _INT_LIMIT:
                return issue(
                    IssueCode.NUMBER_TOO_LONG,
                    path,
                    f"integer has more than {MAX_INT_DIGITS} digits",
                )
        elif isinstance(node, dict | list | tuple):
            if depth > MAX_DEPTH:
                return issue(
                    IssueCode.TOO_DEEP,
                    path,
                    f"document nests mappings and lists more than {MAX_DEPTH} levels deep",
                )
            if isinstance(node, dict):
                for key, value in node.items():
                    if not isinstance(key, str):
                        return issue(
                            IssueCode.INVALID_KEY,
                            path,
                            f"mapping keys must be strings; got {type(key).__name__}",
                        )
                    if _SURROGATE_RE.search(key) is not None:
                        return issue(
                            IssueCode.INVALID_UNICODE,
                            [*path, key],
                            "a key contains an unpaired UTF-16 surrogate",
                        )
                    stack.append((value, depth + 1, [*path, key]))
            else:
                stack.extend((value, depth + 1, [*path, i]) for i, value in enumerate(node))
    return []


def to_plain(spec: BaseModel) -> dict[str, Any]:
    """The canonical plain form of a spec: JSON types, model field order, defaults omitted."""
    return spec.model_dump(mode="json", exclude_defaults=True)
