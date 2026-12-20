"""Structured validation issues: what the MCP server, the HTTP API and the Studio show.

Every problem with a document, whether it is unreadable text, a bad field or an
inconsistency between documents, becomes an :class:`Issue` with:

- ``document``: which document it is in (``scene``, ``sensor``, ``atmosphere``, ``run``).
- ``source``: where that document came from (a file path or ``preset:<id>``), if known.
- ``path``: a JSON Pointer (RFC 6901) to the offending value, ``""`` for the whole document.
- ``line``: the 1-based source line, when the document was read from YAML.
- ``severity``: ``error`` or ``warning``; a document with only warnings is valid.
- ``code``: a stable :class:`~orss.specs.codes.IssueCode`.
- ``message``: one sentence saying what is valid and what was found.
- ``value``: the offending value as a JSON scalar, truncated.

Every text field of an issue is guaranteed to encode as UTF-8 (unpaired
surrogates are escaped), so issues can always be serialised.

:func:`issues_from_validation_error` converts a pydantic ``ValidationError``.
It walks the model types along each error's location so that it can drop the
union tags pydantic inserts, name the valid fields for an unknown one, and state
both bounds of a range.
"""

import difflib
import json
import math
import reprlib
import types
import typing
from collections.abc import Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, get_args, get_origin

import annotated_types
from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo

from orss.specs.base import CROSS_FIELD_ERROR_TYPE, Problem, pointer_of, unit_of
from orss.specs.codes import IssueCode, Severity

__all__ = [
    "MAX_ISSUES",
    "MAX_VALUE_CHARS",
    "Issue",
    "JsonScalar",
    "cap_issues",
    "issues_from_problems",
    "issues_from_validation_error",
    "json_pointer",
    "sort_issues",
    "summarize_value",
]

type JsonScalar = str | int | float | bool | None

MAX_VALUE_CHARS = 120
"""Longest text kept in :attr:`Issue.value`."""

MAX_ISSUES = 1000
"""Most issues returned for one check; the last one then says how many were left out."""

_LARGEST_EXACT_INT = 2**53

json_pointer = pointer_of
"""Join path parts into an RFC 6901 JSON Pointer (``""`` for no parts)."""


def _utf8_safe(text: str) -> str:
    """``text`` with unpaired surrogates escaped, so it always encodes as UTF-8."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text


@dataclass(frozen=True, slots=True)
class Issue:
    """One problem with a document. See the module docstring for the fields."""

    document: str
    path: str
    code: IssueCode
    message: str
    value: JsonScalar = None
    line: int | None = None
    severity: Severity = Severity.ERROR
    source: str = ""

    def __post_init__(self) -> None:
        for name in ("document", "path", "message", "source"):
            object.__setattr__(self, name, _utf8_safe(getattr(self, name)))
        if isinstance(self.value, str):
            object.__setattr__(self, "value", _utf8_safe(self.value))

    @property
    def is_error(self) -> bool:
        """True for an error, False for a warning."""
        return self.severity is Severity.ERROR

    def to_dict(self) -> dict[str, JsonScalar]:
        """A JSON-serialisable dictionary with keys in a fixed order."""
        return {
            "document": self.document,
            "source": self.source,
            "path": self.path,
            "line": self.line,
            "severity": str(self.severity),
            "code": str(self.code),
            "message": self.message,
            "value": self.value,
        }

    def __str__(self) -> str:
        where = f"{self.document}:{self.path or '/'}"
        if self.line is not None:
            where += f" (line {self.line})"
        return f"{where}: {self.severity}: {self.message} [{self.code}]"


# --------------------------------------------------------------------------- values


_repr = reprlib.Repr()
_repr.maxlevel = 3
_repr.maxstring = MAX_VALUE_CHARS
_repr.maxother = MAX_VALUE_CHARS
_repr.maxlong = 40


def _int_text(value: int) -> str | None:
    """A placeholder for integers too large to format cheaply, else ``None``."""
    if abs(value) >= 10**40:
        digits = math.floor(value.bit_length() * math.log10(2)) + 1
        return f"<integer of about {digits} digits>"
    return None


def summarize_value(value: object) -> JsonScalar:
    """``value`` as a short JSON scalar for :attr:`Issue.value`.

    Strings are cut to :data:`MAX_VALUE_CHARS`; NaN and infinities become the
    strings ``"nan"``, ``"inf"`` and ``"-inf"``; integers beyond 2**53 become
    strings; lists and mappings become truncated JSON text. Safe for deeply
    nested input and for integers too large to print.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if abs(value) <= _LARGEST_EXACT_INT:
            return value
        return _int_text(value) or _truncate(str(value))
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return _truncate(_utf8_safe(value))
    return _truncate(_utf8_safe(_json_text(value)))


def _json_text(value: object) -> str:
    def default(item: object) -> object:
        if isinstance(item, int) and (big := _int_text(item)) is not None:
            return big
        if isinstance(item, tuple | set | frozenset):
            return list(item)
        return str(item)

    try:
        return json.dumps(value, ensure_ascii=False, default=default)
    except (RecursionError, ValueError, TypeError):
        return _repr.repr(value)


def _truncate(text: str) -> str:
    return text if len(text) <= MAX_VALUE_CHARS else text[: MAX_VALUE_CHARS - 1] + "\u2026"


def _show(value: object) -> str:
    """A short description of an input value for a message: its kind and JSON value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"boolean {str(value).lower()}"
    if isinstance(value, int):
        return f"integer {summarize_value(value)}"
    if isinstance(value, float):
        return f"number {summarize_value(value)}"
    if isinstance(value, str):
        return f"string {json.dumps(_truncate(_utf8_safe(value)), ensure_ascii=False)}"
    if isinstance(value, Mapping):
        return "a mapping"
    if isinstance(value, list | tuple):
        return f"a list of {len(value)} items"
    return type(value).__name__


def _number(value: object) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


# --------------------------------------------------------------------------- ordering and capping


def _natural_key(path: str) -> tuple[tuple[int, int, str], ...]:
    return tuple(
        (0, int(part), "") if part.isdigit() and len(part) < 20 else (1, 0, part)
        for part in path.split("/")
    )


def sort_issues(issues: Iterable[Issue]) -> list[Issue]:
    """Sort by document, then path (list indices numerically), then severity, code, message."""
    return sorted(
        issues,
        key=lambda i: (
            i.document,
            _natural_key(i.path),
            i.severity != Severity.ERROR,
            str(i.code),
            i.message,
        ),
    )


def cap_issues(issues: Sequence[Issue], limit: int = MAX_ISSUES) -> list[Issue]:
    """At most ``limit`` issues; the last one then says how many more there were."""
    if len(issues) <= limit:
        return list(issues)
    kept = list(issues[: limit - 1])
    rest = issues[limit - 1 :]
    errors = sum(1 for i in rest if i.is_error)
    return [
        *kept,
        Issue(
            "",
            "",
            IssueCode.TOO_MANY_ISSUES,
            f"{len(rest)} more issues are not shown ({errors} errors, {len(rest) - errors} "
            "warnings); fix the ones above and check again",
            len(rest),
            severity=Severity.ERROR if errors else Severity.WARNING,
        ),
    ]


def issues_from_problems(
    problems: Iterable[Problem], document: str, prefix: Sequence[str | int] = ()
) -> list[Issue]:
    """Issues for model-rule problems whose paths are relative to ``prefix``."""
    return [
        Issue(
            document,
            pointer_of([*prefix, *p.path]),
            p.code,
            p.render(prefix),
            summarize_value(p.value),
            severity=p.severity,
        )
        for p in problems
    ]


# --------------------------------------------------------------------------- walking model types


@dataclass
class _Location:
    parts: list[str | int] = field(default_factory=list)
    model: type[BaseModel] | None = None
    field_name: str | None = None
    field_info: FieldInfo | None = None
    leaf: Any = None
    constraints: list[Any] = field(default_factory=list)


def _is_model(tp: object) -> typing.TypeGuard[type[BaseModel]]:
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def _unwrap(tp: Any, constraints: list[Any]) -> Any:
    """Strip ``Annotated`` (collecting bounds) and ``X | None``; return the core type."""
    while True:
        origin = get_origin(tp)
        if origin is Annotated:
            base, *metadata = get_args(tp)
            for item in metadata:
                if isinstance(item, FieldInfo):
                    constraints.extend(item.metadata)
                else:
                    constraints.append(item)
            tp = base
            continue
        if origin in (typing.Union, types.UnionType):
            members = [a for a in get_args(tp) if a is not type(None)]
            if len(members) == 1:
                tp = members[0]
                continue
        return tp


def _union_variants(tp: Any) -> dict[str, type[BaseModel]] | None:
    """For a tagged union of models, map each ``type`` tag to its model."""
    if get_origin(tp) not in (typing.Union, types.UnionType):
        return None
    variants: dict[str, type[BaseModel]] = {}
    for member in get_args(tp):
        member = _unwrap(member, [])
        if not _is_model(member) or "type" not in member.model_fields:
            return None
        for tag in get_args(member.model_fields["type"].annotation):
            variants[str(tag)] = member
    return variants


def _walk(root: type[BaseModel], loc: Sequence[str | int]) -> _Location:
    """Follow ``loc`` through the model types, dropping union tags from the path."""
    where = _Location(leaf=root)
    tp: Any = root
    index = 0
    while index < len(loc):
        key = loc[index]
        tp = _unwrap(tp, where.constraints)
        origin = get_origin(tp)
        variants = _union_variants(tp)
        if _is_model(tp):
            where.parts.append(key)
            where.model = tp
            info = tp.model_fields.get(key) if isinstance(key, str) else None
            where.field_name = key if isinstance(key, str) and info is not None else None
            where.field_info = info
            where.constraints = list(info.metadata) if info is not None else []
            tp = info.annotation if info is not None else None
        elif variants is not None and isinstance(key, str) and key in variants:
            tp = variants[key]  # a union tag: not part of the document path
        elif origin in (tuple, list) and isinstance(key, int):
            where.parts.append(key)
            args = [a for a in get_args(tp) if a is not Ellipsis]
            where.constraints = []
            if len(args) == 1 or get_args(tp)[-1] is Ellipsis:
                tp = args[0]
            else:
                tp = args[key] if key < len(args) else None
        elif origin is dict:
            where.parts.append(key)
            key_type, value_type = get_args(tp)
            where.constraints = []
            if index + 1 < len(loc) and loc[index + 1] == "[key]":
                index += 1
                tp = key_type
            else:
                tp = value_type
        else:
            where.parts.append(key)
            tp = None
        index += 1
    where.leaf = _unwrap(tp, where.constraints) if tp is not None else None
    return where


def _expected(where: _Location) -> str:
    leaf = where.leaf
    origin = get_origin(leaf)
    if leaf is float:
        return "a number"
    if leaf is int:
        return "an integer"
    if leaf is str:
        return "a string"
    if leaf is bool:
        return "true or false"
    if origin in (tuple, list):
        return "a list"
    if origin is dict:
        return "a mapping of ids to entries"
    if _is_model(leaf):
        return f"a mapping with fields {', '.join(leaf.model_fields)}"
    if _union_variants(leaf) is not None:
        return "a mapping with a 'type' field"
    if origin is Literal:
        return "one of " + ", ".join(json.dumps(a) for a in get_args(leaf))
    return "a value of the right type"


type _Bound = tuple[object, bool] | None


def _bounds(constraints: Iterable[Any]) -> tuple[_Bound, _Bound]:
    """The (value, inclusive) lower and upper bounds among pydantic's constraint objects."""
    lower: _Bound = None
    upper: _Bound = None
    for item in constraints:
        if isinstance(item, annotated_types.Gt):
            lower = (item.gt, False)
        elif isinstance(item, annotated_types.Ge):
            lower = (item.ge, True)
        elif isinstance(item, annotated_types.Lt):
            upper = (item.lt, False)
        elif isinstance(item, annotated_types.Le):
            upper = (item.le, True)
    return lower, upper


def _range_message(where: _Location, value: object) -> str:
    unit = unit_of(where.field_name)
    suffix = f" {unit}" if unit else ""
    lower, upper = _bounds(where.constraints)
    if lower is not None and upper is not None and lower[1] and upper[1]:
        rule = f"between {_number(lower[0])} and {_number(upper[0])}{suffix}"
    else:
        pieces = []
        if lower is not None:
            pieces.append(f"{'at least' if lower[1] else 'greater than'} {_number(lower[0])}")
        if upper is not None:
            pieces.append(f"{'at most' if upper[1] else 'less than'} {_number(upper[0])}")
        rule = " and ".join(pieces) + suffix
    if isinstance(value, int | float) and not isinstance(value, bool):
        shown = str(summarize_value(value)) if isinstance(value, int) else repr(value)
    else:
        shown = _show(value)
    return f"must be {rule}; got {shown}"


# --------------------------------------------------------------------------- conversion

_TYPE_ERROR_SUFFIXES = ("_type", "_parsing")
_RANGE_ERRORS = frozenset({"greater_than", "greater_than_equal", "less_than", "less_than_equal"})
_CUSTOM_CODES = frozenset(str(code) for code in IssueCode)


def _field_help(where: _Location) -> str:
    if where.field_info is None or not where.field_info.description:
        return ""
    text = where.field_info.description
    return f" ({text if len(text) <= 160 else text[:159] + chr(0x2026)})"


def _convert(error: Mapping[str, Any], root: type[BaseModel], document: str) -> list[Issue]:
    kind: str = error["type"]
    loc: tuple[str | int, ...] = tuple(error["loc"])
    ctx: Mapping[str, Any] = error.get("ctx") or {}
    value = error.get("input")
    where = _walk(root, loc)

    def issue(
        code: IssueCode,
        message: str,
        *,
        parts: Sequence[str | int] | None = None,
        val: object = value,
    ) -> Issue:
        pointer = pointer_of(where.parts if parts is None else parts)
        return Issue(document, pointer, code, message, summarize_value(val))

    if kind == CROSS_FIELD_ERROR_TYPE:
        return issues_from_problems(ctx["problems"], document, where.parts)
    if kind in _CUSTOM_CODES:
        return [issue(IssueCode(kind), str(ctx.get("message", error["msg"])))]
    if kind == "missing":
        return [issue(IssueCode.REQUIRED, f"is required{_field_help(where)}", val=None)]
    if kind == "extra_forbidden":
        name = str(loc[-1]) if loc else ""
        valid = list(where.model.model_fields) if where.model is not None else []
        close = difflib.get_close_matches(name, valid, n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        return [
            issue(
                IssueCode.UNKNOWN_FIELD,
                f"{name[:80]!r} is not a field here; valid fields are {', '.join(valid)}{hint}",
            )
        ]
    if kind in ("union_tag_invalid", "union_tag_not_found"):
        variants = _union_variants(where.leaf) or {}
        choices = ", ".join(repr(t) for t in variants)
        if kind == "union_tag_invalid":
            tag = ctx.get("tag")
            return [
                issue(
                    IssueCode.INVALID_CHOICE,
                    f"type must be one of {choices}; got {tag!r}",
                    parts=[*where.parts, "type"],
                    val=tag,
                )
            ]
        return [
            issue(
                IssueCode.REQUIRED,
                f"is required here and must be one of {choices}",
                parts=[*where.parts, "type"],
                val=None,
            )
        ]
    if kind in ("literal_error", "enum"):
        return [
            issue(
                IssueCode.INVALID_CHOICE,
                f"must be one of {ctx.get('expected')}; got {_show(value)}",
            )
        ]
    if kind in _RANGE_ERRORS:
        return [issue(IssueCode.OUT_OF_RANGE, _range_message(where, value))]
    if kind == "finite_number":
        unit = unit_of(where.field_name)
        return [
            issue(
                IssueCode.NOT_FINITE,
                f"must be a finite number{' in ' + unit if unit else ''}; "
                f"got {summarize_value(value)}",
            )
        ]
    if kind == "string_unicode":
        return [
            issue(
                IssueCode.INVALID_UNICODE,
                "must be valid Unicode text; it has an unpaired surrogate",
            )
        ]
    if kind in ("too_short", "too_long"):
        bound = ctx.get("min_length") if kind == "too_short" else ctx.get("max_length")
        length = len(value) if isinstance(value, Sized) else ctx.get("actual_length")
        if (
            kind == "too_short"
            and isinstance(length, int)
            and isinstance(bound, int)
            and length >= bound
        ):
            # Pydantic also reports a list as too short "after validation" when some of its
            # items failed; those items already have their own issues.
            return []
        rule = "at least" if kind == "too_short" else "at most"
        noun = "item" if bound == 1 else "items"
        return [
            issue(
                IssueCode.WRONG_LENGTH, f"must have {rule} {bound} {noun}; got {length}", val=length
            )
        ]
    if kind.endswith(_TYPE_ERROR_SUFFIXES) or kind in ("int_from_float", "model_attributes_type"):
        return [issue(IssueCode.WRONG_TYPE, f"must be {_expected(where)}; got {_show(value)}")]
    return [issue(IssueCode.INVALID_VALUE, str(error["msg"]))]


def issues_from_validation_error(
    error: ValidationError, model: type[BaseModel], document: str
) -> list[Issue]:
    """Convert a pydantic error raised while validating ``model`` into sorted issues."""
    issues: list[Issue] = []
    for item in error.errors(include_url=False):
        issues.extend(_convert(item, model, document))
    return sort_issues(issues)
