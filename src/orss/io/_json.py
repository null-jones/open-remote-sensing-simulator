"""Canonical JSON: validation, freezing and byte-stable serialisation.

Canonical form (used for provenance and for every JSON ORSS writes):

* keys sorted, separators ``","`` and ``":"`` with no whitespace;
* ASCII only: every non-ASCII character escaped as ``\\uXXXX``;
* floats in Python's shortest round-trip ``repr`` (``0.1``, ``1e-05``, ``400.0``), which is
  stable across platforms for the same value; NaN and infinities are refused (not JSON);
* integers exactly; the values ORSS validates (:func:`freeze_json`) are bounded to
  ``|x| <= 2**53 - 1`` (:data:`MAX_JSON_INT`), the range a JavaScript ``JSON.parse`` reads
  exactly; larger numbers (a 128-bit seed) are written by their owners as decimal strings;
* nesting of at most :data:`MAX_JSON_DEPTH` levels in a value, counting the outermost array
  or object as level 1 (a document that wraps a block may nest
  :data:`DOCUMENT_ENVELOPE_DEPTH` levels more).

Equal values therefore always give equal bytes, and ``dumps(loads(text)) == text`` for
canonical text. Every refusal is an :class:`~orss.errors.InvalidProductError`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from orss.errors import InvalidProductError

__all__ = [
    "DOCUMENT_ENVELOPE_DEPTH",
    "MAX_JSON_DEPTH",
    "MAX_JSON_INT",
    "JSONValue",
    "canonical_dumps",
    "check_text",
    "freeze_json",
    "strict_loads",
    "thaw_json",
]

MAX_JSON_DEPTH = 32
"""Most levels of nested arrays and objects in an ``extra`` or ``georeference`` block; the
outermost array or object is level 1, so 32 nested lists are accepted and 33 are refused."""

DOCUMENT_ENVELOPE_DEPTH = 2
"""Extra levels a whole JSON document may have over a block inside it (the provenance object
around ``extra``, the attribute object around ``georeference``)."""

MAX_JSON_INT = 2**53 - 1
"""Largest integer magnitude accepted in JSON values: ``Number.MAX_SAFE_INTEGER``, the largest
range in which every integer is exactly representable by a double (JavaScript, the web app)."""

type JSONValue = bool | int | float | str | Sequence[JSONValue] | Mapping[str, JSONValue] | None


def check_text(
    value: object,
    field: str,
    *,
    max_length: int,
    allow_empty: bool = False,
    printable: bool = True,
) -> str:
    """Validate a text field: a ``str``, valid Unicode (no lone surrogates), bounded length,
    and (by default) printable (no control characters or line breaks).

    Raises:
        InvalidProductError: naming ``field`` and the rule broken.
    """
    if not isinstance(value, str):
        raise InvalidProductError(f"{field} must be a string, got {type(value).__name__}")
    if not value and not allow_empty:
        raise InvalidProductError(f"{field} must not be empty")
    if len(value) > max_length:
        raise InvalidProductError(
            f"{field} is {len(value)} characters long; at most {max_length} are allowed"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidProductError(f"{field} is not valid Unicode (lone surrogate)") from exc
    if printable and not value.isprintable():
        raise InvalidProductError(
            f"{field} must be printable text without control characters or line breaks"
        )
    return value


def freeze_json(value: object, path: str, depth: int = 0) -> JSONValue:
    """Validate a JSON-serialisable value and return an immutable copy.

    Lists and tuples become tuples, mappings become read-only mappings with sorted keys.
    Allowed leaves: ``None``, ``bool``, ``int`` (``|x| <= 2**53 - 1``), finite ``float`` and
    ``str``. Every string, key or value, at any depth, must be printable text: no control
    characters (terminal escape sequences), line breaks, or bidirectional overrides.
    Containers may nest at most :data:`MAX_JSON_DEPTH` levels (outermost = level 1).

    Raises:
        InvalidProductError: naming the path of the offending element.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if abs(value) > MAX_JSON_INT:
            raise InvalidProductError(
                f"{path}: integer {value} is outside +-(2**53 - 1), the range JSON readers in "
                "JavaScript parse exactly; write larger numbers as decimal strings"
            )
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidProductError(f"{path}: {value!r} is not valid JSON; use null or a string")
        return float(value)
    if isinstance(value, str):
        return check_text(value, path, max_length=1 << 20, allow_empty=True, printable=True)
    if isinstance(value, Mapping | list | tuple) and depth >= MAX_JSON_DEPTH:
        raise InvalidProductError(
            f"{path}: nesting deeper than {MAX_JSON_DEPTH} levels (the outermost array or "
            "object is level 1)"
        )
    if isinstance(value, Mapping):
        items: dict[str, JSONValue] = {}
        for key in sorted(value, key=_sort_key(path)):
            check_text(key, f"{path} key", max_length=256, allow_empty=False, printable=True)
            items[key] = freeze_json(value[key], f"{path}.{key}", depth + 1)
        return MappingProxyType(items)
    if isinstance(value, list | tuple):
        return tuple(freeze_json(v, f"{path}[{i}]", depth + 1) for i, v in enumerate(value))
    raise InvalidProductError(
        f"{path}: {type(value).__name__} is not JSON-serialisable "
        "(use None, bool, int, float, str, list or a str-keyed mapping)"
    )


def _sort_key(path: str) -> Any:
    def key(k: object) -> str:
        if not isinstance(k, str):
            raise InvalidProductError(f"{path}: keys must be strings, got {type(k).__name__}")
        return k

    return key


def thaw_json(value: JSONValue) -> Any:
    """Plain ``dict``/``list`` copy of a frozen JSON value, keys in sorted order."""
    if isinstance(value, Mapping):
        return {k: thaw_json(value[k]) for k in sorted(value)}
    if isinstance(value, tuple | list):
        return [thaw_json(v) for v in value]
    return value


def _check_depth(value: Any, limit: int, what: str) -> None:
    """Refuse nesting beyond ``limit`` levels (iteratively: no recursion on hostile input)."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, dict):
            children: Iterable[Any] = item.values()
        elif isinstance(item, list | tuple):
            children = item
        else:
            continue
        if level > limit:
            raise InvalidProductError(f"{what} is nested deeper than {limit} levels")
        stack.extend((child, level + 1) for child in children)


def canonical_dumps(
    value: Any, *, max_depth: int = MAX_JSON_DEPTH + DOCUMENT_ENVELOPE_DEPTH
) -> str:
    """Serialise plain JSON data in canonical form (see the module docstring).

    Raises:
        InvalidProductError: NaN or an infinity, a value JSON cannot hold, or nesting deeper
            than ``max_depth`` levels.
    """
    _check_depth(value, max_depth, "JSON value")
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except (ValueError, TypeError) as exc:
        raise InvalidProductError(f"value cannot be written as JSON: {exc}") from exc


def _no_constants(name: str) -> Any:
    raise InvalidProductError(f"{name} is not valid JSON")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidProductError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def strict_loads(text: str | bytes, what: str) -> Any:
    """Parse JSON strictly: UTF-8 only, no NaN or Infinity, no duplicate keys, nesting of at
    most ``MAX_JSON_DEPTH + DOCUMENT_ENVELOPE_DEPTH`` levels.

    Raises:
        InvalidProductError: on any violation, naming ``what``.
    """
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidProductError(f"{what} is not valid UTF-8") from exc
    try:
        parsed = json.loads(text, parse_constant=_no_constants, object_pairs_hook=_no_duplicates)
        _check_depth(parsed, MAX_JSON_DEPTH + DOCUMENT_ENVELOPE_DEPTH, "the document")
        return parsed
    except InvalidProductError as exc:
        raise InvalidProductError(f"{what}: {exc}") from exc
    except RecursionError as exc:
        raise InvalidProductError(f"{what} is nested too deeply") from exc
    except ValueError as exc:  # json.JSONDecodeError and int-conversion limits
        raise InvalidProductError(f"{what} is not valid JSON: {exc}") from exc
