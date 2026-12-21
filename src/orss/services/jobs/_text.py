"""Bounded, safe text for anything copied into a result an interface will show.

Exception messages, tracebacks, log lines and stage texts come from operations (arbitrary code)
or from worker output. A language model or a terminal reading them must not be handed control
characters (an ANSI escape rewrites a screen) or bidirectional controls (they reorder text
visually), nor megabytes of text. :func:`escape_text` truncates and escapes; :func:`find_nonfinite`
finds NaN and infinities, which JSON cannot carry.
"""

import math
import unicodedata
from collections.abc import Mapping
from typing import Any

from pydantic import JsonValue

__all__ = [
    "BIDI_CHARACTERS",
    "MAX_JSON_DEPTH",
    "MAX_JSON_INTEGER_BITS",
    "MAX_JSON_NODES",
    "escape_text",
    "find_nonfinite",
    "has_control_characters",
    "json_details",
    "json_shape_problem",
]

MAX_JSON_DEPTH = 32
"""Deepest nesting of lists and mappings accepted in parameters."""
MAX_JSON_NODES = 100_000
"""Most values (containers and scalars) accepted in parameters."""
MAX_JSON_INTEGER_BITS = 256
"""Largest integer accepted in parameters, in bits (the serialiser and pydantic fail on much
larger ones)."""

BIDI_CHARACTERS: frozenset[str] = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
"""Unicode bidirectional formatting characters (ALM, LRM, RLM, embeddings, overrides, isolates)."""
_LINE_SEPARATORS = frozenset("\u2028\u2029")


def _needs_escape(char: str, keep_newlines: bool) -> bool:
    if keep_newlines and char in "\n\t":
        return False
    return unicodedata.category(char) == "Cc" or char in BIDI_CHARACTERS or char in _LINE_SEPARATORS


def has_control_characters(text: str) -> bool:
    """True if ``text`` contains a control character (category Cc), a bidirectional control or
    a Unicode line or paragraph separator."""
    return any(_needs_escape(c, False) for c in text)


def escape_text(text: object, limit: int, *, keep_newlines: bool = False) -> str:
    """``text`` as a string of at most ``limit`` characters with control and bidirectional
    characters written as ``\\x1b`` or ``\\u202e``.

    ``keep_newlines`` leaves line feeds and tabs alone (tracebacks). A truncated text ends with
    ``...[truncated]``; the escaped text, not the original, is measured against ``limit``.
    """
    raw = str(text)
    clipped = raw[: limit + 1]  # escaping only grows the text, so more than limit+1 is wasted
    out = []
    for char in clipped:
        if _needs_escape(char, keep_newlines):
            code = ord(char)
            out.append(f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}")
        else:
            out.append(char)
    escaped = "".join(out)
    if len(escaped) > limit or len(raw) > limit + 1:
        marker = "...[truncated]"
        return escaped[: max(0, limit - len(marker))] + marker
    return escaped


def find_nonfinite(value: object, path: str = "") -> str | None:
    """The path of the first NaN or infinite float inside ``value`` (dicts, lists, tuples), or
    ``None``. Paths read ``steps``, ``bands[2]``, ``a.b``."""
    if isinstance(value, float):
        return path or "(value)" if not math.isfinite(value) else None
    if isinstance(value, dict):
        for key, item in value.items():
            found = find_nonfinite(item, f"{path}.{key}" if path else str(key))
            if found is not None:
                return found
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            found = find_nonfinite(item, f"{path}[{index}]")
            if found is not None:
                return found
    return None


def json_shape_problem(value: object) -> str | None:
    """Why ``value`` (parameters as given by a client) is too hostile to parse, or ``None``.

    Walks without recursion, so a deeply nested value is refused here instead of raising
    ``RecursionError`` in the validator or the serialiser. Refuses nesting deeper than
    :data:`MAX_JSON_DEPTH` (which also catches a container that contains itself), more than
    :data:`MAX_JSON_NODES` values and integers of more than :data:`MAX_JSON_INTEGER_BITS` bits.
    """
    stack: list[tuple[object, int, str]] = [(value, 0, "")]
    seen = 0
    while stack:
        item, depth, path = stack.pop()
        seen += 1
        if seen > MAX_JSON_NODES:
            return f"more than {MAX_JSON_NODES} values"
        where = path or "(value)"
        if isinstance(item, int) and not isinstance(item, bool):
            if item.bit_length() > MAX_JSON_INTEGER_BITS:
                return f"the integer at '{where}' has more than {MAX_JSON_INTEGER_BITS} bits"
        elif isinstance(item, Mapping | list | tuple):
            if depth >= MAX_JSON_DEPTH:
                return f"nesting deeper than {MAX_JSON_DEPTH} levels at '{where}'"
            children = item.items() if isinstance(item, Mapping) else enumerate(item)
            for key, child in children:
                stack.append((child, depth + 1, f"{path}.{key}" if path else str(key)))
    return None


def json_details(
    raw: Mapping[Any, Any], *, max_items: int = 30, max_text: int = 500
) -> dict[str, JsonValue]:
    """``raw`` (an exception's ``details``) as bounded JSON data: keys as text, anything that is
    not null, boolean, finite number, text, list or mapping written as its text, long texts and
    long lists clipped. Never raises."""

    def convert(value: object, depth: int) -> JsonValue:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value if abs(value) < 2**53 else str(value)
        if isinstance(value, float):
            return value if math.isfinite(value) else str(value)
        if isinstance(value, str):
            return escape_text(value, max_text)
        if depth >= 4:
            return escape_text(value, max_text)
        if isinstance(value, Mapping):
            return {
                escape_text(k, 100): convert(v, depth + 1)
                for k, v in list(value.items())[:max_items]
            }
        if isinstance(value, list | tuple | set | frozenset):
            return [convert(v, depth + 1) for v in list(value)[:max_items]]
        return escape_text(value, max_text)

    try:
        return {escape_text(k, 100): convert(v, 0) for k, v in list(raw.items())[:max_items]}
    except Exception:  # pragma: no cover - a hostile mapping must not hide the error itself
        return {}
