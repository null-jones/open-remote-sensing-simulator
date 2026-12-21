"""Bounded, safe text for anything copied into a result an interface will show.

Exception messages, tracebacks, log lines and stage texts come from operations (arbitrary code)
or from worker output. A language model or a terminal reading them must not be handed control
characters (an ANSI escape rewrites a screen) or bidirectional controls (they reorder text
visually), nor megabytes of text. :func:`escape_text` truncates and escapes; :func:`find_nonfinite`
finds NaN and infinities, which JSON cannot carry.
"""

import math
import unicodedata

__all__ = ["BIDI_CHARACTERS", "escape_text", "find_nonfinite", "has_control_characters"]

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
