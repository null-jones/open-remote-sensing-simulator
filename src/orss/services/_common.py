"""Small pieces every service package shares: bounded text, listing problems, cursors, flags.

Standard library and pydantic only, so the job runner and the project store can both import it
without importing each other.

* :func:`escape_text`: text that is safe to put in a result an interface will show.
* :class:`Problem`: one thing wrong with an entry of a listing (``code``, ``message``,
  ``path``), so a client never parses prose.
* :func:`encode_cursor` / :func:`decode_cursor`: opaque pagination cursors. A cursor names the
  *scope* it was made for (for example ``projects`` or ``documents:scene``) and the last
  position returned; one made for another listing is refused.
* :func:`check_flag`: a boolean argument must be exactly ``True`` or ``False``.
* :func:`check_page_limit`: a page size from 1 to :data:`MAX_PAGE`.
"""

import base64
import binascii
import json
import re
import unicodedata
from collections.abc import Callable
from typing import Final

from pydantic import BaseModel, ConfigDict, field_validator

from orss.errors import InvalidArgumentError, InvalidCursorError, OrssError

__all__ = [
    "BIDI_CHARACTERS",
    "DEFAULT_PAGE",
    "MAX_CURSOR_CHARS",
    "MAX_PAGE",
    "Problem",
    "check_flag",
    "check_page_limit",
    "decode_cursor",
    "encode_cursor",
    "escape_text",
    "has_invisible_characters",
]

DEFAULT_PAGE: Final = 50
"""Items per page when ``limit`` is not given."""
MAX_PAGE: Final = 1000
"""Largest ``limit`` accepted."""
MAX_CURSOR_CHARS: Final = 512
"""Longest cursor accepted (a cursor holds a name or a number, never a document)."""

BIDI_CHARACTERS: Final[frozenset[str]] = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
"""Unicode bidirectional formatting characters."""
_LINE_SEPARATORS = frozenset("\u2028\u2029")
_ESCAPED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co"})
"""Control, format (zero-width, BOM, tag characters), surrogate, private-use."""


def _needs_escape(char: str, keep_newlines: bool) -> bool:
    if keep_newlines and char in "\n\t":
        return False
    return (
        char in BIDI_CHARACTERS
        or char in _LINE_SEPARATORS
        or unicodedata.category(char) in _ESCAPED_CATEGORIES
    )


def has_invisible_characters(text: str, *, keep_newlines: bool = False) -> str | None:
    """The first character of ``text`` that is a control, bidirectional, zero-width, byte-order
    mark, tag, line-separator, surrogate or private-use character, or ``None``."""
    for char in text:
        if _needs_escape(char, keep_newlines):
            return char
    return None


def escape_text(text: object, limit: int, *, keep_newlines: bool = False) -> str:
    """``text`` as a string of at most ``limit`` characters with control, bidirectional and
    invisible characters written as ``\\x1b`` or ``\\u202e`` (``\\U000e0041`` beyond the BMP).

    ``keep_newlines`` leaves line feeds and tabs alone. A truncated text ends with
    ``...[truncated]``; the escaped text, not the original, is measured against ``limit``.
    Never raises: an object whose ``__str__`` fails is shown by its type.
    """
    try:
        raw = str(text)
    except Exception:
        raw = f"<{type(text).__name__}>"
    clipped = raw[: limit + 1]  # escaping only grows the text, so more than limit+1 is wasted
    out = []
    for char in clipped:
        if _needs_escape(char, keep_newlines):
            code = ord(char)
            if code < 0x100:
                out.append(f"\\x{code:02x}")
            elif code < 0x10000:
                out.append(f"\\u{code:04x}")
            else:
                out.append(f"\\U{code:08x}")
        else:
            out.append(char)
    escaped = "".join(out)
    if len(escaped) > limit or len(raw) > limit + 1:
        marker = "...[truncated]"
        return escaped[: max(0, limit - len(marker))] + marker
    return escaped


class Problem(BaseModel):
    """One thing wrong with an entry of a listing: a damaged document, an unreadable project, a
    stray file. ``code`` is stable and snake_case (a client switches on it), ``message`` says
    what is wrong and what to do, ``path`` names the entry relative to the listed container (a
    project-relative path, a slug or ``null``), never an absolute server path."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    message: str
    path: str | None = None

    @field_validator("message")
    @classmethod
    def _bounded_message(cls, value: str) -> str:
        return escape_text(value, 2000)

    @field_validator("path")
    @classmethod
    def _bounded_path(cls, value: str | None) -> str | None:
        return None if value is None else escape_text(value, 500)


# ---------------------------------------------------------------------- arguments


def check_flag(value: object, name: str) -> bool:
    """``value`` if it is exactly ``True`` or ``False``.

    A string such as ``"false"`` is truthy, so accepting any value for a flag such as ``force``
    would let a client delete data it meant to keep.

    Raises:
        InvalidArgumentError: ``value`` is anything else; the message names the argument.
    """
    if value is True or value is False:
        return value
    raise InvalidArgumentError(
        f"{name} must be exactly true or false (a boolean); got {type(value).__name__} "
        f"{escape_text(repr(value), 40)}"
    )


def check_page_limit(value: object) -> int:
    """``value`` as a page size.

    Raises:
        InvalidArgumentError: it is not an integer from 1 to :data:`MAX_PAGE`.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_PAGE:
        raise InvalidArgumentError(
            f"limit must be an integer from 1 to {MAX_PAGE}; got {escape_text(repr(value), 40)}"
        )
    return value


# ---------------------------------------------------------------------- cursors

_CURSOR_VERSION = 1
_SCOPE = re.compile(r"[a-z0-9_:/.-]{1,200}")


def encode_cursor(scope: str, position: str | int) -> str:
    """An opaque cursor for the listing ``scope`` (for example ``"projects"`` or
    ``"documents:scene"``) that resumes after ``position`` (a name or a number).

    Clients must treat the result as an opaque string and pass it back unchanged.
    """
    body = json.dumps([_CURSOR_VERSION, scope, position], separators=(",", ":"))
    return base64.urlsafe_b64encode(body.encode("utf-8")).decode("ascii").rstrip("=")


def decode_cursor(
    cursor: object,
    scope: str,
    *,
    error: Callable[[str], OrssError] = InvalidCursorError,
) -> str | int:
    """The position inside ``cursor``, which must have been made for the listing ``scope``.

    Args:
        cursor: the ``next_cursor`` of a previous page.
        scope: what is being listed; a cursor of another listing is refused.
        error: builds the exception to raise from a message (the job runner passes its own).

    Raises:
        InvalidCursorError (or what ``error`` builds): the cursor is not a string, is too
            long, was not made by this library, or belongs to another listing.
    """
    if not isinstance(cursor, str):
        raise error(
            f"cursor must be the next_cursor string of a previous page; got {type(cursor).__name__}"
        )
    if len(cursor) > MAX_CURSOR_CHARS:
        raise error(f"cursor is {len(cursor)} characters; a cursor from next_cursor is shorter")
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        parts = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (ValueError, binascii.Error, UnicodeError, RecursionError):
        raise error(
            "cursor is malformed; pass back the next_cursor of a previous page unchanged"
        ) from None
    if (
        not isinstance(parts, list)
        or len(parts) != 3
        or parts[0] != _CURSOR_VERSION
        or not isinstance(parts[1], str)
        or not _SCOPE.fullmatch(parts[1])
        or isinstance(parts[2], bool)
        or not isinstance(parts[2], str | int)
    ):
        raise error("cursor is malformed; pass back the next_cursor of a previous page unchanged")
    if parts[1] != scope:
        raise error(
            f"this cursor belongs to a different listing ({parts[1]!r}), not {scope!r}; "
            "start again without a cursor"
        )
    position: str | int = parts[2]
    return position
