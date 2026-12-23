"""The strict reader of a table of places: CSV text from anywhere, one object a row.

The file has exactly the header ``id,choice,x_m,y_m,heading_deg`` and UTF-8 text (a byte-order
mark and CRLF line ends are accepted; blank lines are skipped). Each row places one copy of
the choice named in ``choice`` at ``(x_m, y_m)`` in scene metres (east, north), turned
``heading_deg`` degrees counter-clockwise from east. ``id`` names the copy ``<entry>-<id>``:
lower-case letters, digits and ``_``, unique in the table.

Numbers are plain decimals (``12``, ``-4.25``, ``1.5e2``), finite and within the ranges a
scene document allows. Every problem names its row (the header is row 1) and column.

The reader does nothing but read the bytes given to it: opening the file, its size and its
hash are checked by :mod:`orss.services.specs.tables`.
"""

import csv
import io
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from orss.scene.spec.common import MAX_EXTENT_M, ROW_ID_PATTERN
from orss.specs.base import ID_PATTERN

__all__ = [
    "MAX_TABLE_BYTES",
    "MAX_TABLE_PROBLEMS",
    "PLACE_COLUMNS",
    "ROW_ID_PATTERN",
    "PlaceRow",
    "check_places",
    "read_places",
]

MAX_TABLE_BYTES = 32_000_000
"""Most bytes of table files one scene may use."""
MAX_TABLE_PROBLEMS = 20
"""Most problems reported for one table; reading stops there."""
PLACE_COLUMNS = ("id", "choice", "x_m", "y_m", "heading_deg")
MAX_ROW_ID_CHARS = 62
"""Longest row id: ``<entry>-<id>`` must be an id of at most 64 characters."""
_ROW_ID = re.compile(ROW_ID_PATTERN)
_CHOICE = re.compile(ID_PATTERN)
_MAX_LISTED_CHOICES = 20
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_MAX_NUMBER_CHARS = 32
_LIMITS = {
    "x_m": MAX_EXTENT_M,
    "y_m": MAX_EXTENT_M,
    "heading_deg": 360.0,
}


@dataclass(frozen=True, slots=True)
class PlaceRow:
    """One row of a table of places."""

    row: int
    """Its row in the file; the header is row 1."""
    id: str
    choice: str
    x_m: float
    y_m: float
    heading_deg: float


class _Problems(list[str]):
    def add(self, row: int, column: str | None, message: str) -> bool:
        """Record a problem; whether to read on."""
        where = f"row {row}" if column is None else f"row {row}, column {column}"
        self.append(f"{where}: {message}")
        return len(self) < MAX_TABLE_PROBLEMS


def _shown(value: str) -> str:
    # repr escapes control, bidirectional and other unprintable characters.
    return repr(value if len(value) <= 40 else value[:39] + "\u2026")


def _wrong_choice(choices: Collection[str], got: str) -> str:
    listed = sorted(choices)[:_MAX_LISTED_CHOICES]
    more = len(choices) - len(listed)
    names = ", ".join(listed) + (f" and {more} more" if more else "")
    return f"must be one of {names}; got {_shown(got)}"


def _wrong_id(max_id_chars: int, got: str) -> str:
    hint = "; use '_' instead of '-'" if "-" in got else ""
    return f"must be 1-{max_id_chars} lower-case letters, digits or '_'; got {_shown(got)}{hint}"


def read_places(
    data: bytes,
    *,
    max_rows: int,
    choices: Collection[str] | None = None,
    max_id_chars: int = MAX_ROW_ID_CHARS,
) -> tuple[list[PlaceRow], list[str]]:
    """The rows of a table of places, and what is wrong with it (empty rows if anything is).

    Args:
        data: the file's bytes, of at most :data:`MAX_TABLE_BYTES`.
        max_rows: most data rows.
        choices: the names the ``choice`` column may hold; ``None`` for any name that follows
            the id rule.
        max_id_chars: most characters of an ``id``.

    Returns:
        ``(rows, [])`` for a good table, ``([], problems)`` otherwise, at most
        :data:`MAX_TABLE_PROBLEMS` of them. Work is linear in the length of ``data``.
    """
    problems = _Problems()
    if len(data) > MAX_TABLE_BYTES:
        return [], [f"is larger than {MAX_TABLE_BYTES} bytes"]
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        row = data.count(b"\n", 0, exc.start) + 1
        return [], [f"row {row}: is not UTF-8 text; save the table as CSV in UTF-8"]
    if "\0" in text:
        row = text.count("\n", 0, text.index("\0")) + 1
        return [], [f"row {row}: holds a NUL character; a table is plain text"]
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows: list[PlaceRow] = []
    seen: dict[str, int] = {}
    expected = ",".join(PLACE_COLUMNS)
    number = 0
    try:
        header = next(reader, None)
        number = 1
        if header is None or tuple(header) != PLACE_COLUMNS:
            got = "an empty file" if header is None else _shown(",".join(header))
            return [], [
                f"row 1: the header must be exactly {expected!r}, separated by commas; got {got}"
            ]
        for fields in reader:
            number += 1
            if not fields:
                continue
            if len(rows) >= max_rows:
                problems.add(number, None, _too_many(max_rows))
                break
            if len(fields) != len(PLACE_COLUMNS):
                more = problems.add(
                    number,
                    None,
                    f"has {len(fields)} fields; needs {len(PLACE_COLUMNS)} ({expected}), "
                    "separated by commas. Write numbers with a decimal point (12.5, not 12,5) "
                    "and quote a value that holds a comma",
                )
                if not more:
                    break
                continue
            place = _row(number, fields, choices, max_id_chars, seen, problems)
            if place is not None:
                rows.append(place)
            if len(problems) >= MAX_TABLE_PROBLEMS:
                break
    except csv.Error as exc:
        problems.add(number + 1, None, f"is not readable CSV ({str(exc)[:120]})")
    if not problems and not rows:
        problems.add(2, None, "there are no rows; a table needs at least one place")
    return ([], list(problems)) if problems else (rows, [])


def check_places(
    rows: Sequence[PlaceRow], *, max_rows: int, choices: Collection[str], max_id_chars: int
) -> list[str]:
    """What is wrong with the rows of an already read table for one entry that uses it: more
    than ``max_rows`` rows, a choice the entry does not have or an id too long for its name.
    At most :data:`MAX_TABLE_PROBLEMS` problems; empty if none."""
    problems = _Problems()
    if len(rows) > max_rows:
        problems.add(rows[max_rows].row, None, _too_many(max_rows))
        return list(problems)
    for place in rows:
        more = True
        if len(place.id) > max_id_chars:
            more = problems.add(place.row, "id", _wrong_id(max_id_chars, place.id))
        if more and place.choice not in choices:
            more = problems.add(place.row, "choice", _wrong_choice(choices, place.choice))
        if not more:
            break
    return list(problems)


def _too_many(max_rows: int) -> str:
    return f"more than {max_rows} rows; split or thin the table"


def _row(
    number: int,
    fields: list[str],
    choices: Collection[str] | None,
    max_id_chars: int,
    seen: dict[str, int],
    problems: _Problems,
) -> PlaceRow | None:
    ident, choice = fields[0], fields[1]
    good = True
    if not _ROW_ID.fullmatch(ident) or len(ident) > max_id_chars:
        problems.add(number, "id", _wrong_id(max_id_chars, ident))
        good = False
    elif ident in seen:
        problems.add(number, "id", f"{ident!r} is already in row {seen[ident]}; ids must differ")
        good = False
    else:
        seen[ident] = number
    if choices is not None and choice not in choices:
        problems.add(number, "choice", _wrong_choice(choices, choice))
        good = False
    elif choices is None and not _CHOICE.fullmatch(choice):
        problems.add(
            number,
            "choice",
            "must be the name of a choice: a lower-case letter, then up to 63 letters, digits, "
            f"'_' or '-'; got {_shown(choice)}",
        )
        good = False
    values: list[float] = []
    for column, text in zip(PLACE_COLUMNS[2:], fields[2:], strict=True):
        if len(text) > _MAX_NUMBER_CHARS:
            problems.add(
                number,
                column,
                f"must be at most {_MAX_NUMBER_CHARS} characters; got {_shown(text)}",
            )
            good = False
            continue
        if not _NUMBER.fullmatch(text):
            problems.add(number, column, f"must be a finite decimal number; got {_shown(text)}")
            good = False
            continue
        value = float(text)
        limit = _LIMITS[column]
        if not -limit <= value <= limit:  # also refuses the infinity of 1e999
            problems.add(number, column, f"must be from {-limit:g} to {limit:g}; got {text}")
            good = False
            continue
        values.append(value)
    if not good:
        return None
    return PlaceRow(number, ident, choice, values[0], values[1], values[2])
