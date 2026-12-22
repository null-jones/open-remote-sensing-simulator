"""Reading the values of OSM tags. What cannot be read is ``None``, never a guess."""

from __future__ import annotations

import re

__all__ = ["MAX_LENGTH_M", "parse_count", "parse_int", "parse_lanes", "parse_length_m"]

MAX_LENGTH_M = 100_000.0
"""Longer "lengths" are mistakes. Each quantity has a smaller limit of its own."""
MAX_LEVELS = 200.0

_NUMBER = r"(?:[0-9]{1,7}(?:\.[0-9]{1,6}|,[0-9]{1,2})?)"
# "1,000" is left unread: a comma is a decimal mark only before one or two digits.
_METRIC = re.compile(rf"({_NUMBER}) ?(m|km|ft|yd|mi|nmi)?")
_FEET_INCHES = re.compile(rf"""([0-9]{{1,5}})' ?(?:({_NUMBER})")?""")
_UNIT_M = {
    None: 1.0,
    "m": 1.0,
    "km": 1000.0,
    "ft": 0.3048,
    "yd": 0.9144,
    "mi": 1609.344,
    "nmi": 1852.0,
}
_INCH_M = 0.0254
_COUNT = re.compile(_NUMBER)
_INTEGER = re.compile(r"-?[0-9]{1,4}")


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def parse_length_m(
    value: str, *, max_m: float = MAX_LENGTH_M, allow_zero: bool = False
) -> float | None:
    """A length in metres from ``"3.5"``, ``"3.5 m"``, ``"3,5"``, ``"12'6\\""``, ``"10 ft"``,
    ``"1.5 km"``, ``"2 mi"``, ``yd`` or ``nmi`` (international foot 0.3048 m, yard 0.9144 m,
    mile 1609.344 m, nautical mile 1852 m); ``None`` if it cannot be read, is above ``max_m``,
    or is 0 and not ``allow_zero``."""
    value = value.strip()
    if match := _METRIC.fullmatch(value):
        length = _number(match[1]) * _UNIT_M[match[2]]
    elif match := _FEET_INCHES.fullmatch(value):
        length = int(match[1]) * _UNIT_M["ft"] + _number(match[2] or "0") * _INCH_M
    else:
        return None
    return length if (0.0 < length <= max_m) or (allow_zero and length == 0.0) else None


def parse_count(value: str, *, allow_zero: bool = False) -> float | None:
    """A number of storeys (``"3"``, ``"2.5"``) up to :data:`MAX_LEVELS`; else ``None``."""
    value = value.strip()
    if not _COUNT.fullmatch(value):
        return None
    count = _number(value)
    return count if (0.0 < count <= MAX_LEVELS) or (allow_zero and count == 0.0) else None


def parse_int(value: str) -> int | None:
    """A whole number such as ``layer`` or ``lanes``; else ``None``."""
    value = value.strip()
    return int(value) if _INTEGER.fullmatch(value) else None


def parse_lanes(value: str) -> int | None:
    """A number of lanes, at least one; else ``None``."""
    found = parse_int(value)
    return found if found is not None and found > 0 else None
