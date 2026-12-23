"""Limits a pack file is checked against on load."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final

from orss.errors import PackLimitError


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TypeError(f"PackLimits.{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class PackLimits:
    """Upper bounds :meth:`MaterialPack.load` enforces on a pack file, from the file's footer and
    column metadata and before the data is decoded.

    A file over a bound is refused with :class:`~orss.errors.PackLimitError` naming the field.
    :data:`DEFAULT_PACK_LIMITS` suits packs you built yourself (each bound is a margin over
    the largest real pack that could be built: the whole OpenSpecLib v0.3.0 release under
    ``ANY_STATED`` at 1 nm, 26,755 spectra);
    :data:`TIGHT_PACK_LIMITS` is for files from a source you do not control.

    Attributes:
        max_grid_points: wavelengths on the pack grid.
        max_rows: spectra in the pack.
        max_value_bytes: decoded spectral values, ``rows x grid points x 4`` bytes.
        max_footer_bytes: the Parquet footer, in bytes (its key-value JSON included).
        max_section_bytes: each section (sources, exclusion report), uncompressed JSON bytes.
        max_record_bytes: all decoded metadata and provenance columns together, in bytes
            (strings counted as UTF-8 bytes, numbers as 8 bytes).
        max_string_bytes: the longest single string value, in UTF-8 bytes.
        max_list_length: the longest list in a range or basis column (measured, filled,
            missing, clipped ranges; licence basis).
    """

    max_grid_points: int = 10_000
    max_rows: int = 100_000
    max_value_bytes: int = 1 << 30
    max_footer_bytes: int = 4 << 20
    max_section_bytes: int = 64 << 20
    max_record_bytes: int = 256 << 20
    max_string_bytes: int = 16 << 10
    max_list_length: int = 5_000

    def __post_init__(self) -> None:
        for field in fields(self):
            _positive_int(field.name, getattr(self, field.name))


#: Bounds for packs you built yourself. Each is the largest real pack's figure times a margin
#: (``docs/science/physics/materials.md`` section 6.5 gives the measurements).
DEFAULT_PACK_LIMITS: Final = PackLimits()

#: Bounds for a file from a source you do not control: a pack of up to 5,000 spectra on at most
#: 2,500 points, a 1 MiB footer, at most 64 MiB of values, short strings and lists. Loading a
#: refused file costs a few megabytes.
TIGHT_PACK_LIMITS: Final = PackLimits(
    max_grid_points=2_500,
    max_rows=5_000,
    max_value_bytes=64 << 20,
    max_footer_bytes=1 << 20,
    max_section_bytes=8 << 20,
    max_record_bytes=16 << 20,
    max_string_bytes=2 << 10,
    max_list_length=256,
)


def check_limit(name: str, value: int, bound: int, what: str) -> None:
    if value > bound:
        raise PackLimitError(
            f"{what} is {value}; the limit {name} is {bound} (pass a larger PackLimits to "
            "load if you trust this file)",
            limit=name,
            value=value,
            bound=bound,
        )
