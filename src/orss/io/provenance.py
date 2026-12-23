"""Provenance: how a product was made, as a frozen, typed, canonically serialised block.

A product's value as training data depends on knowing exactly how each file was made, so
every writer refuses a product without provenance. The block is deliberately typed rather
than a free dictionary; anything not covered by a field goes in ``extra``.

Canonical JSON (see :mod:`orss.io._json`): sorted keys, no whitespace, ASCII, shortest
round-trip floats, spectra sorted by id. Equal provenance gives equal bytes, and
``Provenance.from_json(p.to_json()) == p``.

Provenance is read back from files that may come from elsewhere and is shown in terminals,
web pages and to language models, so every string in it is printable text (no control
characters, line breaks or bidirectional overrides) and the JSON is safe for a JavaScript
reader: the seed (up to 128 bits) is written as a decimal string, and integers in ``extra``
stay within +-(2**53 - 1).

Schema versions: 1 wrote the seed as a JSON number and allowed any hash text; 2 (current)
writes the seed as a decimal string and requires ``sha256:<64 hex digits>``. Version 1 files
are not read (nothing was released with it).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from orss import __version__ as _orss_version
from orss.errors import InvalidProductError, UnsupportedProductError
from orss.io._json import (
    JSONValue,
    canonical_dumps,
    check_text,
    freeze_json,
    strict_loads,
    thaw_json,
)

__all__ = ["PROVENANCE_SCHEMA_VERSION", "Provenance", "SpectrumSource", "group_sources"]

PROVENANCE_SCHEMA_VERSION = 2
"""Version of the provenance block's JSON layout written by this code."""

MAX_SEED = 2**128 - 1
"""Largest accepted seed (128 bits, the entropy size of ``numpy.random.SeedSequence``)."""

_HASH_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
_SEED_PATTERN = re.compile(r"0|[1-9][0-9]{0,38}")
_VERSION_LENGTH = 128
_NAME_LENGTH = 128
_CITATION_LENGTH = 4096

_SPECTRUM_KEYS = frozenset({"id", "license", "citation"})
_PROVENANCE_KEYS = frozenset(
    {
        "schema_version",
        "software_name",
        "software_version",
        "renderer_name",
        "renderer_version",
        "input_documents_hash",
        "seed",
        "spectra",
        "extra",
    }
)


@dataclass(frozen=True, slots=True)
class SpectrumSource:
    """One library spectrum used to make a product.

    Args:
        id: the spectrum's library id (for example an openspeclib id), 1-256 printable
            characters.
        license: its licence as an SPDX expression (``"CC-BY-4.0"``), 1-128 printable
            characters.
        citation: how to cite it, 1-4096 printable characters.
    """

    id: str
    license: str
    citation: str

    def __post_init__(self) -> None:
        check_text(self.id, "spectrum id", max_length=256)
        check_text(self.license, f"license of spectrum {self.id!r}", max_length=128)
        check_text(self.citation, f"citation of spectrum {self.id!r}", max_length=_CITATION_LENGTH)

    def to_dict(self) -> dict[str, str]:
        return {"citation": self.citation, "id": self.id, "license": self.license}


def group_sources(
    spectra: Iterable[SpectrumSource],
) -> list[tuple[str, str, tuple[str, ...]]]:
    """``(citation, licence, ids)`` of each publication among ``spectra``, sorted, each id once:
    a credit list names a publication once, with the spectra taken from it."""
    found: dict[tuple[str, str], set[str]] = {}
    for spectrum in spectra:
        found.setdefault((spectrum.citation, spectrum.license), set()).add(spectrum.id)
    return [(c, licence, tuple(sorted(ids))) for (c, licence), ids in sorted(found.items())]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Provenance:
    """Required record of how a product was made. All arguments are keyword-only.

    Args:
        software_version: version of the software that wrote the product (default: the
            installed ORSS version).
        renderer_name: renderer or backend that produced the data (``"mitsuba"``,
            ``"analytic"``), 1-128 printable characters.
        renderer_version: its version string.
        input_documents_hash: content hash of the input documents (scene, sensor,
            atmosphere, run), as given by the caller, in the form ``"sha256:"`` followed by
            64 lowercase hexadecimal digits.
        seed: the run's seed, ``0 <= seed < 2**128``; written in the JSON as a decimal
            string (a JSON number above 2**53 does not survive a JavaScript parser).
        spectra: library spectra used, each with licence and citation. Stored sorted by
            id; ids must be unique.
        extra: anything else, JSON-serialisable (str keys; None, bool, int with
            ``|x| <= 2**53 - 1`` (put larger numbers in a string), finite float, str, lists and
            mappings, at most 32 levels deep with ``extra`` itself as level 1). Every string,
            key or value, must be printable text. Stored frozen.
        software_name: default ``"orss"``.
        schema_version: must be :data:`PROVENANCE_SCHEMA_VERSION`.

    No field is filled from the clock, the host or the file system: provenance contains a
    timestamp or a path only if the caller puts one in ``extra``.

    Raises:
        InvalidProductError: any field invalid (the message names it).
    """

    software_version: str = _orss_version
    renderer_name: str
    renderer_version: str
    input_documents_hash: str
    seed: int
    spectra: tuple[SpectrumSource, ...] = ()
    extra: Mapping[str, JSONValue] = field(default_factory=lambda: MappingProxyType({}))
    software_name: str = "orss"
    schema_version: int = PROVENANCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != (
            PROVENANCE_SCHEMA_VERSION
        ):
            raise InvalidProductError(
                f"provenance schema_version must be {PROVENANCE_SCHEMA_VERSION}, "
                f"got {self.schema_version!r}"
            )
        check_text(self.software_name, "provenance software_name", max_length=_NAME_LENGTH)
        check_text(self.software_version, "provenance software_version", max_length=_VERSION_LENGTH)
        check_text(self.renderer_name, "provenance renderer_name", max_length=_NAME_LENGTH)
        if not self.renderer_name.strip():
            raise InvalidProductError("provenance renderer_name must not be only whitespace")
        check_text(self.renderer_version, "provenance renderer_version", max_length=_VERSION_LENGTH)
        if not isinstance(self.input_documents_hash, str) or not _HASH_PATTERN.fullmatch(
            self.input_documents_hash
        ):
            raise InvalidProductError(
                "provenance input_documents_hash must be 'sha256:' followed by 64 lowercase "
                f"hexadecimal digits, got {self.input_documents_hash!r}"
            )
        if type(self.seed) is not int or not 0 <= self.seed <= MAX_SEED:
            raise InvalidProductError(
                f"provenance seed must be an int with 0 <= seed < 2**128, got {self.seed!r}"
            )
        object.__setattr__(self, "spectra", _sorted_spectra(self.spectra))
        if not isinstance(self.extra, Mapping):
            raise InvalidProductError(
                f"provenance extra must be a mapping, got {type(self.extra).__name__}"
            )
        object.__setattr__(self, "extra", freeze_json(self.extra, "provenance extra"))

    # ------------------------------------------------------------------ serialisation

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-compatible dictionary (keys sorted; spectra sorted by id)."""
        return {
            "extra": thaw_json(self.extra),
            "input_documents_hash": self.input_documents_hash,
            "renderer_name": self.renderer_name,
            "renderer_version": self.renderer_version,
            "schema_version": self.schema_version,
            "seed": str(self.seed),
            "software_name": self.software_name,
            "software_version": self.software_version,
            "spectra": [s.to_dict() for s in self.spectra],
        }

    def to_json(self) -> str:
        """Canonical JSON text (no trailing newline). Equal provenance gives equal text."""
        return canonical_dumps(self.to_dict())

    def to_json_bytes(self) -> bytes:
        """Canonical JSON as ASCII bytes followed by one newline: the sidecar file content."""
        return self.to_json().encode("ascii") + b"\n"

    @classmethod
    def from_dict(cls, data: object) -> Provenance:
        """Build from a parsed JSON object, strictly: exactly the documented keys.

        Raises:
            InvalidProductError: unknown or missing keys, or invalid values.
            UnsupportedProductError: a newer ``schema_version`` than this code writes.
        """
        if not isinstance(data, Mapping):
            raise InvalidProductError(
                f"provenance must be a JSON object, got {type(data).__name__}"
            )
        version = data.get("schema_version")
        if type(version) is int and version > PROVENANCE_SCHEMA_VERSION:
            raise UnsupportedProductError(
                f"provenance schema_version {version} is newer than the supported "
                f"{PROVENANCE_SCHEMA_VERSION}"
            )
        _check_keys(data, _PROVENANCE_KEYS, "provenance")
        spectra_raw = data["spectra"]
        if not isinstance(spectra_raw, list):
            raise InvalidProductError("provenance spectra must be a JSON array")
        spectra = []
        for index, item in enumerate(spectra_raw):
            if not isinstance(item, Mapping):
                raise InvalidProductError(f"provenance spectra[{index}] must be a JSON object")
            _check_keys(item, _SPECTRUM_KEYS, f"provenance spectra[{index}]")
            spectra.append(SpectrumSource(item["id"], item["license"], item["citation"]))
        return cls(
            schema_version=data["schema_version"],
            software_name=data["software_name"],
            software_version=data["software_version"],
            renderer_name=data["renderer_name"],
            renderer_version=data["renderer_version"],
            input_documents_hash=data["input_documents_hash"],
            seed=_parse_seed(data["seed"]),
            spectra=tuple(spectra),
            extra=data["extra"],
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> Provenance:
        """Parse provenance JSON strictly (UTF-8, no NaN, no duplicate keys, documented keys
        only). Key order and whitespace in the input do not matter.

        Raises:
            InvalidProductError: malformed JSON or invalid content.
            UnsupportedProductError: a newer ``schema_version``.
        """
        return cls.from_dict(strict_loads(text, "provenance JSON"))

    def __eq__(self, other: object) -> bool:
        """Equal when the canonical JSON is equal (so ``1``, ``1.0`` and ``True`` in
        ``extra`` are different values, as they are in the file)."""
        if not isinstance(other, Provenance):
            return NotImplemented
        return self.to_json() == other.to_json()

    def __hash__(self) -> int:
        return hash(self.to_json())


def _parse_seed(value: object) -> int:
    """The integer of a seed written as a canonical decimal string (no sign, no leading zeros,
    no spaces); a JSON number is refused with the format explained."""
    if isinstance(value, str) and _SEED_PATTERN.fullmatch(value):
        return int(value)
    if isinstance(value, str):
        problem = f"{value!r} is not a canonical decimal string"
    else:
        problem = f"got the {type(value).__name__} {value!r}"
    raise InvalidProductError(
        "provenance seed must be a JSON string of decimal digits without sign, spaces or "
        f'leading zeros, for example "1234" (up to 39 digits; JSON numbers above 2**53 '
        f"are not exact in JavaScript): {problem}"
    )


def _check_keys(data: Mapping[Any, Any], expected: frozenset[str], what: str) -> None:
    keys = set(data)
    missing = expected - keys
    unknown = keys - expected
    if missing or unknown:
        raise InvalidProductError(
            f"{what}: missing keys {sorted(missing)}, unknown keys {sorted(map(str, unknown))}; "
            f"expected exactly {sorted(expected)}"
        )


def _sorted_spectra(spectra: object) -> tuple[SpectrumSource, ...]:
    if isinstance(spectra, str | bytes | Mapping) or not isinstance(spectra, Iterable):
        raise InvalidProductError(
            f"provenance spectra must be a sequence of SpectrumSource, got {type(spectra).__name__}"
        )
    items = tuple(spectra)
    for index, item in enumerate(items):
        if not isinstance(item, SpectrumSource):
            raise InvalidProductError(
                f"provenance spectra[{index}] must be a SpectrumSource, got {type(item).__name__}"
            )
    ordered = tuple(sorted(items, key=lambda s: s.id))
    for first, second in itertools.pairwise(ordered):
        if first.id == second.id:
            raise InvalidProductError(f"provenance spectra: duplicate spectrum id {first.id!r}")
    return ordered
