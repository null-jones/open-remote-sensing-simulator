"""Reading OpenSpecLib Format v1 collection files with pyarrow, checking conformance.

:func:`open_collection` checks the footer (rule F1) and the schema (F2 types, F3, F4 types)
without reading any rows; before the Parquet footer is parsed its length word is checked against
:data:`MAX_PARQUET_FOOTER_BYTES`, and the row count against :data:`MAX_ROWS_PER_FILE`.
:meth:`CollectionFile.rows` then streams the rows one row group at a time, in batches of at
most :data:`BATCH_ROWS` that never span two row groups (so peak memory is bounded by the limits
of one row group, not by the batch size), checking every row against F2 (nulls, empty strings),
F5 to F11 and, after the last row, F12. Any violation raises
:class:`~orss.errors.CollectionFormatError` naming the rule; a ``format_version`` with a major
version other than 1 raises
:class:`~orss.errors.UnsupportedFormatVersionError`. Every row is checked, whether or not it
is later selected, so the verdict on a file does not depend on the selection.

Resource limits (section "Limits" of ``docs/science/physics/materials.md``) are checked before data
is
expanded: from the Parquet metadata when the file is opened, and from list offsets and string
lengths of each decoded batch before any value reaches Python or NumPy.

This reader is a safe consumer, not a validator. It does not check: F13 for ``values_stddev``
(it does not read that column), a corrupt page in, or invalid UTF-8 in, a column it does not
read (extension columns other than the few listed in :class:`SourceRow`, and ``x_`` columns),
and the recommendations R1 to R5. A file whose ``format_version`` has a minor version above
the one transcribed in :mod:`orss.materials._spec` may carry columns, footer members and
vocabulary values this reader does not know (spec section 11); they are ignored, and unknown
vocabulary values simply fail the selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from orss.core import um_to_nm, wavenumber_cm1_to_nm
from orss.errors import CollectionFormatError, UnsupportedFormatVersionError
from orss.materials import _spec
from orss.materials._spdx import LicenceSyntaxError, licence_refs, parse_licence

__all__ = [
    "BATCH_ROWS",
    "MAX_FOOTER_BYTES",
    "MAX_LIST_EXPANSION_BYTES",
    "MAX_PARQUET_FOOTER_BYTES",
    "MAX_ROWS_PER_FILE",
    "MAX_ROW_GROUP_BYTES",
    "MAX_ROW_GROUP_SAMPLES",
    "MAX_SAMPLES_PER_SPECTRUM",
    "MAX_STRING_BYTES",
    "MAX_TEXT_CHUNK_BYTES",
    "CollectionFile",
    "SourceRow",
    "open_collection",
]

#: Rows decoded at a time. OpenSpecLib recommends row groups of at most 250 spectra (R2).
BATCH_ROWS: Final = 256
#: Refuse row groups whose uncompressed size (from the Parquet metadata) exceeds this.
MAX_ROW_GROUP_BYTES: Final = 2 * 2**30
# The limits below are checked before data is expanded. Values come from the OpenSpecLib
# v0.3.0 release (seven files, 47 552 spectra):
#: Most samples one spectrum may have (``wavelengths``, ``values``, ``bandpass_fwhm``). Largest
#: in v0.3.0: 4 595 (USGS ASD spectra). 100 000 is 21.8 times that, and covers a 1 cm-1 FTIR
#: spectrum from 400 to 4000 cm-1 many times over; one spectrum then costs about 1.2 MB.
MAX_SAMPLES_PER_SPECTRUM: Final = 100_000
#: Longest string field in bytes of UTF-8 (every string column, every element of a string
#: list, the ``extra`` JSON). Largest in v0.3.0: 2 594 (an ``extra`` object); every other field
#: is at most 609. 65 536 is 25 times that.
MAX_STRING_BYTES: Final = 65_536
#: Most samples in one row group's ``wavelengths`` (or ``values``) column chunk, from the Parquet
#: metadata. Largest in v0.3.0: 408 443 (100 rows). 4 194 304 is 10 times that and bounds the
#: decoded axis of a group to 32 MiB.
MAX_ROW_GROUP_SAMPLES: Final = 4_194_304
#: Most uncompressed bytes of one text column chunk (one string, string-list or ``extra`` column
#: of one row group), from the Parquet metadata; it includes a dictionary page. Largest in
#: v0.3.0: 101 740 (``extra``; the next is 40 504). 8 MiB is 82 times that and keeps a hostile
#: file that passes this check to a few tens of MB of decoding.
MAX_TEXT_CHUNK_BYTES: Final = 8 * 2**20
#: Most bytes a string-list column chunk (``measurement_processing``, ``material_keywords``) may
#: expand to. pyarrow cannot keep list elements as a dictionary, so a dictionary entry used by
#: many elements is copied once per element; the bound is (elements x uncompressed bytes) for a
#: dictionary-encoded chunk, which no entry can exceed, and the uncompressed bytes otherwise.
#: Largest in v0.3.0: 1 138 992 (389 elements x 2 928 bytes). 64 MiB is 59 times that.
MAX_LIST_EXPANSION_BYTES: Final = 64 * 2**20
#: Largest ``openspeclib`` footer in bytes. Largest in v0.3.0: 32 340 (EcoSIS, 238 datasets).
#: 8 MiB is 259 times that.
MAX_FOOTER_BYTES: Final = 8 * 2**20
#: Most rows (spectra) one file may hold, from the Parquet metadata. Largest in v0.3.0: 23 761
#: (EcoSIS). 250 000 is 10.5 times that. Every row is checked whether or not it is selected, and
#: a row costs about 80 microseconds even when tiny (measured: 300 000 one-sample rows took
#: 24 s and 401 MB), so the cap bounds the time and the per-row bookkeeping (the id set) that a
#: file of excluded rows can cost.
MAX_ROWS_PER_FILE: Final = 250_000
#: Largest Parquet footer (schema, row-group and column-chunk metadata, key-value pairs) in
#: bytes, checked from its length word before it is parsed. Largest in v0.3.0: 645 694 bytes
#: (EcoSIS, 238 row groups). 24 MiB is 39 times that and leaves room for a footer that carries the
#: largest ``openspeclib`` JSON the reader accepts (``MAX_FOOTER_BYTES``, 8 MiB), which pyarrow
#: stores twice (in the key-value metadata and inside the serialised Arrow schema): about 19.6 MB.
#: Parsing a footer that size costs about 450 MB (measured: 559 MB for 30 MB).
MAX_PARQUET_FOOTER_BYTES: Final = 24 * 2**20
_HASH_CHUNK: Final = 4 * 2**20


@dataclass(frozen=True, slots=True)
class SourceRow:
    """One validated row of a collection file, with its axis and values as stored.

    ``wavelengths`` is in ``wavelength_unit``, strictly monotonic (either direction);
    ``values`` is float32 with NaN for missing values. The last five fields are the
    optional source metadata of the ``measurement`` and ``bandpass`` extensions (spec section
    5), which the pack needs to describe a spectrum.
    """

    id: str
    original_id: str
    name: str
    material_name: str
    material_category: str
    quantity: str
    geometry: str
    wavelength_unit: str
    license: str
    dataset_id: str | None
    wavelengths: NDArray[np.float64]
    values: NDArray[np.float32]
    # Optional provenance (extension columns; None when the column is absent or null).
    measurement_instrument_type: str | None = None
    measurement_reference: str | None = None
    #: ``measurement_light_source`` as stored (for example ``"sun"``, ``"lamp"``, ``"laser"``);
    #: None when the column is absent or null. Decides the water-vapour-band rule
    #: (``sunlit_water_bands``).
    measurement_light_source: str | None = None
    #: ``measurement_laboratory``, ``measurement_venue`` (for example ``"laboratory"``,
    #: ``"outdoor"``, ``"airborne"``), ``material_subcategory`` and ``sample_description`` as
    #: stored; None when the column is absent or null. They decide whether a spectrum of unknown
    #: geometry is a laboratory measurement (:func:`orss.materials.is_laboratory_measurement`)
    #: and let a class rule match on subcategory or description.
    measurement_laboratory: str | None = None
    measurement_venue: str | None = None
    material_subcategory: str | None = None
    sample_description: str | None = None
    #: ``measurement_foreoptic`` as stored ("integrating sphere", "leaf clip", ...), and the
    #: row's ``extra`` object, parsed (collection-specific keys), or None; both are what a class
    #: rule may test (``orss.materials.ClassRule``).
    measurement_foreoptic: str | None = None
    #: ``measurement_instrument`` (the instrument's name or code, ``"ASDFRa"``), or None.
    measurement_instrument: str | None = None
    extra: Mapping[str, Any] | None = None
    measurement_processing: tuple[str, ...] | None = None
    #: ``bandpass_fwhm`` in ``wavelength_unit`` (float32; NaN where unknown), same length as
    #: ``wavelengths``.
    bandpass_fwhm: NDArray[np.float32] | None = None
    #: True if ``measurement_processing`` contains ``simulated`` (a synthetic or modelled
    #: spectrum); False if it is stated and does not; None if processing is not stated.
    simulated: bool | None = None


def _canonical_type(t: pa.DataType) -> str:
    """The type as the spec compares it: hints such as dictionary encoding, large/view
    variants and fixed-size lists removed; date64 as date32 (spec section 4)."""
    if pa.types.is_dictionary(t):
        return _canonical_type(t.value_type)
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_string_view(t):
        return "string"
    if pa.types.is_date32(t) or pa.types.is_date64(t):
        return "date32"
    if (
        pa.types.is_list(t)
        or pa.types.is_large_list(t)
        or pa.types.is_fixed_size_list(t)
        or pa.types.is_list_view(t)
        or pa.types.is_large_list_view(t)
    ):
        return f"list<{_canonical_type(t.value_type)}>"
    if pa.types.is_float64(t):
        return "float64"
    if pa.types.is_float32(t):
        return "float32"
    return str(t)


def _is_flat(t: pa.DataType) -> bool:
    """Primitive types or lists of primitive types (rule F3 for ``x_`` columns)."""
    canonical = _canonical_type(t)
    if canonical.startswith("list<"):
        canonical = canonical[5:-1]
    return not any(part in canonical for part in ("struct", "map", "list", "union"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


class _JsonRefusedError(ValueError):
    """Valid-looking JSON that this reader refuses (duplicate key, NaN, Infinity)."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _JsonRefusedError(
                f"object member {key!r} is defined more than once; the last would silently "
                "win, so the file is ambiguous"
            )
        result[key] = value
    return result


def _no_constants(name: str) -> Any:
    raise _JsonRefusedError(f"{name} is not valid JSON (RFC 8259 has no NaN or Infinity)")


def _parse_json(text: str) -> Any:
    """``json.loads`` that refuses duplicate keys at any level, NaN and Infinity.

    Raises:
        ValueError: on invalid JSON or a refused construct (:class:`_JsonRefusedError`).
        RecursionError: if the nesting is deeper than the interpreter allows; callers turn this
            into a format error.
    """
    return json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_no_constants)


class _Checker:
    """Raises CollectionFormatError for one file."""

    def json(self, raw: bytes | str, what: str, rule: str) -> Any:
        """Parse JSON strictly (see :func:`_parse_json`); every failure is a format error."""
        try:
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            return _parse_json(text)
        except UnicodeDecodeError as exc:
            raise self.fail(rule, f"{what} is not valid UTF-8: {exc}") from exc
        except RecursionError as exc:
            raise self.fail(
                rule,
                f"{what} is nested too deeply to parse (deeper than the Python recursion limit "
                "allows, a few hundred levels; real files nest 3 or 4)",
            ) from exc
        except ValueError as exc:
            raise self.fail(rule, f"{what} is not valid JSON: {exc}") from exc

    def __init__(self, path: str) -> None:
        self.path = path

    def fail(self, rule: str, message: str) -> CollectionFormatError:
        return CollectionFormatError(message, rule=rule, path=self.path)

    def string(self, value: object, where: str, *, required_non_empty: bool = False) -> str:
        if not isinstance(value, str) or (required_non_empty and not value):
            what = "a non-empty string" if required_non_empty else "a string"
            raise self.fail("F1", f"footer {where} must be {what}, got {value!r}")
        return value

    def keys(
        self,
        obj: object,
        where: str,
        allowed: frozenset[str],
        required: frozenset[str],
        *,
        strict: bool,
    ) -> dict[str, Any]:
        if not isinstance(obj, dict):
            raise self.fail("F1", f"footer {where} must be a JSON object, got {type(obj).__name__}")
        missing = sorted(required - obj.keys())
        if missing:
            raise self.fail("F1", f"footer {where} is missing required members {missing}")
        extra = sorted(obj.keys() - allowed)
        if strict and extra:
            raise self.fail(
                "F1",
                f"footer {where} has members not in Format v1.0: {extra}; "
                f"allowed: {sorted(allowed)}",
            )
        return obj

    def licence(self, value: object, where: str, refs: Mapping[str, Any], rule: str) -> str:
        if not isinstance(value, str) or not value:
            raise self.fail(rule, f"{where} must be a non-empty licence string, got {value!r}")
        try:
            expression = parse_licence(value)
        except LicenceSyntaxError as exc:
            raise self.fail("F11", f"{where}: {exc}") from exc
        undefined = sorted(licence_refs(expression) - refs.keys())
        if undefined:
            raise self.fail(
                "F11",
                f"{where} uses {undefined}, which collection.license_refs does not define",
            )
        return value


def _check_created(check: _Checker, value: object) -> None:
    text = check.string(value, "created", required_non_empty=True)
    if re.fullmatch(_spec.DATE_TIME_PATTERN, text) is None:
        raise check.fail("F1", f"footer created {text!r} is not an RFC 3339 date-time")
    # Spec section 3: offsets beyond +-23:59 are impossible, whatever datetime accepts.
    offset = re.search(r"[+-]([0-9]{2}):([0-9]{2})$", text)
    if offset is not None and (int(offset.group(1)) > 23 or int(offset.group(2)) > 59):
        raise check.fail(
            "F1", f"footer created {text!r} has the offset {offset.group(0)}; offsets run to 23:59"
        )
    # RFC 3339 allows second 60 (leap seconds); datetime does not, so check 59 instead.
    candidate = text[:17] + "59" + text[19:] if text[17:19] == "60" else text
    try:
        datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError as exc:
        raise check.fail("F1", f"footer created {text!r} is not a real date and time") from exc


def _check_footer(check: _Checker, raw: bytes) -> tuple[dict[str, Any], int]:
    """Validate the ``openspeclib`` footer; return it and its minor version."""
    if len(raw) > MAX_FOOTER_BYTES:
        raise check.fail(
            "limit",
            f"footer key 'openspeclib' is {len(raw)} bytes, above MAX_FOOTER_BYTES "
            f"({MAX_FOOTER_BYTES})",
        )
    footer = check.json(raw, "footer key 'openspeclib'", "F1")
    if not isinstance(footer, dict):
        raise check.fail("F1", "footer 'openspeclib' must be a JSON object")
    version = footer.get("format_version")
    if not isinstance(version, str) or re.fullmatch(_spec.ANY_VERSION_PATTERN, version) is None:
        raise check.fail("F1", f"format_version must be MAJOR.MINOR.PATCH, got {version!r}")
    major, minor, _ = (int(part) for part in version.split("."))
    if major != 1:
        raise UnsupportedFormatVersionError(
            f"format_version {version!r} has major version {major}; this reader supports "
            "OpenSpecLib Format 1.x only (spec section 11)",
            rule="F1",
            path=check.path,
        )
    strict = minor <= _spec.KNOWN_MINOR
    check.keys(footer, "", _spec.FOOTER_KEYS, _spec.FOOTER_REQUIRED, strict=strict)

    collection = check.keys(
        footer["collection"],
        "collection",
        _spec.COLLECTION_KEYS,
        _spec.COLLECTION_REQUIRED,
        strict=strict,
    )
    cid = check.string(collection["id"], "collection.id")
    if re.fullmatch(_spec.COLLECTION_ID_PATTERN, cid) is None:
        raise check.fail("F1", f"collection.id {cid!r} must match {_spec.COLLECTION_ID_PATTERN}")
    check.string(collection["title"], "collection.title", required_non_empty=True)
    check.string(collection["citation"], "collection.citation", required_non_empty=True)
    for key in ("description", "version", "url", "publisher", "license_note", "inclusion_notes"):
        if key in collection:
            check.string(collection[key], f"collection.{key}")
    _check_inclusion(check, collection, "collection")
    if "doi" in collection:
        doi = check.string(collection["doi"], "collection.doi")
        if re.fullmatch(_spec.DOI_PATTERN, doi) is None:
            raise check.fail("F1", f"collection.doi {doi!r} is not a DOI (10.NNNN/...)")
    if "keywords" in collection and not (
        isinstance(collection["keywords"], list)
        and all(isinstance(k, str) for k in collection["keywords"])
    ):
        raise check.fail("F1", "collection.keywords must be a list of strings")
    refs = collection.get("license_refs", {})
    if not isinstance(refs, dict):
        raise check.fail("F1", "collection.license_refs must be a JSON object")
    for ref, definition in refs.items():
        if re.fullmatch(_spec.LICENSE_REF_KEY_PATTERN, ref) is None:
            raise check.fail("F1", f"collection.license_refs key {ref!r} is not LicenseRef-...")
        where = f"collection.license_refs[{ref!r}]"
        check.keys(definition, where, _spec.LICENSE_REF_KEYS, frozenset({"name"}), strict=True)
        check.string(definition["name"], f"{where}.name", required_non_empty=True)
        for key in ("text", "url"):
            if key in definition:
                check.string(definition[key], f"{where}.{key}")
    check.licence(collection["license"], "collection.license", refs, "F1")

    datasets = footer.get("datasets", {})
    if not isinstance(datasets, dict):
        raise check.fail("F1", "footer datasets must be a JSON object")
    for key, dataset in datasets.items():
        if re.fullmatch(_spec.DATASET_ID_PATTERN, key) is None:
            raise check.fail("F1", f"dataset key {key!r} must match {_spec.DATASET_ID_PATTERN}")
        where = f"datasets[{key!r}]"
        check.keys(dataset, where, _spec.DATASET_KEYS, frozenset({"title"}), strict=strict)
        check.string(dataset["title"], f"{where}.title", required_non_empty=True)
        for name in (
            "description",
            "url",
            "license_note",
            "citation",
            "authors",
            "organization",
            "inclusion_notes",
        ):
            if name in dataset:
                check.string(dataset[name], f"{where}.{name}")
        if "doi" in dataset:
            doi = check.string(dataset["doi"], f"{where}.doi")
            if re.fullmatch(_spec.DOI_PATTERN, doi) is None:
                raise check.fail("F1", f"{where}.doi {doi!r} is not a DOI")
        if "license" in dataset:
            check.licence(dataset["license"], f"{where}.license", refs, "F1")
        if "inclusion" in dataset:
            _check_inclusion(check, dataset, where)
        for count in ("spectra_available", "spectra_included"):
            value = dataset.get(count, 0)
            # JSON Schema's "integer" includes 99.0 (spec rule F12's fixture
            # f12_spectra_included_float): an integral float is a valid count.
            if isinstance(value, float) and value.is_integer():
                dataset[count] = value = int(value)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise check.fail(
                    "F1", f"{where}.{count} must be a non-negative integer, got {value!r}"
                )

    extensions = footer["extensions"]
    if not isinstance(extensions, list) or not all(isinstance(e, str) for e in extensions):
        raise check.fail("F1", "footer extensions must be a list of strings")
    if len(set(extensions)) != len(extensions):
        raise check.fail("F1", f"footer extensions has duplicates: {extensions}")
    unknown = sorted(set(extensions) - _spec.EXTENSIONS)
    if strict and unknown:
        raise check.fail("F1", f"unknown extensions {unknown}; known: {sorted(_spec.EXTENSIONS)}")
    _check_created(check, footer["created"])
    check.string(footer["generator"], "generator", required_non_empty=True)
    return footer, minor


def _check_inclusion(check: _Checker, obj: Mapping[str, Any], where: str) -> None:
    if obj.get("inclusion") not in _spec.INCLUSIONS:
        raise check.fail(
            "F1",
            f"{where}.inclusion must be one of {sorted(_spec.INCLUSIONS)}, "
            f"got {obj.get('inclusion')!r}",
        )
    if obj["inclusion"] == "subset" and "inclusion_notes" not in obj:
        raise check.fail("F1", f"{where} is a subset, so inclusion_notes is required")


#: Columns beyond the core ones that the reader decodes: ``extra`` (rule F4), the two string
#: fields and the processing flags exposed on :class:`SourceRow`, the bandpass (exposed, and
#: rule F13 checked) and ``material_keywords`` (null elements, rule F2).
_READ_OPTIONAL: Final = (
    "extra",
    "measurement_instrument_type",
    "measurement_reference",
    "measurement_light_source",
    "measurement_laboratory",
    "measurement_venue",
    "measurement_foreoptic",
    "measurement_instrument",
    "material_subcategory",
    "sample_description",
    "measurement_processing",
    "bandpass_fwhm",
    "material_keywords",
)


def _check_schema(
    check: _Checker, schema: pa.Schema, extensions: frozenset[str], *, strict: bool
) -> tuple[str, ...]:
    """Check column presence and types (F2, F3, F4); return the columns to read."""
    names = list(schema.names)
    duplicates = sorted(n for n, k in Counter(names).items() if k > 1)
    if duplicates:
        raise check.fail("F3", f"duplicate column names {duplicates}")
    for name in _spec.CORE_COLUMNS:
        if name not in names:
            raise check.fail("F2", f"required column {name!r} is missing")
    for field in schema:
        name = field.name
        canonical = _canonical_type(field.type)
        if name in _spec.COLUMNS:
            expected, nullable, extension = _spec.COLUMNS[name]
            if extension not in (None, "*") and extension not in extensions:
                raise check.fail(
                    "F3",
                    f"column {name!r} belongs to extension {extension!r}, which the "
                    "footer does not declare",
                )
            if canonical != expected and not (nullable and canonical == "null"):
                rule = "F2" if extension is None else "F4"
                raise check.fail(rule, f"column {name!r} has type {canonical}, expected {expected}")
        elif name.startswith("x_"):
            if not _is_flat(field.type):
                raise check.fail("F3", f"column {name!r} must be flat (no structs, maps)")
        elif strict:
            raise check.fail(
                "F3", f"column {name!r} is not defined by Format v1.0 and does not start with x_"
            )
        elif not _is_flat(field.type):
            # A newer minor version may add columns, but every column is flat (spec section 6).
            raise check.fail("F3", f"column {name!r} must be flat (no structs, maps)")
    columns = [*_spec.CORE_COLUMNS]
    columns.extend(name for name in _READ_OPTIONAL if name in names)
    return tuple(columns)


def _dictionary_paths(parquet: pq.ParquetFile, columns: tuple[str, ...]) -> list[str]:
    """Names of the top-level string-like columns among ``columns``, to read as dictionaries
    (not expanded to one string per row)."""
    schema = parquet.schema
    paths: list[str] = []
    for index in range(len(schema)):
        leaf = schema.column(index)
        # Top-level columns only: pyarrow cannot read the elements of a list as a dictionary.
        if leaf.physical_type == "BYTE_ARRAY" and leaf.path in columns:
            paths.append(leaf.path)
    return paths


def _as_list(column: pa.Array) -> pa.Array:
    if pa.types.is_list(column.type):
        return column
    return column.cast(pa.list_(column.type.value_type))


class _RefName(str):
    """The ``name`` of a ``license_refs`` definition, carrying the whole definition.

    It behaves as the plain name (comparison, hashing, formatting), so existing callers that
    pass :attr:`CollectionFile.licence_ref_names` to ``LicencePolicy.decide`` keep working,
    and ``decide`` finds the full definition in :attr:`definition`.
    """

    definition: Mapping[str, Any]

    def __new__(cls, definition: Mapping[str, Any]) -> _RefName:
        obj = super().__new__(cls, definition["name"])
        obj.definition = definition
        return obj


#: Optional columns whose contents become :class:`SourceRow` fields.
_OPTIONAL_STRING_FIELDS: Final = (
    "measurement_instrument_type",
    "measurement_reference",
    "measurement_light_source",
    "measurement_laboratory",
    "measurement_venue",
    "measurement_foreoptic",
    "measurement_instrument",
    "material_subcategory",
    "sample_description",
)
#: Columns of lists of samples: their length limits are checked before decoding and expansion.
_SAMPLE_COLUMNS: Final = ("wavelengths", "values", "bandpass_fwhm")
#: Columns of lists of strings (read as plain strings: pyarrow has no nested dictionaries).
_STRING_LIST_COLUMNS: Final = ("measurement_processing", "material_keywords")


class CollectionFile:
    """An opened, footer- and schema-checked OpenSpecLib collection file.

    Use :func:`open_collection` to create one.

    Strings are read as dictionaries where the file stores them that way, so that a
    dictionary entry referenced by many rows is not copied once per row (pyarrow otherwise
    expands a 4 MiB entry used by 128 rows to 512 MiB).

    Attributes:
        path: the file.
        sha256: SHA-256 of the file's bytes, hex.
        footer: the ``openspeclib`` footer object, as stored.
        collection_id: ``footer["collection"]["id"]``.
        format_version: ``footer["format_version"]``.
        num_rows: number of spectra.
    """

    def __init__(self, path: Path, display: str) -> None:
        self.path = path
        self._check = _Checker(display)
        if not path.is_file():
            raise self._check.fail("F1", "not a file")
        self.sha256 = _sha256(path)
        self._check_footer_length(path)
        try:
            # pre_buffer=False: with the default, iter_batches reads ahead and pyarrow
            # retains memory of the order of the whole file while streaming (measured:
            # 460 MB of retained buffers for a 300 MB file); without it, memory stays at a
            # few row groups, which is what "streams in batches" promises.
            probe = pq.ParquetFile(path, pre_buffer=False)
            metadata = probe.metadata.metadata or {}
            schema = probe.schema_arrow
        except UnicodeDecodeError as exc:
            raise self._check.fail(
                "F1", f"a column name in the Parquet schema is not valid UTF-8: {exc}"
            ) from exc
        except (pa.ArrowException, OSError) as exc:
            raise self._check.fail("F1", f"not a readable Parquet file: {exc}") from exc
        if _spec.FOOTER_KEY not in metadata:
            hint = (
                " (this is an index file; pass collection files)"
                if (_spec.INDEX_FOOTER_KEY in metadata)
                else ""
            )
            raise self._check.fail("F1", f"footer key 'openspeclib' is missing{hint}")
        if _spec.INDEX_FOOTER_KEY in metadata:
            raise self._check.fail("F1", "file carries both 'openspeclib' and 'openspeclib_index'")
        self.footer, self._minor = _check_footer(self._check, metadata[_spec.FOOTER_KEY])
        self.collection_id: str = self.footer["collection"]["id"]
        self.format_version: str = self.footer["format_version"]
        self._columns = _check_schema(
            self._check,
            schema,
            frozenset(self.footer["extensions"]),
            strict=self._minor <= _spec.KNOWN_MINOR,
        )
        self.num_rows: int = probe.metadata.num_rows
        if self.num_rows > MAX_ROWS_PER_FILE:
            raise self._check.fail(
                "limit",
                f"the file has {self.num_rows} rows, above MAX_ROWS_PER_FILE "
                f"({MAX_ROWS_PER_FILE}); split the collection",
            )
        self._check_limits(probe.metadata)
        self._parquet = pq.ParquetFile(
            path, pre_buffer=False, read_dictionary=_dictionary_paths(probe, self._columns)
        )

    def _check_footer_length(self, path: Path) -> None:
        """Refuse a file whose Parquet footer is larger than ``MAX_PARQUET_FOOTER_BYTES``,
        from the length word in the last 8 bytes, before pyarrow parses (and expands) it.

        A 30 MB footer costs 559 MB to parse before any other check can run. A file too short
        or without the Parquet magic is left to pyarrow, which reports it as unreadable.
        """
        try:
            size = path.stat().st_size
            if size < 12:
                return
            with path.open("rb") as handle:
                handle.seek(size - 8)
                tail = handle.read(8)
        except OSError as exc:
            raise self._check.fail("F1", f"not a readable Parquet file: {exc}") from exc
        if tail[4:] != b"PAR1":
            return
        length = int.from_bytes(tail[:4], "little")
        if length > MAX_PARQUET_FOOTER_BYTES:
            raise self._check.fail(
                "limit",
                f"the Parquet footer is {length} bytes, above MAX_PARQUET_FOOTER_BYTES "
                f"({MAX_PARQUET_FOOTER_BYTES})",
            )

    def _check_limits(self, metadata: pq.FileMetaData) -> None:
        """Refuse the file, from Parquet metadata alone, if a row group is too big to decode.

        The metadata is written by the file's producer, so these checks bound honest files
        and the accidents of careless writers; the per-batch checks in :meth:`rows` bound the
        work after each batch is decoded whatever the metadata says.
        """
        for index in range(metadata.num_row_groups):
            group = metadata.row_group(index)
            if group.total_byte_size > MAX_ROW_GROUP_BYTES:
                raise self._check.fail(
                    "limit",
                    f"row group {index} is {group.total_byte_size} bytes uncompressed, above "
                    f"the {MAX_ROW_GROUP_BYTES}-byte limit (MAX_ROW_GROUP_BYTES); rewrite it "
                    "with smaller row groups (OpenSpecLib recommends at most 250 spectra per "
                    "group)",
                )
            for position in range(group.num_columns):
                chunk = group.column(position)
                column = chunk.path_in_schema.split(".")[0]
                if column not in self._columns:
                    continue
                if (
                    column not in _SAMPLE_COLUMNS
                    and chunk.total_uncompressed_size > MAX_TEXT_CHUNK_BYTES
                ):
                    raise self._check.fail(
                        "limit",
                        f"column {column!r} of row group {index} is "
                        f"{chunk.total_uncompressed_size} bytes uncompressed, above "
                        f"MAX_TEXT_CHUNK_BYTES ({MAX_TEXT_CHUNK_BYTES})",
                    )
                if column in _STRING_LIST_COLUMNS:
                    expanded = chunk.total_uncompressed_size
                    if chunk.has_dictionary_page:
                        expanded *= chunk.num_values
                    if expanded > MAX_LIST_EXPANSION_BYTES:
                        raise self._check.fail(
                            "limit",
                            f"column {column!r} of row group {index} could expand to "
                            f"{expanded} bytes ({chunk.num_values} elements, "
                            f"{chunk.total_uncompressed_size} bytes uncompressed), above "
                            f"MAX_LIST_EXPANSION_BYTES ({MAX_LIST_EXPANSION_BYTES})",
                        )
                if column in _SAMPLE_COLUMNS and chunk.num_values > MAX_ROW_GROUP_SAMPLES:
                    raise self._check.fail(
                        "limit",
                        f"column {column!r} of row group {index} holds {chunk.num_values} "
                        f"samples, above MAX_ROW_GROUP_SAMPLES ({MAX_ROW_GROUP_SAMPLES}); "
                        "rewrite it with smaller row groups",
                    )
                if column in _SAMPLE_COLUMNS and (
                    chunk.num_values > group.num_rows * MAX_SAMPLES_PER_SPECTRUM
                ):
                    raise self._check.fail(
                        "limit",
                        f"column {column!r} of row group {index} holds {chunk.num_values} "
                        f"samples for {group.num_rows} spectra, more than "
                        f"MAX_SAMPLES_PER_SPECTRUM ({MAX_SAMPLES_PER_SPECTRUM}) each",
                    )

    @property
    def licence_ref_names(self) -> dict[str, str]:
        """``LicenseRef-`` identifier -> the ``name`` of its definition in this file.

        Each value is a ``str`` equal to the name that also carries the whole definition, so
        passing this mapping to ``LicencePolicy.decide`` checks the text and url as well.
        """
        refs = self.footer["collection"].get("license_refs", {})
        return {key: _RefName(value) for key, value in refs.items()}

    @property
    def licence_ref_definitions(self) -> dict[str, dict[str, Any]]:
        """``LicenseRef-`` identifier -> its definition (``name``, ``text``, ``url``) as stored."""
        refs = self.footer["collection"].get("license_refs", {})
        return {key: dict(value) for key, value in refs.items()}

    def citation_for(self, dataset_id: str | None) -> str:
        """The dataset's citation if it has one, else the collection's."""
        if dataset_id is not None:
            dataset = self.footer.get("datasets", {}).get(dataset_id, {})
            citation = dataset.get("citation")
            if isinstance(citation, str) and citation.strip():
                return citation
        citation_text: str = self.footer["collection"]["citation"]
        return citation_text

    def rows(self) -> Iterator[SourceRow]:
        """Every row, checked, in file order.

        Raises:
            CollectionFormatError: at the first row that breaks a rule, or at the end for F12.
        """
        seen: set[str] = set()
        dataset_counts: Counter[str] = Counter()
        refs = self.footer["collection"].get("license_refs", {})
        licences: set[str] = set()
        id_pattern = re.compile(re.escape(self.collection_id) + ":" + _spec.LOCAL_ID_PATTERN)
        strict = self._minor <= _spec.KNOWN_MINOR
        try:
            # One row group at a time: iter_batches over the whole file lets a batch span row
            # groups, so a batch of 256 rows could hold the decoded columns of several groups
            # (measured: 1.06 GB from a 13 MB file although every group passed its limit).
            for group in range(self._parquet.metadata.num_row_groups):
                batches = self._parquet.iter_batches(
                    batch_size=BATCH_ROWS, row_groups=[group], columns=list(self._columns)
                )
                for batch in batches:
                    yield from self._batch_rows(
                        batch, seen, dataset_counts, refs, licences, id_pattern, strict
                    )
        except UnicodeDecodeError as exc:
            raise self._check.fail("F1", f"the Parquet data is not valid UTF-8: {exc}") from exc
        except (pa.ArrowException, OSError) as exc:
            raise self._check.fail("F1", f"the Parquet data cannot be decoded: {exc}") from exc
        self._check_datasets(dataset_counts)

    def _check_datasets(self, counts: Counter[str]) -> None:
        datasets = self.footer.get("datasets", {})
        unknown = sorted(set(counts) - datasets.keys())
        if unknown:
            raise self._check.fail(
                "F12", f"dataset_id values {unknown[:5]} are not in footer datasets"
            )
        unused = sorted(datasets.keys() - set(counts))
        if unused:
            raise self._check.fail("F12", f"footer datasets {unused[:5]} have no rows")
        for key in sorted(datasets):
            included = datasets[key].get("spectra_included")
            if included is not None and included != counts[key]:
                raise self._check.fail(
                    "F12",
                    f"dataset {key!r} states spectra_included={included} but "
                    f"{counts[key]} rows reference it",
                )

    def _check_string_lengths(self, column: pa.Array, name: str) -> None:
        """Refuse a string (or list of strings) column with a field over MAX_STRING_BYTES.

        Measures bytes from the Arrow offsets; nothing is copied into Python objects. A
        dictionary column is measured on its dictionary, which also covers entries this batch
        does not use (they are bounded by the column chunk limit anyway).
        """
        if pa.types.is_dictionary(column.type):
            column = column.dictionary
        if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            column = column.flatten()
            if pa.types.is_dictionary(column.type):
                column = column.dictionary
        if pa.types.is_null(column.type):
            return  # an all-null column of the Arrow null type (spec section 4)
        longest = pc.max(pc.binary_length(column)).as_py()
        if longest is not None and longest > MAX_STRING_BYTES:
            raise self._check.fail(
                "limit",
                f"column {name!r} has a string of {longest} bytes, above MAX_STRING_BYTES "
                f"({MAX_STRING_BYTES})",
            )

    def _strings(self, batch: pa.RecordBatch, name: str, nullable: bool) -> list[Any]:
        column = batch.column(name)
        if column.null_count and not nullable:
            raise self._check.fail("F2", f"column {name!r} contains nulls")
        self._check_string_lengths(column, name)
        try:
            values: list[Any] = column.to_pylist()
        except UnicodeDecodeError as exc:
            raise self._check.fail(
                "F2", f"column {name!r} holds bytes that are not UTF-8: {exc}"
            ) from exc
        if name in _spec.NON_EMPTY_COLUMNS:
            for row, value in enumerate(values):
                if value is not None and not value.strip():
                    raise self._check.fail(
                        "F2",
                        f"column {name!r} has an empty or whitespace-only string at "
                        f"batch row {row}",
                    )
        return values

    def _string_lists(self, batch: pa.RecordBatch, name: str) -> list[tuple[str, ...] | None]:
        """A list<string> column: null elements are refused (F2); a null list is None."""
        column = batch.column(name)
        self._check_string_lengths(column, name)
        flat = column.flatten()
        if flat.null_count:
            raise self._check.fail("F2", f"{name!r} contains null elements")
        try:
            lists: list[Any] = column.to_pylist()
        except UnicodeDecodeError as exc:
            raise self._check.fail(
                "F2", f"column {name!r} holds bytes that are not UTF-8: {exc}"
            ) from exc
        return [None if item is None else tuple(item) for item in lists]

    def _lists(
        self,
        batch: pa.RecordBatch,
        name: str,
        ids: list[str],
        *,
        allow_null: bool = False,
    ) -> tuple[NDArray[Any], NDArray[np.int64], NDArray[np.bool_]]:
        """The flat samples of a list column, the row offsets into them, and which rows are set.

        The length of every list is checked against MAX_SAMPLES_PER_SPECTRUM from the Arrow
        offsets first; only then are the samples copied into NumPy.
        """
        column = _as_list(batch.column(name))
        if column.null_count and not allow_null:
            raise self._check.fail("F2", f"column {name!r} contains null lists")
        raw_lengths = pc.list_value_length(column)
        longest = pc.max(raw_lengths).as_py()
        if longest is not None and longest > MAX_SAMPLES_PER_SPECTRUM:
            raise self._check.fail(
                "limit",
                f"column {name!r} has a list of {longest} samples, above "
                f"MAX_SAMPLES_PER_SPECTRUM ({MAX_SAMPLES_PER_SPECTRUM})",
            )
        present = ~column.is_null().to_numpy(zero_copy_only=False)
        lengths = raw_lengths.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        flat = column.flatten()
        if flat.null_count:
            first = int(np.flatnonzero(flat.is_null().to_numpy(zero_copy_only=False))[0])
            row = int(np.searchsorted(offsets, first, side="right") - 1)
            rule = {"wavelengths": "F8", "values": "F9"}.get(name, "F13")
            raise self._check.fail(rule, f"{ids[row]}: {name} contains null elements")
        return flat.to_numpy(zero_copy_only=False), offsets, present

    def _batch_rows(
        self,
        batch: pa.RecordBatch,
        seen: set[str],
        dataset_counts: Counter[str],
        refs: Mapping[str, Any],
        licences: set[str],
        id_pattern: re.Pattern[str],
        strict: bool,
    ) -> Iterator[SourceRow]:
        check = self._check
        names = batch.schema.names
        text = {
            name: self._strings(batch, name, _spec.COLUMNS[name][1])
            for name in _spec.CORE_COLUMNS
            if _spec.COLUMNS[name][0] == "string"
        }
        ids: list[str] = text["id"]
        optional_text = {
            name: self._strings(batch, name, True)
            for name in _OPTIONAL_STRING_FIELDS
            if name in names
        }
        processing = (
            self._string_lists(batch, "measurement_processing")
            if "measurement_processing" in names
            else None
        )
        if "material_keywords" in names:
            self._string_lists(batch, "material_keywords")  # rule F2 only; not exposed
        extents = {}
        for name in ("wavelength_min_nm", "wavelength_max_nm"):
            column = batch.column(name)
            if column.null_count:
                raise check.fail("F2", f"column {name!r} contains nulls")
            extents[name] = column.to_numpy(zero_copy_only=False)
        wavelengths, wl_offsets, _ = self._lists(batch, "wavelengths", ids)
        values, v_offsets, _ = self._lists(batch, "values", ids)
        bandpass: NDArray[Any] | None = None
        bandpass_offsets = np.empty(0, np.int64)
        bandpass_present = np.empty(0, np.bool_)
        if "bandpass_fwhm" in names:
            bandpass, bandpass_offsets, bandpass_present = self._lists(
                batch, "bandpass_fwhm", ids, allow_null=True
            )
        parsed_extras: list[Any] = [None] * len(ids)
        if "extra" in names:
            self._check_string_lengths(batch.column("extra"), "extra")
            try:
                extras = batch.column("extra").to_pylist()
            except UnicodeDecodeError as exc:
                raise check.fail(
                    "F4", f"column 'extra' holds bytes that are not UTF-8: {exc}"
                ) from exc
            for row, extra in enumerate(extras):
                if extra is None:
                    continue
                parsed = check.json(extra, f"{ids[row]}: extra", "F4")
                if not isinstance(parsed, dict):
                    raise check.fail("F4", f"{ids[row]}: extra is not a JSON object")
                parsed_extras[row] = parsed
        for row, sid in enumerate(ids):
            if id_pattern.fullmatch(sid) is None:
                raise check.fail(
                    "F5",
                    f"id {sid!r} must match '{self.collection_id}:' followed by 1 to 200 "
                    "of [A-Za-z0-9._~-]",
                )
            if sid in seen:
                raise check.fail("F5", f"id {sid!r} occurs more than once")
            seen.add(sid)
            if text["collection"][row] != self.collection_id:
                raise check.fail(
                    "F6",
                    f"{sid}: collection {text['collection'][row]!r} differs from the "
                    f"footer's {self.collection_id!r}",
                )
            for name, vocabulary in (
                ("material_category", _spec.MATERIAL_CATEGORIES),
                ("quantity", _spec.QUANTITIES),
                ("geometry", _spec.GEOMETRIES),
                ("wavelength_unit", _spec.WAVELENGTH_UNITS),
            ):
                if strict and text[name][row] not in vocabulary:
                    raise check.fail(
                        "F7",
                        f"{sid}: {name} {text[name][row]!r} is not in the vocabulary "
                        f"{sorted(vocabulary)}",
                    )
            licence = text["license"][row]
            if licence not in licences:
                check.licence(licence, f"{sid}: license", refs, "F2")
                licences.add(licence)
            axis = np.asarray(wavelengths[wl_offsets[row] : wl_offsets[row + 1]], np.float64)
            data = np.asarray(values[v_offsets[row] : v_offsets[row + 1]], np.float32)
            unit = text["wavelength_unit"][row]
            self._check_axis(sid, axis, data, unit, extents, row)
            fwhm = None
            if bandpass is not None and bandpass_present[row]:
                fwhm = np.asarray(
                    bandpass[bandpass_offsets[row] : bandpass_offsets[row + 1]], np.float32
                )
                self._check_bandpass(sid, fwhm, axis.size)
            dataset_id = text["dataset_id"][row]
            if dataset_id is not None:
                dataset_counts[dataset_id] += 1
            flags = None if processing is None else processing[row]
            yield SourceRow(
                id=sid,
                original_id=text["original_id"][row],
                name=text["name"][row],
                material_name=text["material_name"][row],
                material_category=text["material_category"][row],
                quantity=text["quantity"][row],
                geometry=text["geometry"][row],
                wavelength_unit=unit,
                license=licence,
                dataset_id=dataset_id,
                wavelengths=axis,
                values=data,
                measurement_instrument_type=(
                    optional_text["measurement_instrument_type"][row]
                    if "measurement_instrument_type" in optional_text
                    else None
                ),
                measurement_instrument=(
                    optional_text["measurement_instrument"][row]
                    if "measurement_instrument" in optional_text
                    else None
                ),
                measurement_reference=(
                    optional_text["measurement_reference"][row]
                    if "measurement_reference" in optional_text
                    else None
                ),
                measurement_light_source=(
                    optional_text["measurement_light_source"][row]
                    if "measurement_light_source" in optional_text
                    else None
                ),
                measurement_laboratory=(
                    optional_text["measurement_laboratory"][row]
                    if "measurement_laboratory" in optional_text
                    else None
                ),
                measurement_venue=(
                    optional_text["measurement_venue"][row]
                    if "measurement_venue" in optional_text
                    else None
                ),
                material_subcategory=(
                    optional_text["material_subcategory"][row]
                    if "material_subcategory" in optional_text
                    else None
                ),
                sample_description=(
                    optional_text["sample_description"][row]
                    if "sample_description" in optional_text
                    else None
                ),
                measurement_foreoptic=(
                    optional_text["measurement_foreoptic"][row]
                    if "measurement_foreoptic" in optional_text
                    else None
                ),
                extra=parsed_extras[row],
                measurement_processing=flags,
                bandpass_fwhm=fwhm,
                simulated=None if flags is None else "simulated" in flags,
            )

    def _check_bandpass(self, sid: str, fwhm: NDArray[np.float32], samples: int) -> None:
        """Rule F13 for ``bandpass_fwhm``: as long as the axis, finite and >= 0 or NaN."""
        if fwhm.size != samples:
            raise self._check.fail(
                "F13", f"{sid}: bandpass_fwhm has {fwhm.size} elements, wavelengths {samples}"
            )
        if np.isinf(fwhm).any() or (fwhm[np.isfinite(fwhm)] < 0.0).any():
            raise self._check.fail(
                "F13", f"{sid}: bandpass_fwhm must be finite and non-negative, or NaN"
            )

    def _check_axis(
        self,
        sid: str,
        axis: NDArray[np.float64],
        data: NDArray[np.float32],
        unit: str,
        extents: Mapping[str, NDArray[np.float64]],
        row: int,
    ) -> None:
        check = self._check
        if axis.size < 2:
            raise check.fail(
                "F8", f"{sid}: wavelengths has {axis.size} elements, at least 2 needed"
            )
        if not (np.isfinite(axis).all() and (axis > 0.0).all()):
            raise check.fail("F8", f"{sid}: wavelengths must be finite and > 0")
        steps = np.diff(axis)
        if not ((steps > 0.0).all() or (steps < 0.0).all()):
            raise check.fail("F8", f"{sid}: wavelengths is not strictly monotonic")
        if data.size != axis.size:
            raise check.fail(
                "F9", f"{sid}: values has {data.size} elements, wavelengths {axis.size}"
            )
        if np.isinf(data).any():
            raise check.fail("F9", f"{sid}: values contains infinities")
        finite = data[np.isfinite(data)]
        if finite.size and float(np.abs(finite).max()) > _spec.SENTINEL_MAGNITUDE:
            raise check.fail(
                "F9",
                f"{sid}: values contains a sentinel of magnitude above 1e10 "
                "(missing values must be NaN)",
            )
        if unit not in _spec.WAVELENGTH_UNITS:
            return  # a newer minor version's unit: F10 cannot be checked; selection excludes it
        ends = axis[[0, -1]]
        ends_nm = (
            ends if unit == "nm" else um_to_nm(ends) if unit == "um" else wavenumber_cm1_to_nm(ends)
        )
        for name, expected in (
            ("wavelength_min_nm", float(ends_nm.min())),
            ("wavelength_max_nm", float(ends_nm.max())),
        ):
            stated = float(extents[name][row])
            if not (
                math.isfinite(stated)
                and abs(stated - expected) <= _spec.EXTENT_RTOL * max(abs(stated), abs(expected))
            ):
                raise check.fail(
                    "F10", f"{sid}: {name} is {stated!r} but the axis gives {expected!r} nm"
                )


def open_collection(path: str | os.PathLike[str]) -> CollectionFile:
    """Open an OpenSpecLib Format v1 collection file and check its footer and schema.

    Args:
        path: the ``.parquet`` file.

    Raises:
        CollectionFormatError: the file is missing, not Parquet, or breaks F1 to F4.
        UnsupportedFormatVersionError: ``format_version`` is not 1.x.
    """
    display = os.fspath(path)
    return CollectionFile(Path(display), display)
