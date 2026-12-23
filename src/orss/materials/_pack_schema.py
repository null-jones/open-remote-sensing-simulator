"""The columns, layouts, footer keys and format version of the pack file."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import pyarrow as pa

from orss.errors import MaterialPackFormatError, PackVersionError

PACK_FOOTER_KEY: Final = b"orss_material_pack"

#: ``MAJOR.MINOR.PATCH`` of the file format this ORSS writes. A reader accepts its own MAJOR
#: with a MINOR not greater than its own (any PATCH); see ``docs/science/physics/materials.md``
#: section 6 for the rule and for what each version added.
PACK_FORMAT_VERSION: Final = "2.2.0"
READ_MAJOR: Final = 2
READ_MINOR: Final = 2
VERSION_PATTERN: Final = re.compile(
    r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})"
)

ROW_GROUP: Final = 250
#: Names of the section row groups, in file order, after the spectrum row groups.
SECTIONS: Final = ("sources", "exclusions")
#: Rows hashed, checked or decoded at a time when a column is processed in pieces.
SLICE: Final = 1024
HASH_DOMAIN: Final = b"orss-material-pack-content/2"


STRING_COLUMNS: Final = (
    "spectrum_id",
    "class_name",
    "collection_id",
    "original_id",
    "name",
    "material_name",
    "material_category",
    "quantity",
    "geometry",
    "reflectance_kind",
    "license",
    "citation",
    "source_file",
    "source_wavelength_unit",
    "resampling",
    "reflectance_tier",
    "scale",
)
FLOAT_COLUMNS: Final = (
    "source_min_nm",
    "source_max_nm",
    "step_ratio",
    "source_max_step_nm",
    "measured_fraction",
    "clip_max_excursion",
)
OPTIONAL_FLOAT_COLUMNS: Final = ("noise_sigma_median", "noise_sigma_max", "bandpass_fwhm_nm")
INT_COLUMNS: Final = ("source_samples", "clipped_samples", "bin_mean_count", "point_value_count")
#: Record field -> its parts as parallel list columns (name, Arrow type).
RANGE_COLUMNS: Final[dict[str, tuple[tuple[str, pa.DataType], ...]]] = {
    "measured_ranges_nm": (("measured_low_nm", pa.float64()), ("measured_high_nm", pa.float64())),
    "filled_ranges_nm": (("filled_low_nm", pa.float64()), ("filled_high_nm", pa.float64())),
    "missing_ranges_nm": (
        ("missing_low_nm", pa.float64()),
        ("missing_high_nm", pa.float64()),
        ("missing_reason", pa.string()),
    ),
    "clip_ranges_nm": (
        ("clip_first_nm", pa.float64()),
        ("clip_last_nm", pa.float64()),
        ("clip_sign", pa.int64()),
    ),
    "point_value_ranges_nm": (
        ("point_value_low_nm", pa.float64()),
        ("point_value_high_nm", pa.float64()),
    ),
}


def _record_columns() -> tuple[tuple[str, pa.DataType, bool], ...]:
    """The record columns in file order: ``(name, Arrow type, nullable)``."""
    columns: list[tuple[str, pa.DataType, bool]] = [
        (name, pa.string(), False) for name in STRING_COLUMNS
    ]
    columns.append(("dataset_id", pa.string(), True))
    columns.append(("measurement_instrument_type", pa.string(), True))
    columns.append(("license_basis", pa.list_(pa.string()), False))
    columns += [(name, pa.float64(), False) for name in FLOAT_COLUMNS]
    columns += [(name, pa.int64(), False) for name in INT_COLUMNS]
    columns += [(name, pa.float64(), True) for name in OPTIONAL_FLOAT_COLUMNS]
    for parts in RANGE_COLUMNS.values():
        columns += [(name, pa.list_(kind), False) for name, kind in parts]
    columns.append(("has_missing", pa.bool_(), False))
    columns.append(("simulated", pa.bool_(), True))
    columns.append(("point_ranges_recorded", pa.bool_(), False))
    columns.append(("geometry_assumed", pa.bool_(), False))
    return tuple(columns)


RECORD_COLUMNS: Final = _record_columns()
RECORD_NAMES: Final = tuple(name for name, _, _ in RECORD_COLUMNS)

#: The record columns that format 2.1.0 added to the 2.0.0 layout.
NEW_IN_2_1: Final = frozenset(
    {
        "reflectance_tier",
        "scale",
        "measurement_instrument_type",
        "bin_mean_count",
        "point_value_count",
        "bandpass_fwhm_nm",
        "point_value_low_nm",
        "point_value_high_nm",
        "simulated",
        "point_ranges_recorded",
    }
)


#: The record column that format 2.2.0 added to the 2.1 layout.
NEW_IN_2_2: Final = frozenset({"geometry_assumed"})


@dataclass(frozen=True, slots=True)
class LeafKind:
    """One Parquet column chunk of the file: which column it belongs to and how it is decoded.

    ``shape`` is ``"scalar"`` (one slot per row), ``"values"`` (the spectrum, one item per grid
    point per row), ``"list"`` (a list column's items) or ``"section"`` (a one-row section
    column, null in spectrum rows). ``text`` is True for strings, the leaves read as
    dictionaries."""

    column: str
    shape: str
    text: bool


@dataclass(frozen=True, slots=True)
class Layout:
    """The columns of the file format of one minor version (a file is read with the layout of
    the version it declares)."""

    minor: int
    record_columns: tuple[tuple[str, pa.DataType, bool], ...]
    record_names: tuple[str, ...]
    file_schema: pa.Schema
    file_names: tuple[str, ...]
    dictionary_paths: tuple[str, ...]
    leaf_paths: tuple[str, ...]
    leaf_kinds: tuple[LeafKind, ...]


def _leaf_kind(field: pa.Field) -> LeafKind:
    kind = field.type
    if field.name in ("section_name", "section_data"):
        return LeafKind(field.name, "section", False)
    if field.name == "values":
        return LeafKind(field.name, "values", False)
    if pa.types.is_list(kind):
        return LeafKind(field.name, "list", pa.types.is_string(kind.value_type))
    return LeafKind(field.name, "scalar", pa.types.is_string(kind))


def layout_of(minor: int) -> Layout:
    columns = tuple(
        c
        for c in RECORD_COLUMNS
        if (minor >= 1 or c[0] not in NEW_IN_2_1) and (minor >= 2 or c[0] not in NEW_IN_2_2)
    )
    schema = pa.schema(
        [pa.field(name, kind) for name, kind, _ in columns]
        + [
            pa.field("values", pa.list_(pa.float32())),
            pa.field("section_name", pa.string()),
            pa.field("section_data", pa.binary()),
        ]
    )
    return Layout(
        minor=minor,
        record_columns=columns,
        record_names=tuple(name for name, _, _ in columns),
        file_schema=schema,
        file_names=tuple(schema.names),
        dictionary_paths=tuple(
            [name for name, kind, _ in columns if pa.types.is_string(kind)]
            + ["license_basis.list.element", "missing_reason.list.element"]
        ),
        leaf_paths=tuple(
            f"{f.name}.list.element" if pa.types.is_list(f.type) else f.name for f in schema
        ),
        leaf_kinds=tuple(_leaf_kind(f) for f in schema),
    )


LAYOUTS: Final = {0: layout_of(0), 1: layout_of(1), 2: layout_of(2)}
#: The layout this ORSS writes.
CURRENT: Final = LAYOUTS[READ_MINOR]


#: Footer keys, in the order a reader expects (``content_sha256`` is added last).
FOOTER_KEYS: Final = (
    "pack_format_version",
    "software",
    "created",
    "grid_wavelength_nm",
    "selection",
    "required_coverage_nm",
    "licence_policy",
    "processing",
    "class_rules",
    "class_rule_matches",
    "licences_included",
    "attributions",
)
#: The footer keys that format 2.2.0 added (a footer of an older minor has none).
NEW_FOOTER_KEYS_2_2: Final = frozenset({"attributions", "class_rule_matches"})
#: Metadata keys derived from the sources, never stored.
DERIVED_KEYS: Final = ("licence_definitions", "citations")


def check_version(footer: Mapping[str, Any]) -> int:
    """Check the declared version; return its minor version (the layout to read it with)."""
    declared: Any = footer.get("pack_format_version")
    reader = PACK_FORMAT_VERSION
    match = VERSION_PATTERN.fullmatch(declared) if isinstance(declared, str) else None
    if match is None:
        raise PackVersionError(
            f"pack_format_version {declared!r} is not MAJOR.MINOR.PATCH; this ORSS reads "
            f"{READ_MAJOR}.0.0 to {READ_MAJOR}.{READ_MINOR}.x (it writes {reader})",
            file_version=str(declared),
            reader_version=reader,
        )
    major, minor = int(match.group(1)), int(match.group(2))
    if major != READ_MAJOR:
        raise PackVersionError(
            f"pack_format_version {declared} has major version {major}; this ORSS "
            f"(format {reader}) reads only major version {READ_MAJOR}: rebuild the pack with "
            "this ORSS, or read it with the ORSS that wrote it",
            file_version=str(declared),
            reader_version=reader,
        )
    if minor > READ_MINOR:
        raise PackVersionError(
            f"pack_format_version {declared} has minor version {minor}, newer than "
            f"{READ_MINOR}, the newest this ORSS (format {reader}) reads: it may carry fields "
            "this reader would ignore or misread; upgrade ORSS",
            file_version=str(declared),
            reader_version=reader,
        )
    return minor


def check_footer_keys(footer: Mapping[str, Any], minor: int = READ_MINOR) -> None:
    """The footer has exactly the keys of the minor version it declares."""
    expected = {*FOOTER_KEYS, "content_sha256"}
    if minor < 2:
        expected -= NEW_FOOTER_KEYS_2_2
    unknown = sorted(set(footer) - expected)
    if unknown:
        raise MaterialPackFormatError(
            f"unknown footer keys {unknown}; a pack of format {PACK_FORMAT_VERSION} has "
            f"exactly {sorted(expected)}"
        )
    missing = sorted(expected - set(footer))
    if missing:
        raise MaterialPackFormatError(f"footer keys missing: {missing}")
