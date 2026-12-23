"""Helpers for the pack-file tests (WP-1.3g): read a pack file into parts, edit them, write them
back (optionally with a recomputed content hash, as a hostile writer would), and an
independent, pure-Python re-implementation of the content hash from the format description in
``docs/science/physics/materials.md`` section 6.4 (it shares no code with ``orss.materials.pack``).
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FOOTER_KEY = b"orss_material_pack"
SECTION_NAMES = ("sources", "exclusions")

# The record columns in file order, written out here so the test does not take them from the
# implementation: (name, kind). Kinds: str, str? (nullable), f8, f8? (nullable), i8, bool,
# list<f8>, list<i8>, list<str>.
HASH_COLUMNS: tuple[tuple[str, str], ...] = (
    ("spectrum_id", "str"),
    ("class_name", "str"),
    ("collection_id", "str"),
    ("original_id", "str"),
    ("name", "str"),
    ("material_name", "str"),
    ("material_category", "str"),
    ("quantity", "str"),
    ("geometry", "str"),
    ("reflectance_kind", "str"),
    ("license", "str"),
    ("citation", "str"),
    ("source_file", "str"),
    ("source_wavelength_unit", "str"),
    ("resampling", "str"),
    ("reflectance_tier", "str"),
    ("scale", "str"),
    ("dataset_id", "str?"),
    ("measurement_instrument_type", "str?"),
    ("license_basis", "list<str>"),
    ("source_min_nm", "f8"),
    ("source_max_nm", "f8"),
    ("step_ratio", "f8"),
    ("source_max_step_nm", "f8"),
    ("measured_fraction", "f8"),
    ("clip_max_excursion", "f8"),
    ("source_samples", "i8"),
    ("clipped_samples", "i8"),
    ("bin_mean_count", "i8"),
    ("point_value_count", "i8"),
    ("noise_sigma_median", "f8?"),
    ("noise_sigma_max", "f8?"),
    ("bandpass_fwhm_nm", "f8?"),
    ("measured_low_nm", "list<f8>"),
    ("measured_high_nm", "list<f8>"),
    ("filled_low_nm", "list<f8>"),
    ("filled_high_nm", "list<f8>"),
    ("missing_low_nm", "list<f8>"),
    ("missing_high_nm", "list<f8>"),
    ("missing_reason", "list<str>"),
    ("clip_first_nm", "list<f8>"),
    ("clip_last_nm", "list<f8>"),
    ("clip_sign", "list<i8>"),
    ("point_value_low_nm", "list<f8>"),
    ("point_value_high_nm", "list<f8>"),
    ("has_missing", "bool"),
    ("simulated", "bool?"),
    ("point_ranges_recorded", "bool"),
    ("geometry_assumed", "bool"),
)

#: The columns added by format 2.1.0 (WP-1.3h).
NEW_IN_2_1 = frozenset(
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
#: The column added by format 2.2.0 (WP-1.3k).
NEW_IN_2_2 = frozenset({"geometry_assumed"})
#: The columns of format 2.1.x: without the 2.2.0 column.
HASH_COLUMNS_2_1 = tuple(c for c in HASH_COLUMNS if c[0] not in NEW_IN_2_2)
#: The columns of format 2.0.0: the same list without the new ones.
HASH_COLUMNS_2_0 = tuple(c for c in HASH_COLUMNS_2_1 if c[0] not in NEW_IN_2_1)


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _part(label: str, payload: bytes) -> bytes:
    name = label.encode("utf-8")
    return struct.pack("<I", len(name)) + name + struct.pack("<Q", len(payload)) + payload


def _strings(label: str, items: Sequence[str]) -> bytes:
    encoded = [s.encode("utf-8") for s in items]
    lengths = struct.pack(f"<{len(encoded)}q", *(len(e) for e in encoded))
    return _part(f"{label}.lengths", lengths) + _part(f"{label}.bytes", b"".join(encoded))


def _column(label: str, kind: str, items: Sequence[Any]) -> bytes:
    n = len(items)
    if kind.startswith("list<"):
        inner = kind[5:-1]
        lengths = struct.pack(f"<{n}q", *(len(x) for x in items))
        flat = [v for x in items for v in x]
        return _part(f"{label}.row_lengths", lengths) + _column(f"{label}.item", inner, flat)
    out = b""
    if kind.endswith("?"):
        out += _part(f"{label}.valid", bytes(0 if v is None else 1 for v in items))
        kind = kind[:-1]
        items = [("" if kind == "str" else 0.0) if v is None else v for v in items]
    if kind == "str":
        return out + _strings(label, items)
    if kind == "f8":
        return out + _part(label, struct.pack(f"<{n}d", *items))
    if kind == "i8":
        return out + _part(label, struct.pack(f"<{n}q", *items))
    if kind == "bool":
        return out + _part(label, bytes(1 if v else 0 for v in items))
    raise AssertionError(kind)


def reference_hash(
    footer: dict[str, Any],
    sources: Any,
    exclusions: Any,
    grid: Sequence[float],
    columns: dict[str, list[Any]],
    values: Sequence[Sequence[float]],
    column_spec: Sequence[tuple[str, str]] = HASH_COLUMNS,
) -> str:
    """The content hash by the documented encoding, computed with ``struct`` and ``hashlib`` only.

    ``footer`` is the footer dict (``content_sha256`` is ignored), ``columns`` maps column name to
    the list of Python values per spectrum, ``values`` is a list of rows of floats (float32 values
    given as Python floats; NaN allowed).
    """
    body = {k: v for k, v in footer.items() if k != "content_sha256"}
    out = _part("domain", b"orss-material-pack-content/2")
    out += _part("footer", canonical_json(body))
    out += _part("sources", canonical_json(sources))
    out += _part("exclusions", canonical_json(exclusions))
    out += _part("grid", struct.pack(f"<{len(grid)}d", *grid))
    for name, kind in column_spec:
        out += _column(name, kind, columns[name])
    flat = [v for row in values for v in row]
    out += _part("values", struct.pack(f"<{len(flat)}f", *flat))
    return hashlib.sha256(out).hexdigest()


@dataclass
class Parts:
    """A pack file taken apart. ``spectra`` holds the spectrum rows (record columns and
    ``values``); ``sections`` the parsed JSON of each section (None if the section is null)."""

    footer: dict[str, Any]
    spectra: pa.Table
    sections: dict[str, Any] = field(default_factory=dict)

    def columns(self) -> dict[str, list[Any]]:
        return {name: self.spectra.column(name).to_pylist() for name in self.spectra.column_names}

    def rehash(self) -> None:
        """Set ``footer['content_sha256']`` to the reference hash of the current parts."""
        cols = self.columns()
        values = [[float(v) for v in row] for row in cols["values"]]
        self.footer["content_sha256"] = reference_hash(
            self.footer,
            self.sections.get("sources"),
            self.sections.get("exclusions"),
            self.footer["grid_wavelength_nm"],
            cols,
            values,
            HASH_COLUMNS_2_0
            if str(self.footer["pack_format_version"]).startswith("2.0.")
            else HASH_COLUMNS_2_1
            if str(self.footer["pack_format_version"]).startswith("2.1.")
            else HASH_COLUMNS,
        )


def read_parts(path: Path) -> Parts:
    """Take a pack file apart (the section rows are the last two rows)."""
    table = pq.read_table(path)
    md = pq.read_metadata(path)
    footer = json.loads((md.metadata or {})[FOOTER_KEY])
    n = table.num_rows - len(SECTION_NAMES)
    spectra = table.slice(0, n).drop_columns(["section_name", "section_data"])
    sections = {}
    for offset, name in enumerate(SECTION_NAMES):
        blob = table.column("section_data")[n + offset].as_py()
        assert table.column("section_name")[n + offset].as_py() == name
        sections[name] = json.loads(blob)
    return Parts(footer, spectra, sections)


def write_parts(
    parts: Parts,
    target: Path,
    *,
    rehash: bool = False,
    row_group_size: int = 250,
    page_checksum: bool = True,
    extra_columns: dict[str, pa.Array] | None = None,
    key_values: dict[str, str] | None = None,
    raw_footer: bytes | None = None,
) -> Path:
    """Write parts as a pack file, as the format describes (own writer, not the package's).

    ``rehash`` recomputes the content hash first, as a hostile writer would; ``extra_columns``
    adds columns to the spectrum rows; ``key_values`` adds footer key-value entries.
    """
    if rehash:
        parts.rehash()
    spectra = parts.spectra
    for name, column in (extra_columns or {}).items():
        spectra = spectra.append_column(name, column)
    n = spectra.num_rows
    schema = spectra.schema.append(pa.field("section_name", pa.string())).append(
        pa.field("section_data", pa.binary())
    )

    def padded(table: pa.Table, label: str | None, blob: bytes | None) -> pa.Table:
        rows = table.num_rows
        columns = [table.column(i) for i in range(table.num_columns)]
        columns.append(pa.array([label] * rows, pa.string()))
        columns.append(pa.array([blob] * rows, pa.binary()))
        return pa.table(columns, schema=schema)

    writer = pq.ParquetWriter(
        target,
        schema,
        compression="zstd",
        store_schema=False,
        write_page_checksum=page_checksum,
        write_statistics=False,
    )
    footer_bytes = raw_footer if raw_footer is not None else canonical_json(parts.footer)
    writer.add_key_value_metadata({FOOTER_KEY: footer_bytes})
    for key, value in (key_values or {}).items():
        writer.add_key_value_metadata({key: value})
    with writer:
        if n:
            writer.write_table(padded(spectra, None, None), row_group_size=row_group_size)
        for name in SECTION_NAMES:
            empty = pa.table(
                [pa.nulls(1, field.type) for field in spectra.schema], schema=spectra.schema
            )
            writer.write_table(padded(empty, name, canonical_json(parts.sections.get(name))))
    return target


def forge(
    source: Path,
    target: Path,
    *,
    footer: Callable[[dict[str, Any]], None] | None = None,
    table: Callable[[pa.Table], pa.Table] | None = None,
    sections: Callable[[dict[str, Any]], None] | None = None,
    rehash: bool = False,
    **kwargs: Any,
) -> Path:
    """Write an edited copy of a pack file. With ``rehash=True`` the content hash is recomputed
    (a forgery that passes the checksum); without it the hash is the old one."""
    parts = read_parts(source)
    if footer is not None:
        footer(parts.footer)
    if table is not None:
        parts.spectra = table(parts.spectra)
    if sections is not None:
        sections(parts.sections)
    return write_parts(parts, target, rehash=rehash, **kwargs)


def values_array(array: np.ndarray, dtype: pa.DataType | None = None) -> pa.Array:
    """A ``values`` column (list of float32 by default) from a 2-D array."""
    kind = pa.float32() if dtype is None else dtype
    n, g = array.shape
    offsets = pa.array(np.arange(n + 1, dtype=np.int32) * g, pa.int32())
    return pa.ListArray.from_arrays(offsets, pa.array(array.reshape(-1), type=kind))


def with_column(data: pa.Table, name: str, column: pa.Array | pa.ChunkedArray) -> pa.Table:
    return data.set_column(data.schema.get_field_index(name), name, column)
