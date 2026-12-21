"""Reading a pack file with limits checked before data is decoded."""

from __future__ import annotations

import itertools
import json
import os
import struct
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import InvalidGridError, MaterialPackFormatError, PackLimitError
from orss.materials._pack_hash import canonical_json, content_sha256_of
from orss.materials._pack_limits import PackLimits, check_limit
from orss.materials._pack_records import Records
from orss.materials._pack_schema import (
    LAYOUTS,
    PACK_FOOTER_KEY,
    PACK_FORMAT_VERSION,
    READ_MINOR,
    RECORD_NAMES,
    SECTIONS,
    Layout,
    check_footer_keys,
    check_version,
)
from orss.materials._pack_verify import (
    check_columns,
    check_new_fields,
    check_values,
    verify_consistency,
)
from orss.materials.licence import LicencePolicy
from orss.materials.report import ExclusionReport
from orss.materials.tiers import reflectance_tier

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack


def _read_footer_length(path: str | os.PathLike[str], limits: PackLimits) -> None:
    with Path(path).open("rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size < 12:
            raise MaterialPackFormatError(
                f"not a readable Parquet file: only {size} bytes (a pack is larger than that)"
            )
        handle.seek(size - 8)
        tail = handle.read(8)
    if tail[4:] != b"PAR1":
        raise MaterialPackFormatError(
            "not a readable Parquet file: it does not end with the Parquet magic bytes PAR1 "
            "(truncated or not Parquet)"
        )
    footer_length = struct.unpack("<I", tail[:4])[0]
    if footer_length > size - 12:
        raise MaterialPackFormatError(
            "not a readable Parquet file: the footer length exceeds the file (truncated)"
        )
    check_limit("max_footer_bytes", footer_length, limits.max_footer_bytes, "the Parquet footer")


def _parse_footer(raw: bytes) -> dict[str, Any]:
    def refuse(token: str) -> Any:
        raise ValueError(f"{token} is not valid JSON")

    footer = json.loads(raw.decode("utf-8"), parse_constant=refuse)
    if not isinstance(footer, dict):
        raise MaterialPackFormatError(
            f"the footer must be a JSON object, got {type(footer).__name__}"
        )
    return footer


def _grid_of(footer: Mapping[str, Any], limits: PackLimits) -> SpectralGrid:
    wavelengths = footer["grid_wavelength_nm"]
    if not isinstance(wavelengths, list):
        raise MaterialPackFormatError("grid_wavelength_nm must be a list of numbers")
    check_limit("max_grid_points", len(wavelengths), limits.max_grid_points, "the grid")
    if not all(isinstance(w, int | float) and not isinstance(w, bool) for w in wavelengths):
        raise MaterialPackFormatError("grid_wavelength_nm must contain only numbers")
    try:
        return SpectralGrid(np.asarray(wavelengths, dtype=np.float64))
    except InvalidGridError as exc:
        raise MaterialPackFormatError(f"the pack grid is not valid: {exc}") from exc


def _row_bound(limits: PackLimits, grid_points: int) -> int:
    """The most bytes one spectrum can occupy, uncompressed, if every string and list is at its
    limit: values, the 19 string columns, the two string lists, eleven numeric lists, 16 numbers."""
    text = limits.max_string_bytes + 16
    lists = limits.max_list_length
    return 8 * grid_points + 19 * text + 2 * lists * text + 11 * lists * 16 + 16 * 16 + 4096


def _chunk_checks(
    md: Any, limits: PackLimits, grid_points: int, layout: Layout
) -> tuple[list[int], int]:
    """Check the footer's row-group metadata against ``limits`` before any page is read; return
    the rows of each spectrum row group and the number of spectrum rows.

    Only the row-group level of the metadata is used (rows, ``total_byte_size`` which is the sum
    of the uncompressed column-chunk sizes, number of column chunks), never the per-column-chunk
    objects: in pyarrow 26 building one for a corrupted footer can abort the process.
    """
    groups = md.num_row_groups
    spectrum_groups = groups - len(SECTIONS)
    if spectrum_groups < 0:  # pragma: no cover - needs a footer no writer makes; fuzzed
        raise MaterialPackFormatError(
            f"the file has {groups} row groups; a pack has its spectra and {len(SECTIONS)} "
            "section row groups"
        )
    if md.num_columns != len(
        layout.leaf_paths
    ):  # pragma: no cover - needs a footer no writer makes; fuzzed
        raise MaterialPackFormatError(
            f"the file has {md.num_columns} columns; a pack has {len(layout.leaf_paths)}"
        )
    leaves = [md.schema.column(i).path for i in range(md.num_columns)]
    if leaves != list(layout.leaf_paths):
        raise MaterialPackFormatError(
            f"the Parquet columns are {leaves}; expected {list(layout.leaf_paths)} "
            "(unknown or reordered column)"
        )
    rows_of: list[int] = []
    total = 0
    per_row = _row_bound(limits, grid_points)
    for index in range(groups):
        group = md.row_group(index)
        rows, size = group.num_rows, group.total_byte_size
        is_section = index >= spectrum_groups
        if group.num_columns != len(
            layout.leaf_paths
        ):  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(
                f"row group {index} has {group.num_columns} column chunks; a pack has "
                f"{len(layout.leaf_paths)}"
            )
        if is_section:
            if rows != 1:  # pragma: no cover - needs a footer no writer makes; fuzzed
                raise MaterialPackFormatError(f"section row group {index} must have one row")
            check_limit(
                "max_section_bytes",
                size,
                limits.max_section_bytes + 4096,
                f"section row group {index} ({SECTIONS[index - spectrum_groups]!r})",
            )
            continue
        if rows < 1:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(f"row group {index} is empty")
        total += rows
        rows_of.append(rows)
        check_limit("max_rows", total, limits.max_rows, "the pack's number of spectra")
        check_limit(
            "max_value_bytes",
            total * grid_points * 4,
            limits.max_value_bytes,
            f"the decoded values ({total} spectra x {grid_points} points x 4 bytes)",
        )
        bound = rows * per_row + 65536
        if size > bound:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise PackLimitError(
                f"row group {index} ({rows} spectra) declares {size} uncompressed bytes; with "
                f"max_string_bytes {limits.max_string_bytes}, max_list_length "
                f"{limits.max_list_length} and {grid_points} grid points it could hold at most "
                f"{bound}: a string or list is over its limit (max_record_bytes bounds the "
                "decoded metadata of the whole pack)",
                limit="max_record_bytes",
                value=size,
                bound=bound,
            )
    return rows_of, total


def _check_schema(pf: pq.ParquetFile, layout: Layout) -> None:
    schema = pf.schema_arrow
    if schema.names != list(layout.file_names):
        unknown = sorted(set(schema.names) - set(layout.file_names))
        missing = sorted(set(layout.file_names) - set(schema.names))
        raise MaterialPackFormatError(
            f"the columns are not those of a pack: unknown {unknown}, missing {missing}; "
            f"expected, in order: {list(layout.file_names)}"
        )
    for field in schema:
        expected = layout.file_schema.field(field.name).type
        if field.type != expected:
            raise MaterialPackFormatError(
                f"column {field.name!r} has type {field.type}; expected {expected}"
            )


def _string_chunks(column: pa.ChunkedArray) -> Iterator[pa.Array]:
    """The dictionary arrays holding a string column's values (a list column's items)."""
    for chunk in column.chunks:
        yield chunk.flatten() if pa.types.is_list(chunk.type) else chunk


def _check_group_sizes(
    table: pa.Table, limits: PackLimits, used: list[int], layout: Layout
) -> None:
    """Exact size checks on a decoded row group; strings are still dictionaries."""
    for name, kind, _ in layout.record_columns:
        column = table.column(name)
        if pa.types.is_list(kind):
            for chunk in column.chunks:
                if len(chunk):
                    longest = int(pc.max(pc.list_value_length(chunk)).as_py())
                    check_limit(
                        "max_list_length", longest, limits.max_list_length, f"a list in {name!r}"
                    )
        leaf = kind.value_type if pa.types.is_list(kind) else kind
        if pa.types.is_string(leaf):
            for items in _string_chunks(column):
                if not pa.types.is_dictionary(items.type):  # pragma: no cover - read_dictionary
                    items = items.dictionary_encode()
                dictionary = items.dictionary
                if len(dictionary):
                    lengths = np.asarray(
                        pc.binary_length(dictionary).to_numpy(zero_copy_only=False), dtype=np.int64
                    )
                    check_limit(
                        "max_string_bytes",
                        int(lengths.max()),
                        limits.max_string_bytes,
                        f"a string in {name!r}",
                    )
                    indices = np.asarray(
                        pc.fill_null(items.indices, 0).to_numpy(zero_copy_only=False)
                    )
                    valid = np.asarray(items.is_valid().to_numpy(zero_copy_only=False))
                    used[0] += int(lengths[indices[valid]].sum())
        else:
            used[0] += 8 * (
                column.length()
                + sum(len(c.flatten()) for c in column.chunks if pa.types.is_list(c.type))
            )
        check_limit(
            "max_record_bytes", used[0], limits.max_record_bytes, "the decoded metadata columns"
        )


def _read_sections(
    pf: pq.ParquetFile, first_group: int, limits: PackLimits, layout: Layout
) -> dict[str, bytes]:
    sections: dict[str, bytes] = {}
    for offset, expected in enumerate(SECTIONS):
        table = pf.read_row_group(first_group + offset, use_threads=False)
        for name in layout.file_names:
            if name not in ("section_name", "section_data") and table.column(name).null_count != 1:
                raise MaterialPackFormatError(
                    f"section row group {first_group + offset} has a value in {name!r}"
                )
        label = table.column("section_name").to_pylist()[0]
        blob = table.column("section_data").to_pylist()[0]
        if label != expected or not isinstance(blob, bytes):
            raise MaterialPackFormatError(
                f"section row group {first_group + offset} is {label!r}; expected {expected!r}"
            )
        check_limit(
            "max_section_bytes", len(blob), limits.max_section_bytes, f"section {expected!r}"
        )
        sections[expected] = blob
    return sections


def _parse_section(name: str, blob: bytes) -> Any:
    try:
        value = json.loads(blob.decode("utf-8"))
        if canonical_json(value) != blob:  # pragma: no cover - the hash covers these bytes
            raise MaterialPackFormatError(f"section {name!r} is not canonical JSON")
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, MaterialPackFormatError):
            raise
        raise MaterialPackFormatError(f"section {name!r} is not valid JSON: {exc}") from exc
    return value


def _read_data(
    pf: pq.ParquetFile, rows_of: list[int], grid_points: int, limits: PackLimits, layout: Layout
) -> tuple[NDArray[np.float32], pa.Table]:
    total = sum(rows_of)
    values = np.empty((total, grid_points), dtype=np.float32)
    tables = []
    used = [0]
    row = 0
    for index, rows in enumerate(rows_of):
        group = pf.read_row_group(index, use_threads=False)
        if group.num_rows != rows:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(
                f"row group {index} has {group.num_rows} rows; expected {rows}"
            )
        for name in ("section_name", "section_data"):
            if (
                group.column(name).null_count != rows
            ):  # pragma: no cover - needs a footer no writer makes; fuzzed
                raise MaterialPackFormatError(f"row group {index} has a value in {name!r}")
        column = group.column("values").combine_chunks()
        if column.null_count or column.values.null_count:
            raise MaterialPackFormatError("values must be non-null list<float32> without nulls")
        offsets = np.asarray(column.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
        if not (np.diff(offsets) == grid_points).all():
            raise MaterialPackFormatError("values length differs from the grid")
        flat = column.flatten().to_numpy(zero_copy_only=False)
        block = flat.reshape(rows, grid_points)
        values[row : row + rows] = block
        record_table = group.select(list(layout.record_names))
        _check_group_sizes(record_table, limits, used, layout)
        flags = np.asarray(
            record_table.column("has_missing").combine_chunks().to_numpy(zero_copy_only=False),
            dtype=bool,
        )
        check_values(
            values[row : row + rows], flags, record_table.column("spectrum_id").to_pylist()
        )
        tables.append(record_table)
        row += rows
    if tables:
        table = pa.concat_tables(tables)
    else:
        table = pa.table(
            [pa.array([], t) for _, t, _ in layout.record_columns],
            names=list(layout.record_names),
        )
    return values, table


def upgrade_pack(
    table: pa.Table,
    values: NDArray[np.float32],
    footer: dict[str, Any],
    blobs: Mapping[str, bytes],
    grid: SpectralGrid,
    layout: Layout,
) -> tuple[pa.Table, dict[str, Any]]:
    """Read a pack of an older minor version as the current one.

    The recorded hash is first checked against the old encoding (the columns of that version).
    The new columns are then filled from what the old file holds: the tier from the geometry;
    the two resampling counts from the bin-mean share and the number of finite values; the
    scale ``"unknown"`` (the instrument type was not recorded), no instrument type, no
    ``simulated`` flag, no bandpass, and no point-value ranges (``point_ranges_recorded`` is
    False). The footer's version becomes the current one, so the upgraded pack has the
    current content hash, not the file's. Raises if the old hash does not match.
    """
    stored = footer["content_sha256"]
    core = {k: v for k, v in footer.items() if k != "content_sha256"}
    computed = content_sha256_of(
        grid, values, table, canonical_json(core), blobs, names=layout.record_names
    )
    if stored != computed:
        raise MaterialPackFormatError(
            "content checksum mismatch: the file was modified or corrupted"
        )
    n = table.num_rows
    finite = np.isfinite(values).sum(axis=1).astype(np.int64) if n else np.zeros(0, dtype=np.int64)
    ratio = np.asarray(table.column("step_ratio").to_numpy(), dtype=np.float64)
    bins = np.rint(ratio * finite).astype(np.int64)
    geometry = table.column("geometry").to_pylist()
    empty = pa.array([[] for _ in range(n)], pa.list_(pa.float64()))
    new: dict[str, pa.Array | pa.ChunkedArray] = {
        "reflectance_tier": pa.array([reflectance_tier(g) for g in geometry], pa.string()),
        "scale": pa.array(["unknown"] * n, pa.string()),
        "measurement_instrument_type": pa.nulls(n, pa.string()),
        "bin_mean_count": pa.array(bins, pa.int64()),
        "point_value_count": pa.array(finite - bins, pa.int64()),
        "bandpass_fwhm_nm": pa.nulls(n, pa.float64()),
        "point_value_low_nm": empty,
        "point_value_high_nm": empty,
        "simulated": pa.nulls(n, pa.bool_()),
        "point_ranges_recorded": pa.array([False] * n, pa.bool_()),
    }
    columns = [
        table.column(name) if name in table.column_names else new[name] for name in RECORD_NAMES
    ]
    upgraded = {**footer, "pack_format_version": PACK_FORMAT_VERSION}
    upgraded["content_sha256"] = "0" * 64  # replaced: the pack hashes its own new content
    return pa.table(columns, names=list(RECORD_NAMES)), upgraded


def _load_unchecked(
    cls: type[MaterialPack],
    path: str | os.PathLike[str],
    policy: LicencePolicy | None,
    limits: PackLimits,
) -> MaterialPack:
    _read_footer_length(path, limits)
    thrift_limit = min(limits.max_footer_bytes, 1_000_000)
    try:
        pf = pq.ParquetFile(
            path,
            thrift_string_size_limit=limits.max_footer_bytes,
            thrift_container_size_limit=thrift_limit,
            page_checksum_verification=True,
        )
    except pa.ArrowException as exc:
        raise MaterialPackFormatError(f"not a readable Parquet file: {exc}") from exc
    md = pf.metadata
    keys = md.metadata or {}
    raw = keys.get(PACK_FOOTER_KEY)
    if raw is None:
        raise MaterialPackFormatError("no 'orss_material_pack' footer")
    other = sorted(k.decode("utf-8", "replace") for k in keys if k != PACK_FOOTER_KEY)
    if other:
        raise MaterialPackFormatError(f"unknown footer key-value entries {other}")
    footer = _parse_footer(raw)
    layout = LAYOUTS[check_version(footer)]
    check_footer_keys(footer)
    grid = _grid_of(footer, limits)
    _check_schema(pf, layout)
    rows_of, _ = _chunk_checks(md, limits, grid.size, layout)
    pf = pq.ParquetFile(
        path,
        metadata=md,
        read_dictionary=list(layout.dictionary_paths),
        page_checksum_verification=True,
    )
    values, table = _read_data(pf, rows_of, grid.size, limits, layout)
    blobs = _read_sections(pf, len(rows_of), limits, layout)
    if layout.minor < READ_MINOR:
        table, footer = upgrade_pack(table, values, footer, blobs, grid, layout)
    check_columns(table)
    ids = table.column("spectrum_id").to_pylist()
    if any(a >= b for a, b in itertools.pairwise(ids)):
        raise MaterialPackFormatError("spectra must be sorted by id with no duplicates")
    stored = footer["content_sha256"]
    if not isinstance(stored, str):
        raise MaterialPackFormatError("content_sha256 must be a string")
    core = {k: v for k, v in footer.items() if k != "content_sha256"}
    if layout.minor < READ_MINOR:
        stored = None  # verified by upgrade_pack against the file's own encoding
    values.flags.writeable = False
    missing = np.asarray(
        table.column("has_missing").combine_chunks().to_numpy(zero_copy_only=False), dtype=bool
    )
    pack = object.__new__(cls)
    pack._assemble(
        grid,
        values,
        table,
        core,
        blobs,
        missing,
        Records(table),
        digest=stored,
    )
    check_new_fields(table, values)  # after the checksum: a change is reported as one
    sources = _parse_section("sources", blobs["sources"])
    exclusions = _parse_section("exclusions", blobs["exclusions"])
    if exclusions is None:
        raise MaterialPackFormatError("the pack has no exclusion report")
    ExclusionReport.from_dict(exclusions)
    verify_consistency(footer, sources, exclusions, table, policy)
    return pack


def load_pack(
    cls: type[MaterialPack],
    path: str | os.PathLike[str],
    policy: LicencePolicy | None,
    limits: PackLimits,
) -> MaterialPack:
    """Read a pack file; every failure is a :class:`~orss.errors.MaterialError` naming ``path``."""
    try:
        return _load_unchecked(cls, path, policy, limits)
    except MaterialPackFormatError as exc:
        exc.args = (f"{path}: {exc.args[0]}", *exc.args[1:])
        raise
    except (
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
        InvalidGridError,
        pa.ArrowException,
    ) as exc:
        raise MaterialPackFormatError(f"{path}: malformed pack: {exc!r}") from exc
    except OSError as exc:
        raise MaterialPackFormatError(f"{path}: not a readable Parquet file: {exc}") from exc
