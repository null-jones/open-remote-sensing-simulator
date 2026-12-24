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

from orss import _os
from orss._site import doc_url
from orss.core import SpectralGrid
from orss.errors import (
    InvalidGridError,
    MaterialPackFormatError,
    PackIntegrityError,
    PackLimitError,
    PackNotFoundError,
)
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
    LeafKind,
    check_footer_keys,
    check_version,
)
from orss.materials._pack_verify import (
    check_columns,
    check_new_fields,
    check_values,
    verify_consistency,
)
from orss.materials._parquet_footer import ChunkSize, read_row_group_sizes
from orss.materials._progress import ProgressCallback, report
from orss.materials.attributions import required_attributions
from orss.materials.licence import LicencePolicy
from orss.materials.report import ExclusionReport
from orss.materials.tiers import reflectance_tier

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack


def _read_footer(path: str | os.PathLike[str], limits: PackLimits) -> bytes:
    """The raw Thrift footer of the Parquet file, after the footer-size limit is checked."""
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
        check_limit(
            "max_footer_bytes", footer_length, limits.max_footer_bytes, "the Parquet footer"
        )
        handle.seek(size - 8 - footer_length)
        return handle.read(footer_length)


def strict_json(raw: bytes | str, what: str) -> Any:
    """Parse JSON, refusing a repeated object key anywhere (the last would win and a content
    hash over the parsed value would not notice) and ``NaN`` or ``Infinity``."""

    def refuse(token: str) -> Any:
        raise ValueError(f"{token} is not valid JSON")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise MaterialPackFormatError(
                    f"{what} has the key {key!r} more than once: a pack names each key once "
                    "(the last would win and the content hash would not show it)"
                )
            result[key] = value
        return result

    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return json.loads(text, parse_constant=refuse, object_pairs_hook=pairs)


def _parse_footer(raw: bytes) -> dict[str, Any]:
    footer = strict_json(raw, "the footer")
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


def _chunk_checks(
    md: Any, raw_footer: bytes, limits: PackLimits, grid_points: int, layout: Layout
) -> tuple[list[int], int]:
    """Check the footer against ``limits`` before any page is read; return the rows of each
    spectrum row group and the number of spectrum rows.

    Per column chunk the *decoded* size is known from the footer: ``num_values``, the number of
    slots the chunk decodes to, whatever its encoding (a run-length encoded page of 25 million
    zeros is a few bytes in the file). It is read with :mod:`orss.materials._parquet_footer`
    because pyarrow can abort the process when it builds the object for a corrupted column
    chunk. Checked here, for every spectrum row group of ``rows`` spectra:

    * a scalar column has ``rows`` slots, ``values`` has ``rows x grid points`` slots;
    * a list column has at most ``rows x max_list_length`` items (``max_list_length``);
    * a string column's uncompressed bytes are within ``max_string_bytes`` per slot;
    * the numeric slots of the record columns fit ``max_record_bytes`` at 8 bytes each;
    * a section row group has one slot per column and a ``section_data`` chunk of at most
      ``max_section_bytes`` (plus 4096 bytes of page overhead).

    What this cannot cover is a file whose pages disagree with its own footer: pyarrow refuses
    it when it reads that page, but it has read the page by then.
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
    sizes = read_row_group_sizes(raw_footer)
    if len(sizes) != groups:  # pragma: no cover - the two readers disagree on a corrupt footer
        raise MaterialPackFormatError(
            f"the footer lists {len(sizes)} row groups but the Parquet reader finds {groups}"
        )
    rows_of: list[int] = []
    total = 0
    declared_record_bytes = 0
    for index in range(groups):
        group = md.row_group(index)
        rows = group.num_rows
        size = sizes[index]
        if size.num_rows != rows or len(size.chunks) != len(layout.leaf_kinds):
            raise MaterialPackFormatError(  # pragma: no cover - fuzzed
                f"row group {index}: the footer declares {size.num_rows} rows and "
                f"{len(size.chunks)} column chunks; the Parquet reader finds {rows} rows"
            )
        if index >= spectrum_groups:
            _check_section_group(index, rows, size.chunks, spectrum_groups, limits, layout)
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
        for kind, chunk in zip(layout.leaf_kinds, size.chunks, strict=True):
            declared_record_bytes += _check_chunk(index, rows, kind, chunk, limits, grid_points)
            check_limit(
                "max_record_bytes",
                declared_record_bytes,
                limits.max_record_bytes,
                "the decoded metadata columns (from the footer)",
            )
    return rows_of, total


def _check_chunk(
    group: int, rows: int, kind: LeafKind, chunk: ChunkSize, limits: PackLimits, grid_points: int
) -> int:
    """Check one column chunk of a spectrum row group; return the bytes it adds to the decoded
    record columns that the footer already proves (numeric slots at 8 bytes)."""
    where = f"row group {group}, column {kind.column!r}"
    slots = chunk.num_values
    if kind.shape == "section":
        if slots != rows:
            raise MaterialPackFormatError(
                f"{where} holds {slots} values for {rows} spectra; a spectrum row has none here"
            )
        return 0
    if kind.shape == "scalar" and slots != rows:
        raise MaterialPackFormatError(f"{where} holds {slots} values for {rows} spectra")
    if kind.shape == "values" and slots != rows * grid_points:
        raise MaterialPackFormatError(
            f"values length differs from the grid: {where} holds {slots} items for {rows} "
            f"spectra, the grid has {grid_points} points ({rows * grid_points} expected)"
        )
    if kind.shape == "list":
        bound = rows * limits.max_list_length
        if slots < rows:
            raise MaterialPackFormatError(f"{where} holds {slots} slots for {rows} spectra")
        if slots > max(bound, rows):
            raise PackLimitError(
                f"{where} holds {slots} list items for {rows} spectra; with max_list_length "
                f"{limits.max_list_length} it can hold at most {bound} (pass a larger "
                "PackLimits to load if you trust this file)",
                limit="max_list_length",
                value=slots,
                bound=bound,
            )
    if kind.text:
        allowed = slots * (limits.max_string_bytes + 16) + 65_536
        if chunk.total_uncompressed_size > allowed:
            raise PackLimitError(
                f"{where} holds {chunk.total_uncompressed_size} uncompressed bytes of text for "
                f"{slots} strings; with max_string_bytes {limits.max_string_bytes} it can hold "
                f"at most {allowed}: a string is over its limit",
                limit="max_string_bytes",
                value=chunk.total_uncompressed_size,
                bound=allowed,
            )
        return 0
    return 0 if kind.shape == "values" else 8 * slots


def _check_section_group(
    index: int,
    rows: int,
    chunks: tuple[ChunkSize, ...],
    spectrum_groups: int,
    limits: PackLimits,
    layout: Layout,
) -> None:
    name = SECTIONS[index - spectrum_groups]
    if rows != 1:  # pragma: no cover - needs a footer no writer makes; fuzzed
        raise MaterialPackFormatError(f"section row group {index} must have one row")
    for kind, chunk in zip(layout.leaf_kinds, chunks, strict=True):
        if chunk.num_values != 1:  # pragma: no cover - needs a footer no writer makes; fuzzed
            raise MaterialPackFormatError(
                f"section row group {index}: column {kind.column!r} holds {chunk.num_values} "
                "slots; a section row has one"
            )
        if kind.column == "section_data":
            check_limit(
                "max_section_bytes",
                chunk.total_uncompressed_size,
                limits.max_section_bytes + 4096,
                f"section row group {index} ({name!r})",
            )


def _check_schema(pf: pq.ParquetFile, layout: Layout, declared: str) -> None:
    schema = pf.schema_arrow
    if schema.names != list(layout.file_names):
        unknown = sorted(set(schema.names) - set(layout.file_names))
        missing = sorted(set(layout.file_names) - set(schema.names))
        raise MaterialPackFormatError(
            f"the columns are not those of a pack of format {declared}: unknown {unknown}, "
            f"missing {missing}; a file has exactly the columns of the minor version it "
            f"declares, in order: {list(layout.file_names)} (section 6.3 of "
            f"{doc_url('science/physics/materials.md')})"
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
        value = strict_json(blob, f"section {name!r}")
        if canonical_json(value) != blob:
            raise MaterialPackFormatError(f"section {name!r} is not canonical JSON")
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, MaterialPackFormatError):
            raise
        raise MaterialPackFormatError(f"section {name!r} is not valid JSON: {exc}") from exc
    return value


def _read_data(
    pf: pq.ParquetFile,
    rows_of: list[int],
    grid_points: int,
    limits: PackLimits,
    layout: Layout,
    progress: ProgressCallback | None = None,
) -> tuple[NDArray[np.float32], pa.Table]:
    total = sum(rows_of)
    values = np.empty((total, grid_points), dtype=np.float32)
    tables = []
    used = [0]
    row = 0
    for index, rows in enumerate(rows_of):
        report(progress, "reading spectra", index, len(rows_of))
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
    report(progress, "reading spectra", len(rows_of), len(rows_of))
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
    False); from format 2.2.0, ``geometry_assumed`` is False (an older pack never assumed a
    geometry) and the footer's ``attributions`` are derived from the records and sources, as
    ``build_pack`` derives them (a pack of ``ANY_STATED`` may hold ECOSTRESS or SLUM spectra).
    The footer's version becomes the current one, so the upgraded pack has the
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
        "geometry_assumed": pa.array([False] * n, pa.bool_()),
    }
    columns = [
        table.column(name) if name in table.column_names else new[name] for name in RECORD_NAMES
    ]
    upgraded = {**footer, "pack_format_version": PACK_FORMAT_VERSION}
    rules = footer["class_rules"]
    # Which rule gave a class was never recorded: null, not a guessed count.
    upgraded["class_rule_matches"] = [None] * len(rules) if isinstance(rules, list) else []
    upgraded["content_sha256"] = "0" * 64  # replaced: the pack hashes its own new content
    try:
        upgraded["attributions"] = required_attributions(
            zip(
                table.column("collection_id").to_pylist(),
                [tuple(b) for b in table.column("license_basis").to_pylist()],
                strict=True,
            ),
            json.loads(blobs["sources"]),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise MaterialPackFormatError(
            f"sources[].footer does not have the OpenSpecLib footer shape: {exc!r}"
        ) from exc
    return pa.table(columns, names=list(RECORD_NAMES)), upgraded


def _load_unchecked(
    cls: type[MaterialPack],
    path: str | os.PathLike[str],
    policy: LicencePolicy | None,
    limits: PackLimits,
    expected_sha256: str | None,
    progress: ProgressCallback | None,
) -> MaterialPack:
    report(progress, "reading the footer", 0, 1)
    raw_footer = _read_footer(path, limits)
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
    declared: str = footer["pack_format_version"]
    check_footer_keys(footer, layout.minor)
    if expected_sha256 is not None and footer["content_sha256"] != expected_sha256:
        raise PackIntegrityError(
            f"the file records content_sha256 {footer['content_sha256']!r}, not the "
            f"expected_sha256 {expected_sha256!r}: this is not the pack you expected "
            "(for a file of an older format version the file's own recorded hash is compared)",
            expected=expected_sha256,
            found=str(footer["content_sha256"]),
        )
    grid = _grid_of(footer, limits)
    _check_schema(pf, layout, declared)
    rows_of, _ = _chunk_checks(md, raw_footer, limits, grid.size, layout)
    del raw_footer
    pf = pq.ParquetFile(
        path,
        metadata=md,
        read_dictionary=list(layout.dictionary_paths),
        page_checksum_verification=True,
    )
    values, table = _read_data(pf, rows_of, grid.size, limits, layout, progress)
    blobs = _read_sections(pf, len(rows_of), limits, layout)
    report(progress, "verifying", 0, 1)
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
        file_format_version=declared,
    )
    check_new_fields(table, values)  # after the checksum: a change is reported as one
    sources = _parse_section("sources", blobs["sources"])
    exclusions = _parse_section("exclusions", blobs["exclusions"])
    if exclusions is None:
        raise MaterialPackFormatError("the pack has no exclusion report")
    ExclusionReport.from_dict(exclusions)
    verify_consistency(footer, sources, exclusions, table, policy)
    report(progress, "verifying", 1, 1)
    return pack


def load_pack(
    cls: type[MaterialPack],
    path: str | os.PathLike[str],
    policy: LicencePolicy | None,
    limits: PackLimits,
    expected_sha256: str | None = None,
    progress: ProgressCallback | None = None,
) -> MaterialPack:
    """Read a pack file; every failure is a :class:`~orss.errors.MaterialError` naming ``path``."""
    try:
        return _load_unchecked(cls, path, policy, limits, expected_sha256, progress)
    except PackIntegrityError as exc:
        exc.args = (f"{path}: {exc.args[0]}", *exc.args[1:])
        raise
    except MaterialPackFormatError as exc:
        exc.args = (f"{path}: {exc.args[0]}", *exc.args[1:])
        raise
    except FileNotFoundError as exc:
        raise PackNotFoundError(
            f"no pack file at {_os.shown(path)}: {exc.strerror or exc}"
        ) from exc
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
