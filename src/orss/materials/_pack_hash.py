"""The content hash of a pack (docs/science/physics/materials.md section 6.4)."""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.materials._pack_schema import HASH_DOMAIN, RECORD_COLUMNS, RECORD_NAMES, SECTIONS, SLICE


def canonical_json(data: object) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _part(digest: Any, label: str, length: int, chunks: Iterable[Any]) -> None:
    """Hash one framed part: ``u32le len(label) | label | u64le length | payload``."""
    name = label.encode("utf-8")
    digest.update(struct.pack("<I", len(name)) + name + struct.pack("<Q", length))
    written = 0
    for chunk in chunks:
        digest.update(chunk)
        written += memoryview(chunk).nbytes
    if written != length:  # pragma: no cover - an internal invariant
        raise AssertionError(f"hash part {label!r}: wrote {written} bytes, declared {length}")


def _arrays(column: pa.ChunkedArray | pa.Array) -> list[pa.Array]:
    return list(column.chunks) if isinstance(column, pa.ChunkedArray) else [column]


def _plain_strings(arrays: Sequence[pa.Array]) -> Iterator[pa.Array]:
    """The string arrays in pieces of at most ``SLICE`` values, dictionaries decoded and
    nulls replaced by empty strings."""
    for array in arrays:
        for start in range(0, len(array), SLICE):
            piece = array.slice(start, SLICE)
            if pa.types.is_dictionary(piece.type):
                piece = piece.dictionary_decode()
            if piece.null_count:
                piece = pc.fill_null(piece, "")
            yield piece


def _string_offsets(piece: pa.Array) -> NDArray[np.int32]:
    if len(piece) == 0:
        return np.zeros(1, dtype=np.int32)
    return np.frombuffer(
        piece.buffers()[1], dtype=np.int32, count=len(piece) + 1, offset=piece.offset * 4
    )


def _hash_strings(digest: Any, label: str, arrays: Sequence[pa.Array]) -> None:
    lengths = [np.diff(_string_offsets(piece)).astype("<i8") for piece in _plain_strings(arrays)]
    flat = np.concatenate(lengths) if lengths else np.zeros(0, dtype="<i8")
    _part(digest, f"{label}.lengths", flat.nbytes, [flat.tobytes()])

    def data() -> Iterator[memoryview]:
        for piece in _plain_strings(arrays):
            offsets = _string_offsets(piece)
            buffer = piece.buffers()[2]
            if buffer is not None and offsets[-1] > offsets[0]:
                yield memoryview(buffer)[int(offsets[0]) : int(offsets[-1])]

    _part(digest, f"{label}.bytes", int(flat.sum()), data())


def _hash_numbers(digest: Any, label: str, arrays: Sequence[pa.Array], dtype: str) -> None:
    pieces = []
    for array in arrays:
        if pa.types.is_boolean(array.type):
            pieces.append(np.asarray(array.to_numpy(zero_copy_only=False), dtype=np.uint8))
        else:
            pieces.append(np.asarray(array.to_numpy(zero_copy_only=False), dtype=dtype))
    flat = np.concatenate(pieces) if pieces else np.zeros(0, dtype=dtype)
    _part(digest, label, flat.nbytes, [np.ascontiguousarray(flat).tobytes()])


def _hash_column(
    digest: Any, label: str, column: pa.ChunkedArray | pa.Array, *, nullable: bool = False
) -> None:
    """Hash one column's logical content, independent of Parquet encoding and chunking.

    A column that may be null (``nullable``) has a ``.valid`` part (one byte per row, 1 for a
    value) and its nulls count as 0 or the empty string in the other parts."""
    arrays = _arrays(column)
    kind = column.type
    if pa.types.is_list(kind):
        lengths = [
            np.asarray(pc.list_value_length(array).to_numpy(zero_copy_only=False), dtype="<i8")
            for array in arrays
        ]
        flat = np.concatenate(lengths) if lengths else np.zeros(0, dtype="<i8")
        _part(digest, f"{label}.row_lengths", flat.nbytes, [flat.tobytes()])
        _hash_column(
            digest,
            f"{label}.item",
            pa.chunked_array([a.flatten() for a in arrays], kind.value_type),
        )
        return
    if nullable:
        valid = [
            np.asarray(array.is_valid().to_numpy(zero_copy_only=False), dtype=np.uint8)
            for array in arrays
        ]
        _part(digest, f"{label}.valid", sum(v.size for v in valid), [v.tobytes() for v in valid])
    if pa.types.is_string(kind) or pa.types.is_dictionary(kind):
        _hash_strings(digest, label, arrays)
    elif pa.types.is_float64(kind):
        _hash_numbers(
            digest, label, [pc.fill_null(a, 0.0) if a.null_count else a for a in arrays], "<f8"
        )
    elif pa.types.is_int64(kind):
        _hash_numbers(digest, label, arrays, "<i8")
    elif pa.types.is_boolean(kind):
        _hash_numbers(
            digest, label, [pc.fill_null(a, False) if a.null_count else a for a in arrays], "<u1"
        )
    else:  # pragma: no cover - the schema has no other type
        raise AssertionError(f"cannot hash a column of type {kind}")


def content_sha256_of(
    grid: SpectralGrid,
    values: NDArray[np.float32],
    columns: pa.Table,
    footer: bytes,
    sections: Mapping[str, bytes],
    names: Sequence[str] = RECORD_NAMES,
) -> str:
    """SHA-256 of the pack's content (``docs/science/physics/materials.md`` section 6.4).

    The digest covers, as framed parts: a domain string; the canonical JSON of the footer
    without ``content_sha256``; the canonical JSON of each section; the grid (float64 little
    endian); every record column in file order, as logical content (strings as int64 lengths
    then UTF-8 bytes, numbers little endian, lists as row lengths then the flattened items,
    a validity part where a column has nulls); and the values (float32 little endian, C order).
    ``names`` are the record columns hashed, in file order: all of them for the current format,
    those of format 2.0 to check a file of that version.
    """
    digest = hashlib.sha256()
    _part(digest, "domain", len(HASH_DOMAIN), [HASH_DOMAIN])
    _part(digest, "footer", len(footer), [footer])
    for name in SECTIONS:
        _part(digest, name, len(sections[name]), [sections[name]])
    wavelength = np.ascontiguousarray(grid.wavelength_nm, dtype="<f8")
    _part(digest, "grid", wavelength.nbytes, [wavelength.tobytes()])
    nullable_of = {name: nullable for name, _, nullable in RECORD_COLUMNS}
    for name in names:
        _hash_column(digest, name, columns.column(name), nullable=nullable_of[name])
    block = np.ascontiguousarray(values, dtype="<f4").reshape(-1)
    # The buffer itself, not .tobytes(): no copy of a possibly very large array.
    _part(digest, "values", block.nbytes, [block.view(np.uint8)])
    return digest.hexdigest()
