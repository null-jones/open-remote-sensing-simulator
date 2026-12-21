"""The sizes of the column chunks of a Parquet file, read from the raw footer.

``pyarrow`` can abort the whole process when the metadata object of a single column chunk is
built from a corrupted footer (found by fuzzing, pyarrow 26), so the loader cannot ask it for
the number of values in a column chunk. The footer is a Thrift compact-protocol structure; this
module reads the three fields the loader needs (per row group and column chunk: the number of
values and the uncompressed size) with a small reader that has no native code to crash in, a
depth bound and a bound on the number of items (one per footer byte at most).

``num_values`` of a column chunk is the number of decoded slots: for a list column, the number of
list items (an empty or null list counts one). It is what decides how much memory decoding the
chunk takes, whatever the encoding: a dictionary or run-length encoded page of 25 million zeros is
a few bytes on disk and 100 MB decoded, which is why the compressed size of a row group, which
Parquet records, cannot stand in for it.

Thrift field numbers are those of ``parquet.thrift`` (``FileMetaData.row_groups`` = 4,
``RowGroup.columns`` = 1 and ``num_rows`` = 3, ``ColumnChunk.meta_data`` = 3,
``ColumnMetaData.num_values`` = 5 and ``total_uncompressed_size`` = 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

from orss.errors import MaterialPackFormatError

__all__ = ["ChunkSize", "RowGroupSizes", "read_row_group_sizes"]

_MAX_DEPTH: Final = 12
_STOP: Final = 0
_TYPE_BOOL_TRUE: Final = 1
_TYPE_BOOL_FALSE: Final = 2
_TYPE_BYTE: Final = 3
_TYPE_I16, _TYPE_I32, _TYPE_I64 = 4, 5, 6
_TYPE_DOUBLE: Final = 7
_TYPE_BINARY: Final = 8
_TYPE_LIST, _TYPE_SET, _TYPE_MAP, _TYPE_STRUCT = 9, 10, 11, 12


@dataclass(frozen=True, slots=True)
class ChunkSize:
    """One column chunk: decoded slots and uncompressed bytes, as the footer declares them."""

    num_values: int
    total_uncompressed_size: int


@dataclass(frozen=True, slots=True)
class RowGroupSizes:
    """One row group: its rows and its column chunks in file order."""

    num_rows: int
    chunks: tuple[ChunkSize, ...]


class _Reader:
    __slots__ = ("budget", "data", "pos")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.budget = len(data) + 8  # every item takes at least one byte

    def _take(self, count: int) -> bytes:
        end = self.pos + count
        if count < 0 or end > len(self.data):
            raise MaterialPackFormatError("the Parquet footer ends inside a field")
        chunk = self.data[self.pos : end]
        self.pos = end
        return chunk

    def _spend(self) -> None:
        self.budget -= 1
        if self.budget < 0:
            raise MaterialPackFormatError("the Parquet footer holds more items than bytes")

    def varint(self) -> int:
        result = 0
        for shift in range(0, 70, 7):
            byte = self._take(1)[0]
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return result
        raise MaterialPackFormatError("the Parquet footer holds an over-long integer")

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def value(self, kind: int, depth: int) -> Any:
        self._spend()
        if kind == _TYPE_BOOL_TRUE:
            return True
        if kind == _TYPE_BOOL_FALSE:
            return False
        if kind == _TYPE_BYTE:
            return int.from_bytes(self._take(1), "little", signed=True)
        if kind in (_TYPE_I16, _TYPE_I32, _TYPE_I64):
            return self.zigzag()
        if kind == _TYPE_DOUBLE:
            return self._take(8)
        if kind == _TYPE_BINARY:
            return self._take(self.varint())
        if kind in (_TYPE_LIST, _TYPE_SET):
            return self._list(depth)
        if kind == _TYPE_MAP:
            return self._map(depth)
        if kind == _TYPE_STRUCT:
            return self.struct(depth)
        raise MaterialPackFormatError(f"the Parquet footer holds an unknown field type {kind}")

    def _list(self, depth: int) -> list[Any]:
        header = self._take(1)[0]
        size, kind = header >> 4, header & 0x0F
        if size == 0x0F:
            size = self.varint()
        if size > self.budget:
            raise MaterialPackFormatError("the Parquet footer holds more items than bytes")
        if kind in (_TYPE_BOOL_TRUE, _TYPE_BOOL_FALSE):  # a bool element is one byte
            return [self._take(1)[0] == _TYPE_BOOL_TRUE for _ in range(size)]
        return [self.value(kind, depth + 1) for _ in range(size)]

    def _map(self, depth: int) -> dict[Any, Any]:
        size = self.varint()
        if size == 0:
            return {}
        if size > self.budget:
            raise MaterialPackFormatError("the Parquet footer holds more items than bytes")
        types = self._take(1)[0]
        key_kind, value_kind = types >> 4, types & 0x0F
        result: dict[Any, Any] = {}
        for _ in range(size):
            key = self.value(key_kind, depth + 1)
            result[key if isinstance(key, int | bytes) else repr(key)] = self.value(
                value_kind, depth + 1
            )
        return result

    def struct(self, depth: int) -> dict[int, Any]:
        if depth > _MAX_DEPTH:
            raise MaterialPackFormatError("the Parquet footer is nested too deeply")
        fields: dict[int, Any] = {}
        previous = 0
        while True:
            header = self._take(1)[0]
            if header == _STOP:
                return fields
            kind, delta = header & 0x0F, header >> 4
            previous = previous + delta if delta else self.zigzag()
            fields[previous] = self.value(kind, depth + 1)


def _integer(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MaterialPackFormatError(f"the Parquet footer has {what} {value!r}")
    return value


def read_row_group_sizes(footer: bytes) -> tuple[RowGroupSizes, ...]:
    """The row groups of a Parquet footer (the Thrift bytes between the data and the 8-byte
    tail), each with its rows and the sizes of its column chunks.

    Raises:
        MaterialPackFormatError: the footer does not parse, or has no metadata for a column chunk.
    """
    root = _Reader(footer).struct(0)
    groups = root.get(4)
    if not isinstance(groups, list):
        raise MaterialPackFormatError("the Parquet footer has no row groups list")
    result = []
    for position, group in enumerate(groups):
        if not isinstance(group, dict) or not isinstance(group.get(1), list):
            raise MaterialPackFormatError(f"row group {position} has no column chunks")
        chunks = []
        for index, chunk in enumerate(group[1]):
            meta = chunk.get(3) if isinstance(chunk, dict) else None
            if not isinstance(meta, dict):
                raise MaterialPackFormatError(
                    f"row group {position}, column chunk {index} has no readable metadata "
                    "(encrypted?)"
                )
            chunks.append(
                ChunkSize(
                    _integer(meta.get(5), "a number of values"),
                    _integer(meta.get(6), "an uncompressed size"),
                )
            )
        result.append(RowGroupSizes(_integer(group.get(3), "a number of rows"), tuple(chunks)))
    return tuple(result)
