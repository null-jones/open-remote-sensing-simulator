"""WP-1.3j item 4: the Thrift compact-protocol reader of the Parquet footer, on bytes written by
hand from the Thrift compact specification (not produced by the reader's own code).

Encoding used below: a field header byte is ``delta << 4 | type`` (types: 1 true, 2 false, 3 byte,
4 i16, 5 i32, 6 i64, 7 double, 8 binary, 9 list, 10 set, 11 map, 12 struct); integers are
zigzag varints; a list header is ``size << 4 | element type`` (size 15 means a varint follows); a
struct ends with 0x00.
"""

from __future__ import annotations

import pytest

from orss.errors import MaterialPackFormatError
from orss.materials._parquet_footer import read_row_group_sizes

STOP = b"\x00"


def zz(n: int) -> bytes:
    """zigzag varint of ``n`` (small non-negative n only: 2n < 128)."""
    assert 0 <= n < 64
    return bytes([n << 1])


def chunk(num_values: int, size: int) -> bytes:
    """ColumnChunk{3: ColumnMetaData{5: num_values, 6: total_uncompressed_size}}, both i64."""
    meta = b"\x56" + zz(num_values) + b"\x16" + zz(size)  # field 5 type i64, then field 6 type i64
    # ColumnMetaData starts at field id 5: the first header carries delta 5 from 0.
    return b"\x3c" + meta + STOP + STOP  # field 3 (struct) of the chunk, delta 3


def row_group(rows: int, chunks: list[bytes]) -> bytes:
    body = b"\x19" + bytes([len(chunks) << 4 | 12]) + b"".join(chunks)  # field 1: list<struct>
    return body + b"\x26" + zz(rows) + STOP  # field 3 (i64), delta 2 from field 1


def footer(groups: list[bytes], extras: bytes = b"") -> bytes:
    # FileMetaData: field 4 (list<struct>) of row groups, delta 4 from 0; ``extras`` are fields
    # 5, 6, ... that follow it.
    return b"\x49" + bytes([len(groups) << 4 | 12]) + b"".join(groups) + extras + STOP


def test_hand_written_footer_is_read() -> None:
    """Item 4: two row groups with 3 and 2 column chunks give their rows, values and sizes."""
    data = footer(
        [row_group(5, [chunk(5, 7), chunk(10, 40), chunk(0, 0)]), row_group(2, [chunk(2, 9)])]
    )
    groups = read_row_group_sizes(data)
    assert [g.num_rows for g in groups] == [5, 2]
    assert [(c.num_values, c.total_uncompressed_size) for c in groups[0].chunks] == [
        (5, 7),
        (10, 40),
        (0, 0),
    ]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "ends inside"),
        (b"\x49", "ends inside"),
        (b"\x05" + b"\x80" * 12, "over-long integer"),  # delta 0: an id as a varint, never ends
        (b"\x1d", "unknown field type"),  # field type 13 does not exist
        (b"\x1c" * 40 + STOP * 40, "nested too deeply"),
        (b"\x49\xfc\xff\xff\xff\x0f", "more items than bytes"),  # list of 4 billion structs
        (b"\x1b\xff\xff\xff\xff\x0f", "more items than bytes"),  # map of 4 billion entries
        (STOP, "no row groups"),
        (b"\x19\x0c" + STOP, "no row groups"),  # field 1 is a list, field 4 absent
        (footer([b"\x00"]), "no column chunks"),
        (footer([row_group(1, [b"\x00"])]), "no readable metadata"),
        (footer([row_group(1, [b"\x3c" + STOP + STOP])]), "a number of values"),
    ],
)
def test_malformed_footers_are_refused_with_the_packages_error(data: bytes, message: str) -> None:
    """Item 4: a footer that ends early, nests too deeply, announces more items than it has
    bytes, has an unknown type, lacks row groups, chunk metadata or sizes raises
    MaterialPackFormatError naming the problem (never another exception, never a crash)."""
    with pytest.raises(MaterialPackFormatError, match=message):
        read_row_group_sizes(data)


def test_every_wire_type_is_skipped_correctly() -> None:
    """Item 4: fields the reader does not use (bool, byte, i16, i32, double, binary, set, map, a
    list of bools) are read past, so the row groups are still found and the stop byte is reached."""
    extras = (
        b"\x11"  # field 5: bool true
        + b"\x12"  # field 6: bool false
        + b"\x13\x05"  # field 7: byte
        + b"\x14"
        + zz(3)  # field 8: i16
        + b"\x15"
        + zz(9)  # field 9: i32
        + b"\x17"
        + b"\x00" * 8  # field 10: double
        + b"\x18\x02ab"  # field 11: binary of 2 bytes
        + b"\x1a"
        + bytes([2 << 4 | 5])
        + zz(1)
        + zz(2)  # field 12: set of 2 i32
        + b"\x1b\x02"
        + bytes([8 << 4 | 5])
        + b"\x01a"
        + zz(4)
        + b"\x01b"
        + zz(5)  # 13: map
        + b"\x1b\x00"  # field 14: an empty map
        + b"\x19"
        + bytes([2 << 4 | 1])
        + b"\x01\x02"  # field 15: list of 2 bools
    )
    groups = read_row_group_sizes(footer([row_group(3, [chunk(3, 4)])], extras))
    assert [g.num_rows for g in groups] == [3]
    assert groups[0].chunks[0].num_values == 3
