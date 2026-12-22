"""The parts of TIFF 6.0 and BigTIFF that an elevation file needs, read defensively.

The image file directories are walked first, with every count and offset checked against the
file, so that loops and absurd sizes are refused before anything parses the tags. Tags are
then read by ``tifffile``. Strips and tiles are decompressed here to bytes, never past the
size they declare: deflate by :mod:`zlib`; LZW by Pillow's libtiff, which is only ever shown
8-bit samples without a predictor (given the real sample type it cannot read float64 and
returns wrong values for big-endian compressed data). Byte order and the predictors (TIFF
6.0 section 14; Adobe TIFF Technical Note 3 for floating point) are undone with NumPy.
"""

from __future__ import annotations

import io
import struct
import zlib
from typing import Any, BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss.errors import ElevationFileError, ElevationLimitError

NONE, LZW, DEFLATE, ADOBE_DEFLATE = 1, 5, 32946, 8

_MAX_DIRECTORIES = 64
_MAX_ENTRIES = 512
#: all the tag values of the first image together: tags may overlap, so a small file can
#: declare far more than it holds (2**20 offsets and counts of 8 bytes are 16 MiB)
_MAX_TAG_BYTES = 32 * 2**20
#: bytes per value of each field type (TIFF 6.0 section 2; 16-18 are BigTIFF's)
_TYPE_BYTES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
_TYPE_BYTES |= {13: 4, 16: 8, 17: 8, 18: 8}
_NEW_SUBFILE_TYPE = 254
_MASK_BIT = 4


def check_directories(handle: BinaryIO, size: int) -> None:
    """Walk every image file directory, reading only the directories themselves.

    Args:
        handle: the open file.
        size: its length, bytes.

    Raises:
        ElevationFileError: not a TIFF, offsets outside the file, a loop, repeated tags, or
            an internal mask (which the reader would ignore).
        ElevationLimitError: too many directories or tags, or a tag too large.
    """

    def take(offset: int, count: int) -> bytes:
        if offset < 0 or offset + count > size:
            raise ElevationFileError("file", f"points outside itself (byte {offset} of {size})")
        handle.seek(offset)
        data = handle.read(count)
        if len(data) != count:
            raise ElevationFileError("file", "is shorter than its own directory says")
        return data

    head = take(0, 8)
    order = {b"II": "<", b"MM": ">"}.get(head[:2])
    magic = struct.unpack(order + "H", head[2:4])[0] if order else 0
    if order is None or magic not in (42, 43):
        raise ElevationFileError("file", "is not a TIFF file")
    big = magic == 43
    if big:
        if struct.unpack(order + "HH", head[4:8]) != (8, 0):
            raise ElevationFileError("file", "is a BigTIFF with a bad header")
        offset = struct.unpack(order + "Q", take(8, 8))[0]
    else:
        offset = struct.unpack(order + "I", head[4:8])[0]
    count_code, word, entry_bytes = ("Q", "Q", 20) if big else ("H", "I", 12)
    word_bytes = struct.calcsize(word)
    seen: set[int] = set()
    while offset:
        if offset in seen:
            raise ElevationFileError("file", "has image directories that form a loop")
        if len(seen) == _MAX_DIRECTORIES:
            raise ElevationLimitError("file", f"has more than {_MAX_DIRECTORIES} images")
        first = not seen
        seen.add(offset)
        width = struct.calcsize(count_code)
        entries = struct.unpack(order + count_code, take(offset, width))[0]
        if entries > _MAX_ENTRIES:
            raise ElevationLimitError("file", f"has a directory of {entries} tags")
        table = take(offset + width, entries * entry_bytes + word_bytes)
        tags: set[int] = set()
        total = 0
        for start in range(0, entries * entry_bytes, entry_bytes):
            tag, kind = struct.unpack_from(order + "HH", table, start)
            count = struct.unpack_from(order + word, table, start + 4)[0]
            value = table[start + 4 + word_bytes : start + entry_bytes]
            if tag in tags:
                raise ElevationFileError(f"tag {tag}", "appears twice")
            tags.add(tag)
            if tag == _NEW_SUBFILE_TYPE and kind in (3, 4):
                flags = struct.unpack_from(order + ("H" if kind == 3 else "I"), value)[0]
                if flags & _MASK_BIT:
                    raise ElevationFileError(
                        "file",
                        "holds a transparency mask, which is not read: rewrite it with a "
                        "nodata value instead",
                    )
            if not first:
                continue
            if kind not in _TYPE_BYTES:
                raise ElevationFileError(f"tag {tag}", f"has the unknown type {kind}")
            length = _TYPE_BYTES[kind] * count
            total += length
            if total > _MAX_TAG_BYTES:
                raise ElevationLimitError(
                    f"tag {tag}", f"declares {length} bytes, bringing the tags to {total}"
                )
            if length > word_bytes and struct.unpack(order + word, value)[0] + length > size:
                raise ElevationFileError(f"tag {tag}", "points outside the file")
        offset = struct.unpack_from(order + word, table, entries * entry_bytes)[0]
    if not seen:
        raise ElevationFileError("file", "has no image")


def decompress(data: bytes, compression: int, rows: int, row_bytes: int) -> bytes:
    """Exactly ``rows * row_bytes`` bytes of one strip or tile.

    Raises:
        ElevationFileError: the data are damaged, or do not come to that size.
    """
    expected = rows * row_bytes
    if compression == NONE:
        out = data
    elif compression in (DEFLATE, ADOBE_DEFLATE):
        stream = zlib.decompressobj()
        try:
            out = stream.decompress(data, expected + 1)
        except zlib.error as exc:
            raise ElevationFileError("file", f"has damaged deflate data: {exc}") from exc
        if len(out) == expected and not stream.eof:
            raise ElevationFileError("file", "has a deflate stream that does not end")
    else:
        out = _lzw(data, rows, row_bytes)
    if len(out) != expected:
        raise ElevationFileError(
            "file", f"has a strip or tile that does not come to its declared {expected} bytes"
        )
    return out


def _lzw(data: bytes, rows: int, row_bytes: int) -> bytes:
    """LZW through libtiff: the data are wrapped as a one-strip 8-bit greyscale TIFF."""
    tags = (
        (256, 4, row_bytes),  # ImageWidth
        (257, 4, rows),  # ImageLength
        (258, 3, 8),  # BitsPerSample
        (259, 3, LZW),  # Compression
        (262, 3, 1),  # PhotometricInterpretation
        (273, 4, 8 + 2 + 9 * 12 + 4),  # StripOffsets: straight after this directory
        (277, 3, 1),  # SamplesPerPixel
        (278, 4, rows),  # RowsPerStrip
        (279, 4, len(data)),  # StripByteCounts
    )
    parts = [b"II", struct.pack("<HIH", 42, 8, len(tags))]
    for tag, kind, value in tags:
        packed = struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)
        parts.append(struct.pack("<HHI", tag, kind, 1) + packed)
    parts += [struct.pack("<I", 0), data]
    try:
        with Image.open(io.BytesIO(b"".join(parts)), formats=["TIFF"]) as image:
            return image.tobytes()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ElevationFileError("file", f"has damaged LZW data: {exc}") from exc


def samples(
    raw: bytes,
    rows: int,
    width: int,
    dtype: np.dtype[Any],
    order: Literal["<", ">"],
    predictor: int,
) -> NDArray[np.generic]:
    """The ``(rows, width)`` samples of a decompressed strip or tile, in native byte order.

    Args:
        raw: ``rows * width * dtype.itemsize`` bytes.
        rows: rows in the block.
        width: samples in a row of the block.
        dtype: the sample type, native byte order.
        order: the file's byte order, ``"<"`` or ``">"``.
        predictor: 1 none, 2 horizontal differencing of whole samples, 3 floating point
            (bytes of each row regrouped most significant first, then differenced).
    """
    size = dtype.itemsize
    if predictor == 3:
        differences = np.frombuffer(raw, np.uint8).reshape(rows, width * size)
        planes = np.cumsum(differences, axis=1, dtype=np.uint8).reshape(rows, size, width)
        joined = np.ascontiguousarray(planes.transpose(0, 2, 1))
        return joined.view(dtype.newbyteorder(">")).reshape(rows, width).astype(dtype)
    if predictor == 2:
        word = np.dtype(f"u{size}")
        steps = np.frombuffer(raw, word.newbyteorder(order)).reshape(rows, width)
        return np.cumsum(steps, axis=1, dtype=word).view(dtype)
    return np.frombuffer(raw, dtype.newbyteorder(order)).reshape(rows, width).astype(dtype)
