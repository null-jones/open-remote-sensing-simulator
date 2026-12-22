"""Write GeoTIFF files byte by byte, for tests of the reader.

Nothing here uses a TIFF library: the structure follows TIFF Revision 6.0 (Adobe, 1992:
section 2 the file and its directory, section 13 LZW, section 14 horizontal differencing,
section 15 tiles), Adobe TIFF Technical Note 3 (floating-point predictor), the BigTIFF
header, and the GeoTIFF tags of OGC 19-008r4. Written for clarity, not speed.
"""

from __future__ import annotations

import itertools
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

SHORT, LONG, DOUBLE, ASCII, LONG8 = 3, 4, 12, 2, 16
_CODES = {SHORT: "H", LONG: "I", DOUBLE: "d", LONG8: "Q"}


def lzw(data: bytes) -> bytes:
    """TIFF 6.0 section 13: codes packed most significant bit first, 9 to 12 bits, the width
    growing one code early, ClearCode (256) first and EndOfInformation (257) last."""
    bits, held, width = bytearray(), 0, 9
    buffer = 0

    def put(code: int) -> None:
        nonlocal buffer, held
        buffer = (buffer << width) | code
        held += width
        while held >= 8:
            held -= 8
            bits.append((buffer >> held) & 0xFF)
        buffer &= (1 << held) - 1

    def fresh() -> dict[bytes, int]:
        return {bytes([i]): i for i in range(256)}

    table, free = fresh(), 258
    put(256)
    prefix = b""
    for value in data:
        longer = prefix + bytes([value])
        if longer in table:
            prefix = longer
            continue
        put(table[prefix])
        table[longer] = free
        free += 1
        prefix = bytes([value])
        if free == 4094:
            put(256)
            table, free, width = fresh(), 258, 9
        elif free == 1 << width:
            width += 1
    if prefix:
        put(table[prefix])
        free += 1
        if free == 1 << width and width < 12:
            width += 1
    put(257)
    if held:
        bits.append((buffer << (8 - held)) & 0xFF)
    return bytes(bits)


def encode_block(block: np.ndarray, order: str, predictor: int, compression: int) -> bytes:
    """The bytes of one strip or tile."""
    size = block.dtype.itemsize
    stored = block.astype(block.dtype.newbyteorder(order))
    if predictor == 1 or compression == 1:  # the tag means nothing on uncompressed data
        raw = stored.tobytes()
    elif predictor == 2:
        # section 14: differences of whole samples, taken as integers of the same width
        rows = []
        for row in block.view(f"u{size}").tolist():
            steps = [row[0]] + [(b - a) % (1 << 8 * size) for a, b in itertools.pairwise(row)]
            rows.append(np.array(steps, dtype=f"{order}u{size}").tobytes())
        raw = b"".join(rows)
    else:
        # technical note 3: the row's bytes regrouped, most significant first whatever the
        # file's byte order, then differenced byte by byte
        rows = []
        for row in block:
            big = row.astype(block.dtype.newbyteorder(">")).tobytes()
            planes = [big[i] for plane in range(size) for i in range(plane, len(big), size)]
            rows.append(bytes([planes[0]] + [(b - a) % 256 for a, b in itertools.pairwise(planes)]))
        raw = b"".join(rows)
    if compression == 1:
        return raw
    return lzw(raw) if compression == 5 else zlib.compress(raw)


@dataclass
class GeoTiff:
    """What to write. ``values`` is the image; row 0 is the north edge."""

    values: np.ndarray
    order: str = "<"
    big: bool = False
    compression: int = 1
    predictor: int = 1
    tile: tuple[int, int] | None = None  # (rows, columns)
    rows_per_strip: int | None = None
    scale: tuple[float, float] = (0.001, 0.001)
    origin: tuple[float, float] = (10.0, 50.0)  # model coordinates of raster point (0, 0)
    raster_type: int | None = 1
    model: int = 2
    crs: int = 4326
    keys: dict[int, int | str] = field(default_factory=dict)
    nodata: str | None = None
    overviews: int = 0
    tags: dict[int, tuple[int, object] | None] = field(default_factory=dict)  # override, drop
    absent_blocks: tuple[int, ...] = ()

    def blocks(self, values: np.ndarray) -> list[np.ndarray]:
        height, width = values.shape
        if self.tile is None:
            step = self.rows_per_strip or height
            return [values[top : top + step] for top in range(0, height, step)]
        rows, cols = self.tile
        out = []
        for top in range(0, height, rows):
            for left in range(0, width, cols):
                part = values[top : top + rows, left : left + cols]
                full = np.full((rows, cols), 7, dtype=values.dtype)  # padding: any value
                full[: part.shape[0], : part.shape[1]] = part
                out.append(full)
        return out

    def _geo_tags(self) -> dict[int, tuple[int, object]]:
        keys: dict[int, int | str] = {1024: self.model}
        if self.raster_type is not None:
            keys[1025] = self.raster_type
        keys[2048 if self.model == 2 else 3072] = self.crs
        keys |= self.keys
        directory = [1, 1, 0, len(keys)]
        text = ""
        for key in sorted(keys):
            value = keys[key]
            if isinstance(value, str):
                directory += [key, 34737, len(value) + 1, len(text)]
                text += value + "|"
            else:
                directory += [key, 0, 1, value]
        out: dict[int, tuple[int, object]] = {
            33550: (DOUBLE, [self.scale[0], self.scale[1], 0.0]),
            33922: (DOUBLE, [0.0, 0.0, 0.0, self.origin[0], self.origin[1], 0.0]),
            34735: (SHORT, directory),
        }
        if text:
            out[34737] = (ASCII, text)
        if self.nodata is not None:
            out[42113] = (ASCII, self.nodata)
        return out

    def bytes(self) -> bytes:
        order = self.order
        word = "Q" if self.big else "I"
        inline = struct.calcsize(word)
        mark = b"II" if order == "<" else b"MM"
        if self.big:
            out = bytearray(mark + struct.pack(order + "HHHQ", 43, 8, 0, 0))
        else:
            out = bytearray(mark + struct.pack(order + "HI", 42, 0))
        link = 8 if self.big else 4  # where the offset of the next directory goes
        images = [self.values]
        for _ in range(self.overviews):
            images.append(images[-1][::2, ::2])
        kind = {"i": 2, "f": 3, "u": 1}[self.values.dtype.kind]
        for number, values in enumerate(images):
            offsets, counts = [], []
            for index, block in enumerate(self.blocks(values)):
                data = encode_block(block, order, self.predictor, self.compression)
                if number == 0 and index in self.absent_blocks:
                    offsets.append(0)
                    counts.append(0)
                    continue
                offsets.append(len(out))
                counts.append(len(data))
                out += data + b"\0" * (len(data) % 2)
            place = LONG8 if self.big else LONG
            tags: dict[int, tuple[int, object]] = {
                256: (LONG, [values.shape[1]]),
                257: (LONG, [values.shape[0]]),
                258: (SHORT, [values.dtype.itemsize * 8]),
                259: (SHORT, [self.compression]),
                262: (SHORT, [1]),
                277: (SHORT, [1]),
                317: (SHORT, [self.predictor]),
                339: (SHORT, [kind]),
            }
            if self.tile is None:
                tags[273] = (place, offsets)
                tags[278] = (LONG, [self.rows_per_strip or values.shape[0]])
                tags[279] = (place, counts)
            else:
                tags |= {322: (LONG, [self.tile[1]]), 323: (LONG, [self.tile[0]])}
                tags |= {324: (place, offsets), 325: (place, counts)}
            if number == 0:
                tags |= self._geo_tags()
                for code, value in self.tags.items():
                    if value is None:
                        tags.pop(code, None)
                    else:
                        tags[code] = value
            else:
                tags[254] = (LONG, [1])
            entries = []
            for code in sorted(tags):
                type_, value = tags[code]
                if type_ == ASCII:
                    assert isinstance(value, str)
                    payload = value.encode() + b"\0"
                    count = len(payload)
                else:
                    assert isinstance(value, list)
                    payload = struct.pack(f"{order}{len(value)}{_CODES[type_]}", *value)
                    count = len(value)
                if len(payload) > inline:
                    where = len(out)
                    out += payload + b"\0" * (len(payload) % 2)
                    payload = struct.pack(order + word, where)
                entry = struct.pack(order + "HH" + word, code, type_, count)
                entries.append(entry + payload.ljust(inline, b"\0"))
            struct.pack_into(order + word, out, link, len(out))
            out += struct.pack(order + ("Q" if self.big else "H"), len(entries))
            out += b"".join(entries)
            link = len(out)
            out += struct.pack(order + word, 0)
        return bytes(out)
