"""Sentinel-2 band images: JPEG 2000 through Pillow (OpenJPEG), with the stretch undone.

Sentinel-2 L1C bands hold 15 bits. Pillow decodes a file of 9 to 16 bits into 16-bit pixels by
shifting every value up by ``16 - depth`` bits, so a 15-bit file comes out doubled. The depth is
read from the file's own codestream header (the SIZ marker) and the shift is undone, which is
exact. A decoded value with low bits set would mean that Pillow no longer stretches, and is
refused.

Digital numbers to reflectance: ``rho = (DN + offset) / quantification``, both from the
product's metadata; DN 0 is no data.

Reference: ISO/IEC 15444-1 (JPEG 2000), annex A.5.1 (SIZ: ``Ssiz`` = depth - 1 in the low seven
bits, the high bit for signed); Sentinel-2 Product Specification Document (the offsets of
processing baseline 04.00).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Jpeg2KImagePlugin

#: the largest side of a Sentinel-2 band, pixels (a 10 m band of a tile)
MAX_SIDE = 10980
#: how much of a file is searched for the codestream header
_HEADER_BYTES = 1 << 16
_NO_DATA_DN = 0


class Jp2Error(ValueError):
    """A file that is not a single-band unsigned JPEG 2000 of a readable size."""


class SealedImageError(PermissionError):
    """A sealed image was asked for (the Utrecht picture, until the synthetic one is committed)."""


#: names of the files that nobody may open before WP-2.16c is committed
SEALED_NAME = "T31UFT_"


@dataclass(frozen=True)
class Header:
    """What the codestream says of its pixels."""

    width: int
    height: int
    depth: int


def read_header(path: Path) -> Header:
    """Size and bit depth from the SIZ marker of a JPEG 2000 file (``.jp2`` or bare codestream).

    Raises:
        Jp2Error: no SIZ marker, more than one component, or signed pixels.
    """
    with path.open("rb") as handle:
        head = handle.read(_HEADER_BYTES)
    start = head.find(b"\xff\x4f\xff\x51")  # SOC, SIZ
    if start < 0 or len(head) < start + 45:
        raise Jp2Error(f"{path.name}: no JPEG 2000 codestream header")
    # Lsiz, Rsiz, then Xsiz, Ysiz, XOsiz, YOsiz, tile sizes and origins, Csiz, Ssiz
    fields = struct.unpack_from(">HH8IHB", head, start + 4)
    xsiz, ysiz, xo, yo = fields[2:6]
    components, ssiz = fields[10], fields[11]
    if components != 1:
        raise Jp2Error(f"{path.name}: {components} components; a Sentinel-2 band has one")
    if ssiz & 0x80:
        raise Jp2Error(f"{path.name}: signed pixels are not a Sentinel-2 band")
    return Header(width=xsiz - xo, height=ysiz - yo, depth=(ssiz & 0x7F) + 1)


def _decode(path: Path) -> NDArray[np.uint16]:
    """The digital numbers of a band as stored in the file (no seal; used to cut crops)."""
    header = read_header(path)
    if not (0 < header.width <= MAX_SIDE and 0 < header.height <= MAX_SIDE):
        raise Jp2Error(
            f"{path.name}: {header.width}x{header.height} pixels; at most {MAX_SIDE} a side"
        )
    if header.depth > 16:
        raise Jp2Error(f"{path.name}: {header.depth} bits; at most 16")
    # Opened by its class, not by Image.open, whose pixel limit is below a 10 m band. The size
    # was checked above.
    with Jpeg2KImagePlugin.Jpeg2KImageFile(path) as image:
        pixels = np.asarray(image)
    if pixels.shape != (header.height, header.width):
        raise Jp2Error(f"{path.name}: decoded {pixels.shape}, header says otherwise")
    if header.depth <= 8:
        return pixels.astype(np.uint16)
    shift = 16 - header.depth
    values = pixels.astype(np.uint16, copy=False)
    if shift and bool((values & ((1 << shift) - 1)).any()):
        raise Jp2Error(
            f"{path.name}: a {header.depth}-bit file decoded with its low {shift} bit(s) set: "
            "Pillow no longer stretches such files, so the reader must be changed"
        )
    return (values >> shift).astype(np.uint16, copy=False)


def read_digital_numbers(path: Path) -> NDArray[np.uint16]:
    """The digital numbers of a band.

    Raises:
        SealedImageError: a band of the Utrecht picture.
        Jp2Error: a file that is not a band.
    """
    if path.name.startswith(SEALED_NAME):
        raise SealedImageError(
            f"{path.name} is sealed until the synthetic Utrecht image is committed (WP-2.16c)"
        )
    return _decode(path)


def to_reflectance(
    digital_numbers: NDArray[np.integer], *, offset: float, quantification: float
) -> NDArray[np.float64]:
    """Top-of-atmosphere reflectance (fraction) of digital numbers; DN 0 is NaN.

    Equation: ``rho = (DN + offset) / quantification``. ``offset`` is the band's
    ``RADIO_ADD_OFFSET`` (-1000 since processing baseline 04.00) and ``quantification`` the
    ``QUANTIFICATION_VALUE``, both from ``MTD_MSIL1C.xml``.
    """
    if not quantification > 0:
        raise ValueError(f"quantification must be positive, got {quantification!r}")
    dn = np.asarray(digital_numbers)
    result = (dn.astype(np.float64) + offset) / quantification
    result[dn == _NO_DATA_DN] = np.nan
    return result
