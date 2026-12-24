"""Read the part of a GeoTIFF elevation file that a scene needs into an :class:`ElevationGrid`.

The file is a local, single-band GeoTIFF or BigTIFF (cloud-optimised included), with int16,
float32 or float64 samples, uncompressed, LZW or deflate, in strips or tiles. Coordinates are
geographic (WGS 84, NAD83 or ETRS89) or UTM on those datums, and elevations are in metres.
Only the full-resolution image is read, and of it only the strips or tiles that cross the
crop; the file is also read once from end to end to take its SHA-256.

References: TIFF Revision 6.0 (Adobe, 1992); OGC GeoTIFF Standard 1.1 (OGC 19-008r4).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import tifffile
from numpy.typing import NDArray

from orss._fsutil import open_untrusted
from orss.errors import (
    ElevationFileError,
    ElevationHashError,
    ElevationLimitError,
    InvalidGeoValueError,
    OrssError,
)
from orss.geo import _tiff
from orss.geo._values import FloatArray, scalar
from orss.geo.frames import from_utm, utm_projection

MIN_ELEVATION_M = -12_000.0
MAX_ELEVATION_M = 10_000.0
"""Elevations outside this range are refused: usually a nodata value the file does not name."""

_GEOGRAPHIC = {
    4326: "WGS 84",
    4269: "NAD83",
    4258: "ETRS89",
    4759: "NAD83(NSRS2007)",
    6318: "NAD83(2011)",
}
#: projected EPSG code of zone 0, first and last zone, southern, datum
_UTM_CODES = (
    (32600, 1, 60, False, "WGS 84"),
    (32700, 1, 60, True, "WGS 84"),
    (26900, 1, 23, False, "NAD83"),
    (6329, 1, 19, False, "NAD83(2011)"),
    (6269, 59, 60, False, "NAD83(2011)"),
    (25800, 28, 38, False, "ETRS89"),
)
_VERTICAL_DATUMS = {3855: "EGM2008", 5103: "NAVD88", 5703: "NAVD88", 5773: "EGM96"}
#: vertical CRS codes (EPSG) that are not heights in metres
_REFUSED_VERTICAL = {
    5702: "is in feet",
    6358: "is a depth in feet",
    6360: "is in feet",
    8228: "is in feet",
    8050: "is in feet",
    8051: "is a depth in feet",
    8052: "is in feet",
    8053: "is a depth in feet",
    5715: "is a depth, positive downwards",
    6357: "is a depth, positive downwards",
}
_ELLIPSOIDAL_CODES = {4979, *range(5001, 5100)}
_UNDECLARED_NODATA = -9999.0
"""The commonest nodata value: refused when neither the file nor the caller declares it."""

_METRE = 9001
_DATUM_TEXT = re.compile(r"[A-Za-z0-9 ._-]{1,32}")
_DEGREE = 9102
_METRE_NAMES = {"m", "metre", "metres", "meter", "meters"}
#: the most GDAL metadata (tag 42112) read: it holds a few short items
MAX_METADATA_CHARS = 64 * 1024
_ROLE = re.compile(r"""\brole\s*=\s*(["'])(scale|offset|unittype)\1""")
#: datums known by name, after the words "height" and "geoid" and any suffix are taken off
_DATUM_NAMES = {
    "navd88": "NAVD88",
    "navd 88": "NAVD88",
    "north american vertical datum of 1988": "NAVD88",
    "egm2008": "EGM2008",
    "egm 2008": "EGM2008",
    "egm96": "EGM96",
    "egm 96": "EGM96",
}
#: the only tags whose values are read; others could send the parser anywhere in the file
_TAGS = {254, 256, 257, 258, 259, 266, 273, 274, 277, 278, 279, 317, 322, 323, 324, 325, 339}
_TAGS |= {33550, 33922, 34264, 34735, 34737, 42112, 42113}  # GeoTIFF and GDAL
_DTYPES = {(16, 2): np.int16, (32, 3): np.float32, (64, 3): np.float64}


class _Quiet(logging.Filter):
    """Drops what tifffile logs while this module reads: damage is reported as an error."""

    def __init__(self) -> None:
        super().__init__()
        self.reading = threading.local()

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(self.reading, "active", False)


_QUIET = _Quiet()
logging.getLogger("tifffile").addFilter(_QUIET)


@dataclass(frozen=True)
class ElevationLimits:
    """The most a read may involve. All are checked before any sample is decoded.

    Attributes:
        max_file_bytes: size of the file.
        max_block_bytes: decoded size of one strip or tile.
        max_grid_bytes: size of the elevation array returned.
        max_blocks: strips or tiles in the file.
        max_decoded_bytes: strips or tiles the crop touches times their decoded size, which
            bounds the work of decoding.
    """

    max_file_bytes: int = 4 * 2**30
    max_block_bytes: int = 64 * 2**20
    max_grid_bytes: int = 2**30
    max_blocks: int = 2**20
    max_decoded_bytes: int = 4 * 2**30


@dataclass(frozen=True)
class GeographicBox:
    """A box of latitude and longitude; ``west_deg > east_deg`` crosses the date line.

    Raises:
        InvalidGeoValueError: a bound outside its range, or ``south_deg >= north_deg``.
    """

    west_deg: float
    south_deg: float
    east_deg: float
    north_deg: float

    def __post_init__(self) -> None:
        for name, limit in (
            ("west_deg", 180.0),
            ("south_deg", 90.0),
            ("east_deg", 180.0),
            ("north_deg", 90.0),
        ):
            object.__setattr__(self, name, scalar(name, getattr(self, name), -limit, limit))
        if not self.south_deg < self.north_deg:
            raise InvalidGeoValueError("north_deg", "must be greater than south_deg")


@dataclass(frozen=True)
class GridCrs:
    """The horizontal coordinates of a grid.

    Attributes:
        epsg: the file's EPSG code.
        datum: ``"WGS 84"``, ``"NAD83"``, ``"ETRS89"`` or a NAD83 realisation; all are used
            as WGS 84.
        zone: UTM zone, or ``None`` for geographic coordinates.
        south: whether a UTM grid has the southern false northing.
    """

    epsg: int
    datum: str
    zone: int | None = None
    south: bool = False


@dataclass(frozen=True)
class ElevationGrid:
    """Elevation samples on a regular grid; sample ``(row, col)`` is a point.

    ``x = x_first + col * x_step`` and ``y = y_first - row * y_step``, so row 0 is the
    northernmost. ``x`` and ``y`` are longitude and latitude in degrees for a geographic
    grid, UTM easting and northing in metres otherwise.

    Attributes:
        elevation_m: ``(rows, cols)``, read-only, float32 (float64 if the file is), NaN
            where the file has no value.
        x_first: x of column 0.
        y_first: y of row 0.
        x_step: spacing of the columns, > 0.
        y_step: spacing of the rows, > 0.
        crs: the horizontal coordinates.
        registration: what the file declares: ``"point"`` (values at its tie points) or
            ``"area"`` (values at cell centres). Already applied to ``x_first``, ``y_first``.
        vertical_datum: as the file names it, else as stated by the caller, else ``None``.
        vertical_datum_from_file: whether ``vertical_datum`` came from the file.
        sha256: of the whole file, hex.
        window: ``(row, col)`` of sample ``(0, 0)`` in the file's image.
        nodata: the value that was read as missing, or ``None``.
        nodata_from_file: whether ``nodata`` came from the file.
    """

    elevation_m: NDArray[np.floating[Any]]
    x_first: float
    y_first: float
    x_step: float
    y_step: float
    crs: GridCrs
    registration: Literal["point", "area"]
    vertical_datum: str | None
    vertical_datum_from_file: bool
    sha256: str
    window: tuple[int, int]
    nodata: float | None = None
    nodata_from_file: bool = False

    @property
    def x(self) -> FloatArray:
        """x of every column."""
        return self.x_first + self.x_step * np.arange(self.elevation_m.shape[1])

    @property
    def y(self) -> FloatArray:
        """y of every row."""
        return self.y_first - self.y_step * np.arange(self.elevation_m.shape[0])

    def latitude_longitude(self) -> tuple[FloatArray, FloatArray]:
        """``(latitude_deg, longitude_deg)`` of every sample, each ``(rows, cols)``."""
        x, y = np.meshgrid(self.x, self.y)
        if self.crs.zone is None:
            return y, np.mod(x + 180.0, 360.0) - 180.0
        return from_utm(x, y, zone=self.crs.zone, south=self.crs.south)


def vertical_of(path: Path) -> tuple[bool, str | None]:
    """Whether the GeoTIFF at ``path`` names its unit (metres) and which vertical datum it
    names, from its header alone; no sample is read.

    Raises:
        As :func:`read_elevation` of the header.
    """
    limits = ElevationLimits()
    handle, size = open_untrusted(Path(path), "elevation file")
    with handle:
        _tiff.check_directories(handle, size)
        unit_named, datum, firm = _Image.read(handle, size, limits).vertical()
    if datum is not None and not firm and not _DATUM_TEXT.fullmatch(datum):
        datum = None
    return unit_named, datum


def elevation_shape(path: Path) -> tuple[int, int, float, float, bool]:
    """``(rows, cols, x_step, y_step, geographic)`` of the GeoTIFF at ``path``, from its header
    alone; no sample is read. The steps are degrees where ``geographic``, else metres.

    Raises:
        As :func:`read_elevation` of the header.
    """
    handle, size = open_untrusted(Path(path), "elevation file")
    with handle:
        _tiff.check_directories(handle, size)
        image = _Image.read(handle, size, ElevationLimits())
    return image.height, image.width, image.x_step, image.y_step, image.crs.zone is None


def read_elevation(
    path: Path,
    *,
    crop: GeographicBox | None = None,
    require_cover: bool = True,
    expected_sha256: str | None = None,
    elevation_unit: Literal["m"] | None = None,
    vertical_datum: str | None = None,
    nodata: float | None = None,
    allow_minus_9999: bool = False,
    limits: ElevationLimits | None = None,
) -> ElevationGrid:
    """The samples of ``path`` that cover ``crop``, with one beyond it on each side.

    Args:
        path: a local GeoTIFF; a symlink is refused.
        crop: the area needed, or ``None`` for the whole image.
        require_cover: refuse a file that does not reach all of ``crop``; if false, return
            the part it has.
        expected_sha256: the file's SHA-256 in hex, to be checked before it is parsed.
        elevation_unit: ``"m"``, required when the file does not name its unit and only if
            the elevations are in metres; feet are not supported, convert first. USGS 3DEP
            is metres (NAVD88) and Copernicus GLO-30 metres (EGM2008).
        vertical_datum: what the elevations are measured from, for a file that does not say:
            ``"NAVD88"`` for USGS 3DEP, ``"EGM2008"`` for Copernicus GLO-30.
        nodata: the value that marks missing samples, for a file that does not declare one;
            a value other than the file's own is refused.
        allow_minus_9999: -9999 is a real height or depth here. Otherwise a sample of exactly
            -9999 that is not the declared nodata is refused.
        limits: the most the read may involve.

    Returns:
        The grid. Missing samples (NaN, the file's nodata value, absent tiles) are NaN.

    Raises:
        ElevationFileError: a file that is damaged or not of a supported kind.
        ElevationLimitError: a size beyond ``limits``.
        ElevationHashError: the hash does not match.
        ProductNotFoundError, ProductAccessError, UnsafePathError: the path cannot be read.
    """
    limits = limits or ElevationLimits()
    if nodata is not None and (isinstance(nodata, bool) or not isinstance(nodata, int | float)):
        raise InvalidGeoValueError("nodata", f"must be a number, got {nodata!r}")
    handle, size = open_untrusted(Path(path), "elevation file")
    with handle:
        before = _state(handle)
        if size > limits.max_file_bytes:
            limit = limits.max_file_bytes
            raise ElevationLimitError("file", f"is {size} bytes; the limit is {limit}")
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected_sha256 is not None and expected_sha256.lower() != digest:
            raise ElevationHashError("sha256", f"does not match the file's, {digest}")
        _tiff.check_directories(handle, size)
        image = _Image.read(handle, size, limits)
        unit_named, datum_named, firm = image.vertical()
        # free text: the caller's word wins, and what cannot be written down is not taken
        if not firm and datum_named is not None:
            usable = vertical_datum is None and _DATUM_TEXT.fullmatch(datum_named)
            datum_named = datum_named if usable else None
        if not unit_named and elevation_unit is None:
            raise ElevationFileError(
                "unit", _unit_advice(datum_named), reason="unit_unnamed", value=datum_named
            )
        if elevation_unit not in (None, "m"):
            raise InvalidGeoValueError("unit", f'must be "m", got {elevation_unit!r}')
        given = None if vertical_datum is None else _known_datum(vertical_datum) or vertical_datum
        if datum_named and given is not None and given != datum_named:
            raise ElevationFileError(
                "vertical_datum",
                f"is {vertical_datum!r} but the file says {datum_named!r}",
                reason="datum_mismatch",
            )
        nodata_from_file = image.nodata is not None
        if nodata is not None:
            if image.nodata is not None and not image.same_value(image.nodata, float(nodata)):
                raise ElevationFileError(
                    "nodata",
                    f"is {nodata!r} but the file declares {image.nodata!r}",
                    reason="nodata_mismatch",
                )
            image.nodata = float(nodata)
        rows, cols = image.window(crop, require_cover)
        grid = image.decode(rows, cols, limits, allow_minus_9999)
        if _state(handle) != before:
            raise ElevationFileError("file", "changed while it was read", reason="changed")
    grid.setflags(write=False)
    off = image.offset
    return ElevationGrid(
        elevation_m=grid,
        x_first=image.x0 + (cols[0] + off) * image.x_step,
        y_first=image.y0 - (rows[0] + off) * image.y_step,
        x_step=image.x_step,
        y_step=image.y_step,
        crs=image.crs,
        registration="point" if off == 0.0 else "area",
        vertical_datum=datum_named or vertical_datum,
        vertical_datum_from_file=datum_named is not None,
        sha256=digest,
        window=(rows[0], cols[0]),
        nodata=image.nodata,
        nodata_from_file=nodata_from_file,
    )


@dataclass
class _Image:
    """The first image of a checked file: its layout, georeferencing and tags."""

    handle: BinaryIO
    order: Literal["<", ">"]
    height: int
    width: int
    dtype: np.dtype[Any]
    compression: int
    predictor: int
    block_rows: int
    block_cols: int
    tiled: bool
    offsets: tuple[int, ...]
    counts: tuple[int, ...]
    keys: dict[int, int | str]
    metadata: str
    nodata: float | None
    crs: GridCrs
    offset: float
    x0: float
    y0: float
    x_step: float
    y_step: float

    @classmethod
    def read(cls, handle: BinaryIO, size: int, limits: ElevationLimits) -> _Image:
        _QUIET.reading.active = True
        try:
            handle.seek(0)
            with tifffile.TiffFile(handle, name="elevation.tif") as tiff:
                order = tiff.byteorder
                page = tiff.pages.first
                tags = {t.code: t.value for t in page.tags.values() if t.code in _TAGS}
            return cls._from_tags(handle, size, limits, order, tags)
        except OrssError:
            raise
        except Exception as exc:  # a damaged file can make a parser raise anything
            raise ElevationFileError("file", f"cannot be parsed: {type(exc).__name__}") from exc
        finally:
            _QUIET.reading.active = False

    @classmethod
    def _from_tags(
        cls,
        handle: BinaryIO,
        size: int,
        limits: ElevationLimits,
        order: Literal["<", ">"],
        tags: dict[int, Any],
    ) -> _Image:
        def numbers(code: int, name: str, default: int | None = None) -> tuple[Any, ...]:
            if code not in tags:
                if default is None:
                    raise ElevationFileError(name, f"(tag {code}) is missing")
                return (default,)
            value = tags[code]
            return tuple(np.atleast_1d(np.asarray(value)).tolist())

        def whole(code: int, name: str, default: int | None = None) -> int:
            values = numbers(code, name, default)
            if len(values) != 1 or not isinstance(values[0], int) or values[0] < 0:
                raise ElevationFileError(name, f"must be one whole number, got {values[:4]}")
            return int(values[0])

        height, width = whole(257, "ImageLength"), whole(256, "ImageWidth")
        if not (0 < height < 2**31 and 0 < width < 2**31):
            raise ElevationFileError("ImageWidth", f"gives an image of {width} by {height}")
        if whole(277, "SamplesPerPixel", 1) != 1:
            raise ElevationFileError("SamplesPerPixel", "must be 1: one band of elevations")
        if whole(254, "NewSubfileType", 0) & 1:
            raise ElevationFileError("NewSubfileType", "says the first image is an overview")
        for code, name in ((266, "FillOrder"), (274, "Orientation")):
            if whole(code, name, 1) != 1:
                raise ElevationFileError(name, "must be 1")
        kind = (whole(258, "BitsPerSample"), whole(339, "SampleFormat", 1))
        if kind not in _DTYPES:
            raise ElevationFileError("BitsPerSample", "must be int16, float32 or float64")
        dtype = np.dtype(_DTYPES[kind])
        compression = whole(259, "Compression", 1)
        if compression not in (_tiff.NONE, _tiff.LZW, _tiff.DEFLATE, _tiff.ADOBE_DEFLATE):
            raise ElevationFileError(
                "Compression", f"{compression} is not supported; use deflate or LZW"
            )
        # libtiff and others ignore the tag on uncompressed data, and writers leave it there
        predictor = 1 if compression == _tiff.NONE else whole(317, "Predictor", 1)
        if predictor not in (1, 2, 3) or (predictor == 3 and dtype.kind != "f"):
            raise ElevationFileError("Predictor", f"{predictor} does not apply to {dtype}")
        tiled = 322 in tags
        if tiled:
            block_cols, block_rows = whole(322, "TileWidth"), whole(323, "TileLength")
            offsets, counts = numbers(324, "TileOffsets"), numbers(325, "TileByteCounts")
        else:
            block_cols = width
            block_rows = min(whole(278, "RowsPerStrip", 2**32 - 1), height)
            offsets, counts = numbers(273, "StripOffsets"), numbers(279, "StripByteCounts")
        if block_rows < 1 or block_cols < 1:
            raise ElevationFileError("TileWidth", "or the strip length is zero")
        block_bytes = block_rows * block_cols * dtype.itemsize
        if block_bytes > limits.max_block_bytes:
            raise ElevationLimitError(
                "TileWidth",
                f"or the strip length makes blocks of {block_bytes} bytes; the limit is "
                f"{limits.max_block_bytes}: rewrite the file in tiles",
            )
        blocks = math.ceil(height / block_rows) * math.ceil(width / block_cols)
        if blocks > limits.max_blocks:
            raise ElevationLimitError("file", f"has {blocks} strips or tiles")
        if len(offsets) != blocks or len(counts) != blocks:
            raise ElevationFileError("file", f"should list {blocks} strips or tiles")

        keys = _geo_keys(tags)
        crs = _crs(keys)
        raster_type = keys.get(1025, 1)
        if raster_type not in (1, 2):
            raise ElevationFileError("GTRasterTypeGeoKey", f"{raster_type} is unknown")
        offset = 0.0 if raster_type == 2 else 0.5
        x0, y0, x_step, y_step = _transform(tags)
        _check_extent(crs, x0, y0, x_step, y_step, width, height)
        nodata = None
        if 42113 in tags:
            text = str(tags[42113]).strip("\x00 ")
            try:
                nodata = float(text)
            except ValueError as exc:
                raise ElevationFileError(
                    "GDAL_NODATA", f"is not a number: {_shown(text)!r}"
                ) from exc
        return cls(
            handle,
            order,
            height,
            width,
            dtype,
            compression,
            predictor,
            block_rows,
            block_cols,
            tiled,
            tuple(int(v) for v in offsets),
            tuple(int(v) for v in counts),
            keys,
            str(tags.get(42112, "")),
            nodata,
            crs,
            offset,
            x0,
            y0,
            x_step,
            y_step,
        )

    def vertical(self) -> tuple[bool, str | None, bool]:
        """Whether the file names its unit (metres), the vertical datum it names, and whether
        that name is firm (a code or a datum known by name) or only free text."""
        unit_named = False
        for role, text in _gdal_items(self.metadata):
            text = text.strip()
            if role == "unittype":
                if text.lower() not in _METRE_NAMES:
                    raise ElevationFileError("GDAL_METADATA", f"gives the unit {_shown(text)!r}")
                unit_named = True
            elif _number(text) != (1.0 if role == "scale" else 0.0):
                raise ElevationFileError(
                    "GDAL_METADATA", f"gives a value {role}, which is not applied"
                )
        units = self.keys.get(4099)
        if units is not None:
            if units != _METRE:
                raise ElevationFileError("VerticalUnitsGeoKey", f"{units} is not metres")
            unit_named = True
        code = self.keys.get(4096)
        citation = str(self.keys.get(4097, "")).strip() or None
        if isinstance(code, int) and code in _REFUSED_VERTICAL:
            raise ElevationFileError("VerticalGeoKey", f"EPSG:{code} {_REFUSED_VERTICAL[code]}")
        if code in _ELLIPSOIDAL_CODES:
            raise ElevationFileError(
                "VerticalGeoKey", f"EPSG:{code}: ellipsoidal heights are not supported"
            )
        if isinstance(code, int) and code not in (0, 32767):
            return unit_named, _VERTICAL_DATUMS.get(code, f"EPSG:{code}"), True
        if citation is not None:
            if re.search(r"ftus|feet|foot|\(ft", citation, re.IGNORECASE):
                shown = _shown(citation)
                raise ElevationFileError("VerticalCitationGeoKey", f"{shown!r} is in feet")
            if (known := _known_datum(citation)) is not None:
                return unit_named, known, True
        return unit_named, citation, False

    def window(
        self, crop: GeographicBox | None, require_cover: bool
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Half-open row and column ranges of the samples to read."""
        if crop is None:
            return (0, self.height), (0, self.width)
        west, east = crop.west_deg, crop.east_deg
        if east < west:
            east += 360.0
        if self.crs.zone is None:
            middle = self.x0 + 0.5 * self.width * self.x_step
            turn = 360.0 * round((middle - 0.5 * (west + east)) / 360.0)
            x_low, x_high = west + turn, east + turn
            y_low, y_high = crop.south_deg, crop.north_deg
        else:
            # the edges of the box curve on the grid: project points along all four
            lon = np.linspace(west, east, 65)
            lat = np.linspace(crop.south_deg, crop.north_deg, 65)
            edge_lat = np.concatenate(
                [np.full(65, crop.south_deg), np.full(65, crop.north_deg), lat, lat]
            )
            edge_lon = np.concatenate([lon, lon, np.full(65, west), np.full(65, east)])
            edge_lon = np.mod(edge_lon + 180.0, 360.0) - 180.0
            projection = utm_projection(self.crs.zone, south=self.crs.south)
            x, y = projection.forward(edge_lat, edge_lon)
            x_low, x_high, y_low, y_high = x.min(), x.max(), y.min(), y.max()
        slack = 1e-6  # of a cell: a bound on a sample does not need the next one
        cols = self._range(
            (x_low - self.x0) / self.x_step - self.offset + slack,
            (x_high - self.x0) / self.x_step - self.offset - slack,
            self.width,
            require_cover,
        )
        rows = self._range(
            (self.y0 - y_high) / self.y_step - self.offset + slack,
            (self.y0 - y_low) / self.y_step - self.offset - slack,
            self.height,
            require_cover,
        )
        return rows, cols

    def coverage(self) -> str:
        """Where the file's samples lie, in degrees."""
        x = self.x0 + self.x_step * (self.offset + np.array([0, self.width - 1]))
        y = self.y0 - self.y_step * (self.offset + np.array([0, self.height - 1]))
        if self.crs.zone is None:
            longitude, latitude = np.mod(x + 180.0, 360.0) - 180.0, y
            about = ""
        else:
            latitude, longitude = from_utm(
                *np.meshgrid(x, y), zone=self.crs.zone, south=self.crs.south
            )
            longitude, latitude = longitude.mean(axis=0), latitude.mean(axis=1)
            about = "about "
        return (
            f"which reaches {about}longitude {longitude[0]:.5f} to {longitude[1]:.5f} and "
            f"latitude {latitude[1]:.5f} to {latitude[0]:.5f} degrees"
        )

    def same_value(self, a: float, b: float) -> bool:
        """Whether two nodata values mark the same samples."""
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if self.dtype.kind != "f":
            return a == b
        with np.errstate(over="ignore"):
            return bool(np.asarray(a).astype(self.dtype) == np.asarray(b).astype(self.dtype))

    def _range(self, low: float, high: float, size: int, require_cover: bool) -> tuple[int, int]:
        first = math.floor(low)
        last = max(math.ceil(high), first + 1)
        if require_cover and (first < 0 or last >= size):
            raise ElevationFileError("crop", f"is not covered by the file, {self.coverage()}")
        first, last = max(first, 0), min(last, size - 1)
        if last <= first:
            raise ElevationFileError("crop", f"does not overlap the file, {self.coverage()}")
        return first, last + 1

    def decode(
        self,
        rows: tuple[int, int],
        cols: tuple[int, int],
        limits: ElevationLimits,
        allow_minus_9999: bool,
    ) -> NDArray[np.floating[Any]]:
        out_type = np.dtype(np.float64 if self.dtype.itemsize == 8 else np.float32)
        shape = (rows[1] - rows[0], cols[1] - cols[0])
        need = shape[0] * shape[1] * out_type.itemsize
        if need > limits.max_grid_bytes:
            raise ElevationLimitError(
                "crop",
                f"needs {shape[1]} by {shape[0]} samples, {need} bytes; the limit is "
                f"{limits.max_grid_bytes}: ask for a smaller area",
            )
        across = math.ceil(self.width / self.block_cols)
        wanted = [
            (row, col)
            for row in range(rows[0] // self.block_rows, (rows[1] - 1) // self.block_rows + 1)
            for col in range(cols[0] // self.block_cols, (cols[1] - 1) // self.block_cols + 1)
        ]
        size = self.handle.seek(0, 2)
        block_bytes = self.block_rows * self.block_cols * self.dtype.itemsize
        for row, col in wanted:
            offset, count = self.offsets[row * across + col], self.counts[row * across + col]
            if offset < 0 or count < 0 or offset + count > size:
                raise ElevationFileError("file", "has a strip or tile outside the file")
            # LZW and deflate expand incompressible data by at most half
            if count > 2 * block_bytes + 1024:
                raise ElevationLimitError("file", f"has a strip or tile of {count} bytes")
        present = sum(1 for row, col in wanted if self.counts[row * across + col] > 0)
        if present * block_bytes > limits.max_decoded_bytes:
            raise ElevationLimitError(
                "crop",
                f"needs {present} strips or tiles of {block_bytes} bytes decoded; the limit is "
                f"{limits.max_decoded_bytes} bytes in all: ask for a smaller area",
            )
        undeclared = 0
        out = np.full(shape, np.nan, dtype=out_type)
        for row, col in wanted:
            index = row * across + col
            if self.offsets[index] == 0 or self.counts[index] == 0:
                continue  # an absent tile of a sparse file
            top, left = row * self.block_rows, col * self.block_cols
            height = self.block_rows if self.tiled else min(self.block_rows, self.height - top)
            self.handle.seek(self.offsets[index])
            data = self.handle.read(self.counts[index])
            if len(data) != self.counts[index]:
                raise ElevationFileError("file", "has a truncated strip or tile")
            raw = _tiff.decompress(
                data, self.compression, height, self.block_cols * self.dtype.itemsize
            )
            block = _tiff.samples(
                raw, height, self.block_cols, self.dtype, self.order, self.predictor
            )
            r0, r1 = max(rows[0], top), min(rows[1], top + height)
            c0, c1 = max(cols[0], left), min(cols[1], left + self.block_cols)
            part = block[r0 - top : r1 - top, c0 - left : c1 - left]
            values = self._values(part, out_type)
            out[r0 - rows[0] : r1 - rows[0], c0 - cols[0] : c1 - cols[0]] = values
            undeclared += int(np.count_nonzero(values == _UNDECLARED_NODATA))
        if undeclared and not allow_minus_9999:
            raise ElevationFileError(
                "nodata",
                f"{undeclared} of {out.size} samples are exactly -9999, which is not declared "
                "as missing: if it marks missing data, say so with nodata: -9999 (beside the "
                "file's other settings)",
                reason="undeclared_nodata",
                value=_UNDECLARED_NODATA,
            )
        return out

    def _values(
        self, part: NDArray[np.generic], out_type: np.dtype[Any]
    ) -> NDArray[np.floating[Any]]:
        """``part`` as elevations: missing values NaN, impossible ones refused."""
        values = part.astype(out_type)
        missing = np.isnan(values)
        if self.nodata is not None and math.isfinite(self.nodata):
            # compare in the file's type: -9999.9 is not the same number as float32 and float64
            if self.dtype.kind == "f":
                with np.errstate(over="ignore"):  # a float64 nodata on a float32 file
                    missing |= part == np.asarray(self.nodata).astype(self.dtype)
            else:
                missing |= part == self.nodata
        elif self.nodata is not None:
            missing |= part == self.nodata
        if self.nodata is not None and abs(self.nodata) > 1e30 and self.dtype.kind == "f":
            # "-3.40282e+38" is how the lowest float32 is often written: not the same number
            wide = part.astype(np.float64)  # or the nodata would be cast, perhaps to infinity
            missing |= np.isclose(wide, self.nodata, rtol=1e-5, atol=0.0)
        values[missing] = np.nan
        present = values[~missing]
        if present.size and not (
            present.min() >= MIN_ELEVATION_M and present.max() <= MAX_ELEVATION_M
        ):
            worst = float(present[np.argmax(np.abs(present))])
            raise ElevationFileError(
                "elevation_m",
                f"holds {worst:.6g}, outside {MIN_ELEVATION_M:g} to {MAX_ELEVATION_M:g} m "
                "(a nodata value the file does not declare?)",
                reason="out_of_range",
                value=worst,
            )
        return values


def _state(handle: BinaryIO) -> tuple[int, int, int]:
    status = os.fstat(handle.fileno())
    return status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _unit_advice(datum_named: str | None) -> str:
    """What to write for a file that names no unit. Common products are examples; which one a
    file is cannot be told from it, so nothing is assumed."""
    datum = "" if datum_named else " (and say what they are measured from, vertical_datum)"
    return (
        "is needed: the file does not name the unit of its elevations. If they are in metres "
        f"set unit: m{datum}; feet are not supported, convert first. USGS 3DEP is "
        "metres (vertical_datum: NAVD88), Copernicus GLO-30 is metres "
        "(vertical_datum: EGM2008)"
    )


@lru_cache(maxsize=4)
def _gdal_items(metadata: str) -> tuple[tuple[str, str], ...]:
    """The ``(role, text)`` items of GDAL's metadata that change what a sample means. The time
    taken is proportional to the text, which is refused beyond :data:`MAX_METADATA_CHARS`."""
    if len(metadata) > MAX_METADATA_CHARS:
        raise ElevationFileError(
            "GDAL_METADATA", f"holds {len(metadata)} characters; the limit is {MAX_METADATA_CHARS}"
        )
    found = []
    for piece in metadata.split("<Item")[1:]:
        head, closed, rest = piece.partition(">")
        role = _ROLE.search(head) if closed else None
        body = rest.partition("<")[0]
        if role is not None and rest.startswith("</Item>", len(body)):
            found.append((role[2], body))
    return tuple(found)


def _known_datum(text: str) -> str | None:
    """The usual name of a datum written as "NAVD88 height (m)", "NAVD88/Geoid12B" and such."""
    plain = text.lower().split("(")[0].split("/")[0]
    words = [w for w in plain.split() if w not in ("height", "geoid", "heights")]
    return _DATUM_NAMES.get(" ".join(words))


def _shown(text: str) -> str:
    """Text out of a file, fit to be quoted: short, one line, no markup or control characters."""
    return "".join(c if c.isascii() and (c.isalnum() or c in " ._/()+-") else "?" for c in text)[
        :40
    ]


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _geo_keys(tags: dict[int, Any]) -> dict[int, int | str]:
    """The GeoKey directory (tag 34735): short values, and text from tag 34737."""
    if 34735 not in tags:
        raise ElevationFileError("GeoKeyDirectory", "is missing: this is not a GeoTIFF")
    directory = [int(v) for v in np.atleast_1d(np.asarray(tags[34735])).tolist()]
    if len(directory) < 4 or directory[0] != 1 or len(directory) < 4 + 4 * directory[3]:
        raise ElevationFileError("GeoKeyDirectory", "is malformed")
    text = str(tags.get(34737, ""))
    keys: dict[int, int | str] = {}
    for start in range(4, 4 + 4 * directory[3], 4):
        key, location, count, value = directory[start : start + 4]
        if location == 0:
            keys[key] = value
        elif location == 34737:
            keys[key] = text[value : value + count].strip("|\x00 ")
    return keys


def _crs(keys: dict[int, int | str]) -> GridCrs:
    model = keys.get(1024)
    if model == 2:
        code = keys.get(2048)
        if not isinstance(code, int) or code not in _GEOGRAPHIC:
            raise ElevationFileError(
                "GeographicTypeGeoKey",
                f"is {code}; geographic files must be WGS 84, NAD83 or ETRS89: reproject",
            )
        if keys.get(2054, _DEGREE) != _DEGREE:
            raise ElevationFileError("GeogAngularUnitsGeoKey", "must be degrees")
        return GridCrs(code, _GEOGRAPHIC[code])
    if model == 1:
        code = keys.get(3072)
        if keys.get(3076, _METRE) != _METRE:
            raise ElevationFileError("ProjLinearUnitsGeoKey", "must be metres")
        for base, first, last, south, datum in _UTM_CODES:
            if isinstance(code, int) and first <= code - base <= last:
                return GridCrs(code, datum, code - base, south)
        raise ElevationFileError(
            "ProjectedCSTypeGeoKey",
            f"is {code}; projected files must be UTM on WGS 84, NAD83 or ETRS89: reproject",
        )
    raise ElevationFileError("GTModelTypeGeoKey", f"is {model}; needs geographic or UTM")


def _transform(tags: dict[int, Any]) -> tuple[float, float, float, float]:
    """``(x0, y0, x_step, y_step)``: model coordinates of raster point (0, 0), and the steps."""

    def doubles(code: int) -> list[float]:
        values = [float(v) for v in np.atleast_1d(np.asarray(tags[code])).tolist()]
        if not all(math.isfinite(v) for v in values):
            raise ElevationFileError("ModelTiepoint", "or the pixel scale is not finite")
        return values

    if 34264 in tags:
        m = doubles(34264)
        if len(m) != 16 or m[1] != 0 or m[4] != 0 or m[10] not in (0.0, 1.0) or m[11] != 0:
            raise ElevationFileError(
                "ModelTransformation", "must be north-up without rotation or vertical scale"
            )
        x0, y0, x_step, y_step = m[3], m[7], m[0], -m[5]
    elif 33550 in tags and 33922 in tags:
        scale, tie = doubles(33550), doubles(33922)
        if len(scale) != 3 or len(tie) != 6:
            raise ElevationFileError("ModelTiepoint", "needs one tie point and a pixel scale")
        if scale[2] not in (0.0, 1.0) or tie[2] != 0 or tie[5] != 0:
            raise ElevationFileError("ModelPixelScale", "has a vertical scale or offset")
        x_step, y_step = scale[0], scale[1]
        x0, y0 = tie[3] - tie[0] * x_step, tie[4] + tie[1] * y_step
    else:
        raise ElevationFileError("ModelTiepoint", "and the pixel scale are missing")
    if not (x_step > 0 and y_step > 0):
        raise ElevationFileError("ModelPixelScale", "must be positive: a north-up grid")
    return x0, y0, x_step, y_step


def _check_extent(
    crs: GridCrs, x0: float, y0: float, x_step: float, y_step: float, width: int, height: int
) -> None:
    """Refuse coordinates that are not on the Earth."""
    x1, y1 = x0 + width * x_step, y0 - height * y_step
    if crs.zone is None:
        steps, x_range, y_range = (1e-8, 1.0), (-360.0, 360.0), (-90.0, 90.0)
        slack = max(x_step, y_step)
    else:
        steps, x_range, y_range = (1e-3, 1e5), (-4e6, 5e6), (-1.1e7, 2.1e7)
        slack = 0.0
    if not all(steps[0] <= s <= steps[1] for s in (x_step, y_step)):
        raise ElevationFileError("ModelPixelScale", f"of {x_step:g}, {y_step:g} is not plausible")
    inside = (
        x_range[0] - slack <= x0 <= x1 <= x_range[1] + slack
        and y_range[0] - slack <= y1 <= y0 <= y_range[1] + slack
    )
    if not inside:
        raise ElevationFileError(
            "ModelTiepoint", f"puts the grid at x {x0:g} to {x1:g}, y {y1:g} to {y0:g}"
        )
