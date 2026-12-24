"""GeoTIFF writing: an image with its place on the map (OGC GeoTIFF 1.1).

The georeference is the block a run puts in its product (``product.georeference``). With a
``map.transform`` the file gets the coordinate reference system and the transform; without
one (a tilted view, terrain) it gets the four corners as ground control points in WGS 84
latitude and longitude. Pixel (0, 0) is the outer corner of the upper-left pixel
("pixel is area").
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from numpy.typing import NDArray

from orss.errors import InvalidProductError, ProductWriteError, TargetExistsError
from orss.io._fs import check_path_arg

__all__ = ["geotiff_tags", "write_geotiff"]

_SHORT, _ASCII, _DOUBLE = "H", "s", "d"
_GEO_KEY_DIRECTORY, _GEO_DOUBLES, _GEO_ASCII = 34735, 34736, 34737
_PIXEL_SCALE, _TIEPOINT, _TRANSFORMATION = 33550, 33922, 34264
_GDAL_NODATA = 42113


def geotiff_tags(georeference: Mapping[str, Any], rows: int, columns: int) -> list[tuple[Any, ...]]:
    """The TIFF tags (for ``tifffile``'s ``extratags``) that place an image of this size.

    Raises:
        InvalidProductError: a georeference without a map transform and without corners.
    """
    block = georeference.get("map")
    if isinstance(block, Mapping) and block.get("transform") is not None:
        return _transformed(block["crs"], [float(v) for v in block["transform"]])
    corners = georeference.get("footprint_latitude_longitude_deg")
    if corners is None:
        raise InvalidProductError("the georeference has no map transform and no corners")
    points: list[float] = []
    for (column, row), (latitude, longitude) in zip(
        ((0, 0), (columns, 0), (columns, rows), (0, rows)), corners, strict=True
    ):
        points += [float(column), float(row), 0.0, float(longitude), float(latitude), 0.0]
    keys = [(1024, 2), (1025, 1), (2048, 4326), (2054, 9102)]
    return [_tag(_TIEPOINT, _DOUBLE, points), *_key_tags(keys)]


def _transformed(crs: Mapping[str, Any], transform: Sequence[float]) -> list[tuple[Any, ...]]:
    x0, a, b, y0, d, e = transform
    if b == 0.0 and d == 0.0 and a > 0.0 and e < 0.0:
        place = [
            _tag(_PIXEL_SCALE, _DOUBLE, [a, -e, 0.0]),
            _tag(_TIEPOINT, _DOUBLE, [0.0, 0.0, 0.0, x0, y0, 0.0]),
        ]
    else:
        matrix = [a, b, 0, x0, d, e, 0, y0, 0, 0, 0, 0, 0, 0, 0, 1]
        place = [_tag(_TRANSFORMATION, _DOUBLE, [float(v) for v in matrix])]
    epsg = crs.get("epsg")
    if epsg is not None:
        keys = [(1024, 1), (1025, 1), (3072, int(epsg)), (3076, 9001)]
        return place + _key_tags(keys)
    # a user-defined transverse Mercator on WGS 84
    doubles = [
        (3080, crs["central_meridian_deg"]),
        (3081, crs["latitude_of_origin_deg"]),
        (3082, crs["false_easting_m"]),
        (3083, crs["false_northing_m"]),
        (3092, crs["scale_factor"]),
    ]
    keys = [
        (1024, 1),
        (1025, 1),
        (2048, 4326),
        (2054, 9102),
        (3072, 32767),
        (3074, 32767),
        (3075, 1),
        (3076, 9001),
    ]
    return place + _key_tags(keys, doubles=doubles, citation=str(crs["name"]))


def _key_tags(
    shorts: Sequence[tuple[int, int]],
    *,
    doubles: Sequence[tuple[int, float]] = (),
    citation: str | None = None,
) -> list[tuple[Any, ...]]:
    """The GeoKey directory and its parameter tags; keys are written in ascending order."""
    entries: dict[int, tuple[int, int, int]] = {key: (0, 1, value) for key, value in shorts}
    values: list[float] = []
    for key, value in doubles:
        entries[key] = (_GEO_DOUBLES, 1, len(values))
        values.append(float(value))
    text = ""
    if citation is not None:
        text = citation + "|"
        entries[3073] = (_GEO_ASCII, len(text), 0)  # PCSCitationGeoKey
    directory = [1, 1, 0, len(entries)]
    for key in sorted(entries):
        directory += [key, *entries[key]]
    tags = [_tag(_GEO_KEY_DIRECTORY, _SHORT, directory)]
    if values:
        tags.append(_tag(_GEO_DOUBLES, _DOUBLE, values))
    if text:
        tags.append((_GEO_ASCII, _ASCII, 0, text, True))
    return tags


def _tag(code: int, kind: str, values: Sequence[float]) -> tuple[Any, ...]:
    return (code, kind, len(values), tuple(values), True)


def write_geotiff(
    path: str | os.PathLike[str],
    data: NDArray[Any],
    georeference: Mapping[str, Any],
    *,
    description: str = "",
    rgb: bool = False,
    overwrite: bool = False,
) -> Path:
    """Write ``(rows, columns)`` or ``(rows, columns, bands)`` values as a GeoTIFF.

    The values are stored unchanged (a bool mask as uint8), deflate compressed. Missing
    floating point values are NaN and are named so in the ``GDAL_NODATA`` tag.

    Raises:
        InvalidProductError: data of another shape, or a georeference that places nothing.
        TargetExistsError: ``path`` exists and ``overwrite`` is not set.
        ProductWriteError: the file system refused; nothing partial is left.
    """
    array = np.asarray(data)
    if array.ndim not in (2, 3) or (rgb and (array.ndim != 3 or array.shape[2] != 3)):
        raise InvalidProductError(
            f"a GeoTIFF needs (rows, columns) or (rows, columns, bands) values, got {array.shape}"
        )
    if array.dtype == np.bool_:
        array = array.astype(np.uint8)
    tags = geotiff_tags(georeference, array.shape[0], array.shape[1])
    if array.dtype.kind == "f":
        tags.append((_GDAL_NODATA, _ASCII, 0, "nan", True))
    target = Path(check_path_arg(path, "path"))
    if target.exists() and not overwrite:
        raise TargetExistsError(f"{target.name} exists; pass overwrite to replace it")
    partial: str | None = None
    try:
        handle, partial = tempfile.mkstemp(prefix=".geotiff-", suffix=".tif", dir=target.parent)
        os.close(handle)
        tifffile.imwrite(
            partial,
            array,
            photometric="rgb" if rgb else "minisblack",
            planarconfig="contig" if array.ndim == 3 else None,
            compression="zlib",
            metadata=None,
            description=description or None,
            extratags=tags,
        )
        Path(partial).chmod(0o644)
        Path(partial).replace(target)
    except OSError as exc:
        raise ProductWriteError(f"writing {target.name} failed: {exc.strerror or exc}") from exc
    finally:
        if partial is not None:
            with contextlib.suppress(OSError):
                Path(partial).unlink()
    return target
