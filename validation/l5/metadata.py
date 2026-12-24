"""What the Sentinel-2 product's metadata files say: georeference, angles, spectral responses.

``MTD_MSIL1C.xml`` holds the radiometry (quantification, offsets, responses at 1 nm) and
``MTD_TL.xml`` the tile's grid and the sun and view angles on a 5 km grid, per band and
detector. Both are read with a document type declaration refused, so no entity can be declared.

Angles: zenith and azimuth in degrees, azimuth clockwise from north, towards the sun and from the
ground towards the sensor (the conventions of ``orss.atmosphere.model.SunViewGeometry``).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.parsers import expat

import numpy as np
from numpy.typing import NDArray

#: bands in the order of the metadata's ``bandId``
BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)  # fmt: skip
_MAX_BYTES = 8 * 2**20

FloatArray = NDArray[np.float64]


class MetadataError(ValueError):
    """A metadata file that lacks something or holds something unreadable."""


def parse_xml(data: bytes) -> ET.Element:
    """The root of an XML document that has no document type declaration.

    Raises:
        MetadataError: a DTD (and so any entity), a file over 8 MiB, or malformed XML.
    """
    if len(data) > _MAX_BYTES:
        raise MetadataError(f"XML of {len(data)} bytes; at most {_MAX_BYTES}")

    def refuse(*_: object) -> None:
        raise MetadataError("a document type declaration is not allowed (no entities)")

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = refuse
    try:
        parser.Parse(data, True)
        return ET.fromstring(data)  # noqa: S314 - a DTD was refused above
    except (expat.ExpatError, ET.ParseError) as error:
        raise MetadataError(f"not well-formed XML: {error}") from error


def _local(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _all(root: ET.Element, name: str) -> list[ET.Element]:
    return [element for element in root.iter() if _local(element) == name]


def _one(root: ET.Element, name: str) -> ET.Element:
    found = _all(root, name)
    if len(found) != 1:
        raise MetadataError(f"expected one <{name}>, found {len(found)}")
    return found[0]


def _child(element: ET.Element, name: str) -> ET.Element:
    for child in element:
        if _local(child) == name:
            return child
    raise MetadataError(f"<{_local(element)}> has no <{name}>")


def _text(element: ET.Element) -> str:
    if element.text is None:
        raise MetadataError(f"<{_local(element)}> is empty")
    return element.text.strip()


def _number(element: ET.Element) -> float:
    try:
        return float(_text(element))
    except ValueError as error:
        raise MetadataError(f"<{_local(element)}> is not a number") from error


@dataclass(frozen=True)
class SpectralResponse:
    """A band's measured response, linear between its samples and zero outside them."""

    band: str
    resolution_m: int
    wavelength_nm: FloatArray
    response: FloatArray


@dataclass(frozen=True)
class Product:
    """The radiometry of ``MTD_MSIL1C.xml``.

    Attributes:
        spacecraft: ``SPACECRAFT_NAME``, which satellite of the pair.
        quantification: digital numbers per unit reflectance.
        offsets: ``RADIO_ADD_OFFSET`` of each band.
        sun_distance_factor: ``U``, the inverse square of the Earth-Sun distance in AU.
        solar_irradiance_w_m2_um: the product's band irradiance of the sun at 1 AU.
        responses: each band's response.
    """

    spacecraft: str
    quantification: float
    offsets: Mapping[str, float]
    sun_distance_factor: float
    solar_irradiance_w_m2_um: Mapping[str, float]
    responses: Mapping[str, SpectralResponse]

    @property
    def earth_sun_distance_au(self) -> float:
        return 1.0 / math.sqrt(self.sun_distance_factor)


def _band(element: ET.Element, attribute: str) -> str:
    try:
        return BANDS[int(element.attrib[attribute])]
    except (KeyError, ValueError, IndexError) as error:
        raise MetadataError(f"<{_local(element)}> has no usable {attribute}") from error


def read_product(path: Path) -> Product:
    """The radiometry of ``MTD_MSIL1C.xml``."""
    root = parse_xml(path.read_bytes())
    offsets = {_band(e, "band_id"): _number(e) for e in _all(root, "RADIO_ADD_OFFSET")}
    solar = {_band(e, "bandId"): _number(e) for e in _all(root, "SOLAR_IRRADIANCE")}
    responses = {}
    for entry in _all(root, "Spectral_Information"):
        band = _band(entry, "bandId")
        wavelength = _child(entry, "Wavelength")
        table = _child(entry, "Spectral_Response")
        step = _number(_child(table, "STEP"))
        values = np.array(_text(_child(table, "VALUES")).split(), dtype=np.float64)
        start = _number(_child(wavelength, "MIN"))
        responses[band] = SpectralResponse(
            band,
            round(_number(_child(entry, "RESOLUTION"))),
            start + step * np.arange(values.size),
            values,
        )
    if not offsets or set(offsets) != set(responses):
        raise MetadataError("offsets and responses must cover the same bands")
    return Product(
        _text(next(e for e in root.iter() if e.tag.endswith("SPACECRAFT_NAME"))),
        _number(_one(root, "QUANTIFICATION_VALUE")),
        offsets,
        _number(_one(root, "U")),
        solar,
        responses,
    )


@dataclass(frozen=True)
class TileGrid:
    """The pixel grid of one resolution: upper left corner, pixel size and size in pixels."""

    ulx_m: float
    uly_m: float
    resolution_m: int
    rows: int
    cols: int


@dataclass(frozen=True)
class AngleGrid:
    """Angles on the 5 km grid, degrees; NaN outside the detector. Node (row ``i``, column
    ``j``) lies ``j * step`` east and ``i * step`` south of the tile's upper left corner."""

    step_m: float
    zenith_deg: FloatArray
    azimuth_deg: FloatArray

    def at(self, east_of_ulx_m: float, south_of_uly_m: float) -> tuple[float, float]:
        """``(zenith, azimuth)`` at a point, bilinear over the nodes that have values.

        Azimuths are averaged as directions, so 359 and 1 degrees give 0. Where some of the
        four nodes are NaN (the edge of a detector), the others are weighted alone.

        Raises:
            MetadataError: outside the grid, or all four nodes NaN.
        """
        row, col = south_of_uly_m / self.step_m, east_of_ulx_m / self.step_m
        rows, cols = self.zenith_deg.shape
        if not (0 <= row <= rows - 1 and 0 <= col <= cols - 1):
            raise MetadataError("point outside the angle grid")
        i, j = min(int(row), rows - 2), min(int(col), cols - 2)
        fi, fj = row - i, col - j
        weights = np.array([[(1 - fi) * (1 - fj), (1 - fi) * fj], [fi * (1 - fj), fi * fj]])
        zenith = self.zenith_deg[i : i + 2, j : j + 2]
        azimuth = self.azimuth_deg[i : i + 2, j : j + 2]
        valid = np.isfinite(zenith) & np.isfinite(azimuth) & (weights >= 0)
        total = weights[valid].sum()
        if not total > 0:
            raise MetadataError("no angle at this point (outside the detector)")
        w = weights[valid] / total
        rad = np.radians(azimuth[valid])
        mean = math.degrees(math.atan2(float(w @ np.sin(rad)), float(w @ np.cos(rad)))) % 360.0
        return float(w @ zenith[valid]), mean


@dataclass(frozen=True)
class Tile:
    """``MTD_TL.xml``.

    Attributes:
        sensing_time: ISO 8601, UTC.
        epsg: the tile's projection.
        grids: the pixel grid of each resolution (10, 20, 60 m).
        sun: the sun's angles.
        view: each band's view angles by detector number.
    """

    sensing_time: str
    epsg: int
    grids: Mapping[int, TileGrid]
    sun: AngleGrid
    view: Mapping[str, Mapping[int, AngleGrid]]


def _values(element: ET.Element) -> FloatArray:
    rows = [_text(v).split() for v in _child(element, "Values_List")]
    try:
        return np.array(rows, dtype=np.float64)
    except ValueError as error:
        raise MetadataError("angle grid rows differ in length or are not numbers") from error


def _angles(element: ET.Element) -> AngleGrid:
    zenith, azimuth = _child(element, "Zenith"), _child(element, "Azimuth")
    step = _number(_child(zenith, "COL_STEP"))
    if _number(_child(zenith, "ROW_STEP")) != step:
        raise MetadataError("angle grid steps differ between rows and columns")
    return AngleGrid(step, _values(zenith), _values(azimuth))


def read_tile(path: Path) -> Tile:
    """The grid and angles of ``MTD_TL.xml``."""
    root = parse_xml(path.read_bytes())
    code = _text(_one(root, "HORIZONTAL_CS_CODE"))
    if not code.startswith("EPSG:"):
        raise MetadataError(f"not an EPSG code: {code!r}")
    geocoding = _one(root, "Tile_Geocoding")
    sizes = {
        int(e.attrib["resolution"]): (
            int(_number(_child(e, "NROWS"))),
            int(_number(_child(e, "NCOLS"))),
        )
        for e in _all(geocoding, "Size")
    }
    grids = {}
    for e in _all(geocoding, "Geoposition"):
        res = int(e.attrib["resolution"])
        if _number(_child(e, "XDIM")) != res or _number(_child(e, "YDIM")) != -res:
            raise MetadataError("pixel size does not match the resolution")
        rows, cols = sizes[res]
        grids[res] = TileGrid(_number(_child(e, "ULX")), _number(_child(e, "ULY")), res, rows, cols)
    view: dict[str, dict[int, AngleGrid]] = {}
    for e in _all(root, "Viewing_Incidence_Angles_Grids"):
        view.setdefault(_band(e, "bandId"), {})[int(e.attrib["detectorId"])] = _angles(e)
    return Tile(
        _text(_one(root, "SENSING_TIME")),
        int(code.removeprefix("EPSG:")),
        grids,
        _angles(_one(root, "Sun_Angles_Grid")),
        view,
    )
