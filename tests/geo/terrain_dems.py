"""Made-up elevation files for the tests of the terrain import: a ramp that rises to the east
by :data:`GRADE`, so that heights and slope have closed forms."""

from pathlib import Path
from typing import Any

import numpy as np
from tests.geo.tiff_writer import GeoTiff

from orss.geo import LocalFrame

LATITUDE, LONGITUDE = 45.0, -30.0
STEP_DEG = 0.0001
HALF = 100
"""Posts each side of the middle: about 1.1 km north and south, 0.8 km east and west."""
MIDDLE_M = 100.0
GRADE = 0.1


def ramp() -> np.ndarray:
    """Heights ``MIDDLE_M + GRADE * east`` of the posts, row 0 north."""
    at = (np.arange(2 * HALF + 1) - HALF) * STEP_DEG
    latitude, longitude = np.meshgrid(LATITUDE - at, LONGITUDE + at, indexing="ij")
    east, _ = LocalFrame(LATITUDE, LONGITUDE).to_local(latitude, longitude)
    return (MIDDLE_M + GRADE * east).astype(np.float32)


def write_ramp(folder: Path, name: str = "dem.tif", **changes: Any) -> Path:
    """The ramp as a GeoTIFF with point registration that names no unit and no datum;
    ``changes`` are fields of :class:`~tests.geo.tiff_writer.GeoTiff`."""
    fields: dict[str, Any] = {
        "values": ramp(),
        "scale": (STEP_DEG, STEP_DEG),
        "origin": (LONGITUDE - HALF * STEP_DEG, LATITUDE + HALF * STEP_DEG),
        "raster_type": 2,
    } | changes
    path = folder / name
    path.write_bytes(GeoTiff(**fields).bytes())
    return path
