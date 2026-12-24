"""Places on Earth: map projections, a local frame on an origin, and elevation files.

A scene with a place uses :class:`LocalFrame`: transverse Mercator coordinates centred on the
origin with scale factor 1, x east and y north, in metres (ADR-0003, decision 1). Elevation
data and OpenStreetMap extracts are brought into that frame from geographic or UTM
coordinates. Geographic coordinates are taken as WGS 84; NAD83 and ETRS89 differ from it by
amounts this package ignores. :func:`read_elevation` reads the part of a GeoTIFF elevation
file that a scene needs, and :func:`build_terrain` makes the ground mesh of it.

All functions broadcast their array arguments and work in float64. Angles are degrees,
lengths metres. The equations and references are in ``docs/science/physics/geodesy.md``.
"""

from orss.geo.elevation import (
    ElevationGrid,
    ElevationLimits,
    GeographicBox,
    GridCrs,
    read_elevation,
    vertical_of,
)
from orss.geo.frames import (
    LOCAL_FRAME_MAX_LATITUDE_DEG,
    UTM_MAX_LATITUDE_DEG,
    UTM_MIN_LATITUDE_DEG,
    LocalFrame,
    from_utm,
    to_utm,
    utm_projection,
    utm_zone,
)
from orss.geo.heights import HeightGrid, regular_heights
from orss.geo.projection import (
    GRS80,
    MAX_EASTING_OFFSET_M,
    WGS84,
    Ellipsoid,
    TransverseMercator,
)
from orss.geo.terrain import (
    ShadowMargin,
    TerrainSurface,
    Thinning,
    build_terrain,
    geographic_box,
    mesh_spacing_m,
    refine_terrain,
    shadow_margin_m,
)

__all__ = [
    "GRS80",
    "LOCAL_FRAME_MAX_LATITUDE_DEG",
    "MAX_EASTING_OFFSET_M",
    "UTM_MAX_LATITUDE_DEG",
    "UTM_MIN_LATITUDE_DEG",
    "WGS84",
    "ElevationGrid",
    "ElevationLimits",
    "Ellipsoid",
    "GeographicBox",
    "GridCrs",
    "HeightGrid",
    "LocalFrame",
    "ShadowMargin",
    "TerrainSurface",
    "Thinning",
    "TransverseMercator",
    "build_terrain",
    "from_utm",
    "geographic_box",
    "mesh_spacing_m",
    "read_elevation",
    "refine_terrain",
    "regular_heights",
    "shadow_margin_m",
    "to_utm",
    "utm_projection",
    "utm_zone",
    "vertical_of",
]
