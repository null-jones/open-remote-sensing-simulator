"""Product I/O: the in-memory product container, its provenance, and its file formats.

* :class:`Product` - ordered, named :class:`Layer` arrays ``(rows, cols[, bands])`` sharing
  rows and columns, each with a :class:`LayerKind`, a unit from :data:`UNITS`, an optional
  :class:`BandTable` (centres and FWHMs in nm) and nodata; plus a required-for-writing
  :class:`Provenance` (canonical JSON).
* Zarr v3 (:func:`write_zarr`, :func:`read_zarr`, lazy :class:`ZarrLayer`) for whole
  products.
* ENVI (:func:`write_envi`, :func:`read_envi`) for one spectral cube at a time.
* Quick-look PNG (:func:`render_quicklook` in memory, :func:`write_quicklook` to disk).

Every writer is atomic, refuses to overwrite unless asked and never writes outside its
directory or through a symlink. Every reader treats its input as untrusted and checks
:class:`ReadLimits` before allocating. GeoTIFF/COG and STAC are not provided here yet.
Formats, conventions and guarantees: ``docs/guides/products.md``.
"""

from orss.io.envi import ENVI_DATA_TYPES, read_envi, write_envi
from orss.io.geotiff import write_geotiff, write_geotiff_cube
from orss.io.limits import DEFAULT_READ_LIMITS, ReadLimits
from orss.io.product import (
    LAYER_NAME_PATTERN,
    UNITS,
    BandTable,
    Layer,
    LayerKind,
    Product,
)
from orss.io.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    Provenance,
    SpectrumSource,
    group_sources,
)
from orss.io.quicklook import (
    DEFAULT_MAX_DIM,
    DEFAULT_NODATA_RGB,
    DEFAULT_PERCENTILES,
    DEFAULT_RGB_WAVELENGTHS_NM,
    Quicklook,
    render_quicklook,
    write_quicklook,
)
from orss.io.zarr_io import (
    ZarrLayer,
    ZarrProduct,
    ZarrWriter,
    open_zarr_writer,
    read_zarr,
    store_problems,
    write_zarr,
)

__all__ = [
    "DEFAULT_MAX_DIM",
    "DEFAULT_NODATA_RGB",
    "DEFAULT_PERCENTILES",
    "DEFAULT_READ_LIMITS",
    "DEFAULT_RGB_WAVELENGTHS_NM",
    "ENVI_DATA_TYPES",
    "LAYER_NAME_PATTERN",
    "PROVENANCE_SCHEMA_VERSION",
    "UNITS",
    "BandTable",
    "Layer",
    "LayerKind",
    "Product",
    "Provenance",
    "Quicklook",
    "ReadLimits",
    "SpectrumSource",
    "ZarrLayer",
    "ZarrProduct",
    "ZarrWriter",
    "group_sources",
    "open_zarr_writer",
    "read_envi",
    "read_zarr",
    "render_quicklook",
    "store_problems",
    "write_envi",
    "write_geotiff",
    "write_geotiff_cube",
    "write_quicklook",
    "write_zarr",
]
