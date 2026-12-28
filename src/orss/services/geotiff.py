"""One layer of a run's product as a GeoTIFF, for a GIS."""

from __future__ import annotations

import os
from pathlib import Path

from orss.errors import InvalidProductError
from orss.io import read_zarr, write_geotiff
from orss.io.limits import DEFAULT_READ_LIMITS
from orss.services.run.output import PRODUCT_NAME

__all__ = ["export_geotiff"]


def export_geotiff(
    output_dir: str | os.PathLike[str],
    layer: str,
    destination: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Write ``layer`` of the run in ``output_dir`` as a GeoTIFF, values unchanged.

    Bands are the layer's bands in order; their centre wavelengths (nm) are in the file's
    ``ImageDescription``. The default destination is ``<output_dir>_<layer>.tif``, beside the
    run's directory: a file inside it would stand in the way of running again with
    ``--overwrite``.

    Raises:
        InvalidProductError: no such layer, or a product without a place on the map (its scene
            has no ``origin``).
        TargetExistsError, ProductReadError, ProductWriteError.
    """
    root = Path(output_dir)
    with read_zarr(root / PRODUCT_NAME, limits=DEFAULT_READ_LIMITS) as product:
        if layer not in product.names:
            raise InvalidProductError(f"no layer {layer!r}; layers are {list(product.names)}")
        if product.georeference is None:
            raise InvalidProductError(
                "the product has no place on the map: give the scene an origin "
                "{latitude_deg, longitude_deg} and run it again, or use `orss export`, "
                "which writes a file without a position"
            )
        selected = product[layer]
        bands = selected.bands
        description = f"ORSS {layer} ({selected.unit})"
        if bands is not None:
            description += "; band centres in nm: " + ", ".join(f"{c:g}" for c in bands.centre_nm)
        if destination is None:
            resolved = root.resolve()
            destination = resolved.parent / f"{resolved.name}_{layer}.tif"
        return write_geotiff(
            destination,
            selected[...],
            product.georeference,
            description=description,
            overwrite=overwrite,
        )
