"""The outlines of a run's instances as GeoJSON, in latitude and longitude, on request.

An outline follows the edges of the pixels of ``instance_mask``: it is what the image shows,
not the object's footprint. It is placed on the map with the product's pixel transform, which
holds on the flat ground the camera looks at; what stands above that ground leans away from the
image centre, and its outline with it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from orss._fsutil import atomic_write
from orss.errors import InvalidProductError, ProductWriteError
from orss.geo.projection import TransverseMercator
from orss.io import read_zarr
from orss.io.limits import DEFAULT_READ_LIMITS
from orss.services.run.output import PRODUCT_NAME
from orss.truth.instances import instance_statistics
from orss.truth.names import instance_name
from orss.truth.outlines import Ring, outlines

__all__ = ["export_outlines", "instance_outlines"]

_DECIMALS = 8  # of a degree: about a millimetre


def instance_outlines(output_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """The GeoJSON FeatureCollection (RFC 7946: WGS 84 longitude and latitude, degrees; outer
    rings counterclockwise, holes clockwise) of the instances the run in ``output_dir`` shows,
    one feature each, by instance id. ``properties``: ``instance_id``, ``name`` (null if the
    product has none), ``class`` (of most of its pixels) and ``pixels``.

    Raises:
        InvalidProductError: no instance mask, or an image without a pixel transform (a scene
            without ``origin``, a tilted view or terrain).
        LimitExceededError: more pixel edges than are traced.
        ProductReadError.
    """
    with read_zarr(Path(output_dir) / PRODUCT_NAME, limits=DEFAULT_READ_LIMITS) as product:
        if "instance_mask" not in product.names:
            raise InvalidProductError(
                "the run has no instance mask: add instance_mask to the run's outputs and run "
                "it again"
            )
        if product.georeference is None:
            raise InvalidProductError(
                "the product has no place on the map: give the scene an origin "
                "{latitude_deg, longitude_deg} and run it again"
            )
        transform, projection = _placement(product.georeference)
        mask = np.asarray(product["instance_mask"][...])
        classes = np.asarray(product["class_mask"][...]) if "class_mask" in product.names else None
        assert product.provenance is not None  # noqa: S101 - a run product always has one
        labels = product.provenance.extra.get("labels")
    labels = labels if isinstance(labels, Mapping) else {}
    class_names = labels.get("class_mask")
    class_names = class_names if isinstance(class_names, Mapping) else {}
    seen = instance_statistics(mask)
    kinds = _majority(mask, classes, seen.ids)
    x0, a, b, y0, d, e = transform

    def ring(corners: Ring, clockwise: bool) -> list[list[float]]:
        column, row = np.array(corners, np.float64).T
        latitude, longitude = projection.inverse(
            x0 + a * column + b * row, y0 + d * column + e * row
        )
        east, north = np.asarray(longitude), np.asarray(latitude)
        # twice the signed area, about the first corner so that nothing cancels
        dx, dy = east - east[0], north - north[0]
        area = float(np.sum(dx * np.roll(dy, -1) - np.roll(dx, -1) * dy))
        points = [
            [round(float(x), _DECIMALS), round(float(y), _DECIMALS)]
            for x, y in zip(east, north, strict=True)
        ]
        if (area < 0) != clockwise:
            points.reverse()
        return [*points, points[0]]

    features = []
    for place, (number, polygons) in enumerate(outlines(mask).items()):
        parts = [[ring(p.outer, False), *(ring(hole, True) for hole in p.holes)] for p in polygons]
        kind = None if kinds is None else class_names.get(str(int(kinds[place])))
        features.append(
            {
                "type": "Feature",
                "id": number,
                "geometry": {"type": "Polygon", "coordinates": parts[0]}
                if len(parts) == 1
                else {"type": "MultiPolygon", "coordinates": parts},
                "properties": {
                    "instance_id": number,
                    "name": instance_name(labels, number),
                    "class": kind,
                    "pixels": int(seen.counts[place]),
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def export_outlines(
    output_dir: str | os.PathLike[str],
    destination: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Write :func:`instance_outlines` to ``destination``, by default
    ``<output_dir>_outlines.geojson`` beside the run's directory.

    Raises:
        TargetExistsError, ProductWriteError, and as :func:`instance_outlines`.
    """
    found = instance_outlines(output_dir)
    if destination is None:
        root = Path(output_dir).resolve()
        destination = root.parent / f"{root.name}_outlines.geojson"
    target = Path(destination)
    text = json.dumps(found, separators=(",", ":")) + "\n"
    try:
        atomic_write(target.parent, target.name, text.encode("utf-8"), overwrite=overwrite)
    except OSError as exc:
        raise ProductWriteError(f"cannot write {target}: {exc.strerror or exc}") from exc
    return target


def _placement(
    georeference: Mapping[str, Any],
) -> tuple[list[float], TransverseMercator]:
    """The pixel transform and projection a product records."""
    record = georeference.get("map")
    if not isinstance(record, Mapping):
        raise InvalidProductError("the product's place on the map has no coordinate system")
    if record.get("transform") is None:
        raise InvalidProductError(str(record.get("reason") or "the image has no map transform"))
    try:
        crs = record["crs"]
        projection = TransverseMercator(
            latitude_of_origin_deg=float(crs["latitude_of_origin_deg"]),
            central_meridian_deg=float(crs["central_meridian_deg"]),
            scale_factor=float(crs["scale_factor"]),
            false_easting_m=float(crs["false_easting_m"]),
            false_northing_m=float(crs["false_northing_m"]),
        )
        transform = [float(v) for v in record["transform"]]
        if len(transform) != 6:
            raise ValueError("a transform has six numbers")
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidProductError(f"the product's place on the map cannot be read: {exc}") from exc
    return transform, projection


def _majority(
    mask: np.ndarray[Any, Any], classes: np.ndarray[Any, Any] | None, ids: np.ndarray[Any, Any]
) -> np.ndarray[Any, Any] | None:
    """The class of most pixels of each instance of ``ids``; the first of equals."""
    if classes is None or not ids.size:
        return None
    on = (mask > 0) & (classes >= 0)
    places = np.searchsorted(ids, mask[on])
    pairs, counts = np.unique(places * 256 + classes[on].astype(np.int64), return_counts=True)
    out = np.full(ids.size, -1, np.int64)
    order = np.lexsort((-pairs % 256, counts))  # by count, the smallest class last of equals
    out[pairs[order] // 256] = pairs[order] % 256
    return out
