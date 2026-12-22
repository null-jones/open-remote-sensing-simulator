"""Which pixels of a product to look at first: a few on clearly different materials.

The choice depends only on the product, so it is the same every time.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from orss.io import ZarrProduct
from orss.services.products import open_product

__all__ = ["PickedPixel", "PixelPicks", "choose_pixels", "pick_pixels"]

PICK_COUNT: Final = 3
_SEARCH_SIDE: Final = 1024  # larger images are searched on every n-th pixel
_DEPTH_PX: Final = 8  # deeper inside a surface than this is no better
_SHADOWED: Final = 0.2
#: the labels that say what a pixel is, the most telling first
_LABEL_LAYERS: Final = ("material_id", "abundance", "class_mask", "instance_mask")
_SPECTRA_LAYERS: Final = ("surface_reflectance", "radiance")


class PickedPixel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    row: int
    col: int
    value: int | None = Field(description="The label at the pixel, if the product has labels.")
    name: str | None


class PixelPicks(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label_layer: str | None = Field(
        description="The layer that says what each pixel is: a mask, or the abundance cube."
    )
    names: dict[str, str] = Field(description="Label value to name.")
    picks: tuple[PickedPixel, ...]


def _unit(x: NDArray[Any]) -> NDArray[np.float64]:
    return np.nan_to_num(np.asarray(x, dtype=np.float64))


def _deepest(mask: NDArray[np.bool_], wanted: NDArray[np.bool_]) -> tuple[int, int]:
    """The pixel of ``wanted`` furthest inside ``mask`` (to :data:`_DEPTH_PX`), then nearest the
    middle of the image, then first in reading order."""
    inside = np.asarray(ndimage.distance_transform_edt(np.pad(mask, 1)), dtype=np.float64)
    depth = np.minimum(inside[1:-1, 1:-1], _DEPTH_PX)
    best = depth[wanted].max()
    rows, cols = np.nonzero(wanted & (depth == best))
    centre = ((mask.shape[0] - 1) / 2, (mask.shape[1] - 1) / 2)
    off = (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2
    i = int(np.argmin(off))  # the first of equals: np.nonzero gives reading order
    return int(rows[i]), int(cols[i])


def choose_pixels(
    labels: NDArray[np.int64] | None,
    spectra: NDArray[Any],
    shadow: NDArray[Any] | None = None,
    count: int = PICK_COUNT,
) -> list[tuple[int, int, int | None]]:
    """``(row, col, label)`` of up to ``count`` pixels that differ clearly.

    ``labels`` (rows, cols) holds a surface per pixel, negative for none; ``spectra`` (rows,
    cols, bands) what tells them apart; ``shadow`` (rows, cols) the shadowed share, 0 to 1.
    The largest surface comes first, then the one whose mean spectrum is furthest from those
    taken. With fewer surfaces than ``count``, the rest are the pixels whose spectrum is
    furthest from those taken.
    """
    values = _unit(spectra)
    lit = np.ones(values.shape[:2], dtype=bool) if shadow is None else _unit(shadow) < _SHADOWED
    found: list[tuple[int, int, int | None]] = []
    taken: list[NDArray[np.float64]] = []
    if labels is not None and (labels >= 0).any():
        kinds, sizes = np.unique(labels[labels >= 0], return_counts=True)
        big = sizes >= max(9, labels.size // 1000)
        if big.any():
            kinds, sizes = kinds[big], sizes[big]
        means = [values[labels == k].mean(axis=0) for k in kinds]
        order = [int(np.argmax(sizes))]
        while len(order) < min(count, len(kinds)):
            apart = [
                -1.0 if i in order else min(float(np.linalg.norm(m - means[j])) for j in order)
                for i, m in enumerate(means)
            ]
            order.append(int(np.argmax(apart)))
        for i in order:
            mask = labels == kinds[i]
            row, col = _deepest(mask, mask & lit if (mask & lit).any() else mask)
            found.append((row, col, int(kinds[i])))
            taken.append(values[row, col])
    while len(found) < min(count, values.shape[0] * values.shape[1]):
        apart_map: NDArray[np.float64] = np.zeros(values.shape[:2])
        if taken:
            distances = np.stack([np.linalg.norm(values - t, axis=-1) for t in taken])
            apart_map = np.asarray(distances.min(axis=0), dtype=np.float64)
        for row, col, _ in found:
            apart_map[row, col] = -1.0
        best = apart_map >= apart_map.max() - 1e-9
        row, col = _deepest(best, best)
        found.append((row, col, None if labels is None else int(labels[row, col])))
        taken.append(values[row, col])
    return found


def _names(extra: Mapping[str, Any], layer: str) -> dict[str, str]:
    listed = (extra.get("labels") or {}).get(layer)
    if isinstance(listed, list | tuple):
        return {str(i): str(name) for i, name in enumerate(listed)}
    if isinstance(listed, Mapping):
        return {str(k): str(v) for k, v in listed.items()}
    return {}


def _labels_of(product: ZarrProduct, step: int) -> tuple[str | None, NDArray[np.int64] | None]:
    for name in _LABEL_LAYERS:
        if name not in product:
            continue
        layer = product[name]
        data = layer[::step, ::step]
        if len(layer.shape) == 3:  # abundance: the material with the largest share
            share = np.nan_to_num(data)
            found = np.where(share.max(axis=-1) > 0, share.argmax(axis=-1), -1)
        else:
            found = np.where(data == layer.nodata, -1, data) if layer.nodata is not None else data
        return name, np.asarray(found, dtype=np.int64)
    return None, None


def pick_pixels(project: str | os.PathLike[str], product_id: str) -> PixelPicks:
    """Up to three pixels on clearly different materials of a product, the same every time.

    Raises:
        ProductNotFoundError, UnsafePathError.
    """
    with open_product(Path(project), product_id) as product:
        spectral = next((n for n in _SPECTRA_LAYERS if n in product), None)
        if spectral is None:
            return PixelPicks(label_layer=None, names={}, picks=())
        cube = product[spectral]
        step = max(1, -(-max(cube.shape[:2]) // _SEARCH_SIDE))
        layer, labels = _labels_of(product, step)
        shadow = (
            product["shadow_fraction"][::step, ::step] if "shadow_fraction" in product else None
        )
        spectra = cube[::step, ::step]
        if spectra.ndim == 2:
            spectra = spectra[:, :, None]
        extra = product.provenance.extra
        names = _names(extra, layer) if layer else {}
        picks = tuple(
            PickedPixel(
                row=row * step,
                col=col * step,
                value=value,
                name=None if value is None else names.get(str(value)),
            )
            for row, col, value in choose_pixels(labels, spectra, shadow)
        )
        return PixelPicks(label_layer=layer, names=names, picks=picks)
