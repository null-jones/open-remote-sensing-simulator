"""Which pixels of a product to look at first: a few on clearly different materials.

The choice depends only on the product, so it is the same every time. Its cost is bounded: the
search is over at most :data:`_SEARCH_PIXELS` pixels and :data:`_SEARCH_BANDS` bands, read one
chunk at a time, and the answer is remembered for as long as the product does not change.
"""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from orss.io import ZarrLayer, ZarrProduct
from orss.services.products import open_product, product_revision
from orss.truth.names import instance_name

__all__ = ["PickedPixel", "PixelPicks", "choose_pixels", "pick_pixels"]

PICK_COUNT: Final = 3
_SEARCH_PIXELS: Final = 66_000  # larger images are searched on every n-th pixel
_SEARCH_BANDS: Final = 60  # spread over the range
_READERS: Final = 4  # chunks decoded at once
_REMEMBERED: Final = 64  # products whose picks are kept
_HAS_DATA: Final = 0.9  # of the bands that have data anywhere
_ELSEWHERE: Final = 0.2  # of the image's diagonal, between picks on the same surface
_NEARLY: Final = 0.9  # as different as the most different, for a place to count
_DEPTH_PX: Final = 8  # deeper inside a surface than this is no better
_SHADOWED: Final = 0.2
_PURE: Final = 0.95  # a share of one material that is as good as all of it
_APART: Final = 0.08  # of the image's diagonal, between picked pixels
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


def _deepest(
    mask: NDArray[np.bool_],
    lit: NDArray[np.bool_],
    purity: NDArray[np.float64] | None,
    taken: list[tuple[int, int, int | None]],
    apart: float = _APART,
) -> tuple[int, int]:
    """The best pixel of ``mask`` to look at.

    It is lit, away from the pixels already taken, nearly as pure as the surface gets, then as
    deep inside as the rest (to :data:`_DEPTH_PX`), then nearest the middle of the image, then
    first in reading order. A wish that no pixel meets is dropped.
    """
    rows, cols = np.indices(mask.shape)
    gap = apart * float(np.hypot(*mask.shape))
    away = np.ones(mask.shape, dtype=bool)
    for row, col, _ in taken:
        away &= np.hypot(rows - row, cols - col) >= gap
    wanted = mask
    for wish in (lit, away):
        if (wanted & wish).any():
            wanted = wanted & wish
    if purity is not None:
        enough = min(_PURE, float(np.quantile(purity[wanted], 0.98)))
        wanted = wanted & (purity >= enough)
    inside = np.asarray(ndimage.distance_transform_edt(np.pad(mask, 1)), dtype=np.float64)
    depth = np.minimum(inside[1:-1, 1:-1], _DEPTH_PX)
    rows, cols = np.nonzero(wanted & (depth == depth[wanted].max()))
    centre = ((mask.shape[0] - 1) / 2, (mask.shape[1] - 1) / 2)
    off = (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2
    i = int(np.argmin(off))  # the first of equals: np.nonzero gives reading order
    return int(rows[i]), int(cols[i])


def choose_pixels(
    labels: NDArray[np.int64] | None,
    spectra: NDArray[Any],
    shadow: NDArray[Any] | None = None,
    purity: NDArray[Any] | None = None,
    count: int = PICK_COUNT,
    classes: NDArray[Any] | None = None,
) -> list[tuple[int, int, int | None]]:
    """``(row, col, label)`` of up to ``count`` pixels that differ clearly.

    ``labels`` (rows, cols) holds a surface per pixel, negative for none; ``spectra`` (rows,
    cols, bands) what tells them apart; ``shadow`` (rows, cols) the shadowed share and
    ``purity`` (rows, cols) the largest share of one material, both 0 to 1, ``classes`` (rows,
    cols) the semantic class of each pixel where ``labels`` are finer than classes.

    The largest surface comes first. Each next one has the greatest distance between its mean
    spectrum and those taken, times the fourth root of its area: a large surface that differs
    well counts for more than a small one that differs a little more. A surface of a class not
    yet taken comes before a second one of a taken class (not the paint of two cars while there
    is ground). With fewer surfaces than
    ``count``, the rest are the pixels whose spectrum is furthest from those taken, elsewhere
    in the image where that can be. A pixel without data (in more than a tenth of the bands that
    have data anywhere) is never one of them.
    """
    raw = np.asarray(spectra, dtype=np.float64)
    finite = np.isfinite(raw)
    somewhere = finite.any(axis=(0, 1))
    if not somewhere.any():
        return []
    valid = finite[:, :, somewhere].mean(axis=-1) >= _HAS_DATA
    if labels is not None:
        labels = np.where(valid, labels, -1)
    values = _unit(raw)
    lit = np.ones(values.shape[:2], dtype=bool) if shadow is None else _unit(shadow) < _SHADOWED
    pure = None if purity is None else _unit(purity)
    found: list[tuple[int, int, int | None]] = []
    taken: list[NDArray[np.float64]] = []
    if labels is not None and (labels >= 0).any():
        on = labels >= 0
        kinds, which, sizes = np.unique(labels[on], return_inverse=True, return_counts=True)
        # the mean spectrum of every surface at once: a mask of objects may hold thousands
        means = np.stack(
            [np.bincount(which, values[:, :, b][on], len(kinds)) for b in range(values.shape[2])],
            axis=1,
        ) / sizes[:, None].astype(np.float64)
        big = sizes >= max(9, labels.size // 1000)
        if big.any():
            kinds, sizes, means = kinds[big], sizes[big], means[big]
        of_class = np.zeros(len(kinds), dtype=np.int64)  # the class most of its pixels have
        if classes is not None:
            for i, kind in enumerate(kinds):
                seen, times = np.unique(np.asarray(classes)[labels == kind], return_counts=True)
                of_class[i] = seen[int(np.argmax(times))]
        order = [int(np.argmax(sizes))]
        nearest = np.full(len(kinds), np.inf)
        while len(order) < min(count, len(kinds)):
            nearest = np.minimum(nearest, np.linalg.norm(means - means[order[-1]], axis=1))
            worth = nearest * sizes.astype(np.float64) ** 0.25
            worth[order] = -1.0
            new = (worth >= 0) & ~np.isin(of_class, of_class[order])
            if new.any():
                worth[~new] = -1.0
            order.append(int(np.argmax(worth)))
        for i in order:
            row, col = _deepest(labels == kinds[i], lit, pure, found)
            found.append((row, col, int(kinds[i])))
            taken.append(values[row, col])
    rows, cols = np.indices(valid.shape)
    while len(found) < min(count, int(valid.sum())):
        apart_map: NDArray[np.float64] = np.zeros(valid.shape)
        if taken:
            distances = np.stack([np.linalg.norm(values - t, axis=-1) for t in taken])
            apart_map = np.asarray(distances.min(axis=0), dtype=np.float64)
        free = valid.copy()
        for row, col, _ in found:
            free[row, col] = False
        elsewhere = free.copy()
        for row, col, _ in found:
            elsewhere &= np.hypot(rows - row, cols - col) >= _ELSEWHERE * np.hypot(*valid.shape)
        # Elsewhere is only preferred among pixels about as different.
        most = float(apart_map[free].max())
        if (apart_map[elsewhere] >= _NEARLY * most).any():
            free = elsewhere
        best = free & (apart_map >= _NEARLY * float(apart_map[free].max()) - 1e-9)
        row, col = _deepest(best, lit, None, found, _ELSEWHERE)
        kind = None if labels is None or labels[row, col] < 0 else int(labels[row, col])
        found.append((row, col, kind))
        taken.append(values[row, col])
    return found


def _names(extra: Mapping[str, Any], layer: str) -> dict[str, str]:
    listed = (extra.get("labels") or {}).get(layer)
    if isinstance(listed, list | tuple):
        return {str(i): str(name) for i, name in enumerate(listed)}
    if isinstance(listed, Mapping):
        return {str(k): str(v) for k, v in listed.items()}
    return {}


def _sample(layer: ZarrLayer, step: int, bands: NDArray[np.intp] | None = None) -> NDArray[Any]:
    """Every ``step``-th pixel of a layer, in ``bands`` only, holding a few chunks at a time."""
    rows, cols = layer.shape[:2]
    deep = layer.shape[2:] if bands is None else (len(bands),)
    out = np.empty((len(range(0, rows, step)), len(range(0, cols, step)), *deep), layer.dtype)
    high, wide = layer.chunks[:2]

    def read(corner: tuple[int, int]) -> None:
        top, left = corner
        first_row, first_col = -top % step, -left % step
        block = layer[top : top + high, left : left + wide]
        part = block[first_row::step, first_col::step]
        if bands is not None:
            part = part[..., bands]
        row, col = (top + first_row) // step, (left + first_col) // step
        out[row : row + part.shape[0], col : col + part.shape[1]] = part

    corners = [(top, left) for top in range(0, rows, high) for left in range(0, cols, wide)]
    with ThreadPoolExecutor(_READERS) as readers:
        list(readers.map(read, corners))
    return out


def _labels_of(product: ZarrProduct, step: int) -> tuple[str | None, NDArray[np.int64] | None]:
    for name in _LABEL_LAYERS:
        if name not in product:
            continue
        layer = product[name]
        data = _sample(layer, step)
        if len(layer.shape) == 3:  # abundance: the material with the largest share
            share = np.nan_to_num(data)
            found = np.where(share.max(axis=-1) > 0, share.argmax(axis=-1), -1)
        else:
            found = np.where(data == layer.nodata, -1, data) if layer.nodata is not None else data
        return name, np.asarray(found, dtype=np.int64)
    return None, None


def _search(product: ZarrProduct) -> PixelPicks:
    # water has no surface reflectance: there the radiance says what a pixel is
    layers = ("radiance",) if "water_body" in product.provenance.extra else _SPECTRA_LAYERS
    spectral = next((n for n in layers if n in product), None)
    if spectral is None:
        return PixelPicks(label_layer=None, names={}, picks=())
    cube = product[spectral]
    rows, cols = cube.shape[:2]
    step = max(1, math.ceil(math.sqrt(rows * cols / _SEARCH_PIXELS)))
    layer, labels = _labels_of(product, step)
    shadow = _sample(product["shadow_fraction"], step) if "shadow_fraction" in product else None
    purity = None
    if "abundance" in product:
        purity = np.nan_to_num(_sample(product["abundance"], step)).max(axis=-1)
    bands = None
    if len(cube.shape) == 3:
        count = min(_SEARCH_BANDS, cube.shape[2])
        bands = np.unique(np.linspace(0, cube.shape[2] - 1, count).round().astype(np.intp))
    spectra = np.asarray(_sample(cube, step, bands), dtype=np.float64)
    if spectra.ndim == 2:
        spectra = spectra[:, :, None]
    names = _names(product.provenance.extra, layer) if layer else {}
    classes = None
    if layer in ("material_id", "abundance") and "class_mask" in product:
        classes = _sample(product["class_mask"], step)
    chosen = choose_pixels(labels, spectra, shadow, purity, classes=classes)
    table = product.provenance.extra.get("labels")
    if layer == "instance_mask" and isinstance(table, Mapping):  # copies are in ranges
        for _, _, value in chosen:
            if value is not None and (name := instance_name(table, value)) is not None:
                names[str(value)] = name
    picks = tuple(
        PickedPixel(
            row=row * step,
            col=col * step,
            value=value,
            name=None if value is None else names.get(str(value)),
        )
        for row, col, value in chosen
    )
    return PixelPicks(label_layer=layer, names=names, picks=picks)


_lock = threading.Lock()  # one search at a time: its memory is the bound
_found: OrderedDict[tuple[str, str, str], PixelPicks] = OrderedDict()


def pick_pixels(project: str | os.PathLike[str], product_id: str) -> PixelPicks:
    """Up to three pixels on clearly different materials of a product, the same every time.

    Raises:
        ProductNotFoundError, UnsafePathError.
    """
    key = (os.fspath(project), product_id, product_revision(project, product_id))
    with _lock:
        if key not in _found:
            with open_product(Path(project), product_id) as product:
                _found[key] = _search(product)
            while len(_found) > _REMEMBERED:
                _found.popitem(last=False)
        _found.move_to_end(key)
        return _found[key]
