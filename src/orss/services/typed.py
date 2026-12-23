"""How much of a pixel or area wears a spectrum that was typed in, not measured."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from orss.errors import InvalidProductError
from orss.io import ZarrProduct
from orss.services.products import MAX_REGION_SAMPLES, open_product

__all__ = ["TypedShare", "typed_share"]


class TypedShare(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    share: float | None = Field(
        description="Of the pixels asked about, 0 to 1; null where the product cannot tell."
    )
    materials: tuple[str, ...] = Field(description="The typed-in ones there, the largest first.")


_UNKNOWN = TypedShare(share=None, materials=())


def _listed(value: object) -> dict[str, str]:
    """Label value to name, from a list or a mapping; anything else names nothing."""
    if isinstance(value, list | tuple):
        return {str(i): str(name) for i, name in enumerate(value)}
    if isinstance(value, Mapping):
        return {str(k): str(v) for k, v in value.items()}
    return {}


def _window(product: ZarrProduct, name: str, window: tuple[slice, slice]) -> NDArray[Any]:
    layer = product[name]
    rows, cols = window
    deep = layer.shape[2] if len(layer.shape) == 3 else 1
    if (rows.stop - rows.start) * (cols.stop - cols.start) * deep > MAX_REGION_SAMPLES:
        raise InvalidProductError(f"the area is too large; ask for fewer pixels of {name!r}")
    return layer[rows, cols]


def _ordered(shares: Mapping[str, float]) -> tuple[str, ...]:
    return tuple(sorted((n for n, s in shares.items() if s > 0), key=lambda n: (-shares[n], n)))


def typed_share(
    project: str | os.PathLike[str],
    product_id: str,
    row: int,
    col: int,
    rows: int = 1,
    cols: int = 1,
) -> TypedShare:
    """The share of the window that wears typed-in spectra, all of them together.

    Read from ``abundance`` where there is one (the true shares within each pixel), else from
    ``material_id`` (whole pixels), else from ``class_mask`` (a pixel counts if its class wears
    any typed-in spectrum). A product that does not record which spectra were typed in, or has
    none of these layers, gives a null share.

    Raises:
        ProductNotFoundError, UnsafePathError, InvalidProductError (a window outside the image).
    """
    with open_product(Path(project), product_id) as product:
        high, wide = product.rows, product.cols
        if not (0 <= row < high and 0 <= col < wide and rows >= 1 and cols >= 1):
            raise InvalidProductError(f"the window must lie in the {high} x {wide} image")
        window = (slice(row, min(row + rows, high)), slice(col, min(col + cols, wide)))
        extra = product.provenance.extra
        settings = extra.get("settings")
        typed = settings.get("typed_materials") if isinstance(settings, Mapping) else None
        if not isinstance(settings, Mapping) or not isinstance(typed, list | tuple):
            return _UNKNOWN
        typed_names = {str(n) for n in typed}
        labels = extra.get("labels")
        labels = labels if isinstance(labels, Mapping) else {}
        if "abundance" in product and labels.get("abundance"):
            names = _listed(labels["abundance"])
            part = np.nan_to_num(np.asarray(_window(product, "abundance", window), np.float64))
            mean = part.reshape(-1, part.shape[-1]).mean(axis=0)
            found = {
                names[str(i)]: float(s)
                for i, s in enumerate(mean)
                if names.get(str(i)) in typed_names
            }
            return TypedShare(share=min(1.0, sum(found.values())), materials=_ordered(found))
        by_class = settings.get("typed_classes")
        by_class = by_class if isinstance(by_class, Mapping) else {}
        for layer in ("material_id", "class_mask"):
            names = _listed(labels.get(layer))
            if layer not in product or not names:
                continue
            values, counts = np.unique(_window(product, layer, window), return_counts=True)
            total = int(counts.sum())
            share = 0.0
            found = {}
            for value, count in zip(values.tolist(), counts.tolist(), strict=True):
                name = names.get(str(value))
                if name is None:
                    continue
                listed = [name] if layer == "material_id" else by_class.get(name)
                worn = listed if isinstance(listed, list | tuple) else []
                worn = [str(w) for w in worn if str(w) in typed_names]
                if worn:
                    share += count / total
                    for w in worn:
                        found[w] = found.get(w, 0.0) + count / total
            return TypedShare(share=min(1.0, share), materials=_ordered(found))
        return _UNKNOWN
