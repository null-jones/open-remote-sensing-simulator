"""What every way of assembling a run does with its traced tiles.

The run that holds the whole image (:mod:`~orss.services.run.pipeline`), the one written as
its tiles come (:mod:`~orss.services.run.streamed`, with or without blur) and the first pass
(:mod:`~orss.services.run.first_pass`) trace tiles the same way and pack what they give the
same way. This module imports none of them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.views import ViewNode
from orss.io import LayerKind
from orss.render.assembly import Environment
from orss.render.renderer import NoiseSamples, relative_standard_error
from orss.render.transfer import TransferBlock
from orss.render.view_assembly import ViewAssembler
from orss.services.run.renderer import RenderTile, Window
from orss.services.run.views import FrameViews

__all__ = [
    "TRUTH_DESCRIPTIONS",
    "TRUTH_LAYERS",
    "put_noise",
    "put_transfer",
    "relative_noise",
    "trace_tiles",
    "transfer_block",
    "truth_key",
    "view_assembler",
]

TRUTH_LAYERS = {
    # output name: (renderer key, dtype, kind, unit, nodata)
    "instance_mask": ("instance_id", np.int32, LayerKind.MASK, "1", -1),
    "class_mask": ("class_index", np.int16, LayerKind.MASK, "1", -1),
    "material_id": ("material_index", np.int16, LayerKind.MASK, "1", -1),
    "abundance": ("abundance", np.float32, LayerKind.TRUTH, "1", None),
    "shadow_fraction": ("shadow_fraction", np.float32, LayerKind.TRUTH, "1", None),
    "height": ("height_m", np.float32, LayerKind.TRUTH, "m", None),
    "ground_elevation": ("ground_elevation_m", np.float32, LayerKind.TRUTH, "m", None),
    "water_depth": ("water_depth_m", np.float32, LayerKind.TRUTH, "m", np.nan),
    "water_depth_below": ("water_depth_below_m", np.float32, LayerKind.TRUTH, "m", np.nan),
}
TRUTH_DESCRIPTIONS = {
    "water_depth": "Truth: depth of the water where the refracted view meets the bottom, below "
    "the water level (what the pixel shows); NaN off water",
    "water_depth_below": "Truth: depth of the water straight below where the view meets the "
    "surface (at the pixel's place on a map); NaN off water",
}

#: A place in an array of pixels: its rows and its columns.
Place = tuple[slice, slice]
_WHOLE: Place = (slice(None), slice(None))


def truth_key(name: str) -> str:
    """The renderer's name of a truth array."""
    return name if name == "surface_reflectance" else TRUTH_LAYERS[name][0]


def trace_tiles(
    render: Callable[[Window], RenderTile],
    windows: Sequence[Window],
    workers: int,
    check_cancelled: Callable[[], None] | None,
    take: Callable[[Window, RenderTile], None],
    before: Callable[[int], None] | None = None,
) -> None:
    """Trace ``windows``, ``workers`` at a time, and give each tile to ``take`` in their order.

    ``check_cancelled`` is called while tiles are traced, and ``before`` with the number of
    tiles done before each group.
    """
    pool = ThreadPoolExecutor(workers)
    try:
        for start in range(0, len(windows), workers):
            if before is not None:
                before(start)
            group = windows[start : start + workers]
            pending = [pool.submit(render, window) for window in group]
            while check_cancelled and wait(pending, timeout=0.2).not_done:
                check_cancelled()
            for window, future in zip(group, pending, strict=True):
                take(window, future.result())
    finally:
        pool.shutdown(cancel_futures=True)


def put_transfer(
    into: NDArray[Any], rendered: TransferBlock, at: Place = _WHOLE, of: Place = _WHOLE
) -> None:
    """Copy the pixels ``of`` a tile's transfer to ``at`` of ``(rows, cols, 1 + bases, K)``."""
    into[(*at, 0)] = rendered.k_dir[of]
    for j, k_sky in enumerate(rendered.k_sky):
        into[(*at, 1 + j)] = k_sky[of]


def transfer_block(
    part: NDArray[Any], wavelength_nm: NDArray[np.float64], row: int, column: int = 0
) -> TransferBlock:
    """The block that ``part``, packed by :func:`put_transfer`, holds; its first pixel is at
    ``row``, ``column`` of the image."""
    values = np.asarray(part, dtype=np.float64)
    return TransferBlock(
        wavelength_nm=wavelength_nm,
        k_dir=values[:, :, 0],
        k_sky=np.moveaxis(values[:, :, 1:], 2, 0),
        row_offset=row,
        col_offset=column,
    )


def put_noise(
    into: NDArray[Any], noise: NoiseSamples, at: Place = _WHOLE, of: Place = _WHOLE
) -> None:
    """Copy the pixels ``of`` a tile's noise estimates to ``at`` of
    ``(rows, cols, groups, 1 + bases, K)``."""
    into[(*at, slice(None), 0)] = np.moveaxis(noise.k_dir, 0, 2)[of]
    into[(*at, slice(None), slice(1, None))] = np.moveaxis(noise.k_sky, (0, 1), (2, 3))[of]


def relative_noise(
    samples: NDArray[Any],
    factors: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    wavelength_nm: tuple[float, ...],
) -> NDArray[Any]:
    """Standard error of the radiance relative to it, ``(rows, cols, K)``, from estimates
    packed by :func:`put_noise` and the factors of
    :func:`~orss.services.run.accuracy.assembly_factors`."""
    moved = np.moveaxis(np.asarray(samples), (2, 3), (0, 1))
    estimates = NoiseSamples(np.asarray(wavelength_nm), moved[:, 0], moved[:, 1:])
    sun, sky, offset = factors
    return relative_standard_error(estimates, sun=sun, sky=sky, offset=offset)


def view_assembler(
    nodes: dict[ViewNode, AtmosphereTables],
    tables: AtmosphereTables,
    views: FrameViews | None,
    environment: Environment,
) -> ViewAssembler | None:
    """The assembly with each pixel's own view; None where one view serves the frame."""
    if views is None:
        return None
    return ViewAssembler(
        nodes, tables, environment, views.u, views.v, views.zenith_deg, views.azimuth_deg
    )
