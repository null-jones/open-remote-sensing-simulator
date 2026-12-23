"""The adapter of the tracing loop in Rust (ADR-0006, WP-1.16d1): what Python works out and
copies in, the ray batches it answers with the intersector, and what it takes back.

The Python tracer (:mod:`orss.render.tracer`) is the reference; every piece of the Rust loop is
tested against it (tests/render/test_rust_loop.py).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import SKY_AZIMUTH_BINS, SKY_ZENITH_EDGES_DEG, TabulatedSky
from orss.render.camera import Camera
from orss.render.sampling import SkyImportance

__all__ = ["camera_row", "importance_row", "sky_rows", "supported_sky"]


def supported_sky(bases: Sequence[SkyBasis]) -> bool:
    """Whether the core can evaluate every basis: the isotropic one and tabulated shapes."""
    return all(type(basis) in (IsotropicSky, TabulatedSky) for basis in bases)


def sky_rows(bases: Sequence[SkyBasis]) -> list[tuple[object, ...] | None]:
    """The bases as tables for the core (:func:`supported_sky`)."""
    rows: list[tuple[object, ...] | None] = []
    for basis in bases:
        if isinstance(basis, TabulatedSky):
            table = basis.table.ravel().tolist()
            rows.append(
                (basis.solar_azimuth_deg, list(SKY_ZENITH_EDGES_DEG), SKY_AZIMUTH_BINS, table)
            )
        else:
            rows.append(None)
    return rows


def importance_row(sky: SkyImportance) -> tuple[object, ...]:
    """The importance table, which Python builds, for the core."""
    return (
        sky.n_mu,
        sky.n_azimuth,
        sky.probability.tolist(),
        sky.row_probability.tolist(),
        sky.row_cumulative.tolist(),
        sky.column_cumulative.ravel().tolist(),
        float(sky.bin_solid_angle),
    )


def camera_row(camera: Camera, origin_m: np.ndarray, top_m: float) -> tuple[object, ...]:
    """The camera for the core: axes and position relative to ``origin_m`` (m), and the height
    ``max(top_m, 0) + 1`` above which downward rays are started."""
    right, up, forward = camera.axes
    position = camera.position_m - origin_m
    return (
        right.tolist(),
        up.tolist(),
        forward.tolist(),
        position.tolist(),
        float(camera.rows),
        float(camera.cols),
        float(camera.gsd_m),
        float(camera.altitude_m),
        camera.projection == "orthographic",
        max(float(top_m), 0.0) + 1.0,
    )
