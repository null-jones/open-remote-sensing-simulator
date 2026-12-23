"""The adapter of the tracing loop in Rust (ADR-0006, WP-1.16d1): what Python works out and
copies in, the ray batches it answers with the intersector, and what it takes back.

The Python tracer (:mod:`orss.render.tracer`) is the reference; every piece of the Rust loop is
tested against it (tests/render/test_rust_loop.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np

from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import SKY_AZIMUTH_BINS, SKY_ZENITH_EDGES_DEG, TabulatedSky
from orss.render.camera import Camera
from orss.render.geometry import Geometry
from orss.render.intersect import Hits
from orss.render.sampling import SkyImportance

__all__ = ["camera_row", "compile_scene", "hit_tables", "importance_row", "sky_rows", "supported_sky"]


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


def _as(values: np.ndarray, dtype: type) -> np.ndarray:
    return np.ascontiguousarray(values, dtype).ravel()


def geometry_tables(geometry: Geometry) -> dict[str, np.ndarray]:
    """The arrays of ``geometry`` in the types the core reads."""
    return {
        "v0": _as(geometry.v0, np.float64),
        "e1": _as(geometry.e1, np.float64),
        "e2": _as(geometry.e2, np.float64),
        "normals": _as(geometry.normals, np.float64),
        "smooth": _as(geometry.smooth, np.uint8),
        "uvs": _as(geometry.uvs, np.float64),
        "slot": _as(geometry.slot, np.uint32),
        "face_offset": _as(geometry.face_offset, np.uint32),
        "mesh_of": _as(geometry.mesh_of, np.uint32),
        "linear": _as(geometry.linear, np.float64),
        "translation": _as(geometry.translation, np.float64),
        "normal_matrix": _as(geometry.normal_matrix, np.float64),
        "slot_offset": _as(geometry.slot_offset, np.uint32),
        "instance_id": _as(geometry.instance_id, np.int64),
        "class_index": _as(geometry.class_index, np.uint32),
        "material": _as(geometry.material_table, np.uint32),
    }


def hit_tables(found: Hits) -> dict[str, np.ndarray]:
    """What the intersector found, in the types the core reads."""
    return {
        "index": _as(found.index, np.int64),
        "t": _as(found.t, np.float32),
        "instance": _as(found.instance, np.int64),
        "face": _as(found.face, np.int64),
        "u": _as(found.u, np.float32),
        "v": _as(found.v, np.float32),
    }


def compile_scene(
    core: ModuleType,
    geometry: Geometry,
    *,
    ground_material: int,
    ground_class: int,
    n_materials: int,
    n_classes: int,
) -> Any:
    """The scene's tables in the core (``orss_core.Scene``), copied once."""
    return core.Scene(
        geometry_tables(geometry),
        ground_material=ground_material,
        ground_class=ground_class,
        ground_origin_m=geometry.origin_m[:2].tolist(),
        n_materials=n_materials,
        n_classes=n_classes,
    )
