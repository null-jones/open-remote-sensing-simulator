"""Helpers shared by the renderer's tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from orss.render.camera import Camera
from orss.render.geometry import Instance, TriangleMesh, plane_mesh, transform_matrix
from orss.render.materials import Curve, Lambertian, Material, constant_curve
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import RenderScene, build_scene

WL = np.array([450.0, 550.0, 850.0])


def curve(name: str, *values: float) -> Curve:
    """A spectrum with the given values at :data:`WL`."""
    return Curve(name, WL, np.array(values))


def parts_scene(
    placed: list[tuple[TriangleMesh, np.ndarray, list[int]]],
    materials: list[Material],
    ground: Material | None = None,
) -> RenderScene:
    """A scene of (mesh, matrix, material indices) with a ground (default black)."""
    materials = [*materials, ground or Lambertian(constant_curve(0.0))]
    meshes = [p[0] for p in placed]
    instances = [
        Instance(i, matrix, tuple(slots), i + 1, 0) for i, (_, matrix, slots) in enumerate(placed)
    ]
    return build_scene(meshes, instances, materials, ground_material=len(materials) - 1)


def plane(size: float, height: float, rotation=(0.0, 0.0, 0.0), at=(0.0, 0.0)) -> tuple:
    matrix = transform_matrix((at[0], at[1], height), rotation)
    matrix[:, :3] *= (size, size, 1.0)
    return plane_mesh(), matrix


def renders(
    make: Callable[[int], Renderer], count: int, entropy: int
) -> tuple[np.ndarray, np.ndarray]:
    """(K_dir, K_sky) of ``count`` renders with seeds hashed from ``entropy``, stacked."""
    seeds = np.random.SeedSequence(entropy).generate_state(count)
    dirs, skies = [], []
    for seed in seeds:
        renderer = make(int(seed))
        rows, cols = renderer.image_shape
        k_dir = np.zeros((rows, cols, len(WL)))
        k_sky = np.zeros((len(renderer.sky_bases), rows, cols, len(WL)))
        for block in renderer.transfer_blocks(WL):
            r, c = block.row_offset, block.col_offset
            h, w = block.shape
            k_dir[r : r + h, c : c + w] = block.k_dir
            k_sky[:, r : r + h, c : c + w] = block.k_sky
        dirs.append(k_dir)
        skies.append(k_sky)
    return np.stack(dirs), np.stack(skies)


def z_of_means(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """z-scores between two sets of independent values, renders along the first axis."""
    error = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    difference = a.mean(0) - b.mean(0)
    scale = np.abs(a.mean(0)) + np.abs(b.mean(0))
    # rounding, where both are exact
    return np.where(
        np.abs(difference) <= 1e-5 * scale + 1e-9, 0.0, difference / np.maximum(error, 1e-30)
    )


def small_camera(rows: int = 8, cols: int = 8, gsd: float = 0.5, **kw) -> Camera:
    return Camera(rows, cols, gsd, **kw)


def settings(**kw) -> RenderSettings:
    return RenderSettings(**{"samples_per_pixel": 16, "max_depth": 12, **kw})
