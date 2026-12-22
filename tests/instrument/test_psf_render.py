"""WP-1.7d step 1: what the renderer's pixel is, measured on a rendered slanted edge.

The camera samples are uniform over the square pixel, so the image's MTF is the pixel's sinc
and a kernel must hold the rest of the blur only.
"""

from __future__ import annotations

import numpy as np
import pytest
from psf_kit import EDGE_ANGLE_DEG, slanted_edge_mtf

from orss.instrument import BlurModel, apply_blur, blur_kernel, pixel_mtf
from orss.render.camera import Camera
from orss.render.geometry import Instance, plane_mesh, transform_matrix
from orss.render.materials import Lambertian, constant_curve
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import build_scene

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


def rendered_edge(size: int) -> np.ndarray:
    """A bright sheet right of an edge 5 degrees from the image's columns, on darker ground."""
    matrix = transform_matrix((0.0, 0.0, 0.001), (0.0, 0.0, EDGE_ANGLE_DEG))
    a = np.radians(EDGE_ANGLE_DEG)
    matrix[:, :3] *= (1000.0, 1000.0, 1.0)
    matrix[0, 3], matrix[1, 3] = 500.0 * np.cos(a), 500.0 * np.sin(a)
    scene = build_scene(
        [plane_mesh()],
        [Instance(0, matrix, (0,), 1, 0)],
        [Lambertian(constant_curve(0.6)), Lambertian(constant_curve(0.1))],
        ground_material=1,
    )
    camera = Camera(size, size, gsd_m=0.5, altitude_m=2000.0)
    settings = RenderSettings(samples_per_pixel=64, max_depth=2, seed=1707, workers=1)
    renderer = Renderer(scene, camera, 30.0, 0.0, settings=settings)
    image = np.zeros((size, size))
    for block in renderer.transfer_blocks(np.array([450.0, 550.0])):
        rows, cols = block.shape
        r, c = block.row_offset, block.col_offset
        image[r : r + rows, c : c + cols] = block.k_dir[:, :, 0]
    return np.asarray((image - image.min()) / (image.max() - image.min()))


def test_the_renderers_pixel_is_a_square_box_and_the_blurred_edge_has_the_kernels_mtf() -> None:
    """64 stratified samples a pixel over about 90 rows leave far less than the 3 % of the L4
    criterion (seed 1707)."""
    model = BlurModel(sigma_across_px=0.4309, sigma_along_px=0.4309)
    kernel = blur_kernel(model)
    half = kernel.shape[0] // 2
    image = rendered_edge(96 + 2 * half)
    sharp = image[half:-half, half:-half]
    soft = apply_blur(image[:, :, None], kernel[None])[:, :, 0]
    a = np.radians(EDGE_ANGLE_DEG)
    fx, fy = 0.5 * np.cos(a), 0.5 * np.sin(a)
    assert slanted_edge_mtf(sharp, 0.5) == pytest.approx(float(pixel_mtf(fx, fy)), rel=0.03)
    f = np.arange(kernel.shape[0]) - half
    along = float((kernel.sum(axis=0) * np.cos(2 * np.pi * fx * f)).sum())
    applied = along * float((kernel.sum(axis=1) * np.cos(2 * np.pi * fy * f)).sum())
    # separable to well within the tolerance: a Gaussian
    assert slanted_edge_mtf(soft, 0.5) == pytest.approx(
        applied * float(pixel_mtf(fx, fy)), rel=0.03
    )
