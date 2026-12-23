"""Flat scenes render as they did before repeated meshes were stored once (WP-1.18).

The first values were made by the code of main at cc161a3, before instancing. WP-1.10h changed
every image (random numbers keyed by pixel, sample and bounce, sky directions by brightness
times cosine, the shadow split and linked noise groups) and the values were made again; over 48
seeds the sums agree with the old code's (|z| < 0.4, 2 parts in 10,000). The exact hash
holds on macOS arm64 with the locked packages, where it was made; the last bit of Embree and
NumPy differs on other machines, so there the sums are compared within a tolerance.
"""

from __future__ import annotations

import hashlib
import platform
import sys

import numpy as np
import pytest
from tests.render.render_helpers import (
    WL,
    curve,
    parts_scene,
    plane,
    settings,
    small_camera,
)

from orss.render.geometry import box_mesh, sphere_mesh, transform_matrix
from orss.render.materials import Lambertian
from orss.render.renderer import Renderer

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

#: SHA-256 of every array below, in order
HASH = "3cab3a643bfd7107be9ec0721342c568c23b85b0b03751367868401339dcda20"
#: sums of k_dir and k_sky over the image, per wavelength
SUMS = (
    (34.47933333223227, 54.5029853062224, 80.03708356443894),
    (144.73737389966846, 229.24996869266033, 336.67947748303413),
)


def _arrays() -> list[np.ndarray]:
    """A tilted plate, two boxes and a sphere over the ground, seen off nadir; some placed
    more than once, so that the route has something to choose."""
    grey = Lambertian(curve("a", 0.2, 0.5, 0.8))
    red = Lambertian(curve("b", 0.7, 0.3, 0.1))
    ball = sphere_mesh(2)
    placed = [
        (*plane(2.0, 0.8, (30, 0, 0)), [1]),
        (box_mesh(), transform_matrix((1.0, 1.0, 0.5), (0, 0, 30)), [0]),
        (box_mesh(), transform_matrix((-1.0, -1.0, 0.5), (0, 0, 70)), [1]),
        (ball, transform_matrix((-1.0, 1.0, 0.6), scale=(0.6, 0.6, 0.6)), [1]),
        (ball, transform_matrix((1.2, -1.0, 0.4), scale=(0.4, 0.4, 0.4)), [0]),
    ]
    renderer = Renderer(
        parts_scene(placed, [grey, red], grey),
        small_camera(24, 24, 0.2, view_zenith_deg=20.0),
        40.0,
        120.0,
        settings=settings(samples_per_pixel=8, seed=11, workers=1),
    )
    assert renderer.intersector.name == "embree"
    out: list[np.ndarray] = []
    for tile in renderer.tiles():
        transfer, truth = tile.transfer(WL), tile.truth
        out += [transfer.k_dir, transfer.k_sky]
        out += [truth.instance_id, truth.class_id, truth.material_abundance]
        out += [truth.shadow_fraction, truth.height_m]
    return out


def test_a_flat_scene_is_as_before():
    arrays = _arrays()
    k_dir = sum(a.sum(axis=(0, 1)) for a in arrays[0::7])
    k_sky = sum(a.sum(axis=(0, 1, 2)) for a in arrays[1::7])
    assert k_dir == pytest.approx(np.array(SUMS[0]), rel=2e-3, abs=0)
    assert k_sky == pytest.approx(np.array(SUMS[1]), rel=2e-3, abs=0)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        digest = hashlib.sha256()
        for array in arrays:
            digest.update(np.ascontiguousarray(array).tobytes())
        assert digest.hexdigest() == HASH
