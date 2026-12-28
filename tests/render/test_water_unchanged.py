"""WP-8.2: a scene without water gives the same bytes as before water was added (ADR-0009).

The hashes were made by the code before water (commit 2301b9be, which has the column only). Like
:mod:`tests.render.test_flat_unchanged`, the exact hash holds on macOS arm64 with the locked
packages; elsewhere the sums are compared within a tolerance.

The hash of ``materials`` is of WP-1.16h, which multiplies a history's spectra in the order of
their symbols: it moved in the last bit of the transfer.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, small_camera
from tests.render.test_layered import NOISE, compiled, document, layered

from orss.atmosphere.sky import TabulatedSky
from orss.render.geometry import box_mesh, sphere_mesh, transform_matrix
from orss.render.materials import BiLambertian, Gloss, Lambertian, Specular, constant_curve
from orss.render.renderer import Renderer

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

SKY = TabulatedSky(0.0, [[1 + np.cos(np.radians(10 * k + 5)) for k in range(36)]] * 13)


def _plain() -> Renderer:
    placed = [
        (*plane(2.0, 0.6, (25, 0, 0)), [1]),
        (box_mesh(), transform_matrix((1.0, -0.5, 0.5), (0, 0, 40)), [0]),
        (sphere_mesh(2), transform_matrix((-1.0, 1.0, 0.6), scale=(0.6, 0.6, 0.6)), [1]),
    ]
    grey = Lambertian(curve("a", 0.2, 0.5, 0.8))
    red = Lambertian(curve("b", 0.7, 0.3, 0.1))
    return Renderer(
        parts_scene(placed, [grey, red], grey),
        small_camera(16, 16, 0.25, view_zenith_deg=25.0, view_azimuth_deg=200.0),
        35.0,
        80.0,
        settings=settings(samples_per_pixel=8, seed=5, workers=1, surface_reflectance=True),
    )


def _materials() -> Renderer:
    wavelength = np.array([400.0, 900.0])
    metal = Specular.metal("steel", _constant(2.0, 3.0), 0.1, wavelength)
    gloss = Gloss(curve("g", 0.3, 0.4, 0.5), constant_curve(0.04), 0.2)
    leaf = BiLambertian(curve("r", 0.1, 0.2, 0.45), curve("t", 0.1, 0.1, 0.4))
    placed = [
        (box_mesh(), transform_matrix((1.0, 0.5, 0.5), (0, 0, 20)), [0]),
        (box_mesh(), transform_matrix((-1.0, 0.0, 0.5), (0, 0, 60)), [1]),
        (*plane(1.5, 1.4, (10, 20, 0), (0.0, -0.8)), [2]),
    ]
    return Renderer(
        parts_scene(placed, [metal, gloss, leaf], Lambertian(curve("c", 0.3, 0.3, 0.3))),
        small_camera(16, 16, 0.25, view_zenith_deg=15.0),
        40.0,
        150.0,
        sky_bases=(_isotropic(), SKY),
        settings=settings(samples_per_pixel=8, seed=9, workers=1),
    )


def _layers() -> Renderer:
    doc = document(layered(NOISE), wall="low")
    return Renderer(
        compiled(doc, seed=2),
        small_camera(16, 16, 0.3, view_zenith_deg=10.0),
        40.0,
        150.0,
        settings=settings(samples_per_pixel=8, seed=3, workers=1),
    )


def _constant(n: float, k: float) -> Any:
    from orss.render.optical_constants import OpticalConstants

    return OpticalConstants(
        "made up",
        "test",
        "none",
        lambda w: np.full(np.shape(w), n),
        lambda w: np.full(np.shape(w), k),
    )


def _isotropic() -> Any:
    from orss.atmosphere.model import IsotropicSky

    return IsotropicSky()


def _arrays(make: Callable[[], Renderer]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for tile in make().tiles():
        transfer, truth = tile.transfer(WL), tile.truth
        out += [transfer.k_dir, transfer.k_sky]
        out += [truth.instance_id, truth.class_id, truth.material_abundance]
        out += [truth.shadow_fraction, truth.height_m]
    return out


#: name -> (scene, SHA-256, sums of k_dir and of k_sky at each wavelength)
SCENES: dict[str, tuple[Callable[[], Renderer], str, tuple[tuple[float, ...], ...]]] = {
    "plain": (
        _plain,
        "54104cea27bb6046480672af8782904ae9a03489f0f17a1f9353e8b32729abe7",
        (
            (16.57138695600588, 26.477041015175928, 38.68831557329031),
            (69.738430082798, 105.0645310729742, 150.6324420645833),
        ),
    ),
    "materials": (
        _materials,
        "e1e4027f97dd862936392dc2da14f2687819df19edaa88356d27a502f99de460",
        (
            (13.887285394645005, 14.955327620817116, 18.194182654697215),
            (130.02142008394003, 139.3257593214512, 164.96405437588692),
        ),
    ),
    "layers": (
        _layers,
        "a6d9f6dc7000408baa244d14e0fbffe5166c95008512708b3fdb9f9b3d2a7579",
        (
            (21.54840834112474, 21.54840834112474, 21.54840834112474),
            (72.43057846277952, 72.43057846277952, 72.43057846277952),
        ),
    ),
}


# the digest pins the Python tracer's bytes
@pytest.mark.usefixtures("python_tracer")
@pytest.mark.parametrize("name", sorted(SCENES))
def test_wp82_a_scene_without_water_is_as_before(name: str) -> None:
    make, expected, sums = SCENES[name]
    arrays = _arrays(make)
    k_dir = sum(a.sum(axis=(0, 1)) for a in arrays[0::7])
    k_sky = sum(a.sum(axis=(0, 1, 2)) for a in arrays[1::7])
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    assert k_dir == pytest.approx(np.array(sums[0]), rel=2e-3, abs=0)
    assert k_sky == pytest.approx(np.array(sums[1]), rel=2e-3, abs=0)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert digest.hexdigest() == expected
