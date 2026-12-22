"""The whole renderer against Mitsuba's own ``path`` integrator on one scene."""

import sys

import numpy as np
import pytest
from tests.render.render_helpers import curve, parts_scene, renders, settings, z_of_means

from orss.render.camera import Camera, direction_vector
from orss.render.geometry import box_mesh, plane_mesh, transform_matrix
from orss.render.materials import Lambertian
from orss.render.renderer import Renderer

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

pytestmark = pytest.mark.external

GROUND, BOX, PANEL = 0.4, 0.7, 0.55
SUN_ZENITH_DEG, SUN_AZIMUTH_DEG = 40.0, 135.0
SKY = 0.3  # sky radiance for a normal sun irradiance of 1
BOX_AT = ((0.6, 0.4, 0.75), (0.0, 0.0, 30.0), (1.0, 1.2, 1.5))
PANEL_AT = ((-0.9, -0.3, 0.8), (0.0, 55.0, 0.0), (1.6, 1.6, 1.0))


def placement(at, rotation, scale) -> np.ndarray:
    matrix = transform_matrix(at, rotation)
    matrix[:, :3] *= scale
    return matrix


def ours(seed: int) -> Renderer:
    box, panel = box_mesh(), plane_mesh()
    placed = [
        (box, placement(*BOX_AT), [0] * max(len(box.slots), 1)),
        (panel, placement(*PANEL_AT), [1]),
    ]
    materials = [Lambertian(curve("box", *[BOX] * 3)), Lambertian(curve("panel", *[PANEL] * 3))]
    return Renderer(
        parts_scene(placed, materials, ground=Lambertian(curve("ground", *[GROUND] * 3))),
        Camera(16, 16, 0.25, projection="orthographic"),
        SUN_ZENITH_DEG,
        SUN_AZIMUTH_DEG,
        settings=settings(samples_per_pixel=256, seed=seed, max_depth=24),
    )


def mitsuba_renders(seeds: np.ndarray) -> np.ndarray:
    mi = pytest.importorskip("mitsuba")
    mi.set_variant("metal_ad_mono" if sys.platform == "darwin" else "llvm_ad_mono")

    def grey(value: float) -> dict:
        reflectance = {"type": "uniform", "value": value}
        return {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": reflectance}}

    def to_world(at, rotation, scale):
        # Mitsuba's rectangle spans [-1, 1] and its cube [-1, 1]^3, ours half of that
        matrix = np.vstack([placement(at, rotation, scale), [0, 0, 0, 1]])
        return mi.ScalarTransform4f(matrix @ np.diag([0.5, 0.5, 0.5, 1.0]))

    look = mi.ScalarTransform4f().look_at(origin=[0, 0, 10], target=[0, 0, 0], up=[0, 1, 0])
    sun = direction_vector(SUN_ZENITH_DEG, SUN_AZIMUTH_DEG)
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 24, "rr_depth": 24},
            "sensor": {
                "type": "orthographic",
                "to_world": look @ mi.ScalarTransform4f().scale([2.0, 2.0, 1.0]),
                "film": {
                    "type": "hdrfilm",
                    "width": 16,
                    "height": 16,
                    "pixel_format": "luminance",
                    "rfilter": {"type": "box"},
                },
                "sampler": {"type": "independent", "sample_count": 2048},
            },
            "sun": {
                "type": "directional",
                "direction": [float(-x) for x in sun],
                "irradiance": {"type": "uniform", "value": 1.0},
            },
            "sky": {"type": "constant", "radiance": {"type": "uniform", "value": SKY}},
            "ground": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().scale([2000.0, 2000.0, 1.0]),
                "bsdf": grey(GROUND),
            },
            "box": {"type": "cube", "to_world": to_world(*BOX_AT), "bsdf": grey(BOX)},
            "panel": {"type": "rectangle", "to_world": to_world(*PANEL_AT), "bsdf": grey(PANEL)},
        }
    )
    images = [np.array(mi.render(scene, seed=int(s)), dtype=np.float64) for s in seeds]
    return np.stack([image[..., 0] for image in images])


def test_radiance_agrees_with_mitsubas_path_integrator():
    k_dir, k_sky = renders(ours, 8, 70)
    mine = k_dir[..., 0] + SKY * k_sky[:, 0, ..., 0]
    theirs = mitsuba_renders(np.random.SeedSequence(71).generate_state(8))
    # the shadows and the objects make the picture far from flat, so a turned or mirrored
    # image could not pass
    assert mine.mean(0).std() > 0.02
    blocks = [x.reshape(8, 4, 4, 4, 4).mean((2, 4)) for x in (mine, theirs)]
    assert np.abs(z_of_means(*blocks)).max() < 5
    np.testing.assert_allclose(blocks[0].mean(0), blocks[1].mean(0), rtol=0.02)
    assert mine.mean() == pytest.approx(theirs.mean(), rel=0.003, abs=0)
