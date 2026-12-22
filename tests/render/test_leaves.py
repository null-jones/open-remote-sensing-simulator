"""Leaves: a closed form for a leaf sheet, and which geometry is two-sided."""

import math

import numpy as np
import pytest
from tests.render.render_helpers import (
    curve,
    parts_scene,
    plane,
    renders,
    settings,
    small_camera,
    z_of_means,
)

from orss.errors import RenderError
from orss.render.materials import BiLambertian, Lambertian
from orss.render.renderer import Renderer
from orss.render.scene import compile_scene
from orss.scene.spec import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

RHO = np.array([0.1, 0.3, 0.45])
TAU = np.array([0.05, 0.35, 0.45])
GROUND = np.array([0.3, 0.2, 0.5])
SUN_DEG = 30.0


def sheet(rho: np.ndarray, tau: np.ndarray) -> Renderer:
    def make(seed: int) -> Renderer:
        leaf = BiLambertian(curve("leaf-r", *rho), curve("leaf-t", *tau))
        scene = parts_scene(
            [(*plane(200.0, 1.0), [0])], [leaf], ground=Lambertian(curve("soil", *GROUND))
        )
        return Renderer(
            scene,
            small_camera(4, 4),
            SUN_DEG,
            135.0,
            settings=settings(samples_per_pixel=256, seed=seed, max_depth=24),
        )

    return make


def test_a_leaf_sheet_over_ground_matches_the_closed_form():
    """R = rho + tau^2 r / (1 - rho r); radiance = irradiance R / pi (sheet and ground endless)."""
    k_dir, k_sky = renders(sheet(RHO, TAU), 8, 40)
    total = RHO + TAU**2 * GROUND / (1.0 - RHO * GROUND)
    for stack, truth in (
        (k_dir, total * math.cos(math.radians(SUN_DEG)) / math.pi),
        (k_sky[:, 0], total),
    ):
        values = stack.mean((1, 2))  # one value per render
        error = values.std(0, ddof=1) / math.sqrt(len(values))
        assert np.all(np.abs(values.mean(0) - truth) <= 5 * error + 1e-4 * truth)
        assert np.all(np.abs(values.mean(0) / truth - 1) < 0.01)


def test_a_black_leaf_over_ground_is_black():
    k_dir, k_sky = renders(sheet(RHO * 0, TAU * 0), 2, 41)
    assert k_dir.max() == 0.0
    assert k_sky.max() == 0.0
    assert z_of_means(k_dir, k_dir).max() == 0.0


class Paired:
    """A resolver whose every spectrum is a leaf with a measured transmittance."""

    def spectrum(self, spectrum_id):
        return curve(spectrum_id, *RHO)

    def draw(self, class_id, rng):
        return self.spectrum(class_id)

    def transmittance(self, reflectance):
        return curve(f"t-{reflectance.key}", *TAU)


def leaf_scene(name: str) -> SceneSpec:
    """A sheet (two-sided) and a box of one library material."""
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
            "ground": {"material": "leafy", "semantic_class": "soil"},
            "materials": {"leafy": {"reflectance": {"type": "library", "spectrum_ids": [name]}}},
            "objects": {
                kind: {
                    "geometry": geometry,
                    "transform": {"translation_m": [x, 0, 1]},
                    "material": "leafy",
                    "semantic_class": "plant",
                    "instance_id": x + 1,
                }
                for x, (kind, geometry) in enumerate(
                    (
                        ("sheet", {"type": "plane", "size_m": [1, 1]}),
                        ("block", {"type": "box", "size_m": [1, 1, 1]}),
                    )
                )
            },
        }
    )


def test_only_thin_geometry_becomes_a_leaf():
    scene = leaf_scene("sp:s0000000")
    compiled = compile_scene(scene, resolver=Paired())
    by_instance = {
        i.instance_id: compiled.materials.materials[i.materials[0]] for i in compiled.instances
    }
    assert isinstance(by_instance[1], BiLambertian)
    assert isinstance(by_instance[2], Lambertian)
    # an endless ground has nothing below it: opaque
    assert isinstance(compiled.materials.materials[compiled.ground_material], Lambertian)


class SameKey(Paired):
    """A wrong resolver: the transmittance carries the reflectance's key."""

    def transmittance(self, reflectance):
        return curve(reflectance.key, *TAU)


def test_one_key_for_two_different_spectra_is_refused_naming_both_uses():
    with pytest.raises(RenderError, match="key 'sp:x'") as failure:
        compile_scene(leaf_scene("sp:x"), resolver=SameKey())
    message = str(failure.value)
    assert "the reflectance of material 'leafy'" in message
    assert "the transmittance of material 'leafy'" in message


def test_equal_spectra_may_share_a_key():
    leaf = BiLambertian(curve("same", *RHO), curve("same", *RHO))
    built = parts_scene([(*plane(1.0, 1.0), [0])], [leaf])
    assert built.labels.spectra.count("same") == 1
