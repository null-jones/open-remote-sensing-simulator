"""Leaves: a closed form for a leaf sheet, and spectra paired from material packs."""

import math

import numpy as np
import pytest
from packkit import GRID, direct_pack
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
from orss.render.scene import PackResolver, compile_scene
from orss.scene.spec import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

RHO = np.array([0.1, 0.3, 0.45])
TAU = np.array([0.05, 0.35, 0.45])
GROUND = np.array([0.3, 0.2, 0.5])
SUN_DEG = 30.0
NEEDED = (450.0, 900.0)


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


def packs() -> tuple:
    reflectance = direct_pack(8, GRID, seed=1, level=None)
    through = direct_pack(8, GRID, seed=2, level=0.9)
    pairs = {f"sp:s{i:07d}": f"sp:s{i:07d}" for i in range(8)}
    return reflectance, through, pairs


def test_pack_spectra_are_drawn_by_class_and_paired():
    reflectance, through, pairs = packs()
    resolver = PackResolver(reflectance, transmittance=through, pairs=pairs, needed_nm=NEEDED)
    drawn = resolver.draw("vegetation", np.random.default_rng(3))
    again = resolver.draw("vegetation", np.random.default_rng(3))
    assert drawn.key == again.key
    assert reflectance.get(drawn.key).record.class_name == "vegetation"
    np.testing.assert_allclose(drawn.values, reflectance.get(drawn.key).values, rtol=1e-6)
    paired = resolver.transmittance(drawn)
    assert paired is not None
    # reflectance plus transmittance never above 1, and said so where the data broke it
    assert (drawn.key in resolver.issues) == bool(np.any(drawn.values + 0.9 > 1 + 1e-6))
    np.testing.assert_allclose(paired.values, np.minimum(0.9, 1.0 - drawn.values), rtol=1e-6)
    assert PackResolver(reflectance, needed_nm=NEEDED).transmittance(drawn) is None


def test_pack_resolver_refuses_what_it_cannot_serve():
    with pytest.raises(RenderError, match="MaterialPack"):
        PackResolver(object())
    with pytest.raises(RenderError, match=r"paint\.\*"):
        PackResolver(packs()[0], needed_nm=NEEDED).draw("paint.*", np.random.default_rng(0))


def test_only_thin_geometry_becomes_a_leaf():
    reflectance, through, pairs = packs()
    name = "sp:s0000000"
    scene = SceneSpec.model_validate(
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
    resolver = PackResolver(reflectance, transmittance=through, pairs=pairs, needed_nm=NEEDED)
    compiled = compile_scene(scene, resolver=resolver)
    by_instance = {
        i.instance_id: compiled.materials.materials[i.materials[0]] for i in compiled.instances
    }
    assert isinstance(by_instance[1], BiLambertian)
    assert isinstance(by_instance[2], Lambertian)
    # an endless ground has nothing below it: opaque
    assert isinstance(compiled.materials.materials[compiled.ground_material], Lambertian)


def test_a_resolver_that_does_not_know_the_run_refuses_to_draw():
    resolver = PackResolver(packs()[0])
    assert not resolver.bound
    with pytest.raises(RenderError, match="needed_nm"):
        resolver.draw("vegetation", np.random.default_rng(0))
    resolver.bind(NEEDED)
    assert resolver.draw("vegetation", np.random.default_rng(0)).key.startswith("sp:")
