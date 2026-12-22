"""WP-1.10g: at the camera hit of a layered surface every diffuse material there is recorded,
not one picked.

The oracle for the radiance is the closed form on flat ground, and for everything else the same
renderer with the averaging switched off (one material picked at every hit), which has the same
expectation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, renders, settings, small_camera, z_of_means

from orss.render import tracer
from orss.render.materials import BiLambertian, Gloss, MaterialTable, Mixture
from orss.render.renderer import Renderer
from orss.render.scene import RenderScene, compile_scene
from orss.scene.spec.models import SceneSpec

SUN = (40.0, 150.0)
RHO = {"low": 0.15, "high": 0.75, "paint": 0.45, "grey": 0.3}


def document(*, wall: bool) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": SUN[0], "solar_azimuth_deg": SUN[1]},
        "ground": {"material": "worn"},
        "materials": {
            **{name: {"reflectance": value} for name, value in RHO.items()},
            "worn": {
                "type": "layered",
                # an even blend everywhere, so that every hit has something to choose between
                "base": {
                    "blend": [
                        {"material": "low", "share": 0.5},
                        {"material": "high", "share": 0.5},
                    ],
                    "sharpness": 0,
                },
                "layers": [
                    {"type": "noise", "material": "high", "coverage": 0.4, "scales_m": [1.5, 0.2]},
                    {"type": "noise", "material": "grey", "coverage": 0.3, "scales_m": [0.5, 0.1]},
                    {
                        "type": "markings",
                        "material": "paint",
                        "strokes": [
                            {
                                "type": "segment",
                                "start_m": [-3, -0.5],
                                "end_m": [3, 0.1],
                                "width_m": 0.4,
                            }
                        ],
                    },
                ],
            },
        },
    }
    if wall:  # along the north edge, so that paths meet the ground again after the wall
        doc["objects"] = {
            "wall": {
                "geometry": {"type": "box", "size_m": [12, 0.2, 4]},
                "transform": {"translation_m": [0, 2.2, 2]},
                "material": "high",
                "semantic_class": "building",
                "instance_id": 1,
            }
        }
    return doc


def compiled(*, wall: bool) -> RenderScene:
    return compile_scene(SceneSpec.model_validate(document(wall=wall)), seed=3)


def with_lobes(scene: RenderScene) -> RenderScene:
    """The same scene with a gloss, a leaf and a mixture among its layers' materials (a scene
    document cannot put them there; the tracer must still be right with them)."""
    table = scene.materials
    materials = list(table.materials)
    names = list(table.names or [])
    assert scene.layered is not None
    (entry,) = scene.layered.entries
    by_name = {names[row]: row for row in entry.materials}
    materials[by_name["high"]] = Gloss(curve("g", 0.3, 0.4, 0.5), curve("f", 0.1, 0.1, 0.1), 0.3)
    materials[by_name["grey"]] = BiLambertian(curve("r", 0.2, 0.3, 0.4), curve("t", 0.2, 0.2, 0.2))
    materials[by_name["paint"]] = Mixture(
        curve("m1", 0.6, 0.5, 0.4), curve("m2", 0.1, 0.2, 0.9), 0.3
    )
    made = MaterialTable(materials, names)
    labels = replace(scene.labels, spectra=tuple(c.key for c in made.curves))
    return replace(scene, materials=made, labels=labels)


def maker(scene: RenderScene, **kw: Any) -> Callable[[int], Renderer]:
    camera = small_camera(8, 8, 0.6, view_zenith_deg=20.0, view_azimuth_deg=180.0)
    kw.setdefault("samples_per_pixel", 16)
    return lambda seed: Renderer(scene, camera, *SUN, settings=settings(seed=seed, **kw))


def picked(make: Callable[[int], Renderer], count: int, entropy: int) -> tuple[Any, Any]:
    """``renders`` with one material picked at every hit, the camera hit included."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tracer, "split_first_hits", lambda *args: None)
        return renders(make, count, entropy)


def test_flat_ground_is_exact_at_every_sample_count() -> None:
    """On flat ground the sun gives rho cos(theta) / pi and the isotropic sky rho, so each pixel
    is its abundances times the reflectances, with no noise of choosing even at one sample."""
    scene = compiled(wall=False)
    for samples in (1, 16):
        found = maker(scene, samples_per_pixel=samples)(7)
        (tile,) = found.tiles()
        block = tile.transfer(WL)
        names = found.labels.materials
        rho = tile.truth.material_abundance @ np.array([RHO[n] for n in names])
        assert block.k_sky[0] == pytest.approx(
            np.repeat(rho[..., None], len(WL), -1), rel=1e-5, abs=0
        )
        sun = rho[..., None] * np.cos(np.radians(SUN[0])) / np.pi
        assert block.k_dir == pytest.approx(np.repeat(sun, len(WL), -1), rel=1e-5, abs=0)
    # pixels are mixtures, and picking one material for each sample does not give them exactly
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tracer, "split_first_hits", lambda *args: None)
        (other,) = maker(scene, samples_per_pixel=16)(7).tiles()
    assert np.median(np.abs(other.transfer(WL).k_sky[0][..., 0] - rho)) > 0.01


@pytest.mark.parametrize("lobes", [False, True], ids=["diffuse", "gloss_leaf_mixture"])
def test_the_mean_is_that_of_picking_and_the_noise_is_less(lobes: bool) -> None:
    """|z| < 5 in every pixel, channel and band against picking, with a wall for later bounces.
    With a gloss and a leaf among the layers the diffuse picks are renormalised."""
    scene = compiled(wall=True)
    if lobes:
        scene = with_lobes(scene)
    count = 24
    make = maker(scene, samples_per_pixel=16)
    averaged = renders(make, count, 1500 + lobes)
    reference = picked(make, count, 1600 + lobes)
    for a, b in zip(averaged, reference, strict=True):
        assert np.abs(z_of_means(a, b)).max() < 5
        # over the image, where a bias would not hide in one pixel's noise
        assert np.abs(z_of_means(a.mean(axis=(1, 2)), b.mean(axis=(1, 2)))).max() < 5


def test_a_scene_without_layers_never_reaches_the_averaging() -> None:
    doc = document(wall=True)
    doc["ground"]["material"] = "low"
    scene = compile_scene(SceneSpec.model_validate(doc), seed=3)

    def refuse(*args: object) -> None:
        raise AssertionError("an unlayered scene was split")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tracer, "split_first_hits", refuse)
        (tile,) = maker(scene)(1).tiles()
    assert np.isfinite(tile.transfer(WL).k_dir).all()
