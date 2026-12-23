"""Glass and bare metal in scene documents."""

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from tests.render.render_helpers import settings, small_camera

from orss.render.materials import SPECULAR, Specular
from orss.render.optical_constants import named_constants
from orss.render.renderer import Renderer
from orss.render.scene import compile_scene
from orss.scene.smooth import optical_grid, reflectance_of
from orss.scene.spec import SceneSpec
from orss.scene.spec.models import GlassMaterial, MetalMaterial

STROKE = {"type": "segment", "start_m": [0, 0], "end_m": [1, 0], "width_m": 0.2}


def scene(materials: dict[str, Any], **parts: Any) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "grey"},
        "materials": {"grey": {"reflectance": 0.3}, **materials},
        **parts,
    }


def box(material: str, **more: Any) -> dict[str, Any]:
    return {
        "objects": {
            "thing": {
                "geometry": {"type": "box", "size_m": [1, 1, 1]},
                "material": material,
                "instance_id": 1,
                "semantic_class": "thing",
                **more,
            }
        }
    }


def specular_entries(compiled: Any) -> list[Specular]:
    return [m for m in compiled.materials.materials if isinstance(m, Specular)]


def test_the_defaults() -> None:
    spec = SceneSpec.model_validate(
        scene({"a": {"type": "glass"}, "b": {"type": "metal", "metal": "aluminium"}})
    )
    glass, metal = spec.materials["a"], spec.materials["b"]
    assert isinstance(glass, GlassMaterial)
    assert isinstance(metal, MetalMaterial)
    assert (glass.glass, glass.thickness_mm, glass.roughness) == ("clear", 4.0, 0.01)
    assert glass.interior.type == "constant"
    assert glass.interior.value == 0.05
    assert metal.roughness == 0.2
    again = SceneSpec.model_validate(spec.model_dump(mode="json"))
    assert again == spec


@pytest.mark.parametrize(
    ("material", "says"),
    [
        ({"type": "glass", "roughness": 0.005}, "(?s)roughness.*0 \\(perfectly smooth\\)"),
        ({"type": "glass", "glass": "blue"}, "glass"),
        ({"type": "glass", "interior": 1.5}, "interior"),
        ({"type": "glass", "thickness_mm": 0}, "thickness_mm"),
        ({"type": "metal"}, "metal"),
        ({"type": "metal", "metal": "brass"}, "metal"),
        ({"type": "metal", "metal": "aluminium", "reflectance": 0.5}, "reflectance"),
    ],
)
def test_what_is_refused_names_the_field(material: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=says):
        SceneSpec.model_validate(scene({"a": material}))


def test_glass_and_metal_have_no_brightness() -> None:
    layered = {
        "type": "layered",
        "base": {"material": "grey"},
        "layers": [
            {
                "type": "markings",
                "name": "glazing",
                "material": "pane",
                "brightness": {"cv": 0.1, "patch_m": 0.5},
                "strokes": [
                    {"type": "segment", "start_m": [0, 0], "end_m": [1, 0], "width_m": 0.2}
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="brightness"):
        SceneSpec.model_validate(scene({"pane": {"type": "glass"}, "top": layered}))


@pytest.mark.parametrize(
    ("material", "name"),
    [
        (
            {
                "type": "glass",
                "glass": "green",
                "thickness_mm": 5,
                "roughness": 0,
                "interior": 0.3,  # not the default, so that a lost one shows
            },
            "glass_green",
        ),
        ({"type": "metal", "metal": "aluminium"}, "aluminium"),
    ],
)
def test_the_compiled_material_is_the_fresnel_one(material: dict[str, Any], name: str) -> None:
    compiled = compile_scene(SceneSpec.model_validate(scene({"a": material}, **box("a"))))
    (found,) = specular_entries(compiled)
    assert "a" in compiled.labels.materials
    grid = optical_grid(name)
    constants = named_constants(name)
    if material["type"] == "metal":
        want = Specular.metal("want", constants, 0.2, grid)
        assert found.transmittance_nodes is None
    else:
        from orss.render.materials import constant_curve

        want = Specular.pane(
            "want", constants, 0.0, grid, thickness_mm=5.0, interior=constant_curve(0.3)
        )
    assert np.array_equal(found.reflectance_nodes, want.reflectance_nodes)
    if material["type"] == "glass":
        assert np.array_equal(found.transmittance_nodes, want.transmittance_nodes)
        assert found.interior is not None
        assert want.interior is not None
        assert np.array_equal(found.interior.values, want.interior.values)
        assert found.interior.values == pytest.approx([0.3], abs=1e-12)
    assert found.alpha == want.alpha


def test_the_stand_in_is_the_reflectance_at_normal_incidence() -> None:
    n, k = named_constants("aluminium").evaluate(np.array([550.0]))
    index = complex(n[0], k[0])
    want = abs((index - 1) / (index + 1)) ** 2
    spectrum = reflectance_of(MetalMaterial(type="metal", metal="aluminium"))
    assert spectrum.type == "tabulated"
    assert np.interp(550.0, spectrum.wavelength_nm, spectrum.values) == pytest.approx(want, 1e-9)
    assert (spectrum.wavelength_nm[0], spectrum.wavelength_nm[-1]) == (250.0, 3000.0)


def test_glass_on_a_layered_and_on_a_dirty_surface_stays_glass() -> None:
    layered = {
        "type": "layered",
        "base": {"material": "grey"},
        "layers": [
            {
                "type": "markings",
                "name": "glazing",
                "material": "pane",
                "strokes": [
                    {"type": "segment", "start_m": [0, 0], "end_m": [1, 0], "width_m": 0.2}
                ],
            }
        ],
    }
    materials = {"pane": {"type": "glass"}, "top": layered, "mud": {"reflectance": 0.2}}
    for parts in (box("top"), box("pane", dirt={"material": "mud", "amount": 0.3})):
        compiled = compile_scene(SceneSpec.model_validate(scene(materials, **parts)))
        assert specular_entries(compiled)
        assert compiled.materials.has_specular
        assert (compiled.materials.kind == SPECULAR).any()
        assert compiled.layered is not None


def test_a_layered_hit_split_over_its_diffuse_materials_keeps_its_glass() -> None:
    """Worn ground records every diffuse material at the camera hit (WP-1.10g); glass in the
    same surface is still picked. Under a uniform sky the pixels must mix the two by area."""
    stripes = [
        {"type": "segment", "start_m": [x, -3.0], "end_m": [x, 3.0], "width_m": 0.25}
        for x in np.arange(-3.0, 3.0, 0.5)
    ]
    layered = {
        "type": "layered",
        "base": {"material": "grey"},
        "layers": [
            {"type": "noise", "name": "stain", "material": "dark", "coverage": 0.5,
             "scales_m": [0.05], "softness": 1.0},
            {"type": "markings", "name": "glazing", "material": "pane", "strokes": stripes},
        ],
    }  # fmt: skip
    materials = {"pane": {"type": "glass"}, "dark": {"reflectance": 0.05}, "top": layered}
    document = scene(materials)
    document["ground"] = {"material": "top"}
    compiled = compile_scene(SceneSpec.model_validate(document))
    renderer = Renderer(
        compiled,
        small_camera(8, 8, 0.25, projection="orthographic"),
        40.0,
        150.0,
        settings=settings(samples_per_pixel=512, seed=5),
    )
    grid = np.array([549.0, 550.0])
    pane = reflectance_of(GlassMaterial(type="glass"))
    glass = float(np.interp(550.0, pane.wavelength_nm, pane.values))
    names = list(renderer.labels.materials)
    values = {"grey": 0.3, "dark": 0.05, "pane": glass}
    for tile in renderer.tiles():
        sky = tile.transfer(grid).k_sky[0][..., 1]
        want = tile.truth.material_abundance @ np.array([values[n] for n in names])
        assert sky.mean() == pytest.approx(want.mean(), abs=0.004)


def test_a_wrong_interior_is_offered_only_what_it_can_be() -> None:
    with pytest.raises(ValidationError) as refused:
        SceneSpec.model_validate(scene({"a": {"type": "glass", "interior": 1.2}}))
    message = str(refused.value)
    assert "'constant' or 'tabulated'" in message
    assert "library" not in message
    assert "class" not in message.split("materials.a")[1]


def test_a_misspelt_material_type_is_told_the_types() -> None:
    with pytest.raises(ValidationError, match=r"'glass', 'metal' and 'layered'"):
        SceneSpec.model_validate(scene({"a": {"type": "glas"}}))
