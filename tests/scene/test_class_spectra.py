"""Which spectra each label class of a scene draws."""

from __future__ import annotations

from orss.scene.layered import class_spectra, used_spectra
from orss.scene.spec.models import SceneSpec


def _scene() -> SceneSpec:
    def flat(value: float) -> dict[str, object]:
        return {"reflectance": {"type": "constant", "value": value}}

    def panel(number: int, material: str) -> dict[str, object]:
        return {
            "geometry": {"type": "plane", "size_m": [1, 1]},
            "material": material,
            "semantic_class": "panel",
            "instance_id": number,
        }

    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "metadata": {"name": "Panels"},
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
            "materials": {"soil": flat(0.2), "white": flat(0.6), "black": flat(0.05)},
            "ground": {"material": "soil", "semantic_class": "ground"},
            "objects": {"a": panel(1, "white"), "b": panel(2, "black")},
        }
    )


def test_each_class_has_its_own_materials_and_together_they_are_all_used() -> None:
    found = class_spectra(_scene())
    assert found == {"ground": {"soil"}, "panel": {"white", "black"}}
    assert set().union(*found.values()) == set(used_spectra(_scene())[0])
