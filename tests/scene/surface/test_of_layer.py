"""The ``of_layer`` mask: another layer's region, written once."""

from typing import Any

import numpy as np
import pytest

from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surface_checks import estimate_seconds_per_million
from orss.services.geometry.plan import ground_shapes
from orss.services.specs.documents import check_data

SQUARE = [[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]]
AREAS = {
    "type": "inside_areas",
    "areas": [{"outer_m": SQUARE}],
    "lines": [{"points_m": [[-5.0, 4.0], [5.0, 4.0]], "width_m": 1.0}],
}
OFF = {"type": "inside_polygon", "polygon_m": [[0, 0], [1, 0], [1, 1]], "invert": True}


def document(*layers: dict[str, Any]) -> dict[str, Any]:
    flat = {"reflectance": 0.2}
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "seed": 3,
        "ground": {"material": "ground"},
        "materials": {
            "flat": flat,
            "roads": flat,
            "wear": flat,
            "ground": {
                "type": "layered",
                "base": {"material": "flat"},
                "layers": list(layers),
            },
        },
    }


def layer(name: str, *masks: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {
        "type": "noise",
        "name": name,
        "material": name if name in ("roads", "wear") else "flat",
        "coverage": 0.6,
        "masks": list(masks),
        **more,
    }


def of(name: str, **more: Any) -> dict[str, Any]:
    return {"type": "of_layer", "layer": name, **more}


def weights(doc: dict[str, Any]) -> np.ndarray:
    scene = SceneSpec.model_validate(doc)
    rng = np.random.default_rng(1)
    east, north = rng.uniform(-8, 8, (2, 4000))
    return compile_scene(scene).surface(0).weights(np.column_stack([east, north]))


@pytest.mark.parametrize("invert", [False, True])
def test_of_layer_is_byte_identical_to_writing_the_masks_again(invert: bool) -> None:
    first = layer("roads", AREAS, OFF, coverage=0.3, semantic_class="road")
    written = [{**AREAS}, {**OFF}]
    if invert:
        # Inverting the region is not inverting each mask, so compare with what is left.
        other = weights(document(first, layer("wear", of("roads", invert=True), coverage=1)))
        inside = weights(document(first, layer("wear", *written, coverage=1)))
        assert np.array_equal(other[2] > 0, inside[2] < 1)
        return
    short = weights(document(first, layer("wear", of("roads"))))
    long = weights(document(first, layer("wear", *written)))
    assert short.tobytes() == long.tobytes()
    assert 0 < short[2].mean() < 0.6


@pytest.mark.parametrize(
    ("layers", "names"),
    [
        ([layer("a", of("b")), layer("b", AREAS)], "none to name"),
        ([layer("a", of("a"))], "none to name"),
        ([layer("b", AREAS), layer("a", of("c"))], "'b'"),
        ([layer("b", AREAS), layer("a", of("b")), layer("c", of("a"))], "'b'"),
        ([layer("plain"), layer("b", AREAS), layer("a", of("plain"))], "'b'"),
    ],
)
def test_of_layer_names_an_earlier_layer_without_chains(
    layers: list[dict[str, Any]], names: str
) -> None:
    issues = check_data(document(*layers), "scene").issues
    (issue,) = [i for i in issues if i.severity == "error"]
    assert issue.path.startswith("/materials/ground")
    assert issue.path.endswith("/layer")
    assert names in issue.message


def test_of_layer_costs_its_region_in_every_layer_that_uses_it() -> None:
    def seconds(*layers: dict[str, Any]) -> float:
        material = SceneSpec.model_validate(document(*layers)).materials["ground"]
        return estimate_seconds_per_million(material)  # type: ignore[arg-type]

    base = layer("a", AREAS)
    assert seconds(base, layer("b", of("a"))) == pytest.approx(seconds(base, layer("b", AREAS)))


def test_a_labelled_layer_over_another_region_is_on_the_plan() -> None:
    doc = document(layer("a", AREAS), layer("b", of("a"), semantic_class="road"))
    (shapes,) = ground_shapes(SceneSpec.model_validate(doc))
    assert shapes.semantic_class == "road"
    assert shapes.masks is not None
    assert len(shapes.masks) == 1
