"""``seat: plinth`` (WP-2.9b-5b): a building on a slope at the median ground, on a plinth."""

from typing import Any

import numpy as np
import pytest
from tests.render.test_terrain_render import terrain_of

from orss.errors import SpecValidationError
from orss.render.scene import compile_scene
from orss.scene.placement import seat_scene
from orss.scene.plinth import plinth_mesh
from orss.scene.spec.models import SceneSpec


def plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(0.1 * x)  # rising east


def scene(**objects: Any) -> SceneSpec:
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "origin": {"latitude_deg": 45.0, "longitude_deg": -3.0},
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 90},
            "ground": {
                "type": "terrain",
                "material": "m",
                "elevation": {"path": "d.tif", "sha256": "0" * 64, "credit": "x"},
            },
            "materials": {"m": {"reflectance": 0.3}, "concrete": {"reflectance": 0.2}},
            "objects": objects,
        }
    )


def house(**extra: Any) -> dict[str, Any]:
    base = {
        "geometry": {"type": "box", "size_m": [20.0, 6.0, 4.0]},
        "transform": {"translation_m": [0.0, 0.0, 2.0]},
        "material": "m",
        "semantic_class": "building",
        "instance_id": 1,
        "seat": "plinth",
        "plinth_material": "concrete",
    } | extra
    return {key: value for key, value in base.items() if value is not None}


def _name(compiled: Any, item: Any) -> str:
    return str(compiled.labels.materials[compiled.material_name[item.materials[0]]])


def test_the_floor_is_at_the_median_ground_and_the_plinth_reaches_the_lowest() -> None:
    doc = scene(house=house())
    seat = seat_scene(doc, terrain_of(plane, 100, 100))["house"]
    assert seat.seat == "plinth"
    assert seat.pivot[2] == pytest.approx(0.0, abs=0.02)  # the middle of -1 m to +1 m
    mesh = plinth_mesh("house", doc.objects["house"], seat)
    assert mesh is not None
    z = mesh.vertices[:, 2]
    assert z.max() == pytest.approx(0.0, abs=0.02)
    assert z.min() == pytest.approx(-1.0 - 0.1, abs=0.02)
    # walls only, round a 20 by 6 m footprint
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    np.testing.assert_allclose(normal[:, 2], 0.0, atol=1e-9)
    area = np.linalg.norm(normal, axis=1).sum() / 2
    assert area == pytest.approx(52.0 * 1.1, rel=0.03)


def test_level_ground_and_roof_parts_get_no_plinth() -> None:
    doc = scene(house=house())
    seat = seat_scene(doc, terrain_of(lambda x, y: 0 * x, 50, 50))["house"]
    assert plinth_mesh("house", doc.objects["house"], seat) is None
    doc = scene(house=house(transform={"translation_m": [0.0, 0.0, 9.0]}))
    seat = seat_scene(doc, terrain_of(plane, 100, 100))["house"]
    assert plinth_mesh("house", doc.objects["house"], seat) is None


def test_the_compiled_scene_has_each_plinth_as_part_of_its_building() -> None:
    outline = {
        "type": "extruded_polygon",
        "outer_m": [[-10, -3], [10, -3], [10, 3], [-10, 3]],
        "top_m": 4.0,
    }
    main = house(geometry=outline, transform={"translation_m": [0.0, 0.0, 0.0]})
    wing = house(
        geometry={"type": "box", "size_m": [6.0, 6.0, 3.0]},
        transform={"translation_m": [-13.0, 0.0, 1.5]},  # downhill
        level_with="house",
        seat=None,
        plinth_material=None,
        instance_id=2,
    )
    compiled = compile_scene(scene(house=main, wing=wing), terrain=terrain_of(plane, 100, 100))
    by_id: dict[int, list[Any]] = {}
    for item in compiled.instances:
        by_id.setdefault(item.instance_id, []).append(item)
    assert [len(by_id[1]), len(by_id[2])] == [2, 2]
    for items in by_id.values():
        plinth = items[1]
        assert _name(compiled, plinth) == "concrete"
        assert plinth.class_index == items[0].class_index


def test_a_plinth_without_a_material_takes_the_walls() -> None:
    compiled = compile_scene(
        scene(house=house(plinth_material=None)), terrain=terrain_of(plane, 100, 100)
    )
    assert _name(compiled, compiled.instances[1]) == "m"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"seat": "lowest"}, "applies only with seat: plinth"),
        ({"geometry": {"type": "cylinder", "radius_m": 2, "height_m": 3}}, "for buildings"),
        ({"transform": {"rotation_deg": [10, 0, 0]}}, "stands upright"),
        ({"plinth_material": "brick"}, "not in the materials table"),
    ],
)
def test_what_a_plinth_refuses(change: dict[str, Any], said: str) -> None:
    with pytest.raises((SpecValidationError, ValueError), match=said):
        scene(house=house(**change))
