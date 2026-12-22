"""The extruded_polygon geometry in the scene document (WP-2.10b-3)."""

import math
from typing import Any

import pytest
from pydantic import ValidationError

from orss.errors import SpecLoadError, SpecValidationError
from orss.scene import scatter as scatter_module
from orss.scene.scatter import expand_scatter
from orss.scene.spec import SceneSpec
from orss.scene.spec.common import MAX_SCENE_CORNERS
from orss.services.specs.documents import check_data
from orss.services.specs.serialization import parse_yaml

SQUARE = [[0, 0], [4, 0], [4, 4], [0, 4]]


def _scene(obj: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    house = {
        "geometry": {"type": "extruded_polygon", "outer_m": SQUARE, "top_m": 3},
        "material": "plain",
        "semantic_class": "building",
        "instance_id": 1,
    } | (obj or {})
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 90},
        "ground": {"material": "plain"},
        "materials": {
            "plain": {"reflectance": 0.2},
            "worn": {
                "type": "layered",
                "base": {"material": "plain"},
                "layers": [
                    {"type": "noise", "material": "plain", "coverage": 0.3, "scales_m": [1.0]}
                ],
            },
        },
        "objects": {"house": house},
    } | extra


def _problems(data: dict[str, Any]) -> dict[str, str]:
    return {i.path: i.message for i in check_data(data).issues if i.severity == "error"}


def _geometry(**values: Any) -> dict[str, Any]:
    return _scene(
        {"geometry": {"type": "extruded_polygon", "outer_m": SQUARE, "top_m": 3} | values}
    )


def test_valid_with_holes_slots_and_a_layered_roof() -> None:
    data = _geometry(holes_m=[[[1, 1], [2, 1], [2, 2]]], base_m=-1)
    data["objects"]["house"]["slots"] = {"roof": "worn"}
    assert _problems(data) == {}
    scene = SceneSpec.model_validate(data)
    assert SceneSpec.model_validate(scene.model_dump(mode="json")) == scene


@pytest.mark.parametrize(
    ("values", "path", "words"),
    [
        ({"outer_m": [[0, 0], [4, 4], [4, 0], [0, 4]]}, "outer_m/0", "crosses or touches"),
        ({"outer_m": [[0, 0], [1, 0]]}, "outer_m", "3"),
        ({"holes_m": [[[5, 5], [6, 5], [6, 6]]]}, "holes_m/0", "outside"),
        ({"holes_m": [[[0, 1], [1, 1], [1, 2]]]}, "holes_m/0/0", "move the hole at least 1 mm"),
        ({"top_m": 0}, "top_m", "above base_m"),
        ({"height_m": 4}, "height_m", ""),
    ],
)
def test_errors_name_the_field(values: dict[str, Any], path: str, words: str) -> None:
    problems = _problems(_geometry(**values))
    found = problems[f"/objects/house/geometry/{path}"]
    assert words in found


@pytest.mark.parametrize(
    ("obj", "path", "words"),
    [
        ({"slots": {"side": "plain"}}, "slots/side", "'walls' and 'roof'"),
        ({"material": "worn"}, "material", "walls cannot have"),
        ({"slots": {"walls": "worn"}}, "slots/walls", "walls cannot have"),
        ({"material": None, "slots": {"roof": "plain"}}, "material", "both 'walls' and 'roof'"),
        ({"slots": {"roof": "nothing"}}, "slots/roof", "not in the materials table"),
    ],
)
def test_materials_of_walls_and_roof(obj: dict[str, Any], path: str, words: str) -> None:
    assert words in _problems(_scene(obj))[f"/objects/house/{path}"]


def test_both_slots_need_no_material() -> None:
    assert not _problems(_scene({"material": None, "slots": {"roof": "worn", "walls": "plain"}}))


def test_the_old_name_of_the_outline_is_answered_with_the_new() -> None:
    data = _geometry()
    geometry = data["objects"]["house"]["geometry"]
    geometry["outline_m"] = geometry.pop("outer_m")
    problems = _problems(data)
    assert "did you mean 'outer_m'" in problems["/objects/house/geometry/outline_m"]


def test_holes_that_touch_are_named_with_a_remedy() -> None:
    holes = [[[1, 1], [2, 1], [2, 2]], [[2, 1], [3, 1], [3, 2]]]
    (message,) = _problems(_geometry(holes_m=holes)).values()
    assert "hole 1" in message
    assert "hole 0" in message
    assert "make one hole" in message


def test_corners_are_counted_in_holes_given_as_tuples(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("orss.scene.spec.models.MAX_SCENE_CORNERS", 6)
    data = _geometry(holes_m=(((1, 1), (2, 1), (2, 2)),))
    geometry = data["objects"]["house"]["geometry"]
    geometry["outer_m"] = tuple(tuple(p) for p in geometry["outer_m"])
    with pytest.raises(ValidationError, match="7 corners together"):
        SceneSpec.model_validate(data)


def test_too_many_values_are_explained_in_corners() -> None:
    ring = ", ".join(f"[{k}, 0]" for k in range(70_000))
    with pytest.raises(SpecLoadError) as refused:
        parse_yaml(f"a: [{ring}]")
    assert "corner [x, y]" in str(refused.value)
    assert str(MAX_SCENE_CORNERS) in str(refused.value)


def test_too_many_corners_in_a_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("orss.scene.spec.models.MAX_SCENE_CORNERS", 3)
    assert "4 corners together" in _problems(_scene())["/objects"]


def test_a_scatter_choice_cannot_be_an_outline() -> None:
    house = _scene()["objects"]["house"]
    choice = {k: house[k] for k in ("geometry", "material", "semantic_class")}
    data = _scene(
        scatter={
            "s": {
                "choices": [choice],
                "region": {"type": "rectangle", "size_m": [9, 9]},
                "count": 1,
            }
        }
    )
    assert any(p.startswith("/scatter/s/choices/0/geometry") for p in _problems(data))


@pytest.mark.parametrize("turn", [0.0, 90.0])
def test_scattered_objects_stand_in_the_yard_but_not_in_the_building(turn: float) -> None:
    ell = [[0, 0], [30, 0], [30, 10], [10, 10], [10, 30], [0, 30]]
    region = {"type": "rectangle", "center_m": [15, 15], "size_m": [30, 30]}
    if turn:
        region["center_m"] = [-15, 15]
    car = {
        "geometry": {"type": "box", "size_m": [2, 1, 1]},
        "material": "plain",
        "semantic_class": "vehicle",
    }
    data = _scene(
        {
            "geometry": {"type": "extruded_polygon", "outer_m": ell, "top_m": 3},
            "transform": {"rotation_deg": [0, 0, turn]},
        },
        scatter={"cars": {"choices": [car], "region": region, "count": 40, "seed": 2}},
    )
    placed = expand_scatter(SceneSpec.model_validate(data), {}).objects
    cars = [o.transform.translation_m for k, o in placed.items() if k.startswith("cars")]
    assert len(cars) == 40
    local = [(y, -x) if turn else (x, y) for x, y, _ in cars]
    assert not any((y < 10) or (x < 10) for x, y in local if 0 <= x <= 30 and 0 <= y <= 30)
    assert any(x < 25 and y < 25 for x, y in local)  # the yard, inside the bounding box


def test_scatter_charges_an_outline_by_its_corners(monkeypatch: pytest.MonkeyPatch) -> None:
    ring = [[20 * math.cos(k / 100), 20 * math.sin(k / 100)] for k in range(600)]
    car = {
        "geometry": {"type": "box", "size_m": [2, 1, 1]},
        "material": "plain",
        "semantic_class": "vehicle",
    }
    data = _scene(
        {"geometry": {"type": "extruded_polygon", "outer_m": ring, "top_m": 3}},
        scatter={
            "cars": {
                "choices": [car],
                "region": {"type": "rectangle", "size_m": [50, 50]},
                "count": 40,
                "seed": 2,
            }
        },
    )
    scene = SceneSpec.model_validate(data)
    expand_scatter(scene, {})
    # enough for thousands of looks at a box, not for 40 at an outline of 600 corners
    monkeypatch.setattr("orss.scene.scatter.MAX_CHECKS", 10_000)
    with pytest.raises(SpecValidationError):
        expand_scatter(scene, {})


def _marked(stroke_from: list[float], stroke_to: list[float]) -> dict[str, Any]:
    stroke = {"type": "segment", "start_m": stroke_from, "end_m": stroke_to}
    return {
        "type": "layered",
        "base": {"material": "plain"},
        "layers": [{"type": "markings", "material": "plain", "strokes": [stroke]}],
    }


def test_a_marking_is_judged_against_the_turned_roof() -> None:
    # 10 x 2 m turned a quarter turn: it lies from west 2 to 0, north 0 to 10
    data = _geometry(outer_m=[[0, 0], [10, 0], [10, 2], [0, 2]])
    data["objects"]["house"] |= {"transform": {"rotation_deg": [0, 0, 90]}}
    data["objects"]["house"]["slots"] = {"roof": "worn"}
    data["materials"]["worn"] = _marked([-1, 1], [-1, 9])
    assert _problems(data) == {}
    data["materials"]["worn"] = _marked([1, 1], [9, 1])
    assert any("entirely outside" in m for m in _problems(data).values())


def test_a_material_that_no_roof_uses_does_not_lie_on_the_outline() -> None:
    data = _geometry()
    data["objects"]["house"] |= {"material": "worn", "slots": {"walls": "plain", "roof": "plain"}}
    data["objects"]["slab"] = {
        "geometry": {"type": "plane", "size_m": [4, 4]},
        "transform": {"translation_m": [100, 0, 0.01]},
        "material": "worn",
        "semantic_class": "road",
        "instance_id": 2,
    }
    data["materials"]["worn"] = _marked([1, 1], [3, 1])  # where the house is, not the slab
    assert any("entirely outside" in m for m in _problems(data).values())


def _obstacle(geometry: dict[str, Any], **transform: Any) -> Any:
    data = _geometry(**geometry)
    data["objects"]["house"]["transform"] = transform
    obj = SceneSpec.model_validate(data).objects["house"]
    return scatter_module._obstacle(obj, {})


def test_scatter_sees_the_yard_the_wall_and_the_hole() -> None:
    ring = _obstacle(
        {
            "outer_m": [[0, 0], [20, 0], [20, 20], [0, 20]],
            "holes_m": [[[5, 5], [15, 5], [15, 15], [5, 15]]],
        }
    )
    shape = scatter_module._Shape
    assert not ring.overlaps(shape(10, 10, 1, 1, 0.0))  # a box in the hole
    assert ring.overlaps(shape(5, 10, 1, 1, 0.0))
    assert not ring.overlaps(shape(10, 10, 0, 0, 3.0))  # a circle in the hole
    assert ring.overlaps(shape(10, 10, 0, 0, 6.0))
    assert ring.overlaps(shape(22, 10, 0, 0, 3.0))


def test_scatter_keeps_clear_of_all_that_a_tilted_building_may_cover() -> None:
    tilted = _obstacle({"top_m": 20}, rotation_deg=[45, 0, 0])
    assert (tilted.half_x, tilted.half_y) == (0, 0)  # a circle
    assert tilted.radius == pytest.approx(math.hypot(4 * math.sqrt(2), 20))
