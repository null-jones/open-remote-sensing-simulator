"""WP-8.3a: the ``water`` block of a scene document and what it refuses (ADR-0009)."""

import hashlib
import json
from typing import Any

import numpy as np
import pytest
import yaml

from orss.scene.spec.models import SceneSpec
from orss.services.recipes import recipe_document
from orss.services.specs.documents import check_text
from orss.specs.codes import IssueCode
from orss.specs.hashing import INPUT_HASH, hashed_form

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def document(water: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "m"},
        "materials": {
            "m": {"reflectance": 0.3},
            "g": {"type": "glass", "thickness_mm": 4.0, "roughness": 0.1},
        },
        "water": water,
        **extra,
    }


def errors(scene: dict[str, Any]) -> list[tuple[str, str]]:
    found = check_text(yaml.safe_dump(scene), kind="scene").issues
    return [(i.code.value, i.path) for i in found if i.severity == "error"]


def zone(depth_m: float, x0: float, x1: float) -> dict[str, Any]:
    return {"depth_m": depth_m, "areas": [{"outer_m": [[x0, 0], [x1, 0], [x1, 5], [x0, 5]]}]}


def test_water_is_accepted_and_the_preset_is_pure_water() -> None:
    checked = check_text(yaml.safe_dump(document({"bottom": {"depth": 4}})), kind="scene")
    assert checked.spec is not None
    assert checked.spec.water.preset == "pure_water"  # type: ignore[union-attr]


@pytest.mark.parametrize("depth", [0, -1])
def test_a_depth_of_zero_or_less_is_refused_at_its_path(depth: float) -> None:
    assert errors(document({"bottom": {"depth": depth}})) == [
        (IssueCode.OUT_OF_RANGE.value, "/water/bottom/depth/depth_m")
    ]


@pytest.mark.parametrize(
    ("water", "path"),
    [
        ({"waves": {"wind_m_s": 3}}, "/water/waves"),
        ({"turbidity": 1}, "/water/turbidity"),
        ({"secchi_m": 2}, "/water/secchi_m"),
        ({"bottom": {"depth": {"type": "grid", "path": "x.tif"}}}, "/water/bottom/depth/type"),
    ],
)
def test_what_is_not_built_is_refused_never_ignored(water: dict[str, Any], path: str) -> None:
    found = errors(document({"bottom": {"depth": 2}} | water))
    assert (IssueCode.NOT_YET_SUPPORTED.value, path) in found


@pytest.mark.parametrize(
    ("water", "extra", "path"),
    [
        ({"bottom": {"depth": 4, "material": "g"}}, {}, "/water/bottom/material"),
        ({"bottom": {"depth": 4, "material": "nope"}}, {}, "/water/bottom/material"),
        ({"level_m": 1, "outline": {"areas": [{"outer_m": SQUARE}]}, "bottom": {"depth": 4}},
         {}, "/water"),
    ],
)  # fmt: skip
def test_bad_bottoms_and_levels_are_refused_at_their_paths(
    water: dict[str, Any], extra: dict[str, Any], path: str
) -> None:
    assert any(p.startswith(path) for _, p in errors(document(water, **extra)))


def test_water_over_terrain_is_refused() -> None:
    ground = {"material": "m", "terrain": {"type": "noise", "relief_m": 2.0, "extent_m": 100.0}}
    found = errors(document({"bottom": {"depth": 4}}, ground=ground))
    assert found
    assert all(p.startswith(("/water", "/ground")) for _, p in found)


def test_zones_that_overlap_or_lie_outside_the_outline_are_refused() -> None:
    water = {
        "outline": {"areas": [{"outer_m": SQUARE}]},
        "bottom": {"depth": 4, "zones": [zone(1, 0, 5), zone(2, 4, 8), zone(2, 14, 18)]},
    }
    paths = [p for _, p in errors(document(water))]
    assert "/water/bottom/zones/1/areas" in paths
    assert "/water/bottom/zones/2/areas" in paths


def test_zones_that_only_touch_are_accepted() -> None:
    water = {
        "outline": {"areas": [{"outer_m": SQUARE}]},
        "bottom": {"depth": 4, "zones": [zone(1, 0, 5), zone(2, 5, 10)]},
    }
    assert errors(document(water)) == []


def test_the_pool_recipe_writes_a_valid_scene_of_three_depths() -> None:
    built = recipe_document("pool", {})
    assert not built.issues
    water = yaml.safe_load(built.text)["water"]
    depths = [z["depth_m"] for z in water["bottom"]["zones"]]
    assert sorted([*depths, water["bottom"]["depth"]["depth_m"]]) == [1.0, 3.0, 10.0]
    assert np.ptp(np.array(water["outline"]["areas"][0]["outer_m"]), axis=0).tolist() == [12, 12]


def test_the_shipped_example_is_what_the_recipe_writes() -> None:
    from pathlib import Path

    example = Path(__file__).parents[3] / "examples" / "scenes" / "pool.yaml"
    written = yaml.safe_load(example.read_text(encoding="utf-8"))
    assert written == yaml.safe_load(recipe_document("pool", {}).text)


def test_the_pool_uses_classes_of_the_starter_pack_only() -> None:
    from orss.materials.starter import load_starter_definition

    materials = yaml.safe_load(recipe_document("pool", {}).text)["materials"]
    classes = {m["reflectance"]["class"] for m in materials.values()}
    starter = load_starter_definition().classes
    assert classes <= set(starter)


# -- the review of WP-8.3 -------------------------------------------------------------------


@pytest.mark.parametrize("depth", [4, 4.5, {"type": "constant", "depth_m": 4}])
def test_review_m4_the_published_schema_takes_the_depth_as_the_guide_writes_it(
    depth: Any,
) -> None:
    import json
    from pathlib import Path

    from jsonschema import Draft202012Validator

    path = Path(__file__).parents[3] / "schemas" / "scene.schema.json"
    schema = Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))
    assert list(schema.iter_errors(document({"bottom": {"depth": depth}}))) == []
    assert list(schema.iter_errors(document({"bottom": {"depth": 0}})))


@pytest.mark.parametrize(
    "outline",
    [
        [{"outer_m": [[0, 0], [1, 1], [2, 2]]}],
        [{"outer_m": [[0, 0], [5, 0], [10, 0]]}],
        [{"outer_m": SQUARE, "holes_m": [[list(p) for p in SQUARE]]}],
        [{"outer_m": SQUARE, "holes_m": [[[-1, -1], [11, -1], [11, 11], [-1, 11]]]}],
    ],
)
def test_review_l1_an_outline_without_area_is_refused(outline: list[dict[str, Any]]) -> None:
    found = errors(document({"bottom": {"depth": 4}, "outline": {"areas": outline}}))
    assert found == [(IssueCode.INVALID_RANGE.value, "/water/outline/areas")]


def test_review_l1_a_thin_slanting_canal_and_a_ring_of_water_have_area() -> None:
    canal = [{"outer_m": [[0, 0], [100, 100], [100, 100.001], [0, 0.001]]}]
    ring = [{"outer_m": SQUARE, "holes_m": [[[1, 1], [9, 1], [9, 9], [1, 9]]]}]
    for outline in (canal, ring):
        assert errors(document({"bottom": {"depth": 4}, "outline": {"areas": outline}})) == []


def test_review_l4_a_depth_under_a_millimetre_is_warned_of() -> None:
    water = {"bottom": {"depth": 4, "zones": [zone(0.0004, 0, 5)]}}
    checked = check_text(yaml.safe_dump(document(water)), kind="scene")
    warnings = [(i.path, i.message) for i in checked.issues if i.severity == "warning"]
    assert [p for p, _ in warnings] == ["/water/bottom/zones/0/depth_m"]
    assert "metres" in warnings[0][1]


def test_review_h1_a_zone_may_reach_past_the_outline_without_a_warning() -> None:
    water = {
        "outline": {"areas": [{"outer_m": SQUARE}]},
        "bottom": {"depth": 4, "zones": [zone(1, -3, 5)]},
    }
    assert not check_text(yaml.safe_dump(document(water)), kind="scene").issues


def test_review_h2_a_glass_bottom_inside_layers_is_refused() -> None:
    layers = {"type": "layered", "base": {"material": "g"}}
    scene = document({"bottom": {"depth": 4, "material": "l"}})
    scene["materials"]["l"] = layers
    assert (IssueCode.NOT_YET_SUPPORTED.value, "/water/bottom/material") in errors(scene)


def test_review_h2_a_zone_deeper_than_the_rest_is_refused() -> None:
    found = errors(document({"bottom": {"depth": 2, "zones": [zone(3, 0, 5)]}}))
    assert found == [(IssueCode.INVALID_RANGE.value, "/water/bottom/zones/0/depth_m")]


@pytest.mark.parametrize(
    "name",
    ["waves", "scum", "turbidity", "secchi_m", "layers", "tide_m", "datum",
     "datum_offset_m", "optics"],
)  # fmt: skip
def test_review_h2_every_part_that_is_not_built_is_refused_by_name(name: str) -> None:
    found = errors(document({"bottom": {"depth": 2}, name: 1}))
    assert (IssueCode.NOT_YET_SUPPORTED.value, f"/water/{name}") in found


def test_review_h2_a_bottoms_materials_are_among_the_spectra_of_the_scene() -> None:
    from orss.scene.layered import used_spectra

    scene = document({"bottom": {"depth": 4, "material": "l"}})
    scene["materials"] |= {
        "b": {"reflectance": 0.5},
        "l": {"type": "layered", "base": {"material": "b"}},
    }
    checked = check_text(yaml.safe_dump(scene), kind="scene")
    assert checked.spec is not None
    materials, _ = used_spectra(checked.spec)
    assert "b" in materials


# -- WP-8.9a: walls and sloping bottoms -----------------------------------------------------


def sloped(slope_deg: float, *, depth_m: float = 2.0, outline: bool = True) -> dict[str, Any]:
    depth = {
        "type": "slope",
        "depth_m": depth_m,
        "at_m": [5, 5],
        "slope_deg": slope_deg,
        "down_toward_deg": 90,
    }
    water: dict[str, Any] = {"bottom": {"depth": depth}}
    if outline:
        water["outline"] = {"areas": [{"outer_m": SQUARE}]}
    return document(water)


def found(scene: dict[str, Any]) -> list[tuple[str, str, str]]:
    issues = check_text(yaml.safe_dump(scene), kind="scene").issues
    return [(i.severity, i.code.value, i.message) for i in issues]


def test_wp89a_a_sloping_bottom_is_accepted_and_a_zone_may_lie_over_it() -> None:
    scene = sloped(10.0)
    scene["water"]["bottom"]["zones"] = [zone(2.5, 0, 5)]
    assert errors(scene) == []


def test_wp89a_a_slope_above_20_degrees_is_accepted_with_a_warning() -> None:
    assert [f for f in found(sloped(20.0, depth_m=3.0)) if f[0] == "warning"] == []
    warned = [f for f in found(sloped(21.0, depth_m=3.0)) if f[0] == "warning"]
    assert [(f[1], "20" in f[2]) for f in warned] == [(IssueCode.APPROXIMATED.value, True)]
    assert errors(sloped(21.0, depth_m=3.0)) == []


def test_wp89a_a_bottom_above_the_water_is_refused_saying_where_and_what_to_change() -> None:
    (only,) = [f for f in found(sloped(30.0)) if f[0] == "error"]
    assert only[1] == IssueCode.INVALID_RANGE.value
    # 5 m west of the point the plane is 5 tan 30 = 2.887 m higher than there
    for words in ("(0, ", "depth_m", "slope_deg"):
        assert words in only[2]
    assert "at least 2.887" in only[2]  # the depth_m that would do


def test_wp89a_a_slope_without_an_outline_is_refused() -> None:
    assert [c for c, _ in errors(sloped(5.0, outline=False))] == [
        IssueCode.CONFLICTING_FIELDS.value
    ]


def test_wp89a_the_wall_material_is_a_matt_material_of_the_scene() -> None:
    assert errors(document({"bottom": {"depth": 4, "wall_material": "m"}})) == []
    for name in ("g", "nope"):
        bad = errors(document({"bottom": {"depth": 4, "wall_material": name}}))
        assert [p for _, p in bad] == ["/water/bottom/wall_material"]


def test_wp89a_an_old_document_keeps_its_hash() -> None:
    """The value was written by the code before walls and slopes (integrate/sixth, a31b0c5e)."""
    corners = [[-6, -6], [6, -6], [6, 6], [-6, 6]]
    west = [[-6, -6], [-2, -6], [-2, 6], [-6, 6]]
    old = {
        "kind": "scene",
        "schema_version": 0,
        "metadata": {"name": "p"},
        "sun": {"type": "angles", "solar_zenith_deg": 35.0, "solar_azimuth_deg": 160.0},
        "ground": {"material": "g", "semantic_class": "ground"},
        "materials": {"g": {"reflectance": {"type": "constant", "value": 0.2}}},
        "water": {
            "outline": {"areas": [{"outer_m": corners}]},
            "bottom": {"depth": 10, "zones": [{"depth_m": 1.0, "areas": [{"outer_m": west}]}]},
        },
    }
    form = hashed_form(SceneSpec.model_validate(old), INPUT_HASH)
    digest = hashlib.sha256(json.dumps(form, sort_keys=True).encode()).hexdigest()
    assert digest == "5c06da8ae3b294ab06e5c6d8cbbefdb4d3aa8a3e708f4f116f34f9020eea7f4f"


def test_wp89a_a_slope_of_zero_is_a_constant_depth_to_the_check_too() -> None:
    """Deeper zones are for sloping bottoms: with 0 degrees it is refused as with a number."""
    for slope_deg, refused in ((0.0, True), (5.0, False)):
        scene = sloped(slope_deg)
        scene["water"]["bottom"]["zones"] = [zone(3.0, 0, 5)]
        bad = errors(scene)
        assert [p for _, p in bad] == (["/water/bottom/zones/0/depth_m"] if refused else [])


@pytest.mark.parametrize("kind", ["ramp", ["slope"], 3])
def test_wp89a_a_wrong_kind_of_depth_is_told_every_kind_there_is(kind: Any) -> None:
    scene = document({"bottom": {"depth": {"type": kind, "depth_m": 2.0}}})
    (only,) = [f for f in found(scene) if f[0] == "error"]
    assert "'constant'" in only[2]
    assert "'slope'" in only[2]


def test_wp89a_a_wall_material_without_walls_is_warned_of() -> None:
    warned = found(document({"bottom": {"depth": 4, "wall_material": "m"}}))
    assert any("no walls" in message for severity, _, message in warned if severity == "warning")
    walled = document(
        {"outline": {"areas": [{"outer_m": SQUARE}]}, "bottom": {"depth": 4, "wall_material": "m"}}
    )
    assert not any("no walls" in message for _, _, message in found(walled))
