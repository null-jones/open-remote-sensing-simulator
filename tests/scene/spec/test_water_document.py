"""WP-8.3a: the ``water`` block of a scene document and what it refuses (ADR-0009)."""

from typing import Any

import numpy as np
import pytest
import yaml

from orss.services.recipes import recipe_document
from orss.services.specs.documents import check_text
from orss.specs.codes import IssueCode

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
        ({"content": {"chlorophyll_mg_m3": 3}}, "/water/content"),
        ({"preset": "bloom_lake"}, "/water/preset"),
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
