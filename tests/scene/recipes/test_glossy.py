"""``glossy``: glass and bare metal in the recipes, off by default (WP-1.15d)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import make_library
from tests.scene.recipes.helpers import spec_of

from orss.factory.labels import surface_index
from orss.render.scene import compile_scene
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes.assets import AssetLibrary


def types(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in document["materials"].items() if v.get("type") in ("glass", "metal")}


@pytest.fixture
def library(tmp_path: Path) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path / "lib")])


@pytest.mark.parametrize("with_assets", [False, True])
def test_the_default_is_matte(library: AssetLibrary, with_assets: bool) -> None:
    lib = library if with_assets else None
    for document in (car_park(lib, bays=24, seed=2), lawn(lib, seed=2)):
        assert types(document) == {}
        names = " ".join(document["materials"])
        assert not any(word in names for word in ("windscreen", "side_window", "lamp_post"))
    assert car_park(lib, bays=24, seed=2) == car_park(lib, bays=24, seed=2, glossy=False)


def test_glossy_binds_windows_car_glass_roofs_and_lamp_posts() -> None:
    seen: dict[str, dict[str, Any]] = {}
    # straight rows, and a lot of blocks whose building has a metal roof
    for layout, seed in (("rows", 0), ("blocks", 5)):
        document = car_park(bays=48, seed=seed, layout=layout, glossy=True, spectra="illustrative")
        seen |= types(document)
        compile_scene(spec_of(document), seed=seed)  # no brightness on glass or metal
    for role in ("windscreen", "lamp_post", "side_window"):
        surface_index(role)  # the labelled products know the ids glossy tells apart
    assert seen["windscreen"]["thickness_mm"] == 5.0
    for role in ("galvanised", "roof_metal", "lamp_post"):
        assert seen[role] == {"type": "metal", "metal": "zinc", "roughness": 0.35}


def test_glossy_tints_the_side_windows_of_model_cars(library: AssetLibrary) -> None:
    seen = types(car_park(library, bays=48, glossy=True))
    assert seen["side_window"]["glass"] == "green"
    assert seen["windscreen"]["glass"] == "clear"


def test_a_named_class_wins_over_glossy() -> None:
    document = car_park(
        bays=24, spectra="measured", glossy=True, classes={"windscreen": "paint.line_white"}
    )
    assert "windscreen" not in types(document)


def test_a_lawns_box_bench_stays_matte() -> None:
    assert types(lawn(glossy=True)) == {}
