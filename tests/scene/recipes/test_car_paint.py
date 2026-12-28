"""CR-1: ``car_paint: coated`` in the recipes, off by default."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import make_library
from tests.scene.recipes.helpers import spec_of

from orss.render.scene import compile_scene
from orss.scene.recipes import car_park, container_terminal, lawn
from orss.scene.recipes.assets import AssetLibrary
from orss.services.recipes import recipe_document


@pytest.fixture
def library(tmp_path: Path) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path / "lib")])


def coated(document: dict[str, Any]) -> set[str]:
    return {k for k, v in document["materials"].items() if "coat" in v}


@pytest.mark.parametrize("with_assets", [False, True])
def test_cr1_4_off_by_default_the_document_is_the_same_bytes(
    library: AssetLibrary, with_assets: bool
) -> None:
    lib = library if with_assets else None
    values = {"bays": 24, "seed": 2}
    plain = recipe_document("car_park", values, lib).text
    assert plain == recipe_document("car_park", {**values, "car_paint": "matte"}, lib).text
    assert "coat" not in plain


@pytest.mark.parametrize("with_assets", [False, True])
def test_cr1_4_coated_changes_only_the_body_paint_of_the_cars(
    library: AssetLibrary, with_assets: bool
) -> None:
    lib = library if with_assets else None
    matte = car_park(lib, bays=48, seed=0)
    shiny = car_park(lib, bays=48, seed=0, car_paint="coated")
    names = coated(shiny)
    assert names
    assert all(n.endswith("_coated") for n in names)
    # the same spectra, under a coat
    for name in names:
        base = name.removesuffix("_coated")
        under = shiny["materials"].get(base, matte["materials"][base])
        if base == "illustrative_car_black":  # redrawn with the coat's reflection in it
            under = {**under, "reflectance": shiny["materials"][name]["reflectance"]}
        assert shiny["materials"][name] == {**under, "coat": {}}
    # the objects differ only in which of the two they name
    plain = {k: str(v).replace("_coated", "") for k, v in shiny["objects"].items()}
    assert plain == {k: str(v) for k, v in matte["objects"].items()}
    if with_assets:  # black trim is no body paint: it stays matte
        car = next(v for k, v in shiny["objects"].items() if k.startswith("car_"))
        assert car["slots"]["body"] in names
        assert car["slots"]["trim"] not in names
    if not with_assets:  # spectra written into the document, so no material pack is needed
        boxes = car_park(bays=48, seed=0, car_paint="coated", spectra="illustrative")
        assert compile_scene(spec_of(boxes), seed=0).materials.has_coat


def test_cr1_4_containers_and_hulls_are_not_car_paint() -> None:
    document = container_terminal(seed=1, car_paint="coated")
    used = {
        material
        for entry in document["objects"].values()
        if entry["semantic_class"] not in ("vehicle", "truck")
        for material in [entry.get("material"), *entry.get("slots", {}).values()]
    }
    assert not used & coated(document)
    assert coated(document)


def test_cr1_4_a_lawn_has_no_car_to_coat() -> None:
    assert coated(lawn(seed=2, car_paint="coated")) == set()


def test_cr1_the_coated_black_is_a_panel_with_the_reflection_and_the_matt_one_is_unchanged():
    """A coat alone reflects about 0.04: the black under one is drawn above that."""
    shiny = car_park(None, bays=40, spectra="illustrative", car_paint="coated", seed=3)
    matte = car_park(None, bays=40, spectra="illustrative", seed=3)
    materials = shiny["materials"]
    black = materials["illustrative_car_black_coated"]["reflectance"]["values"]
    assert 0.042 <= min(black) <= max(black) <= 0.045
    old = matte["materials"]["illustrative_car_black"]["reflectance"]["values"]
    assert min(old) == 0.030
    assert (
        materials.get("illustrative_car_black", matte["materials"]["illustrative_car_black"])[
            "reflectance"
        ]["values"]
        == old
    )
