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
from orss.scene.recipes._common import _ILLUSTRATIVE, GLOSSY, Materials
from orss.scene.recipes._parking import CarParkParams
from orss.scene.recipes._place import _CLASS_ROLES, role_of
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
        assert not any(word in names for word in ("windscreen", "side_window"))
    assert car_park(lib, bays=24, seed=2) == car_park(lib, bays=24, seed=2, glossy=False)


def test_glossy_binds_windows_and_car_glass() -> None:
    document = car_park(bays=48, seed=0, glossy=True, spectra="illustrative")
    seen = types(document)
    compile_scene(spec_of(document), seed=0)
    for role in ("windscreen", "side_window"):
        surface_index(role)  # the labelled products know the ids glossy tells apart
    assert seen["windscreen"]["thickness_mm"] == 5.0
    assert {m["type"] for m in seen.values()} == {"glass"}


@pytest.mark.parametrize("glossy", [False, True])
@pytest.mark.parametrize("spectra", ["illustrative", "natural", "measured"])
def test_no_default_class_or_library_model_uses_a_bare_metal_by_itself(
    library: AssetLibrary, glossy: bool, spectra: str
) -> None:
    # every material a slot of a library model can be bound to, of every class family and of
    # the classes that name a metal, for a vehicle and for anything else
    metals = ("metal", "metal.zinc", "metal.aluminium", "metal.galvanised",
              "metal.steel.stainless", "metal.painted")  # fmt: skip
    classes = [*_CLASS_ROLES, *metals, "glass.window", "something.unknown"]
    params = CarParkParams(glossy=glossy, spectra=spectra)
    use = Materials(params)
    for material_class in classes:
        for category in ("vehicles", "street_furniture", "buildings"):
            use(role_of(material_class, category))
    for role in (*_ILLUSTRATIVE, *GLOSSY):
        use(role)
    documents = [
        {"materials": use.table},
        car_park(library, bays=48, glossy=glossy, spectra=spectra),
        # a lot of blocks, whose building has a metal roof
        car_park(library, bays=48, seed=5, layout="blocks", glossy=glossy, spectra=spectra),
        lawn(library, glossy=glossy, spectra=spectra),
    ]
    for document in documents:
        assert not [k for k, v in document["materials"].items() if v.get("type") == "metal"]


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
