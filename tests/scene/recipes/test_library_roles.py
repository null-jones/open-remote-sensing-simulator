"""A user's library marks further categories as usable for a role (WP-2.14k2)."""

import hashlib
from pathlib import Path

import pytest
from tests.scene.recipes.fake_library import add_asset, make_library

from orss.errors import AssetLibraryError
from orss.factory.documents import check_held_out, library_for
from orss.factory.spec import DatasetSpec
from orss.scene.recipes import library_roles
from orss.scene.recipes._parking import VEHICLE_WORDS
from orss.scene.recipes.assets import AssetLibrary
from orss.services.recipes import recipe_document

_SLOT = [{"name": "body", "material_class": "metal.galvanised_steel"}]
CASES: dict[str, tuple[str, dict[str, object]]] = {
    "rows": ("car_park", {"seed": 3, "pixel_m": 0.3}),
    "ring": ("car_park", {"seed": 5, "layout": "ring"}),
    "roadside": ("car_park", {"seed": 2, "layout": "roadside"}),
    "lawn": ("lawn", {"seed": 4}),
}


def _default_library(root: Path) -> Path:
    make_library(root)
    add_asset(root, "buildings", "shed", (18.0, 12.0, 9.0), 0.1, _SLOT)
    add_asset(root, "buildings", "rural_bungalow", (9.0, 7.0, 4.0), 0.1, _SLOT)
    return root


def _hash(library: AssetLibrary, case: str) -> str:
    recipe, parameters = CASES[case]
    return hashlib.sha256(recipe_document(recipe, parameters, library).text.encode()).hexdigest()


# the text each case had before libraries could mark categories (recipes as of 661b9828)
BEFORE: dict[str, str] = {
    "rows": "f533d79d11edce750620b79ce85e15fbe923e845d2524be850ec436e075b836d",
    "ring": "74b2d4713ecf9d329a7004ce4e49d1cd5199f2f4f085169aa508863864658ce2",
    "roadside": "84535bbfc18d50626cabe84864a3804c0d17363f4f51d11721fc884c23d25182",
    "lawn": "1111c793ca12e5a2ee9b0782db98fdd03828cc9cc357d56380c2fdc269ac6d7d",
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_library_without_marks_writes_the_scene_it_wrote_before(
    tmp_path: Path, case: str
) -> None:
    root = _default_library(tmp_path / "lib")
    assert _hash(AssetLibrary.open([root]), case) == BEFORE[case]
    # a category no one marked, and one marked in another library, change nothing
    add_asset(root, "military_vehicles", "apc", (4.0, 1.8, 1.5), 0.05, _SLOT)
    assert _hash(AssetLibrary.open([root]), case) == BEFORE[case]


def _marked(tmp_path: Path) -> Path:
    root = tmp_path / "own"
    for category, name, size in (
        ("army_vehicles", "apc", (4.6, 1.8, 2.0)),
        ("shelters", "shelter", (10.0, 8.0, 4.0)),
        ("huts", "hut", (8.0, 7.0, 4.0)),
        ("bushes", "gorse", (1.8, 1.9, 1.5)),
        ("floodlights", "mast", (0.4, 0.4, 7.0)),
    ):
        add_asset(root, category, name, size, 0.05, _SLOT)
    (root / "library.yaml").write_text(
        "schema_version: 1\ncategories:\n"
        "  army_vehicles: {role: parked_vehicle, kind: truck}\n"
        "  shelters: {role: building}\n"
        "  huts: {role: building, kind: house}\n"
        "  bushes: {role: plant, kind: shrub}\n"
        "  floodlights: {role: street_object, kind: street_lamp}\n"
    )
    return root


def test_marked_categories_are_drawn_for_their_role(tmp_path: Path) -> None:
    library = AssetLibrary.open([_marked(tmp_path)])
    assert {a.draws_as for a in library.assets.values()} == {
        "vehicles", "buildings", "vegetation", "infrastructure",
    }  # fmt: skip
    drawn = recipe_document(
        "car_park", {"seed": 1, "pixel_m": 0.3, "building": "shelter"}, library
    ).text
    for folder in ("army_vehicles/apc", "shelters/shelter", "floodlights/mast"):
        assert f"assets/{folder}." in drawn
    assert "assets/bushes/gorse." in drawn
    street = recipe_document("car_park", {"seed": 2, "layout": "roadside"}, library).text
    assert "assets/huts/hut." in street
    assert "assets/shelters/" not in street  # only a building marked as a house lines a street


def test_a_dataset_can_hold_out_a_marked_vehicle(tmp_path: Path) -> None:
    root = _marked(tmp_path)
    add_asset(root, "army_vehicles", "apc_two", (4.6, 1.8, 2.0), 0.05, _SLOT)
    library = AssetLibrary.open([root])
    spec = DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "count": 4, "seed": 1, "held_out_assets": ["apc"]}
    )
    check_held_out(spec, library)
    assert "apc" not in library_for(spec, "train", library).assets
    assert "apc" in library_for(spec, "test_assets", library).assets
    assert "apc_two" not in library_for(spec, "test_assets", library).assets


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("categories: {}", "schema_version"),
        ("schema_version: 2\ncategories: {}", "schema_version"),
        ("schema_version: 1\ncategories: 3", "categories"),
        ("schema_version: 1\ncategories: {x: &a {role: building}}", "anchors"),
        ("schema_version: 1\ncategories: {Bad-Name: {role: building}}", "folder name"),
        ("schema_version: 1\ncategories: {vehicles: {role: building}}", "already"),
        ("schema_version: 1\ncategories: {nowhere: {role: building}}", "not a folder"),
        ("schema_version: 1\ncategories: {x: building}", "must have role"),
        ("schema_version: 1\ncategories: {x: {role: boat}}", "parked_vehicle"),
        ("schema_version: 1\ncategories: {x: {role: plant}}", "shrub"),
        ("schema_version: 1\ncategories: {x: {role: building, kind: shed}}", "house"),
        ("schema_version: [", "cannot be read"),
        ("x" * 70_000, "larger"),
    ],
)
def test_a_library_file_that_is_wrong_says_how(tmp_path: Path, text: str, said: str) -> None:
    root = _default_library(tmp_path / "lib")
    (root / "x").mkdir()
    (root / "library.yaml").write_text(text)
    with pytest.raises(AssetLibraryError, match=said):
        AssetLibrary.open([root])


def test_the_kinds_of_vehicle_are_those_of_the_fleet() -> None:
    assert set(library_roles.VEHICLE_KINDS) == set(VEHICLE_WORDS)
