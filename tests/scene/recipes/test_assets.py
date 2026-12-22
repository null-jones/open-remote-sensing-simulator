"""Recipes with a configured asset library."""

from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import VEHICLES, add_asset, make_library
from tests.scene.recipes.helpers import spec_of

from orss.errors import AssetLibraryError, InvalidRecipeParameterError
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.services.projects import create_project
from orss.services.recipes import asset_library, recipe_document, save_recipe


@pytest.fixture
def library(tmp_path: Path) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path / "lib")])


def asset_of(entry: dict[str, Any]) -> str:
    return str(entry["geometry"]["path"].split("/")[2].partition(".")[0])


def meshes(document: dict[str, Any], label: str) -> list[dict[str, Any]]:
    return [
        o
        for o in document["objects"].values()
        if o["semantic_class"] == label and o["geometry"]["type"] == "mesh"
    ]


def test_assets_replace_primitives_and_bind_slots_by_class(library: AssetLibrary) -> None:
    document = car_park(library, bays=40, seed=2, pixel_m=0.1)
    spec_of(document)
    cars = meshes(document, "vehicle")
    assert len(cars) == 28
    ids = {asset_of(c) for c in cars}
    assert ids <= set(VEHICLES) - {"pickup_dual_rear_wheel"}  # it does not fit a UK bay
    assert len(ids) >= 3
    paints = {c["slots"]["body"] for c in cars}
    assert len(paints) >= 3
    assert all("car_" in p for p in paints)
    assert {c["slots"]["windscreen"] for c in cars} == {"illustrative_glass"}
    assert {c["slots"]["trim"] for c in cars} == {"illustrative_car_black"}
    assert meshes(document, "tree")
    assert meshes(document, "shrub")
    assert meshes(document, "pole")
    assert not [o for o in document["objects"].values() if o["geometry"]["type"] == "sphere"]
    references = document["metadata"]["references"]
    assert all("A. Maker, CC-BY-4.0" in line for line in references)
    assert len(references) == len({asset_of(o)
                                   for o in document["objects"].values()
                                   if o["geometry"]["type"] == "mesh"})  # fmt: skip


def test_without_a_library_the_document_says_so() -> None:
    for recipe in (car_park, lawn):
        metadata = recipe(seed=1)["metadata"]
        assert "No asset library" in metadata["description"]
        assert "references" not in metadata


def test_the_pixel_chooses_level_and_leaves_out_coarse_shapes(library: AssetLibrary) -> None:
    fine = car_park(library, bays=60, pixel_m=0.06)  # under 0.75 of the compact's 0.1 m
    paths = [c["geometry"]["path"] for c in meshes(fine, "vehicle")]
    assert all(p.endswith("l1.glb") and "hatchback_compact" not in p for p in paths)
    coarse = car_park(library, bays=60, pixel_m=0.5)
    paths = [c["geometry"]["path"] for c in meshes(coarse, "vehicle")]
    assert all(p.endswith("l0.glb") for p in paths)


def test_an_asset_used_a_little_below_its_pixel_is_recorded(library: AssetLibrary) -> None:
    stretched = car_park(library, bays=60, pixel_m=0.08)["metadata"]["description"]
    assert "below their finest_pixel_m: hatchback_compact." in stretched
    assert "below their finest" not in car_park(library, bays=60)["metadata"]["description"]


def test_no_model_is_much_more_than_a_fifth(library: AssetLibrary) -> None:
    document = car_park(library, bays=300, occupancy=1.0, seed=5, standard="us")
    ids = [asset_of(c) for c in meshes(document, "vehicle")]
    # five models fit, so each is expected at most 0.2; 4 standard errors above, n = 300
    assert max(ids.count(i) for i in set(ids)) / len(ids) < 0.2 + 4 * (0.2 * 0.8 / 300) ** 0.5


def test_north_american_bays_take_the_longer_vehicles(library: AssetLibrary) -> None:
    document = car_park(library, bays=100, standard="us", seed=1)
    ids = {asset_of(c) for c in meshes(document, "vehicle")}
    assert "pickup_dual_rear_wheel" in ids


def test_a_lawn_gets_trees_and_a_bench(library: AssetLibrary) -> None:
    document = lawn(library, seed=1)
    spec_of(document)
    assert len(meshes(document, "tree")) == 3
    assert len(meshes(document, "bench")) == 1
    numbers = [o["instance_id"] for o in document["objects"].values()]
    assert numbers == list(range(1, len(numbers) + 1))


def test_install_copies_what_is_used_once_with_attribution(
    library: AssetLibrary, tmp_path: Path
) -> None:
    built = recipe_document("car_park", {"bays": 40}, library)
    scene = tmp_path / "scene"
    written = install_assets(built.document, library, scene)
    used = {o["geometry"]["path"] for o in built.document["objects"].values()  # type: ignore[union-attr]
            if o["geometry"]["type"] == "mesh"}  # fmt: skip
    assert {w for w in written if w.endswith(".glb")} == used
    assert all((scene / p).parent.joinpath("ATTRIBUTION.md").is_file() for p in used)
    assert install_assets(built.document, library, scene) == []  # nothing to do again


def test_install_refuses_a_different_file_a_link_and_a_changed_source(
    library: AssetLibrary, tmp_path: Path
) -> None:
    built = recipe_document("lawn", {}, library)
    scene = tmp_path / "scene"
    first = install_assets(built.document, library, scene)[0]
    (scene / first).write_bytes(b"mine")
    with pytest.raises(AssetLibraryError, match="not overwritten"):
        install_assets(built.document, library, scene)
    assert (scene / first).read_bytes() == b"mine"
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "assets").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(AssetLibraryError, match="link"):
        install_assets(built.document, library, linked)
    assert not (tmp_path / "elsewhere").exists()
    for asset in library.assets.values():
        for level in asset.levels.values():
            level.path.write_bytes(b"changed")
    with pytest.raises(AssetLibraryError, match="SHA-256"):
        install_assets(built.document, library, tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()


def test_library_errors(tmp_path: Path) -> None:
    with pytest.raises(AssetLibraryError, match="not a directory"):
        AssetLibrary.open([tmp_path / "none"])
    with pytest.raises(AssetLibraryError, match="no asset"):
        AssetLibrary.open([tmp_path])
    root = tmp_path / "lib"
    add_asset(root, "vehicles", "one", (4, 1.8, 1.5), None, [{"name": "a", "material_class": "x"}])
    geometry = root / "vehicles" / "one" / "third_party"
    for level in ("l0", "l1"):  # links out of the library are not followed
        (tmp_path / level).write_bytes(b"x")
        (geometry / f"{level}.glb").unlink()
        (geometry / f"{level}.glb").symlink_to(tmp_path / level)
    with pytest.raises(AssetLibraryError, match="no asset"):
        AssetLibrary.open([root])
    (root / "vehicles" / "one" / "asset.yaml").write_text("id: [")
    with pytest.raises(AssetLibraryError, match="cannot be read"):
        AssetLibrary.open([root])


def test_the_library_comes_from_the_user_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)
    assert asset_library() is None
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(make_library(tmp_path / "lib")))
    assert asset_library() is not None
    with pytest.raises(InvalidRecipeParameterError, match="configured by the user"):
        recipe_document("car_park", {"library": "anything"})


def test_save_into_a_project_puts_the_files_beside_the_scene(
    library: AssetLibrary, tmp_path: Path
) -> None:
    root = tmp_path / "demo"
    create_project(root, "Demo")
    saved = save_recipe(root, "main", "car_park", {"bays": 12}, library=library)
    assert saved.created
    assert not [i for i in saved.warnings if "no file" in i.message]
    assert list((root / "documents" / "scenes" / "assets").rglob("*.glb"))
