"""WP-1.13k, M2: a scene stays under the renderer's triangle limit."""

from dataclasses import replace
from pathlib import Path

import pytest
from tests.scene.recipes.fake_library import add_asset, make_library

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking import limits


def _library(tmp_path: Path) -> AssetLibrary:
    root = make_library(tmp_path / "lib")
    add_asset(root, "vegetation", "fir_tree", (3.0, 3.0, 8.0), 0.1,
              [{"name": "leaves", "material_class": "vegetation.foliage.needle"}])  # fmt: skip
    add_asset(root, "vehicles", "big_van", (5.0, 2.0, 2.0), 0.1,
              [{"name": "body", "material_class": "metal"}])  # fmt: skip
    library = AssetLibrary.open([root])
    for name in ("fir_tree", "big_van"):
        found = library.assets[name]
        levels = {
            "L0": replace(found.levels["L0"], triangles=100),
            "L1": replace(found.levels["L1"], triangles=1000),
        }
        library.assets[name] = replace(found, levels=levels)
    return library


def _placed(
    library: AssetLibrary, count: int, name: str = "big_van"
) -> dict[str, dict[str, object]]:
    path = library.assets[name].mesh_path("L1")
    return {f"{name}_{i}": {"geometry": {"type": "mesh", "path": path}} for i in range(count)}


def test_wp113k_models_are_coarsened_to_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    objects = _placed(library, 3)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 2000)
    assert limits.within_triangles(objects, library) == 300
    coarse = library.assets["big_van"].mesh_path("L0")
    assert {o["geometry"]["path"] for o in objects.values()} == {coarse}


def test_wp113k_a_scene_within_the_limit_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    objects = _placed(library, 2)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 2000)
    assert limits.within_triangles(objects, library) == 2000
    assert limits.within_triangles(objects, None) == 0


def test_wp113k_what_cannot_be_coarsened_enough_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 250)
    with pytest.raises(InvalidRecipeParameterError, match="fewer bays"):
        limits.within_triangles(_placed(library, 3), library)


def test_wp118b_plants_are_never_coarsened_and_count_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    fine = library.assets["fir_tree"].mesh_path("L1")
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 2500)
    trees = _placed(library, 500, "fir_tree")
    assert limits.within_triangles(trees, library) == 1000 + 500  # the mesh and its places
    both = trees | _placed(library, 2)  # over the limit: only the vehicles are coarsened
    assert limits.within_triangles(both, library) == 1500 + 200
    assert {o["geometry"]["path"] for k, o in both.items() if k.startswith("fir")} == {fine}
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 1400)
    with pytest.raises(InvalidRecipeParameterError, match="fewer bays"):
        limits.within_triangles(_placed(library, 500, "fir_tree"), library)
