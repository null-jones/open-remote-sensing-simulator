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
    library = AssetLibrary.open([root])
    tree = library.assets["fir_tree"]
    levels = {
        "L0": replace(tree.levels["L0"], triangles=100),
        "L1": replace(tree.levels["L1"], triangles=1000),
    }
    library.assets["fir_tree"] = replace(tree, levels=levels)
    return library


def _trees(library: AssetLibrary, count: int) -> dict[str, dict[str, object]]:
    path = library.assets["fir_tree"].mesh_path("L1")
    return {f"tree_{i}": {"geometry": {"type": "mesh", "path": path}} for i in range(count)}


def test_wp113k_models_are_coarsened_to_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    objects = _trees(library, 3)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 2000)
    assert limits.within_triangles(objects, library) == 300
    coarse = library.assets["fir_tree"].mesh_path("L0")
    assert {o["geometry"]["path"] for o in objects.values()} == {coarse}


def test_wp113k_a_scene_within_the_limit_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    objects = _trees(library, 2)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 2000)
    assert limits.within_triangles(objects, library) == 2000
    assert limits.within_triangles(objects, None) == 0


def test_wp113k_what_cannot_be_coarsened_enough_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _library(tmp_path)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 250)
    with pytest.raises(InvalidRecipeParameterError, match="fewer bays"):
        limits.within_triangles(_trees(library, 3), library)
