"""No two placed objects overlap, by the geometry check itself, with models of real size."""

from pathlib import Path
from typing import Any

import pytest
from tests.scene.recipes.fake_library import add_asset

from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import lawn
from orss.services.geometry import check_geometry
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml

SLOTS = [{"name": "body", "material_class": "metal"}]
SIZES = {  # length, width and height of the largest of each kind in the real library, metres
    ("vehicles", "hatchback_compact"): (4.1, 1.8, 1.5),
    ("vehicles", "saloon_midsize"): (4.9, 2.1, 1.5),
    ("vehicles", "estate_midsize"): (4.8, 2.1, 1.5),
    ("vehicles", "suv_large"): (5.0, 2.2, 1.9),
    ("vehicles", "van_full_size"): (5.3, 2.4, 2.0),
    ("vehicles", "pickup_dual_rear_wheel"): (6.3, 2.4, 1.9),
    ("vegetation", "broadleaf_tree_island"): (4.7, 4.8, 5.0),
    ("vegetation", "broadleaf_tree_small"): (3.6, 3.7, 4.0),
    ("vegetation", "shrub_searsia"): (1.8, 1.9, 2.3),
    ("vegetation", "shrub_willowleaf"): (2.2, 2.3, 1.8),
    ("infrastructure", "street_lamp_two_arm"): (3.86, 3.29, 8.0),
    ("infrastructure", "bench_street"): (1.8, 0.7, 0.9),
}


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    root: Path = tmp_path_factory.mktemp("sized")
    for (category, asset_id), size in SIZES.items():
        add_asset(root, category, asset_id, size, None, SLOTS)
    return AssetLibrary.open([root])


def problems(document: dict[str, Any], library: AssetLibrary) -> list[str]:
    bounds = {}
    for entry in document["objects"].values():
        geometry = entry["geometry"]
        if geometry["type"] != "mesh":
            continue
        asset = library.assets[geometry["path"].split("/")[2].partition(".")[0]]
        x, y = asset.length_m / 2, asset.width_m / 2
        bounds[geometry["path"]] = ((-x, -y, 0.0), (x, y, asset.height_m))
    spec = check_text(dump_yaml(document), kind="scene").spec
    assert spec is not None
    report = check_geometry(spec, mesh_bounds=bounds)
    return [p.message for p in report.problems if p.code == "objects_overlap"]


@pytest.mark.parametrize("seed", range(40))
def test_no_objects_overlap_in_a_car_park(library: AssetLibrary, seed: int) -> None:
    document = car_park(
        library,
        seed=seed,
        bays=(8, 23, 40, 60)[seed % 4],
        standard=("uk", "us")[seed // 4 % 2],
        occupancy=1.0,
    )
    assert problems(document, library) == []
    kinds = {
        (o["semantic_class"], o["geometry"]["type"]) for o in document["objects"].values()
    }  # the models are used, so the check had something to check
    assert {("vehicle", "mesh"), ("tree", "mesh"), ("pole", "mesh")} <= kinds


@pytest.mark.parametrize("seed", range(12))
def test_no_objects_overlap_on_a_lawn(library: AssetLibrary, seed: int) -> None:
    size = (20.0, 30.0, 50.0)[seed % 3]
    document = lawn(library, seed=seed, width_m=size, depth_m=size, trees=8)
    assert problems(document, library) == []
