"""WP-2.9c: what an OpenStreetMap import builds stands properly when its ground is terrain."""

import copy

from tests.scene.test_placement import plane, terrain_of
from tests.services.osm_scene.test_builder import town

from orss.scene.spec.models import SceneSpec
from orss.services.geometry.checks import check_geometry


def test_c1_imported_buildings_stand_on_plinths_and_raise_no_wall_of_warnings() -> None:
    built = town().build()
    walls = {
        name: entry
        for name, entry in built.document["objects"].items()
        if name.startswith("building_")
    }
    assert len(walls) == 4
    assert {entry["seat"] for entry in walls.values()} == {"plinth"}

    document = copy.deepcopy(built.document)
    document["ground"] = {
        "type": "terrain",
        "material": document["ground"]["material"],
        "elevation": {"path": "dem.tif", "sha256": "0" * 64, "credit": "x"},
    }
    ground = terrain_of(plane, half=200.0)  # rises 0.3 to the east: every house is uneven
    problems = check_geometry(SceneSpec.model_validate(document), terrain=ground).problems
    for problem in problems:
        assert not [n for n in problem.objects if n.startswith("building_")], problem.message
    # one line a kind, however many things it names
    codes = [p.code for p in problems]
    assert len(codes) == len(set(codes))

    for entry in document["objects"].values():
        entry.pop("seat", None)
    problems = check_geometry(SceneSpec.model_validate(document), terrain=ground).problems
    assert any(n.startswith("building_") for p in problems for n in p.objects)
