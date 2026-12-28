"""WP-2.9c: what an OpenStreetMap import builds stands properly when its ground is terrain."""

import copy

import numpy as np
from tests.scene.test_placement import plane, terrain_of
from tests.services.osm_scene.test_builder import Map, town

from orss.render.scene import compile_scene
from orss.scene.placement import seat_scene
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.checks import check_geometry
from orss.services.osm_scene import BuilderOptions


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


def test_h3_all_parts_of_one_building_share_one_seat_height_on_a_slope() -> None:
    made = Map()
    made.box(0, 0, 40, 20, building="yes", height="6")
    made.box(2, 2, 12, 18, building__part="yes", height="6")
    made.box(14, 2, 24, 18, building__part="yes", height="20", min_height="6")  # a tower
    made.box(26, 2, 38, 8, building__part="yes", height="8", roof__shape="gabled")
    made.box(26, 12, 38, 18, building__part="yes", height="14", min_height="6")
    built = made.build(options=BuilderOptions(greenery="off"))  # walls, not planting
    names = [n for n in built.document["objects"] if n.startswith(("building", "gable"))]
    assert len(names) >= 5
    document = copy.deepcopy(built.document)
    scene = SceneSpec.model_validate(document)
    ground = terrain_of(plane, half=200.0)
    seats = seat_scene(scene, ground)
    levels = {round(float(seats[n].pivot[2]), 6) for n in names}
    assert len(levels) == 1, {n: seats[n].pivot[2] for n in names}
    assert {seats[n].seat for n in names} == {"plinth"}
    problems = check_geometry(scene, terrain=ground).problems
    uneven = {"floats_over_terrain", "sinks_into_terrain"}
    assert not [p for p in problems if p.code in uneven]
    # flat ground reads neither field: without them every solid stands where it did
    for entry in document["objects"].values():
        entry.pop("level_with", None)
        entry.pop("seat", None)
    plain = {name: {"reflectance": 0.3} for name in document["materials"]}
    with_them, without = (
        compile_scene(SceneSpec.model_validate(entries | {"materials": plain}))
        for entries in (built.document, document)
    )
    assert with_them.instances
    for one, other in zip(with_them.instances, without.instances, strict=True):
        np.testing.assert_array_equal(one.matrix, other.matrix)


def test_c1_what_does_not_stand_on_the_ground_gets_no_plinth() -> None:
    made = Map()
    made.box(0, 0, 20, 10, building="yes", height="9", min_height="4")  # over a passage
    made.box(30, 0, 40, 10, building="roof", height="3")  # an open roof
    objects = made.build().document["objects"]
    found = [e for n, e in objects.items() if n.startswith("building_")]
    assert len(found) == 2
    assert not [e for e in found if "seat" in e]
