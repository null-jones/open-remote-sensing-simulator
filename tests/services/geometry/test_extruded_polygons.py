"""Geometry checks and the plan view judge extruded polygons by their outlines (WP-2.10b-3)."""

import io
import re
import time
from typing import Any

import numpy as np
import pytest
from helpers import at, box, scene, sensor
from PIL import Image, ImageDraw

from orss.scene.footprints import Rings
from orss.services.geometry import check_geometry
from orss.services.geometry.camera import Camera
from orss.services.geometry.instances import instances_of
from orss.services.geometry.plan import _shade_outline, draw_plan
from orss.services.specs.acquisition import effective_acquisition

ELL = [[0, 0], [20, 0], [20, 8], [8, 8], [8, 20], [0, 20]]


def house(outline: list, top: float = 6.0, holes: list | None = None) -> dict[str, Any]:
    return {"type": "extruded_polygon", "outer_m": outline, "holes_m": holes or [], "top_m": top}


def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def codes(objects: dict) -> dict[str, str]:
    return {p.code: p.message for p in check_geometry(scene(objects)).problems}


def outline(shape: dict, dx: float = 0, dy: float = 0, rz: float = 0) -> tuple:
    return shape, at(dx, dy, 0, rz), "building"


def car(x: float, y: float, z: float = 0.75) -> tuple:
    return box(4.0, 2.0, 1.5), at(x, y, z), "vehicle"


def test_terraced_houses_that_share_walls_do_not_overlap() -> None:
    terrace = {f"h{k}": outline(house(rect(6 * k, 0, 6 * k + 6, 9))) for k in range(8)}
    terrace["slant"] = outline(house([[48, 0], [55, 0], [53, 9], [48, 9]]))
    terrace["next"] = outline(house([[55, 0], [60, 0], [60, 9], [53, 9]], top=4.0))
    assert codes(terrace) == {}
    # the same turned: the boxes round these overlap widely
    assert codes({k: (g, at(0, 0, 0, 37.0), c) for k, (g, _, c) in terrace.items()}) == {}


def test_a_car_in_the_yard_of_an_l_is_fine_and_one_in_the_wall_is_not() -> None:
    block = outline(house(ELL))
    assert codes({"block": block, "car": car(14, 14)}) == {}
    assert codes({"block": block, "car": car(14, 9)}) == {}  # touching the wall
    found = codes({"block": block, "car": car(14, 8.5)})["objects_overlap"]
    assert "share 2 m2 of ground" in found
    assert "floating" in codes({"block": block, "car": car(14, 14, z=6.75)})  # nothing under it
    assert codes({"block": block, "car": car(4, 14, z=6.75)}) == {}  # on the roof


def test_a_courtyard_and_round_things() -> None:
    ring = outline(house(rect(0, 0, 30, 30), holes=[rect(8, 8, 22, 22)]))
    tree = ({"type": "sphere", "radius_m": 3.0}, at(15, 15, 3.0), "tree")
    assert codes({"ring": ring, "tree": tree}) == {}
    assert "objects_overlap" in codes(
        {
            "ring": ring,
            "tank": ({"type": "cylinder", "radius_m": 3, "height_m": 4}, at(8, 15, 2), "tank"),
        }
    )


@pytest.mark.parametrize(("depth", "flagged"), [(0.04, False), (0.2, True)])
def test_the_area_limit_between_buildings(depth: float, flagged: bool) -> None:
    # a 10 m wall: 0.4 m2 is under the 0.5 m2 limit, 2 m2 over it
    found = codes(
        {
            "a": outline(house(rect(0, 0, 10, 10))),
            "b": outline(house(rect(10 - depth, 0, 20, 10))),
        }
    )
    assert ("objects_overlap" in found) is flagged


def test_a_camera_in_the_yard_is_not_inside_the_building() -> None:
    view = sensor()
    for where, inside in (((14.0, 14.0), False), ((4.0, 4.0), True)):
        document = scene({"block": outline(house(ELL, top=2000.0), -where[0], -where[1])})
        found = {p.code for p in check_geometry(document, sensor=view).problems}
        assert ("camera_inside_object" in found) is inside, where


def test_a_thousand_buildings_are_checked_quickly() -> None:
    ell = [[0, 0], [9, 0], [9, 4], [4, 4], [4, 9], [0, 9]]
    town = {f"h{k:04d}": outline(house(ell), 9.0 * (k % 40), 9.0 * (k // 40)) for k in range(1000)}
    document = scene(town)
    start = time.process_time()
    assert check_geometry(document).problems == ()
    assert time.process_time() - start < 30  # about 1 s on a laptop; the room is for CI


def _plan(objects: dict) -> np.ndarray:
    document = scene(objects, sun=(45.0, 225.0))
    camera = Camera.of(sensor(), effective_acquisition(None, document, sensor()))
    data = draw_plan(instances_of(document, {}), camera, (45.0, 225.0), check_geometry(document))
    return np.asarray(Image.open(io.BytesIO(data)))


def test_a_rectangle_is_drawn_as_the_box_and_a_yard_stays_open() -> None:
    as_box = _plan({"b": (box(12, 8, 6), at(3, 2, 3), "building")})
    as_polygon = _plan({"b": outline(house(rect(-6, -4, 6, 4)), 3, 2)})
    differ = np.any(as_box != as_polygon, axis=-1)
    assert differ.sum() <= 200  # edge pixels of the two rasterisations, of 912 000
    ring = _plan({"r": outline(house(rect(-20, -20, 20, 20), holes=[rect(-10, -10, 10, 10)]))})
    full = _plan({"r": outline(house(rect(-20, -20, 20, 20)))})
    assert np.any(ring != full, axis=-1).sum() > 1000


@pytest.mark.parametrize("turn", [0.0, 33.0])
@pytest.mark.parametrize(
    ("east", "north", "up"),
    [
        (20.0, 0.0, 0.0),  # clear
        (4.0, 0.0, 0.0),  # overlapping the other box
        (6.0, 0.0, 0.0),  # sharing a wall with it
        (20.0, 0.0, 2.0),  # floating
        (20.0, 0.0, -1.5),  # partly below the ground
        (20.0, 0.0, -9.0),  # wholly below it
    ],
)
def test_a_rectangle_polygon_gets_the_checks_of_a_box(
    east: float, north: float, up: float, turn: float
) -> None:
    found = []
    for moved in (
        (box(6.0, 4.0, 3.0), at(east, north, up + 1.5, turn)),
        (house(rect(-3, -2, 3, 2), top=3.0), at(east, north, up, turn)),
    ):
        other = (box(6.0, 4.0, 3.0), at(0, 0, 1.5, turn), "building")
        checks = check_geometry(scene({"other": other, "it": (*moved, "building")}))
        found.append(
            [
                (
                    p.code,
                    p.objects,
                    p.count,
                    p.lines,
                    re.findall(r"reaches [\d.]+ m below|: move .*?\)|floats [\d.]+ m", p.message),
                )
                for p in checks.problems
            ]
        )
    assert found[0] == found[1]
    # something is found wherever something is wrong; a shared wall (unturned) is not
    fine = up == 0.0 and (east == 20.0 or (east == 6.0 and turn == 0.0))
    assert bool(found[0]) is not fine


def test_a_polygon_below_the_ground_is_not_called_centred() -> None:
    sunk = (house(rect(0, 0, 4, 4)), at(0, 0, -1), "building")
    found = codes({"h": sunk})["partly_below_ground"]
    assert "translation_m z = 0 (now -1)" in found
    assert "base_m above its origin" in found
    assert "centred" not in found


def test_the_move_is_given_in_the_objects_own_translation() -> None:
    # outlines in absolute coordinates, both objects at translation 0
    found = codes(
        {
            "house": outline(house(rect(500, 300, 510, 310))),
            "shed": outline(house(rect(508, 302, 512, 304), top=3.0)),
        }
    )["objects_overlap"]
    assert "move shed 2 m east (translation_m x 0 to 2)" in found


def test_an_off_centre_mesh_is_moved_from_its_own_translation() -> None:
    mesh = {"type": "mesh", "path": "a.obj"}
    built = scene(
        {
            "big": (box(10, 10, 10), at(0, 0, 5), "building"),
            "off": (mesh, at(1, 0, 0), "vehicle"),
        }
    )
    report = check_geometry(built, mesh_bounds={"a.obj": ((3, -1, 0), (5, 1, 8))})
    (problem,) = [p for p in report.problems if p.code == "objects_overlap"]
    # its box is from x = 4 to 6, the other's edge is at 5
    assert "move off 1 m east (translation_m x 1 to 2)" in problem.message


def test_pairs_beyond_the_work_limit_are_said_not_to_be_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("orss.services.geometry.pairs.MAX_FOOTPRINT_WORK", 4_000)
    # five-cornered, so that they are not judged by the quick way
    shape = [[0, 0], [4, 0], [5, 2], [4, 4], [0, 4]]
    report = check_geometry(scene({f"h{k}": outline(house(shape), k * 0.1) for k in range(4)}))
    (note,) = [n for n in report.notes if "not checked for overlap" in n]
    assert "5 pairs" in note
    (problem,) = [p for p in report.problems if p.code == "objects_overlap"]
    assert problem.count == 1
    assert "floating" not in {p.code for p in report.problems}


def test_a_pile_of_rectangles_is_checked_whole() -> None:
    pile = {f"h{k}": outline(house(rect(0, 0, 10, 10)), k * 0.01) for k in range(200)}
    took = time.process_time()
    report = check_geometry(scene(pile))
    # 19,900 pairs at once, about 0.2 s; one at a time they took over 5 s
    assert time.process_time() - took < 4.0
    assert not report.notes
    (problem,) = [p for p in report.problems if p.code == "objects_overlap"]
    assert problem.count == 200 * 199 // 2


def test_scale_stretches_the_ground_covered() -> None:
    block = house(rect(0, 0, 10, 6))
    stretched = {**at(0, 0, 0), "scale": [2.0, 1.0, 1.0]}
    assert codes({"block": outline(block), "car": car(15, 3)}) == {}
    assert "objects_overlap" in codes({"block": (block, stretched, "building"), "car": car(15, 3)})


@pytest.mark.parametrize(("base", "flagged"), [(2.96, False), (2.9, True)])
def test_two_outlines_must_share_more_than_five_centimetres_of_height(
    base: float, flagged: bool
) -> None:
    lintel = house(rect(2, 0, 12, 4), top=3.0) | {"base_m": base}
    found = codes({"a": outline(house(rect(0, 0, 10, 4), top=3.0)), "b": outline(lintel)})
    assert ("objects_overlap" in found) is flagged


def test_a_tilted_outline_is_checked_by_its_box() -> None:
    tilted = (house(ELL), at(0, 0, 0, rx=2.0), "building")
    assert "objects_overlap" in codes({"block": tilted, "car": car(14, 14, z=1.5)})


def test_a_raised_outline_floats() -> None:
    raised = house(rect(0, 0, 4, 4)) | {"base_m": 2.0}
    assert "hangs 2 m" in codes({"h": outline(raised)})["floating"]


@pytest.mark.parametrize("shape", [rect(0, 0, 10, 10), ELL])
def test_half_a_metre_beside_a_wall_is_not_resting_on_it(shape: list) -> None:
    beside = car(-2.5, 4, z=3.0)  # its end at west 0.5
    assert "floating" in codes({"h": outline(house(shape)), "car": beside})
    assert "floating" not in codes({"h": outline(house(shape)), "car": car(-2.0, 4, z=3.0)})


def test_the_shadow_of_a_raised_outline_is_swept_from_its_base_not_from_the_ground() -> None:
    # A 10 m square from 30 to 33 m up, shadows falling 2 m east per metre of height: the
    # shadow of its base starts 60 m east and that of its top ends 76 m east.
    canvas = Image.new("L", (100, 20), 0)
    _shade_outline(
        ImageDraw.Draw(canvas),
        Rings.of(rect(0, 0, 10, 10)),
        lambda x, y: (x, y),
        np.array([2.0, 0.0]),
        30.0,
        33.0,
        75,
        canvas.size,
    )
    shaded = np.asarray(canvas)[5]
    assert (shaded[61:76] == 75).all()
    assert not shaded[:59].any()
    assert not shaded[78:].any()


def test_half_a_metre_from_a_wall_in_the_notch_of_an_l_is_not_resting_on_it() -> None:
    # the boxes round the two overlap, so only the outlines can tell
    block = outline(house(ELL))
    assert "floating" in codes({"h": block, "car": car(10.5, 14, z=3.0)})
    assert "floating" not in codes({"h": block, "car": car(10.0, 14, z=3.0)})
