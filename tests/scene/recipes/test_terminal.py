"""The container terminal recipe (WP-2.13f)."""

from pathlib import Path
from typing import Any, get_args

import pytest
from tests.scene.recipes.fake_library import add_asset
from tests.scene.recipes.helpers import spec_of
from typer.testing import CliRunner

from orss.cli.main import app
from orss.errors import InvalidRecipeParameterError
from orss.mcp.tools import NewScene
from orss.scene.recipes import container_terminal
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.terminal import (
    _SIZES,
    AISLES_M,
    CARGO_BAYS,
    CONTAINER_HEIGHT_M,
    CRANE_TIP_Y_M,
    CRANES_M,
    FENCE_NORTH_M,
    NORTH_ROAD_M,
    PUBLIC_ROAD_M,
    QUAY_EDGE_M,
    QUAY_ROAD_M,
    SHIP_M,
    TRAILER,
    TRAILER_M,
    TRAILER_PARK,
    ContainerTerminalParams,
    _quay_marks,
    _repairs,
    footprint,
    terminal_layout,
)
from orss.scene.recipes.terminal_surroundings import (
    MAX_TREES,
    ROAD_X_M,
    Land,
    area_m2,
    land_plan,
    overlaps,
    trees,
)
from orss.services.geometry.checks import check_geometry
from orss.services.recipes import recipe_document


def counts(document: dict[str, Any]) -> dict[str, int]:
    found: dict[str, int] = {}
    for entry in document["objects"].values():
        label = entry["semantic_class"]
        found[label] = found.get(label, 0) + 1
    return found


def test_a_seed_gives_one_scene_of_thousands_of_objects() -> None:
    first = container_terminal(seed=3)
    assert first == container_terminal(seed=3)
    assert first != container_terminal(seed=4)
    assert 2000 <= len(first["objects"]) <= 5000
    assert counts(first)["container"] > 1200
    assert "opaque surface" in first["metadata"]["description"]
    assert "No asset library" in first["metadata"]["description"]


@pytest.mark.parametrize("seed", [0, 7, 21])
def test_nothing_overlaps(seed: int) -> None:
    document = container_terminal(seed=seed, fill=1.0, traffic=2.0)
    assert len(document["objects"]) <= 5000  # the scene format's limit
    report = check_geometry(spec_of(document))
    assert [p.code for p in report.problems] == []


def test_every_upper_container_stands_on_one() -> None:
    places = terminal_layout(ContainerTerminalParams(seed=5)).placements
    boxes = [p for p in places if p.label == "container"]
    assert {round(p.z / CONTAINER_HEIGHT_M, 6) for p in boxes} == {0.0, 1.0, 2.0, 3.0}
    for box in (p for p in boxes if p.z > 0):
        assert any(
            abs(box.z - p.z - CONTAINER_HEIGHT_M) < 1e-9
            and abs(box.x - p.x) < 0.2
            and abs(box.y - p.y) < 0.3
            and box.asset == p.asset
            for p in boxes
        ), box


def test_the_ship_takes_the_berth_and_moves_nothing_else() -> None:
    params = ContainerTerminalParams(seed=2, traffic=2.0)
    without = terminal_layout(params)
    with_ship = terminal_layout(params, ship=True, trailers=True)
    assert with_ship.placements[: len(without.placements)] == without.placements
    # nothing but the cranes' booms is over the water until the ship comes
    assert {p.label for p in without.placements if p.y < QUAY_EDGE_M} <= {"crane"}
    added = with_ship.placements[len(without.placements) :]
    assert [p.label for p in added].count("ship") == 1
    trailers = [p for p in added if p.asset == TRAILER]
    assert trailers
    assert all(abs(p.y - TRAILER_PARK[1]) < 0.5 for p in trailers)
    assert len(without.placements) + len(added) <= 5000


def test_the_cargo_stands_on_the_hatches() -> None:
    yard = terminal_layout(ContainerTerminalParams(seed=2), ship=True)
    boxes = [p for p in yard.placements if p.label == "container" and p.y < QUAY_EDGE_M]
    assert len(boxes) > 400
    west, south, east, north = footprint(*SHIP_M, 0.0, 228.4, 32.2)
    assert all(west < p.x < east and south < p.y < north for p in boxes)
    under = [p for p in boxes if abs(p.x - CRANES_M[0]) < 6 and p.y > CRANE_TIP_Y_M]
    assert under
    assert max(p.z for p in under) < 11.1
    floors = {floor for _, floor, _, _ in CARGO_BAYS}
    tiers = {(p.z - floor) / CONTAINER_HEIGHT_M for p in boxes for floor in floors}
    assert {0.0, 1.0, 2.0, 3.0, 4.0} <= {round(t, 6) for t in tiers}
    for box in boxes:
        if box.z > 11.1:
            assert any(
                abs(box.z - p.z - CONTAINER_HEIGHT_M) < 1e-6
                and abs(box.x - p.x) < 0.1
                and abs(box.y - p.y) < 0.1
                for p in boxes
            ), box


def test_wear_and_colours_vary_and_a_new_yard_is_not_rusty() -> None:
    worn = terminal_layout(ContainerTerminalParams(seed=1, condition=1.0)).placements
    new = terminal_layout(ContainerTerminalParams(seed=1, condition=0.0)).placements
    worn_paints = {p.paint for p in worn if p.label == "container"}
    new_paints = {p.paint for p in new if p.label == "container"}
    assert len({p.split("/")[0] for p in worn_paints if p}) >= 6
    assert any(p and p.endswith("/rusty") for p in worn_paints)
    assert not any(p and p.endswith("/rusty") for p in new_paints)


def test_fill_and_tiers_control_the_stacks() -> None:
    assert counts(container_terminal(fill=0.0)).get("container", 0) == 0
    low = terminal_layout(ContainerTerminalParams(max_tiers=1)).placements
    assert {p.z for p in low if p.label == "container"} == {0.0}


def test_a_wrong_parameter_is_named() -> None:
    with pytest.raises(InvalidRecipeParameterError, match="max_tiers"):
        container_terminal(max_tiers=9)


def test_library_models_take_the_paint_of_each_box(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    shell = {"name": "shell", "material_class": "paint.container",
             "allowed_variants": ["paint.container", "paint.automotive.*"]}  # fmt: skip
    hardware = {"name": "hardware", "material_class": "metal.galvanised_steel"}
    for name, length in (("iso_container_20ft", 6.058), ("iso_container_40ft", 12.192)):
        add_asset(root, "containers", name, (length, 2.438, 2.591), 0.05, [shell, hardware])
    roof = {"name": "roof", "material_class": "roof.metal_sheet"}
    add_asset(root, "buildings", "warehouse_metal_roof", (13.4, 33.8, 11.1), 0.3, [roof])
    library = AssetLibrary.open([root])

    document = container_terminal(library, seed=1, pixel_m=0.1)  # finer than the shed's 0.3
    spec_of(document)
    boxes = [o for o in document["objects"].values() if o["semantic_class"] == "container"]
    assert all(o["geometry"]["type"] == "mesh" for o in boxes)
    assert len({o["slots"]["shell"] for o in boxes}) > 10
    assert all(o["slots"]["shell"].startswith("illustrative_box_") for o in boxes)
    assert {o["slots"]["hardware"] for o in boxes} == {"illustrative_galvanised"}
    warehouse = [o for o in document["objects"].values() if o["semantic_class"] == "building"]
    meshes = [o for o in warehouse if o["geometry"]["type"] == "mesh"]
    roofs = [o["slots"]["roof"] for o in meshes]
    assert len(roofs) == 4
    assert len(set(roofs)) == 4  # each bay weathered its own way
    assert any("A. Maker" in line for line in document["metadata"]["references"])


def test_the_services_know_the_recipe() -> None:
    text = recipe_document("container_terminal", {"seed": 2, "fill": 0.1})
    assert "container_terminal recipe" in text.text
    assert not [i for i in text.issues if i.severity == "error"]


def test_room_is_left_for_trailers() -> None:
    yard = terminal_layout(ContainerTerminalParams(seed=4, traffic=2.0))
    assert len(yard.trailer_slots) > TRAILER_PARK[3]  # the park, and some behind trucks
    taken = [
        footprint(p.x, p.y, p.heading_deg, *_SIZES[p.asset][:2])
        for p in yard.placements
        if p.z == 0
    ]
    slots = [footprint(*slot, *TRAILER_M) for slot in yard.trailer_slots]
    for n, slot in enumerate(slots):
        others = taken + slots[n + 1 :]
        hits = [
            o
            for o in others
            if slot[0] < o[2] and o[0] < slot[2] and slot[1] < o[3] and o[1] < slot[3]
        ]
        assert not hits, (yard.trailer_slots[n], hits)


def test_repairs_lie_in_the_driven_lanes() -> None:
    lanes = (*AISLES_M, NORTH_ROAD_M, QUAY_ROAD_M)
    for west, south, east, north in _repairs(ContainerTerminalParams(seed=3, condition=1.0)):
        assert east - west <= 6.0
        assert north - south <= 3.0
        assert min(abs(abs((south + north) / 2 - y) - 3.0) for y in lanes) < 1e-6


def test_the_command_line_writes_the_terminal(tmp_path: Path) -> None:
    out = tmp_path / "terminal.yaml"
    result = CliRunner().invoke(
        app, ["scene", "new", "container-terminal", "--fill", "0.1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "container_terminal recipe" in out.read_text()


def test_the_mcp_tool_takes_the_recipe() -> None:
    values = get_args(NewScene.model_fields["recipe"].annotation)
    assert "container_terminal" in values


def test_no_tyre_mark_runs_the_length_of_the_quay() -> None:
    for seed in (1, 5):
        paths = _quay_marks(ContainerTerminalParams(seed=seed))
        assert len(paths) > 40
        assert max(max(x for x, _ in p) - min(x for x, _ in p) for p in paths) < 80.0


def test_the_surroundings_reach_as_far_as_asked_and_move_nothing() -> None:
    alone = container_terminal(seed=3)
    wide = container_terminal(seed=3, surroundings_m=600)
    spec_of(wide)
    assert all(wide["objects"][key] == value for key, value in alone["objects"].items())
    added = [o for k, o in wide["objects"].items() if k not in alone["objects"]]
    assert 100 < len(added) <= 350  # trees only: no building stands in without a model
    assert len(wide["objects"]) <= 5000
    assert {o["semantic_class"] for o in added} == {"tree"}
    for tree in added:
        x, y, _ = tree["transform"]["translation_m"]
        assert y > -80  # on land
        assert not (abs(x) < 212 and -105 < y < 135)  # not on the terminal or the road
    size = wide["materials"]["terminal_ground"]["area"]["size_m"]
    assert size[0] > 1600
    assert size[1] > 1400


def _plan(seed: int = 1, far_m: float = 600.0) -> Land:
    return land_plan(seed, far_m, 220.0, QUAY_EDGE_M, FENCE_NORTH_M, PUBLIC_ROAD_M)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fields_fill_the_land_and_share_their_borders(seed: int) -> None:
    land = _plan(seed)
    assert land == _plan(seed)
    farmland = sum((e - w) * (n - s) for w, s, e, n in land.regions)
    covered = sum(area_m2(f.outline) for f in land.fields)
    assert covered == pytest.approx(farmland, rel=1e-4, abs=0)  # corners are rounded to 1 cm
    areas = [area_m2(f.outline) for f in land.fields]
    assert max(areas) <= 1.2e5
    assert min(areas) >= 8e3
    assert {b.kind for b in land.borders} == {"track", "hedge"}
    assert len(land.borders) >= len(land.fields) - len(land.regions)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_coast_bends_and_the_roads_leave_the_picture(seed: int) -> None:
    land = _plan(seed)
    for coast in (land.west_coast, land.east_coast):
        near = [y for x, y in coast if abs(x) <= 220 + 600]
        assert max(near) - min(near) > 80
    gate = [r for r in land.roads if r[0] == (ROAD_X_M, FENCE_NORTH_M)]
    assert gate
    ends = [r[-1] for r in land.roads]
    assert any(y > FENCE_NORTH_M + 560 for _, y in ends)  # north, to the edge
    assert any(abs(x) > 800 for x, _ in ends)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_works_stand_in_plots_beside_the_road(seed: int) -> None:
    land = _plan(seed)
    assert len(land.plots) >= 8
    for n, plot in enumerate(land.plots):
        assert plot[1] > PUBLIC_ROAD_M[1]
        assert not any(overlaps(plot, other) for other in land.plots[n + 1 :])
    for building in land.buildings:
        assert any(p[0] < building.x < p[2] and p[1] < building.y < p[3] for p in land.plots)
    for x, y, _, _ in trees(seed, land, MAX_TREES):
        assert not any(p[0] < x < p[2] and p[1] < y < p[3] for p in land.plots)


def test_a_library_building_stands_in_the_works(tmp_path: Path) -> None:
    slots = [{"name": "roof", "material_class": "roof.metal_sheet"},
             {"name": "walls", "material_class": "wall.concrete"}]  # fmt: skip
    add_asset(tmp_path, "buildings", "warehouse_gable_long", (54.9, 33.0, 11.7), 0.05, slots)
    built = container_terminal(AssetLibrary.open([tmp_path]), seed=1, surroundings_m=600)
    works = [o for k, o in built["objects"].items() if k.startswith("works_")]
    assert works
    assert {o["semantic_class"] for o in works} == {"building"}
    assert any(
        name.startswith("illustrative_far_roof") for o in works for name in o["slots"].values()
    )
