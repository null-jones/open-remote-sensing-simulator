"""The container terminal recipe (WP-2.13f)."""

import hashlib
import io
import itertools
import math
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from PIL import Image
from tests.scene.recipes.fake_library import add_asset, make_library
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
    MAX_CLUMPS,
    MAX_TREES,
    MAX_YARD_ITEMS,
    ROAD_X_M,
    Land,
    _segment_distance,
    area_m2,
    footprint_of,
    hedge_runs,
    hedges,
    land_plan,
    overlaps,
    trees,
    yard_items,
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
    assert len(added) > 300
    assert len(wide["objects"]) <= 5000
    # no building stands in without a model
    assert {o["semantic_class"] for o in added} <= {
        "tree",
        "vegetation",
        "vehicle",
        "container",
        "pallet",
    }
    for entry in added:
        x, y, _ = entry["transform"]["translation_m"]
        assert y > -90  # on land
        assert not (abs(x) < 212 and -105 < y < 135)  # not on the terminal or the road
    size = wide["materials"]["terminal_ground"]["area"]["size_m"]
    assert size[0] > 1600
    assert size[1] > 1400


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("far", [200.0, 700.0])
def test_every_allowed_width_of_surroundings_is_a_valid_scene(seed: int, far: float) -> None:
    text = recipe_document("container_terminal", {"seed": seed, "surroundings_m": far})
    assert [(i.code, i.path, i.message) for i in text.issues if i.severity == "error"] == []


@pytest.mark.parametrize("far", [5.0, 150.0, 199.9, 700.1, 2000.0])
def test_widths_that_would_not_work_are_refused(far: float) -> None:
    with pytest.raises(InvalidRecipeParameterError):
        container_terminal(surroundings_m=far)


def test_water_is_one_dark_layer_to_the_south_edge() -> None:
    built = container_terminal(seed=1, surroundings_m=400)
    spectrum = built["materials"]["illustrative_water"]["reflectance"]
    assert max(spectrum["values"]) < 0.05
    ground = built["materials"]["terminal_ground"]
    water = [x for x in ground["layers"] if x.get("semantic_class") == "water"]
    assert [x["material"] for x in water] == ["illustrative_water"]
    south = ground["area"]["center_m"][1] - ground["area"]["size_m"][1] / 2
    ys = [p[1] for a in water[0]["masks"][0]["areas"] for p in a["outer_m"]]
    assert min(ys) == pytest.approx(south, abs=0.01)  # no asphalt beyond the sea


def test_fields_bind_named_measured_spectra_unless_illustrative() -> None:
    built = container_terminal(seed=1, surroundings_m=400)
    stubble = built["materials"]["far_stubble_field"]["reflectance"]
    assert stubble["spectrum_ids"] == [
        "usgs_splib07:splib07a_Grass_AETR70_CA01-AETR-2_NPV_ASDFRa_AREF"
    ]
    drawn = container_terminal(seed=1, surroundings_m=400, spectra="illustrative")
    assert {
        m["reflectance"]["type"] for m in drawn["materials"].values() if "reflectance" in m
    } == {"tabulated"}


def _with_maps(tmp_path: Path) -> AssetLibrary:
    root = tmp_path / "lib"
    values = np.tile(np.arange(64, dtype=np.uint8) * 3, (64, 1))
    out = io.BytesIO()
    Image.fromarray(values, "L").save(out, "PNG")
    maps = root / "buildings" / "warehouse_metal_roof" / "third_party" / "maps"
    slots = [
        {"name": "roof", "material_class": "roof.metal_sheet"},
        {
            "name": "wall",
            "material_class": "wall.concrete",
            "detail": {
                "kind": "brightness",
                "limit": 0.2,
                "maps": [
                    {
                        "file": "third_party/maps/wall.png",
                        "sha256": hashlib.sha256(out.getvalue()).hexdigest(),
                    }
                ],
            },
        },
    ]
    add_asset(root, "buildings", "warehouse_metal_roof", (13.4, 33.8, 11.1), 0.05, slots)
    maps.mkdir(parents=True)
    (maps / "wall.png").write_bytes(out.getvalue())
    return AssetLibrary.open([make_library(root)])


def test_a_library_with_maps_gives_a_valid_scene(tmp_path: Path) -> None:
    built = container_terminal(_with_maps(tmp_path), seed=1, surroundings_m=600)
    spec_of(built)
    assert "warehouse_metal_roof" in built["details"]
    works = [o for k, o in built["objects"].items() if k.startswith("works_")]
    assert works
    for building in works:
        assert building["slots"]["roof"].startswith("illustrative_far_roof")
        assert building["slots"]["wall"] == "illustrative_concrete"
    glossy = container_terminal(_with_maps(tmp_path / "again"), seed=1, glossy=True)
    cars = [o for o in glossy["objects"].values() if o["semantic_class"] == "vehicle"]
    sides = {o["slots"]["windows"] for o in cars if "slots" in o}
    assert sides == {"side_window"}  # tinted, as on any vehicle


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_trees_and_works_keep_clear_of_roads_and_tracks(seed: int) -> None:
    land = _plan(seed)
    lines = [(a, b) for road in land.roads for a, b in itertools.pairwise(road)]
    tracks = [(b.start, b.end) for b in land.borders if b.kind == "track"]
    for x, y, _, _ in trees(seed, land, MAX_TREES):
        assert min(_segment_distance((x, y), a, b) for a, b in tracks) >= 6.0
        assert min(_segment_distance((x, y), a, b) for a, b in lines) >= 3.0
    for building in land.buildings:
        w, s, e, n = footprint_of(building)
        for a, b in lines:
            for t in np.linspace(0.0, 1.0, 20):
                x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
                assert not (w - 5 < x < e + 5 and s - 5 < y < n + 5)


def test_hedges_stand_and_yards_hold_things_clear_of_the_buildings() -> None:
    land = _plan(2)
    runs = hedge_runs(land)
    solids = hedges(2, runs, 5000)
    assert len(runs) < len(solids) <= len(runs) + MAX_CLUMPS
    assert len({h.top_m for h in solids}) > 10  # an uneven top
    assert all(0.6 < h.top_m <= 2.6 for h in solids)
    for skirt in solids[: len(runs)]:
        assert max(math.hypot(*p) for p in skirt.outline) > 3.0
    for clump in solids[len(runs) :]:
        assert max(math.hypot(*p) for p in clump.outline) < 3.0  # 2 to 4 m wide
    assert len(hedges(2, runs, len(runs) + 5)) == len(runs) + 5
    items = yard_items(2, land, 1000)
    assert {i.label for i in items} == {"vehicle", "container", "pallet"}
    assert len(items) <= MAX_YARD_ITEMS
    boxes = [footprint_of(b) for b in land.buildings]
    for item in items:
        assert any(p[0] < item.x < p[2] and p[1] < item.y < p[3] for p in land.plots)
        assert not any(w < item.x < e and s < item.y < n for w, s, e, n in boxes)
    assert yard_items(2, land, 10)[10:] == []


def test_vehicles_in_the_aisles_drive_along_them() -> None:
    places = terminal_layout(ContainerTerminalParams(seed=2, traffic=2.0)).placements
    driving = [
        p
        for p in places
        if p.label == "vehicle" and any(abs(abs(p.y - y) - 3.0) < 1e-9 for y in AISLES_M)
    ]
    assert driving
    for place in driving:
        assert abs((place.heading_deg + 90.0) % 180.0 - 90.0) < 8.0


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


@pytest.mark.parametrize("condition", [0.001, 0.01, 0.02, 0.05])
def test_wp213k_a_little_wear_gives_a_valid_scene(condition: float) -> None:
    for seed in (1, 7483537521713639):
        spec_of(container_terminal(seed=seed, condition=condition))
