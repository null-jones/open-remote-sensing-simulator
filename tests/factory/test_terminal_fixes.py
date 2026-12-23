"""WP-2.13k fixes: the findings of the review of the terminal's training labels, one by one."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw
from tests.factory.fake_run import fake_render
from tests.factory.test_chip import SENSOR, _run, _scene
from tests.scene.recipes.fake_library import add_asset, make_library
from tests.scene.recipes.helpers import spec_of

from orss.factory import checks, labels
from orss.factory import chip as chip_module
from orss.factory.chip import export_chip
from orss.factory.documents import scene_documents
from orss.factory.draws import draw_scene
from orss.factory.labels import CLASSES, INSTANCE_CLASSES, SURFACES
from orss.factory.noise import HELD, REGIONS
from orss.factory.spec import DatasetSpec, interleaved
from orss.instrument import detector_parameters_from_spec
from orss.render.camera import Camera
from orss.scene.recipes import container_terminal
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.terminal import (
    FENCE_NORTH_M,
    QUAY_EDGE_M,
    WATER_SOUTH_M,
    WIDTH_M,
    ContainerTerminalParams,
    terminal_layout,
)
from orss.scene.recipes.terminal_plan import TERMINAL_SITES, terminal_plan
from orss.scene.spec.models import SceneSpec
from orss.services import datasets
from orss.services.datasets import build_dataset, check_dataset, noise_outlook
from orss.services.geometry.checks import check_geometry


def _terminals(**values: object) -> DatasetSpec:
    base: dict[str, Any] = {
        "kind": "dataset",
        "schema_version": 0,
        "seed": 1,
        "count": 100,
        "splits": {"train": 14, "val": 2, "test": 2, "test_assets": 0},
        "held_out_assets": [],
        "lawn": {"share": 0},
        "terminal": {"share": 1, "surroundings_m": 200},
    }
    return DatasetSpec.model_validate({**base, **values})


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    root = make_library(tmp_path_factory.mktemp("lib") / "library")
    body = {"name": "body", "material_class": "paint.automotive.white",
            "allowed_variants": ["paint.automotive.*"]}  # fmt: skip
    shell = {"name": "shell", "material_class": "paint.container",
             "allowed_variants": ["paint.container", "paint.automotive.*"]}  # fmt: skip
    hull = {"name": "hull", "material_class": "paint.marine_hull"}
    for name, category, size, slot in (
        ("iso_container_20ft", "containers", (6.058, 2.438, 2.591), shell),
        ("iso_container_40ft", "containers", (12.192, 2.438, 2.591), shell),
        ("ship_container_panamax", "ships", (228.4, 32.2, 30.0), hull),
        ("ship_general_cargo", "ships", (127.07, 19.26, 20.0), hull),
        ("ship_tanker", "ships", (274.99, 44.87, 40.0), hull),
        ("trailer_semi_reefer", "vehicles", (13.6, 2.5, 4.0), body),
        ("truck_box_cabover", "vehicles", (10.0, 2.5, 3.6), body),
        ("truck_recovery_flatbed", "vehicles", (6.9, 2.5, 3.9), body),
        ("storage_tank_flat_roof", "buildings", (17.8, 17.8, 12.0), shell),
    ):
        add_asset(root, category, name, size, 0.3, [slot])
    return AssetLibrary.open([root])


def _road(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in document["objects"].values() if o["semantic_class"] in ("vehicle", "truck")]


def test_h1_a_mixed_default_set_has_no_box_vehicle_in_a_terminal(library: AssetLibrary) -> None:
    spec = DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "seed": 3, "count": 40,
         "terminal": {"share": 0.5}, "splits": {"test_assets": 2},
         "held_out_assets": ["hatchback_supermini"]}
    )  # fmt: skip
    seen = 0
    for index in range(40):
        draw = draw_scene(spec, index)
        if draw.recipe != "terminal":
            continue
        document = scene_documents(spec, draw, library).scene
        road = _road(document)
        seen += len(road)
        assert all(o["geometry"]["type"] == "mesh" for o in road), (index, draw.split)
    assert seen > 100


def test_h2_terminals_vary_and_no_split_shares_a_block_grid(library: AssetLibrary) -> None:
    spec = _terminals()
    draws = [draw_scene(spec, i) for i in range(100)]
    plans = [
        terminal_plan(int(d.parameters["seed"]), int(d.parameters["site"]), library.assets)
        for d in draws
    ]
    assert len({d.parameters["site"] for d in draws}) > 30
    for field in ("columns", "bays", "cranes_x_m", "ship_x_m", "ship_heading_deg", "aisles_m",
                  "warehouse_x_m"):  # fmt: skip
        assert len({getattr(p, field) for p in plans}) > 1, field
    assert {p.ship for p in plans} == {
        "ship_container_panamax",
        "ship_general_cargo",
        "ship_tanker",
    }
    by_split: dict[str, set[object]] = {}
    for draw in draws:
        by_split.setdefault(draw.split, set()).add(draw.parameters["site"])
    assert not by_split["train"] & (by_split["val"] | by_split["test"])
    assert not by_split["val"] & by_split["test"]


@pytest.mark.parametrize("site", [0, 11, 26, 41, 63])
def test_h2_a_varied_terminal_has_nothing_overlapping(library: AssetLibrary, site: int) -> None:
    document = container_terminal(
        library, seed=site, layout="varied", site=site, fill=1.0, traffic=2.0
    )
    assert len(document["objects"]) <= 5000
    assert [p.code for p in check_geometry(spec_of(document)).problems] == []


def test_h2_without_the_new_settings_the_bytes_are_as_before() -> None:
    assert container_terminal(seed=3) == container_terminal(seed=3, layout="standard", sea_m=0)
    assert (
        terminal_layout(ContainerTerminalParams(seed=3)).plan
        == terminal_layout(ContainerTerminalParams(seed=4)).plan
    )


def test_h2_the_check_finds_a_terminal_site_in_two_splits() -> None:
    chips = {
        f"{i:05d}": {
            "id": f"{i:05d}",
            "image_id": i,
            "split": split,
            "recipe": "terminal",
            "seed": i,
            "parameters": {"site": 5, "seed": i},
            "bays": 0,
            "annotated": set(),
            "placed": set(),
        }
        for i, split in enumerate(("train", "val"))
    }
    assert checks._split_problems(_terminals(), chips) == [
        "terminal site 5 is in the splits train, val"
    ]


def test_h2_a_block_with_no_site_for_a_split_is_refused() -> None:
    with pytest.raises(ValueError, match="terminal sites"):
        _terminals(splits={"train": 200, "val": 1, "test": 1, "test_assets": 0})
    assert len(TERMINAL_SITES) == 72
    assert interleaved((14, 2, 2, 0)).count("train") == 14


def _corners(spec: DatasetSpec, index: int, library: AssetLibrary) -> Any:
    draw = draw_scene(spec, index)
    documents = scene_documents(spec, draw, library)
    x, y = documents.run["acquisition"]["scene_centre_offset_m"]
    size = spec.sensor.chip_px
    camera = Camera(
        size,
        size,
        draw.view.gsd_m,
        spec.sensor.altitude_m,
        draw.view.off_nadir_deg,
        draw.view.view_azimuth_deg,
        heading_deg=draw.view.image_top_azimuth_deg,
        target_m=(x, y, 0.0),
    )
    at = np.array([[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]])
    origin, direction = camera.rays(at[:, 0], at[:, 1])
    ground = origin - direction * (origin[:, 2] / direction[:, 2])[:, None]
    return documents, ground[:, :2]


def _in(rects: Any, x: float, y: float) -> bool:
    return any(w <= x <= e and s <= y <= n for w, s, e, n in rects)


@pytest.mark.parametrize("surroundings", [0, 200])
def test_h3_the_water_reaches_past_everything_a_chip_sees(
    library: AssetLibrary, surroundings: int
) -> None:
    spec = _terminals(terminal={"share": 1, "surroundings_m": surroundings})
    seaward = 0
    for index in range(12):
        documents, corners = _corners(spec, index, library)
        assert documents.extent is not None
        for x, y in corners:
            if y < QUAY_EDGE_M:
                seaward += 1
                assert _in(documents.extent, x, y), (index, x, y)
    assert seaward


def test_h3_ground_beyond_the_scene_has_no_label(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    # the camera of the hand-made run looks near (0, 0): a rectangle that covers nothing
    export_chip(
        run, _scene(), SENSOR, tmp_path, tmp_path / "chip", "00000", extent=[(900, 900, 901, 901)]
    )
    classes = np.asarray(Image.open(tmp_path / "chip" / "mask_class.png"))
    surface = np.asarray(Image.open(tmp_path / "chip" / "mask_surface.png"))
    instance = np.asarray(Image.open(tmp_path / "chip" / "mask_instance.png"))
    assert set(np.unique(classes[instance == 0])) == {labels.NO_LABEL}
    assert set(np.unique(surface[instance == 0])) == {labels.NO_LABEL}
    assert np.load(tmp_path / "chip" / "abundance.npy")[instance == 0].sum() == 0
    assert labels.NO_LABEL not in classes[instance > 0]


def test_h4_a_truck_in_a_car_park_is_a_truck(tmp_path: Path) -> None:
    root = tmp_path / "library"
    body = {"name": "body", "material_class": "paint.automotive.white",
            "allowed_variants": ["paint.automotive.*"]}  # fmt: skip
    add_asset(root, "vehicles", "truck_box_cabover", (5.0, 2.0, 2.0), 0.05, [body])
    spec = DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "seed": 1, "lawn": {"share": 0},
         "held_out_assets": [], "splits": {"test_assets": 0}}
    )  # fmt: skip
    document = scene_documents(spec, draw_scene(spec, 0), AssetLibrary.open([root])).scene
    named = [
        o for o in document["objects"].values()
        if "truck_box_cabover" in str(o["geometry"].get("path"))
    ]  # fmt: skip
    assert named
    assert {o["semantic_class"] for o in named} == {"truck"}


def _box(size: tuple[float, float, float]) -> dict[str, Any]:
    return {"type": "box", "size_m": list(size)}


def test_m1_a_ships_own_cargo_is_not_cover(tmp_path: Path) -> None:
    scene = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "materials": {"m": {"reflectance": {"type": "constant", "value": 0.2}}},
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
            "ground": {"material": "m", "semantic_class": "water"},
            "objects": {
                name: {
                    "semantic_class": kind,
                    "instance_id": number,
                    "material": "m",
                    "geometry": _box(size),
                    "transform": {"translation_m": list(at)},
                }
                for name, kind, number, size, at in (
                    ("ship", "ship", 1, (8.0, 4.0, 1.0), (0.0, 0.0, 0.5)),
                    ("box", "container", 2, (4.0, 4.0, 1.0), (0.0, 0.0, 1.5)),
                    ("ashore", "container", 3, (2.0, 2.0, 1.0), (0.0, -4.5, 0.5)),
                )
            },
        }
    )
    camera = Camera(100, 100, 0.1, 1000.0)
    mask = np.zeros((100, 100), np.uint16)
    mask[30:70, 10:90] = 1  # the deck, 8 x 4 m
    mask[30:70, 30:70] = 2  # its cargo covers half of it
    found = {v.name: v for v in labels.vehicle_labels(mask, scene, tmp_path, camera)}
    assert found["ship"].visible_fraction == pytest.approx(1.0, abs=0.03)
    assert found["ship"].visible_px == 1600
    assert found["box"].visible_fraction == pytest.approx(1.0, abs=0.03)


def test_m2_containers_have_a_noise_region_of_their_own() -> None:
    assert "containers" in REGIONS
    instance = np.array([[0, 1, 2, 3]])
    classes = np.array([[CLASSES.index(n) for n in ("ground", "vehicle", "container", "crane")]])
    layer = np.array([[0.001, 0.002, 0.004, 0.01]], np.float32)
    layers = {
        "shadow_fraction": np.zeros((1, 4), np.float32),
        "instance_mask": instance,
        "radiance_noise_560nm": layer,
    }
    params = detector_parameters_from_spec(SENSOR)
    signal = np.full((1, 4, 1), 1000.0)
    found = chip_module._noise(layers, signal, params, [560.0], [1], classes.astype(np.uint8))
    assert {k: v["pixels"] for k, v in found.items() if v["pixels"]} == {
        "sunlit_ground": 1,
        "vehicles": 1,
        "containers": 1,
        "other_objects": 1,
    }
    assert "containers" in noise_outlook("terminal", 32)


def test_m2_a_chip_of_before_without_the_region_is_still_judged() -> None:
    band = {"560": {"render": 0.001, "render_rms": 0.001, "sensor": 0.01}}
    noise = {name: {"pixels": 200, "bands": band} for name in REGIONS if name != "containers"}
    assert checks.chip_noise({"recipe": "terminal", "noise": noise}).state == "met"


def test_m3_the_plan_does_not_call_blurred_terminal_figures_unblurred() -> None:
    assert "without blur" not in noise_outlook("terminal", 32)
    assert "with the default blur" in noise_outlook("terminal", 32)
    assert "without blur" in noise_outlook("car_park", 32)


def test_m4_a_category_list_of_before_is_accepted_and_nothing_else() -> None:
    wanted = {
        "images": [{"id": 1}],
        "annotations": [],
        "categories": [{"id": i, "name": n} for i, n in enumerate(INSTANCE_CLASSES, 1)],
    }
    old = {**wanted, "categories": wanted["categories"][:1]}
    assert datasets._same_annotations(old, wanted)
    assert not datasets._same_annotations({**old, "images": []}, wanted)
    assert not datasets._same_annotations({**old, "categories": []}, wanted)
    assert not datasets._same_annotations(
        {**old, "categories": [{"id": 1, "name": "ship"}]}, wanted
    )


def test_m4_an_old_chip_with_a_wrong_count_is_reported() -> None:
    chip = {"image_id": 0, "rows": 2, "columns": 2, "vehicles": 3}
    coco = {
        "images": [{"id": 0, "file_name": "rgb.png", "width": 2, "height": 2}],
        "annotations": [],
    }
    blank = np.zeros((2, 2), np.uint8)
    assert checks._label_problems(chip, coco, blank, blank) == ["0 annotations for 3 objects"]


@pytest.fixture(scope="module")
def built(
    tmp_path_factory: pytest.TempPathFactory, library: AssetLibrary
) -> tuple[Path, DatasetSpec]:
    folder = tmp_path_factory.mktemp("terminals")
    spec = _terminals(
        count=6, splits={"train": 2, "val": 2, "test": 2, "test_assets": 0},
        sensor={"chip_px": 32},
    )  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
        patch.delenv("ORSS_MATERIAL_PACK", raising=False)
        report = build_dataset(
            spec, folder / "out", library=library, cache=folder / "cache", render=fake_render
        )
    assert report.complete
    return folder / "out", spec


def test_m4_a_set_with_the_category_list_of_before_passes_the_check(
    built: tuple[Path, DatasetSpec], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    shutil.copytree(built[0], out)
    assert check_dataset(out)["fails"] == []
    for path in (out / "annotations").iterdir():
        coco = json.loads(path.read_text())
        coco["categories"] = coco["categories"][:1]
        path.write_text(json.dumps(coco))
    assert check_dataset(out)["fails"] == []


def test_m6_every_split_has_a_chip_at_the_quay_and_the_card_counts_classes(
    built: tuple[Path, DatasetSpec],
) -> None:
    spec = _terminals()
    draws = [draw_scene(spec, i) for i in range(100)]
    quay = [d for d in draws if d.view.at_quay]
    assert {d.split for d in quay} == {"train", "val", "test"}
    assert all(d.parameters["ship"] for d in quay)
    for split in ("train", "val", "test"):
        here = [d for d in draws if d.split == split]
        share = sum(d.view.at_quay for d in here) / len(here)
        assert share == pytest.approx(spec.terminal.quay_share, abs=1 / len(here) + 1e-9)
    out, _ = built
    card = (out / "README.md").read_text()
    assert "| class | train | val | test |" in card
    assert "| vehicle (objects) |" in card
    numbers = json.loads((out / "check.json").read_text())["splits"]
    assert set(numbers["val"]["instances"]) == set(INSTANCE_CLASSES)


def test_m7_water_and_containers_have_surfaces_of_their_own() -> None:
    assert SURFACES[:8] == (
        "asphalt", "concrete", "paint", "grass", "soil", "foliage", "roof", "other"
    )  # fmt: skip
    for name, group in (("water", "water"), ("box_red", "container")):
        assert SURFACES[labels.surface_index(name)] == group


def test_m5_the_recipe_names_trucks_and_the_tank(library: AssetLibrary) -> None:
    document = container_terminal(library, seed=1)
    trucks = [
        o for o in _road(document)
        if "/truck_" in str(o["geometry"].get("path"))
    ]  # fmt: skip
    assert trucks
    assert {o["semantic_class"] for o in trucks} == {"truck"}
    far = container_terminal(library, seed=1, surroundings_m=600)
    tanks = [
        o for o in far["objects"].values()
        if "storage_tank_flat_roof" in str(o["geometry"].get("path"))
    ]  # fmt: skip
    assert tanks
    assert {o["semantic_class"] for o in tanks} == {"tank"}


def test_m5_ship_share_traffic_and_the_view_are_as_the_document_says() -> None:
    def parameters(**terminal: Any) -> list[dict[str, Any]]:
        spec = _terminals(terminal={"share": 1, "quay_share": 0, **terminal})
        return [dict(draw_scene(spec, i).parameters) for i in range(30)]

    assert all(p["ship"] for p in parameters(ship_share=1))
    assert not any(p["ship"] for p in parameters(ship_share=0))
    assert {p["traffic"] for p in parameters(traffic={"min": 0.1, "max": 0.1})} == {0.1}
    assert len({p["traffic"] for p in parameters(traffic={"min": 0.2, "max": 1.5})}) > 10


def test_m5_the_view_moves_by_shares_of_the_terminal_s_width_and_depth(
    library: AssetLibrary,
) -> None:
    spec = _terminals(terminal={"share": 1, "quay_share": 0}, view={"offset_share": 0.4})
    for index in range(10):
        draw = draw_scene(spec, index)
        found = scene_documents(spec, draw, library).run["acquisition"]["scene_centre_offset_m"]
        east, north = draw.view.offset_share
        depth = FENCE_NORTH_M - WATER_SOUTH_M
        assert found == pytest.approx([east * WIDTH_M, north * depth], abs=0.001)


def test_m5_the_noise_rule_holds_a_terminals_sunlit_ground_back() -> None:
    assert HELD["terminal"] == ("sunlit_ground",)
    loud = {"560": {"render": 0.02, "render_rms": 0.02, "sensor": 0.01}}
    noise = {name: {"pixels": 200, "bands": loud} for name in REGIONS}
    assert checks.chip_noise({"recipe": "terminal", "noise": noise}).state == "above"


def test_m5_an_object_without_an_annotation_is_reported() -> None:
    chip = {"image_id": 0, "rows": 2, "columns": 2, "vehicles": 0, "instances": 0}
    coco = {
        "images": [{"id": 0, "file_name": "rgb.png", "width": 2, "height": 2}],
        "annotations": [],
    }
    instance = np.array([[1, 1], [0, 0]], np.uint16)
    classes = np.where(instance == 1, CLASSES.index("container"), 0).astype(np.uint8)
    assert checks._label_problems(chip, coco, instance, classes) == [
        "the container of instance 1 has no annotation"
    ]


def test_export_silhouettes_draw_each_rounded_triangle_once() -> None:
    triangle = np.array([[[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]])
    near = triangle + 0.2
    turned = triangle[:, [2, 0, 1]]
    other = triangle + 20.0
    assert len(labels._distinct(np.concatenate([triangle, near, turned, other]))) == 2


def test_export_the_fewer_triangles_cover_the_same_cells() -> None:
    rng = np.random.default_rng(3)  # many small triangles, as a detailed model has
    triangles = rng.uniform(0.0, 20.0, (2000, 1, 2)) + rng.uniform(0.0, 1.4, (2000, 3, 2))
    covered = []
    for shapes in (
        [[tuple(point) for point in t] for t in triangles],
        labels._distinct(triangles).tolist(),
    ):
        canvas = Image.new("1", (24, 24))
        for shape in shapes:
            ImageDraw.Draw(canvas).polygon(shape, fill=1)
        covered.append(np.asarray(canvas))
    assert len(labels._distinct(triangles)) < len(triangles)
    # the task's bound on a silhouette's area; a cell on an edge may tip with the corner order
    assert covered[1].sum() == pytest.approx(covered[0].sum(), rel=0.03, abs=0)
