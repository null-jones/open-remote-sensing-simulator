"""WP-2.13k: labels and draws of container terminal training sets."""

import re
from pathlib import Path

import numpy as np
import pytest
from tests.scene.recipes.fake_library import add_asset, make_library

from orss.errors import SpecValidationError
from orss.factory import labels
from orss.factory.documents import scene_documents
from orss.factory.draws import draw_scene
from orss.factory.labels import CLASSES, INSTANCE_CLASSES, class_map, ground_classes, surface_index
from orss.factory.spec import DatasetSpec
from orss.scene.recipes import container_terminal
from orss.scene.recipes.assets import AssetLibrary
from orss.services.datasets import load_dataset, plan_dataset

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guides" / "datasets.md"


def _terminals(**values: object) -> DatasetSpec:
    return DatasetSpec.model_validate(
        {
            "kind": "dataset",
            "schema_version": 0,
            "seed": 1,
            "count": 20,
            "splits": {"train": 14, "val": 2, "test": 2, "test_assets": 0},
            "held_out_assets": [],
            "lawn": {"share": 0},
            "terminal": {"share": 1, "surroundings_m": 600},
            **values,
        }
    )


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    root = make_library(tmp_path_factory.mktemp("lib") / "library")
    shell = {"name": "shell", "material_class": "paint.container",
             "allowed_variants": ["paint.container", "paint.automotive.*"]}  # fmt: skip
    hull = {"name": "hull", "material_class": "paint.marine_hull"}
    for name, category, size in (
        ("iso_container_20ft", "containers", (6.058, 2.438, 2.591)),
        ("iso_container_40ft", "containers", (12.192, 2.438, 2.591)),
        ("ship_container_panamax", "ships", (228.0, 32.0, 30.0)),
        ("trailer_semi_reefer", "vehicles", (13.6, 2.5, 4.0)),
        ("storage_tank_flat_roof", "buildings", (17.8, 17.8, 12.0)),
    ):
        add_asset(root, category, name, size, 0.3, [hull if category == "ships" else shell])
    return AssetLibrary.open([root])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_wp213k_every_object_and_ground_material_has_exactly_one_class(
    library: AssetLibrary, seed: int
) -> None:
    document = container_terminal(library, seed=seed, surroundings_m=600, pixel_m=0.4)
    ground = document["materials"][document["ground"]["material"]]
    found = {o["semantic_class"] for o in document["objects"].values()}
    found |= {layer["semantic_class"] for layer in ground["layers"] if "semantic_class" in layer}
    found.add(document["ground"]["semantic_class"])
    names = dict(enumerate(sorted(found)))
    mapped = class_map(np.arange(len(names)), {str(i): n for i, n in names.items()})
    assert {CLASSES[i] for i in mapped} <= set(CLASSES)  # class_map raises on an unknown name
    assert {"container", "ship", "crane", "truck", "vehicle", "water", "road"} <= {
        CLASSES[i] for i in mapped
    }
    used = {o["material"] for o in document["objects"].values() if "material" in o}
    used |= {m for o in document["objects"].values() for m in o.get("slots", {}).values()}
    used |= set(document["materials"]) - {document["ground"]["material"]}
    for material in used:
        surface_index(material)  # raises for a material with no surface group


def test_wp213k_scene_names_map_to_one_class() -> None:
    names = {"0": "lamp", "1": "fence", "2": "pallet", "3": "tank", "4": "water"}
    mapped = class_map(np.arange(5), names)
    assert [CLASSES[i] for i in mapped] == [
        "pole", "other_object", "other_object", "tank", "water"
    ]  # fmt: skip


def test_wp213k_ground_keeps_water_road_and_soil_and_grass_becomes_vegetation() -> None:
    names = ("water", "road", "soil", "ground", "vegetation")
    classes = np.array([[CLASSES.index(n) for n in names]], np.uint8)
    grass = labels.SURFACES.index("grass")
    surfaces = np.full(classes.shape, grass, np.uint8)
    out = ground_classes(classes, surfaces, np.ones(classes.shape, bool))
    assert [CLASSES[i] for i in out[0]] == ["water", "road", "soil", "vegetation", "vegetation"]
    hard = np.full(classes.shape, labels.SURFACES.index("concrete"), np.uint8)
    out = ground_classes(classes, hard, np.ones(classes.shape, bool))
    assert [CLASSES[i] for i in out[0]] == ["water", "road", "soil", "ground", "ground"]


def test_wp213k_the_recipe_labels_trucks_apart_from_vans(library: AssetLibrary) -> None:
    document = container_terminal(library, seed=1)
    for entry in document["objects"].values():
        asset = entry["geometry"].get("path", "/").split("/")[-2].rsplit(".", 1)[0]
        if entry["semantic_class"] == "truck":
            assert asset.startswith(("truck_", "trailer_")) or not asset
        if asset.startswith(("van_", "forklift_", "hatchback_", "saloon_")):
            assert entry["semantic_class"] == "vehicle"


def test_wp213k_a_terminal_without_a_ship(library: AssetLibrary) -> None:
    with_ship = container_terminal(library, seed=1)
    without = container_terminal(library, seed=1, ship=False)
    assert any(o["semantic_class"] == "ship" for o in with_ship["objects"].values())
    assert not any(o["semantic_class"] == "ship" for o in without["objects"].values())
    assert "no ship was asked for" in without["metadata"]["description"]


def test_wp213k_draws_vary_seed_sun_air_stacking_and_ship() -> None:
    spec = _terminals(count=40)
    draws = [draw_scene(spec, i) for i in range(40)]
    assert {d.recipe for d in draws} == {"terminal"}
    assert all(0.3 <= float(d.parameters["fill"]) <= 0.95 for d in draws)  # type: ignore[arg-type]
    assert {d.parameters["max_tiers"] for d in draws} == {1, 2, 3, 4}
    assert {d.parameters["ship"] for d in draws} == {True, False}
    assert len({d.parameters["seed"] for d in draws}) == 40
    assert len({d.sun.time_utc for d in draws}) == 40
    assert len({d.air.aod_550nm for d in draws}) > 30
    assert draws == [draw_scene(spec, i) for i in range(40)]


def test_wp213k_a_drawn_terminal_gives_the_same_documents(library: AssetLibrary) -> None:
    spec = _terminals()
    draw = draw_scene(spec, 3)
    first = scene_documents(spec, draw, library)
    assert first == scene_documents(spec, draw, library)
    assert first.scene["objects"]
    assert first.run["samples_per_pixel"] == 32


@pytest.mark.parametrize(
    ("bad", "where"),
    [
        ({"terminal": {"share": 1, "surroundings_m": 100}}, "surroundings_m"),
        ({"terminal": {"share": 1, "max_tiers": {"min": 1, "max": 9}}}, "max_tiers"),
        ({"lawn": {"share": 0.5}, "terminal": {"share": 0.6}}, "share"),
    ],
)
def test_wp213k_a_wrong_terminal_field_is_named(bad: dict[str, object], where: str) -> None:
    text = "\n".join(
        ["kind: dataset", "schema_version: 0", "seed: 1", "held_out_assets: []",
         "splits: {test_assets: 0}"]
        + [f"{key}: {value}".replace("'", "") for key, value in bad.items()]
    )  # fmt: skip
    with pytest.raises(SpecValidationError, match=where):
        load_dataset(text)


@pytest.mark.parametrize(("number", "gsd"), [(0, (0.3, 0.5)), (1, (5.0, 5.0))])
def test_wp213k_the_guide_documents_plan(number: int, gsd: tuple[float, float]) -> None:
    blocks = re.findall(r"```yaml\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)
    documents = [b for b in blocks if "name: Container terminal chips" in b]
    spec = load_dataset(documents[number])
    assert (spec.view.gsd_m.min, spec.view.gsd_m.max) == gsd
    plan = plan_dataset(spec)
    assert plan.recipes == {"terminal": spec.count}
    assert set(INSTANCE_CLASSES) <= set(CLASSES)
