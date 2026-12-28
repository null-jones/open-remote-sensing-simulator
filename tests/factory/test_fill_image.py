"""WP-2.11l: dataset car parks that fill their images."""

import hashlib
import json
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest
from tests.scene.recipes.parking.geometry import Point, inside

from orss.errors import OrssError
from orss.factory.assemble import _layout_notes, card
from orss.factory.checks import set_report
from orss.factory.chip import _refuse_other_documents
from orss.factory.documents import _centre, _extent_m, _footprint, scene_documents
from orss.factory.draws import SceneDraw, draw_scene
from orss.factory.labels import CLASSES, surface_index
from orss.factory.spec import DatasetSpec
from orss.scene.recipes.parking.large import make_large
from orss.services.datasets import _plain, plan_dataset
from orss.specs import hashing


def dataset(chip_px: int = 256, fill: bool | None = True, **fields: object) -> DatasetSpec:
    car_park: dict[str, object] = {} if fill is None else {"fill_image": fill}
    return DatasetSpec.model_validate(
        {
            "kind": "dataset",
            "schema_version": 0,
            "seed": 11,
            "lawn": {"share": 0.0},
            "sensor": {"chip_px": chip_px},
            "car_park": car_park,
            **fields,
        }
    )


def covered(spec: DatasetSpec, draw: SceneDraw) -> float:
    """The share of the picture's ground that lies on the car park's paving, at 40 x 40
    places."""
    p = draw.parameters
    site = make_large(
        p["lot_width_m"],  # type: ignore[arg-type]
        p["lot_depth_m"],  # type: ignore[arg-type]
        p["standard"],  # type: ignore[arg-type]
        p["seed"],  # type: ignore[arg-type]
    )
    a, b, c, d = (np.array(q) for q in _footprint(spec, draw, _centre(spec, draw, None)))
    steps = (np.arange(40) + 0.5) / 40
    places: Iterator[Point] = (
        tuple((a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v)  # type: ignore[misc]
        for u in steps
        for v in steps
    )
    return sum(inside(site.outline, q) for q in places) / len(steps) ** 2


def _median_share(chip_px: int, count: int) -> float:
    spec = dataset(chip_px)
    return float(np.median([covered(spec, draw_scene(spec, i)) for i in range(count)]))


@pytest.mark.parametrize(("chip_px", "count"), [(256, 60), (512, 60), (1024, 8)])
def test_wp211l_c1_the_car_park_covers_half_the_image(chip_px: int, count: int) -> None:
    # the median of the shares; a margin of 0.2 above the 0.5 asked for
    assert _median_share(chip_px, count) >= 0.7


@pytest.mark.slow
def test_wp211l_c1_over_sixty_seeds_at_1024() -> None:
    assert _median_share(1024, 60) >= 0.7


def test_wp211l_c1_without_the_rule_a_large_image_is_mostly_open_ground() -> None:
    spec = dataset(1024, fill=None)
    draw = draw_scene(spec, 0)
    assert "bays" in draw.parameters
    assert draw.parameters.get("layout") is None


def test_wp211l_c1_the_lot_grows_with_the_image() -> None:
    for i in range(20):
        small, large = draw_scene(dataset(512), i), draw_scene(dataset(1024), i)
        for key in ("lot_width_m", "lot_depth_m"):
            image = 1024 * large.view.gsd_m
            assert 1.05 * image - 0.01 <= large.parameters[key] <= min(1.35 * image, 260) + 0.01  # type: ignore[operator]
            assert large.parameters[key] > small.parameters[key]  # type: ignore[operator]


@pytest.mark.parametrize("fill", [None, False])
def test_wp211l_c4_a_document_that_names_no_new_rule_draws_as_before(fill: bool | None) -> None:
    """Scene 0 of seed 11 as it was drawn before this package (values copied then)."""
    draw = draw_scene(dataset(256, fill=fill, lawn={"share": 0.2}), 0)
    assert dict(draw.parameters) == BEFORE


def test_wp211l_c5_a_scene_is_the_same_alone_and_in_any_count() -> None:
    few, many = dataset(512, count=10), dataset(512, count=1000)
    for i in (7, 3, 0):
        assert draw_scene(few, i) == draw_scene(many, i)
        a = scene_documents(few, draw_scene(few, i), None)
        b = scene_documents(many, draw_scene(many, i), None)
        assert a.scene == b.scene
        assert a.run == b.run


def test_wp211l_c5_the_test_assets_lots_have_us_bays_and_every_lot_is_its_own() -> None:
    spec = dataset(512, seed=3)
    draws = [draw_scene(spec, i) for i in range(100)]
    assert {d.parameters["standard"] for d in draws if d.split == "test_assets"} == {"us"}
    assert len({d.parameters["seed"] for d in draws}) == len(draws)


def test_wp211l_bay_counts_are_not_needed_for_the_splits() -> None:
    # one bay count is one site, too few for four splits, but the new rule does not use it
    car_park = {"fill_image": True, "bays": {"min": 20, "max": 20}}
    DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "seed": 1, "car_park": car_park}
    )
    with pytest.raises(ValueError, match="sites"):
        DatasetSpec.model_validate(
            {
                "kind": "dataset",
                "schema_version": 0,
                "seed": 1,
                "car_park": {"bays": {"min": 20, "max": 20}},
            }
        )


BEFORE: dict[str, object] = {
    "bays": 28,
    "standard": "us",
    "occupancy": 0.5577,
    "condition": 0.05,
    "seed": 3358236601632266,
}


def test_wp211l_c2_every_class_of_a_lot_is_one_a_dataset_labels() -> None:
    spec = dataset(1024)
    for i in (0, 1):
        scene = scene_documents(spec, draw_scene(spec, i), None).scene
        assert {o["semantic_class"] for o in scene["objects"].values()} <= set(CLASSES)


def test_wp211l_c2_a_run_may_name_a_group_after_any_of_its_parts() -> None:
    """A large lot's shelters and a house's roof are several objects with one instance id."""
    part = SimpleNamespace(instance_id=1, group="shelter_1")
    scene = SimpleNamespace(objects={"shelter_1_a": part, "shelter_1_b": part}, scatter={})
    sensor = SimpleNamespace(band_table=list, camera=None)
    extra = {"camera": {}, "labels": {"instance_mask": {"1": "shelter_1_b"}}}

    def check(name: str) -> None:
        extra["labels"] = {"instance_mask": {"1": name}}
        _refuse_other_documents(scene, sensor, extra, [], {}, None, False)  # type: ignore[arg-type]

    check("shelter_1_b")
    check("shelter_1")
    # an object the scene does not have, even where not every object need be named
    extra["labels"] = {"instance_mask": {"1": "shelter_1", "2": "car"}}
    with pytest.raises(OrssError, match="object names differ"):
        _refuse_other_documents(scene, sensor, extra, [], {}, None, True)  # type: ignore[arg-type]
    with pytest.raises(OrssError, match="object names differ"):
        check("kerbs")


def test_wp211l_c2_every_material_of_a_lot_has_a_surface_group() -> None:
    """A chip is refused otherwise, after it was rendered."""
    spec = dataset(1024)
    seen: set[str] = set()
    for i in range(6):
        scene = scene_documents(spec, draw_scene(spec, i), None).scene
        for material, made in scene["materials"].items():
            if "base" not in made:  # the layered pavement is seen as what it is made of
                surface_index(material)  # raises for one without a group
        seen |= set(scene["materials"])
    assert "illustrative_asphalt_section_old" in seen


@pytest.mark.parametrize(
    ("chip_px", "gsd_m", "warns"), [(512, 0.3, False), (1024, 0.3, True), (512, 1.0, True)]
)
def test_wp211l_c1_a_set_whose_images_no_car_park_fills_says_so(
    chip_px: int, gsd_m: float, warns: bool
) -> None:
    spec = DatasetSpec.model_validate(
        {
            "kind": "dataset",
            "schema_version": 0,
            "seed": 1,
            "car_park": {"fill_image": True},
            "view": {"gsd_m": {"min": 0.1, "max": gsd_m}},
            "sensor": {"chip_px": chip_px},
        }
    )
    said = plan_dataset(spec).site_warnings
    assert [("sensor.chip_px" in w and "view.gsd_m.max" in w) for w in said] == [True] * warns
    report = set_report(spec, {})
    assert ("fill_warning" in report) is warns
    text = card(spec, {}, report | {"complete": True}, {})
    assert ("car_park.fill_image cannot fill" in text) is warns


def test_wp211l_c4_a_document_without_fill_image_is_hashed_as_before() -> None:
    """Both digests were computed with the code of the main branch before WP-2.11l."""
    spec = DatasetSpec.model_validate(
        {"kind": "dataset", "schema_version": 0, "seed": 5, "car_park": {"empty_share": 0.1}}
    )

    def digest(data: object) -> str:
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    assert digest(_plain(spec, exclude={"count", "metadata"})) == "44230e3a024e02fa"
    assert digest(hashing.hashed_form(spec, hashing.INPUT_HASH)) == "ebfc7d9f2cb8d800"


def test_wp211l_c2_the_image_stays_on_the_lot_the_way_it_lies() -> None:
    draw = draw_scene(dataset(1024), 0)
    wide, deep = draw.parameters["lot_width_m"], draw.parameters["lot_depth_m"]
    assert wide != deep
    assert _extent_m(draw) == (wide, deep)


@pytest.mark.parametrize("own", [True, False])
def test_wp211l_the_card_says_whether_layouts_repeat(own: bool) -> None:
    """Only car parks of the standard layout share one grid of bays between the splits."""
    said = " ".join(_layout_notes([{"recipe": "car_park"}], own_layouts=own))
    assert ("no two scenes have the same layout" in said) is own
    assert ("the same grid of bays" in said) is not own
