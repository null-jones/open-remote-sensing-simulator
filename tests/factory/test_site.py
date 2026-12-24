"""WP-2.11k: the ground of a site's chips: blocks, splits and draws."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from tests.factory.site_scene import scene_data, site_data, site_spec, write_scene
from tests.factory.test_draws import dataset

from orss.errors import OrssError, SpecValidationError
from orss.factory.checks import _shared_ground
from orss.factory.documents import scene_documents
from orss.factory.draws import draw_scene
from orss.factory.site import MARGIN_PX, overlaps
from orss.factory.spec import DatasetSpec
from orss.render.camera import Camera
from orss.services.dataset_site import open_site

#: turned and well off nadir, so that footprints are far from squares along the axes
TILTED = {"gsd_m": {"min": 0.3, "max": 0.5}, "off_nadir_deg": {"min": 0.0, "max": 40.0}}


def footprint_cells(spec: DatasetSpec, draw: object, top_m: float, cell_m: float) -> set:
    """Independent of the draw's own polygon: the ground cells hit by rays through a dense
    grid of image points (the picture and its margin), stopped at the ground and at every
    height up to the tallest object."""
    view = draw.view
    x, y = draw.parameters["centre_m"]
    camera = Camera(
        32,
        32,
        view.gsd_m,
        spec.sensor.altitude_m,
        view.off_nadir_deg,
        view.view_azimuth_deg,
        heading_deg=view.image_top_azimuth_deg,
        target_m=(x, y, 0.0),
    )
    steps = np.linspace(-MARGIN_PX, 32 + MARGIN_PX, 161)
    u, v = np.meshgrid(steps, steps)
    origin, direction = camera.rays(u.ravel(), v.ravel())
    cells = set()
    for height in np.linspace(0.0, top_m, 5):
        hit = origin + direction * ((height - origin[:, 2]) / direction[:, 2])[:, None]
        cells |= set(map(tuple, np.floor(hit[:, :2] / cell_m).astype(int).tolist()))
    return cells


def test_criterion_2_chips_of_different_splits_never_see_the_same_ground(tmp_path: Path) -> None:
    write_scene(tmp_path, scene_data(240.0, 220.0))
    spec = site_spec(count=600, view=TILTED)
    site = open_site(spec, tmp_path)
    cell_m, top = 0.25, site.facts.top_m
    west, south, east, north = site.facts.area
    seen: dict[str, set] = {}
    worst = 0.0
    for i in range(spec.count):
        draw = draw_scene(spec, i, site.facts)
        cells = footprint_cells(spec, draw, top, cell_m)
        seen.setdefault(draw.split, set()).update(cells)
        worst = max(worst, max(abs((c + 0.5) * cell_m) for c, _ in cells))
        # criterion 6: nothing beyond the site's ground (a cell may straddle the edge)
        for column, row in cells:
            assert west - cell_m <= column * cell_m <= east
            assert south - cell_m <= row * cell_m <= north
    assert set(seen) == {"train", "val", "test"}
    assert not seen["train"] & seen["val"]
    assert not seen["train"] & seen["test"]
    assert not seen["val"] & seen["test"]
    # the chips are dense: they cover much of the ground, so disjointness is not by accident
    total = sum(map(len, seen.values()))
    assert total * cell_m**2 > 0.4 * (east - west) * (north - south)


def test_criterion_2_the_check_finds_ground_two_splits_share() -> None:
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    turned = [[9, 5], [14, 0], [19, 5], [14, 10]]
    apart = [[10, 0], [20, 0], [20, 10], [10, 10]]  # touches the square, shares nothing
    assert overlaps(square, turned)
    assert not overlaps(square, apart)
    chips = {
        "00000": {"split": "train", "seen_m": square},
        "00001": {"split": "val", "seen_m": turned},
        "00002": {"split": "train", "seen_m": turned},
    }
    assert _shared_ground(chips) == [
        "00000 (train) and 00001 (val) see the same ground",
        "00001 (val) and 00002 (train) see the same ground",
    ]


@pytest.mark.parametrize(
    ("width_m", "depth_m", "message"),
    [
        (20.0, 100.0, r"smaller than one chip.*needs .* m"),
        (60.0, 34.0, r"too small for the splits train, val, test.*needs 3 blocks of"),
    ],
)
def test_criterion_6_a_site_too_small_is_refused(
    tmp_path: Path, width_m: float, depth_m: float, message: str
) -> None:
    write_scene(tmp_path, scene_data(width_m, depth_m, objects={}))
    with pytest.raises(OrssError, match=message):
        open_site(site_spec(), tmp_path)


def test_criterion_2_without_val_and_test_one_block_is_enough(tmp_path: Path) -> None:
    write_scene(tmp_path, scene_data(60.0, 34.0, objects={}))
    site = open_site(site_spec(splits={"train": 1, "val": 0, "test": 0}), tmp_path)
    assert [name for name, _ in site.facts.blocks] == ["train"]


def test_criterion_6_the_size_stated_is_enough(tmp_path: Path) -> None:
    write_scene(tmp_path, scene_data(20.0, 100.0, objects={}))
    spec = site_spec(splits={"train": 1, "val": 0, "test": 0})
    with pytest.raises(OrssError) as found:
        open_site(spec, tmp_path)
    needed = float(str(found.value).split("needs ")[1].split(" x ")[0])
    write_scene(tmp_path, scene_data(needed, needed, objects={}, scatter={}))
    area = [-needed / 2, -needed / 2, needed / 2, needed / 2]
    stated = site_spec(site={"area_m": area}, splits={"train": 1, "val": 0, "test": 0})
    open_site(stated, tmp_path)


def test_criterion_3_a_chip_does_not_depend_on_the_count_or_the_order(tmp_path: Path) -> None:
    write_scene(tmp_path)
    few, many = site_spec(count=5), site_spec(count=500)
    site = open_site(few, tmp_path)
    forward = [draw_scene(few, i, site.facts) for i in range(5)]
    backward = [draw_scene(many, i, open_site(many, tmp_path).facts) for i in (4, 3, 2, 1, 0)]
    assert forward == backward[::-1]
    other = site_spec(count=5, seed=8)
    assert draw_scene(other, 0, open_site(other, tmp_path).facts) != forward[0]


def test_criterion_5_only_what_the_plan_names_is_drawn(tmp_path: Path) -> None:
    write_scene(tmp_path)
    spec = site_spec()
    site = open_site(spec, tmp_path)
    chips = [scene_documents(spec, draw_scene(spec, i, site.facts), site=site) for i in range(4)]
    for chip in chips:
        for name in ("house", "car"):  # hand-placed: where they were
            assert chip.site.expanded.objects[name] == site.expanded.objects[name]
    trees = {
        json.dumps(
            [
                o.transform.translation_m
                for n, o in c.site.expanded.objects.items()
                if n.startswith("trees-")
            ]
        )
        for c in chips
    }
    assert len(trees) == 4  # new places each chip
    assert len({c.site.scene.sun.time_utc for c in chips}) == 4
    assert len({json.dumps(c.atmosphere) for c in chips}) == 1  # the air is not drawn
    assert len({json.dumps(c.run["acquisition"]["scene_centre_offset_m"]) for c in chips}) == 4


def test_criterion_5_each_draw_can_be_switched_off_and_on(tmp_path: Path) -> None:
    write_scene(tmp_path)
    spec = site_spec(site={"vary_sun": False, "vary_scatter": False, "vary_air": True})
    site = open_site(spec, tmp_path)
    chips = [scene_documents(spec, draw_scene(spec, i, site.facts), site=site) for i in range(3)]
    for chip in chips:
        assert chip.site.scene.sun == site.scene.sun
        assert chip.site.expanded is site.expanded
    assert len({json.dumps(c.atmosphere) for c in chips}) == 3
    draw = draw_scene(spec, 0, site.facts)
    assert draw.parameters["drawn"] == ["place", "view", "air"]
    assert draw.parameters["scatter_seeds"] == {}


def test_criterion_5_the_drawn_sun_is_at_the_sites_latitude(tmp_path: Path) -> None:
    write_scene(tmp_path)
    spec = site_spec()
    site = open_site(spec, tmp_path)
    for i in range(20):
        sun = draw_scene(spec, i, site.facts).sun
        assert sun.latitude_deg == 52.0
        assert sun.solar_zenith_deg <= spec.sun.max_zenith_deg
        # hour_utc is solar time: at 5 degrees east, 20 minutes ahead of UTC
        hour = int(sun.time_utc[11:13]) + int(sun.time_utc[14:16]) / 60 + 5 / 15
        assert 8.0 - 0.02 <= hour <= 16.0 + 0.02


@pytest.mark.parametrize(
    ("change", "path"),
    [
        ({"site": None}, "site"),
        ({"splits": {"test_assets": 2}}, "test_assets"),
        ({"recipe": None}, "site"),
    ],
)
def test_criterion_1_a_wrong_document_names_the_field(change: dict, path: str) -> None:
    with pytest.raises(ValueError, match=path):
        DatasetSpec.model_validate(site_data() | change)


def test_criterion_1_terrain_and_unknown_classes_are_refused(tmp_path: Path) -> None:
    scene = scene_data()
    scene["objects"]["car"]["semantic_class"] = "zeppelin"
    write_scene(tmp_path, scene)
    with pytest.raises(SpecValidationError, match="zeppelin"):
        open_site(site_spec(), tmp_path)


def test_criterion_7_other_datasets_are_written_and_drawn_as_before() -> None:
    plain = dataset()
    assert plain.recipe is None
    assert plain.site is None
    # the two fields that are new are in no written form of a document that does not use them
    from orss.services.datasets import _plain
    from orss.specs.hashing import INPUT_HASH, hashed_form

    assert not {"recipe", "site"} & set(_plain(plain))
    assert not {"recipe", "site"} & set(hashed_form(plain, INPUT_HASH))
    assert math.isclose(plain.lawn.share, 0.2)
