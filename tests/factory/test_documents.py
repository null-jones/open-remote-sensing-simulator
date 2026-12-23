"""WP-2.7 P2: the documents of a drawn scene, and the held-out vehicle models."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.factory.test_draws import dataset
from tests.scene.recipes.fake_library import make_library

from orss.errors import AssetLibraryError
from orss.factory.documents import check_held_out, library_for, scene_documents
from orss.factory.draws import SceneDraw, describe, draw_scene
from orss.factory.spec import SPLITS, DatasetSpec
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes.assets import AssetLibrary
from orss.services.specs.crosscheck import load_run_bundle
from orss.services.specs.documents import check_data, check_text
from orss.services.specs.serialization import dump_yaml

HELD = ("hatchback_supermini",)
# read before the fixture that hides the variable from every test
REAL_LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY")


@pytest.fixture
def library(tmp_path: Path) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path / "library")])


def first(spec: DatasetSpec, recipe: str, split: str | None = None) -> SceneDraw:
    for index in range(1000):
        draw = draw_scene(spec, index)
        if draw.recipe == recipe and split in (None, draw.split):
            return draw
    raise AssertionError("no such scene")


@pytest.mark.parametrize("recipe", ["car_park", "lawn"])
def test_wp27_p2_a_scene_gives_four_valid_documents_that_agree(tmp_path: Path, recipe: str) -> None:
    spec = dataset()
    draw = first(spec, recipe)
    documents = scene_documents(spec, draw)
    for name in ("scene", "sensor", "atmosphere", "run"):
        data = getattr(documents, name)
        result = check_data(data, name)
        assert not [i for i in result.issues if i.severity.value == "error"]
        (tmp_path / f"{name}.yaml").write_text(dump_yaml(data))
    bundle = load_run_bundle(tmp_path / "run.yaml")
    used = bundle.acquisition
    assert used.time_utc is not None
    assert used.time_utc.strftime("%Y-%m-%dT%H:%M:%SZ") == draw.sun.time_utc
    assert used.image_top_azimuth_deg == draw.view.image_top_azimuth_deg
    assert used.view_zenith_deg == draw.view.off_nadir_deg
    camera = documents.sensor["camera"]
    # ground pixel = altitude * pitch / focal length; the focal length is written to 1e-6 mm
    gsd = 120.0 * camera["pixel_pitch_um"] * 1e-3 / camera["focal_length_mm"]
    assert gsd == pytest.approx(draw.view.gsd_m, rel=1e-5, abs=0)
    aperture = documents.sensor["optics"]["aperture_diameter_mm"]
    assert camera["focal_length_mm"] / aperture == pytest.approx(2.2, rel=1e-5, abs=0)
    assert camera["rows"] == camera["columns"] == 256
    assert documents.run["seed"] == draw.render_seed


def test_wp27_p2_the_documents_say_what_was_drawn() -> None:
    spec = dataset()
    for recipe in ("car_park", "lawn"):
        draw = first(spec, recipe)
        documents = scene_documents(spec, draw)
        assert documents.scene["origin"]["latitude_deg"] == draw.sun.latitude_deg
        model = documents.atmosphere["model"]
        assert (model["profile"], model["aerosol_type"], model["aod_550nm"]) == (
            draw.air.profile,
            draw.air.aerosol_type,
            draw.air.aod_550nm,
        )
        assert model["water_vapour_cm"] == draw.air.water_vapour_cm
        assert documents.run["acquisition"]["view_azimuth_deg"] == draw.view.view_azimuth_deg
    draw = first(spec, "lawn")
    east, north = draw.view.offset_share
    width, depth = float(draw.parameters["width_m"]), float(draw.parameters["depth_m"])  # type: ignore[arg-type]
    assert abs(width - depth) > 1
    offset = scene_documents(spec, draw).run["acquisition"]["scene_centre_offset_m"]
    # written to the millimetre
    assert offset == pytest.approx([east * width, north * depth], abs=6e-4)


def test_wp27_p2_scene_documents_refuses_a_wrong_held_out_list(library: AssetLibrary) -> None:
    spec = dataset(held_out_assets=("hatchback_superminni",))
    with pytest.raises(AssetLibraryError, match="held_out_assets"):
        scene_documents(spec, first(spec, "car_park"), library)


def test_wp27_p2_a_drawn_document_is_reproducible(library: AssetLibrary) -> None:
    spec = dataset(held_out_assets=HELD)
    draw = first(spec, "car_park")
    assert scene_documents(spec, draw, library) == scene_documents(spec, draw, library)


def test_wp27_p2_held_out_vehicles_are_only_in_test_assets(library: AssetLibrary) -> None:
    spec = dataset(held_out_assets=HELD)
    for split in SPLITS:
        usable = library_for(spec, split, library).assets
        vehicles = {i for i, a in usable.items() if a.category == "vehicles"}
        if split == "test_assets":
            assert vehicles == set(HELD)
        else:
            assert vehicles
            assert not vehicles & set(HELD)
        assert "shrub_searsia" in usable  # other assets are shared


def test_wp27_p2_no_scene_parks_a_model_of_the_other_side(library: AssetLibrary) -> None:
    spec = dataset(held_out_assets=HELD)
    seen: dict[bool, set[str]] = {True: set(), False: set()}
    for index in range(60):
        draw = draw_scene(spec, index)
        if draw.recipe != "car_park":
            continue
        for item in scene_documents(spec, draw, library).scene["objects"].values():
            path = item["geometry"].get("path", "")
            if path.startswith("assets/vehicles/"):
                seen[draw.split == "test_assets"].add(path.split("/")[2].split(".")[0])
    assert seen[True] == set(HELD)
    assert seen[False]
    assert not seen[False] & set(HELD)


@pytest.mark.parametrize(
    ("held", "says"),
    [
        (("no_such_car",), "not a vehicle model"),
        (("street_lamp_post",), "not a vehicle model"),
        (("saloon_compact",), "holds out every saloon"),
    ],
)
def test_wp27_p2_a_wrong_held_out_list_is_refused(
    library: AssetLibrary, held: tuple[str, ...], says: str
) -> None:
    with pytest.raises(AssetLibraryError, match=f"held_out_assets.*{says}"):
        check_held_out(dataset(held_out_assets=held), library)


def test_wp27_p2_a_good_held_out_list_passes(library: AssetLibrary) -> None:
    check_held_out(dataset(held_out_assets=HELD), library)


def _scene_errors(document: dict[str, object]) -> list[str]:
    issues = check_text(dump_yaml(document), kind="scene").issues
    return [f"{i.path}: {i.message}" for i in issues if i.severity.value == "error"]


def test_wp27_p2_drawn_scenes_are_valid_documents() -> None:
    spec = dataset()
    for index in range(12):
        draw = draw_scene(spec, index)
        assert not _scene_errors(scene_documents(spec, draw).scene), describe(draw)


@pytest.mark.slow
@pytest.mark.parametrize("recipe", [car_park, lawn])
def test_wp27_p2_every_condition_that_can_be_drawn_gives_a_valid_scene(
    recipe: Callable[..., dict[str, object]],
) -> None:
    for hundredth in range(101):
        assert not _scene_errors(recipe(condition=hundredth / 100)), hundredth


@pytest.mark.external
def test_wp27_p2_the_default_held_out_models_suit_the_real_library() -> None:
    if not REAL_LIBRARY:
        pytest.skip("ORSS_ASSET_LIBRARY is not set")
    library = AssetLibrary.open([REAL_LIBRARY])
    spec = dataset()
    check_held_out(spec, library)
    assert len(spec.held_out_assets) == 9
    # a scene of each split builds, and test_assets parks held-out models only
    for split in SPLITS:
        documents = scene_documents(spec, first(spec, "car_park", split), library)
        parked = {
            item["geometry"]["path"].split("/")[2].split(".")[0]
            for item in documents.scene["objects"].values()
            if item["geometry"].get("path", "").startswith("assets/vehicles/")
        }
        assert parked
        assert (parked <= set(spec.held_out_assets)) == (split == "test_assets")


def test_wp27_chips_measure_noise_from_independent_sets_and_blur_as_stated() -> None:
    spec = dataset()
    assert spec.sensor.blur is not None
    assert spec.sensor.blur.model_dump(exclude_defaults=True) == {
        "type": "parts",
        "diffraction": True,
        "gaussian_px": 0.45,
    }
    documents = scene_documents(spec, draw_scene(spec, 0))
    assert documents.run["noise_independent"] is True
    assert documents.sensor["optics"]["blur"]["gaussian_px"] == 0.45
    # null means none, not the default
    sharp = dataset(sensor={"blur": None})
    assert sharp.sensor.blur is None
    assert "blur" not in scene_documents(sharp, draw_scene(sharp, 0)).sensor["optics"]
    again = DatasetSpec.model_validate(sharp.model_dump(mode="json", exclude_defaults=True))
    assert again.sensor.blur is None
