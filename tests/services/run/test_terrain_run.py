"""Runs of terrain scenes (WP-2.9b-6), against closed forms on planes and a ridge."""

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import ndimage
from tests.geo.tiff_writer import GeoTiff
from tests.scene.test_terrain_document import LAT, LON, STEP_DEG, document
from tests.services.run.conftest import RunWriter, sensor_document
from tests.services.run.test_live import Sink, _execute

from orss.errors import (
    FrameOutsideTerrainError,
    RenderError,
    RunOutputError,
    SpecValidationError,
    TerrainBankError,
    TerrainError,
)
from orss.io import read_zarr
from orss.scene.placement import SEATING_BYTES
from orss.services.geometry import check_run_file
from orss.services.run import live, pipeline, terrain
from orss.services.run.estimate import RunEstimate, estimate_run
from orss.services.run.execute import execute_run
from orss.services.run.pipeline import PRODUCT_NAME, check_resources
from orss.services.run.plan import RunPlan, load_run, plan_run
from orss.services.run.renderer import PathHistoryBackend

#: metres between posts eastwards: the arc of a parallel on WGS 84 (N cos(lat) d_lon)
_E2 = 0.0066943799901413165
_EAST_M = (
    6378137.0
    / math.sqrt(1 - _E2 * math.sin(math.radians(LAT)) ** 2)
    * math.cos(math.radians(LAT))
    * math.radians(STEP_DEG)
)
_REFLECTANCE = 0.2
_OUTPUTS = ["radiance", "instance_mask", "class_mask", "height", "shadow_fraction"]


def _dem(folder: Path, profile: NDArray[np.float64]) -> str:
    """A 101 x 101 file round the origin with the same west-east ``profile`` on every row."""
    values = np.tile(np.asarray(profile, np.float32), (101, 1))
    origin = (LON - 50 * STEP_DEG, LAT + 50 * STEP_DEG)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    folder.mkdir(exist_ok=True)
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _plane(rise_per_post: float, base: float = 100.0) -> NDArray[np.float64]:
    return base + rise_per_post * (np.arange(101) - 50.0)


def _scene(
    sha: str,
    *,
    zenith: float = 30.0,
    azimuth: float = 100.0,
    hut: bool = True,
    **elevation: Any,
) -> Any:
    # a smoothed mesh goes to max_triangles: keep the tests' small
    scene = document(sha, **{"max_triangles": 200_000, **elevation})
    scene["sun"] = {"type": "angles", "solar_zenith_deg": zenith, "solar_azimuth_deg": azimuth}
    scene["materials"]["m"] = {"reflectance": _REFLECTANCE}
    if not hut:
        scene["objects"] = {}
    return scene


def _plan(write_run: RunWriter, scene: Any, name: str = "case", **kwargs: Any) -> RunPlan:
    sensor = kwargs.pop("sensor", None)
    run = write_run(scene, sensor, name=name, outputs=_OUTPUTS, noise_estimate=False, **kwargs)
    bundle, pack = load_run(run)
    return plan_run(bundle, run.parent, pack=pack)


def _layers(plan: RunPlan, out: Path, **kwargs: Any) -> dict[str, NDArray[Any]]:
    execute_run(plan, out, **kwargs)
    product = read_zarr(out / PRODUCT_NAME)
    return {layer.name: np.asarray(layer[...]) for layer in product.layers}


@pytest.mark.parametrize("azimuth", [90.0, 270.0])
def test_wp29b6_a_tilted_plane_gives_the_cosine_of_incidence(
    write_run: RunWriter, tmp_path: Path, azimuth: float
) -> None:
    # The ground rises to the east at atan(3 / dx); with the sun due east or west its
    # incidence angle is the zenith angle plus or minus the slope, and with no atmosphere
    # the radiance is that of the flat ground times cos(i) / cos(zenith). The direct beam on a
    # plane has no sampling noise, so 0.1 % is rounding and the plane's own curvature.
    radiance = {}
    for name, rise in (("flat", 0.0), ("tilted", 3.0)):
        sha = _dem(tmp_path / name, _plane(rise))
        plan = _plan(write_run, _scene(sha, azimuth=azimuth, hut=False), name)
        radiance[name] = _layers(plan, tmp_path / f"out-{name}")["radiance"]
    slope = math.atan(3.0 / _EAST_M)
    toward = 1.0 if azimuth == 90.0 else -1.0  # facing away from an eastern sun
    zenith = math.radians(30.0)
    expected = math.cos(zenith + toward * slope) / math.cos(zenith)
    ratio = radiance["tilted"] / radiance["flat"]
    assert ratio.mean() == pytest.approx(expected, rel=1e-3, abs=0)
    assert ratio.min() == pytest.approx(expected, rel=3e-3, abs=0)
    assert ratio.max() == pytest.approx(expected, rel=3e-3, abs=0)


def test_wp29b6_a_flat_elevation_file_renders_as_flat_ground(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "dem", _plane(0.0))
    on_terrain = _scene(sha, zenith=45.0)
    flat = _scene(sha, zenith=45.0)
    del flat["origin"]
    flat["ground"] = {"material": "m"}
    for name, scene in (("dem", on_terrain), ("flat", flat)):
        scene["objects"]["hut"]["transform"]["translation_m"] = [2, 0, 1.5]
        write = _plan(write_run, scene, name)
        layers = _layers(write, tmp_path / f"out-{name}")
        if name == "dem":
            first = layers
    second = layers
    assert (first["instance_mask"] == second["instance_mask"]).mean() > 0.998  # outline pixels
    assert (first["instance_mask"] == 1).sum() > 20
    assert first["radiance"].mean() == pytest.approx(second["radiance"].mean(), rel=2e-3, abs=0)
    assert first["shadow_fraction"].mean() == pytest.approx(
        second["shadow_fraction"].mean(), abs=2e-3
    )
    assert first["ground_elevation"] == pytest.approx(np.full_like(first["height"], 100), abs=0.01)


def test_wp29b6_labels_heights_and_georeference_on_a_slope(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(1.0))
    scene = _scene(sha, zenith=20.0)
    scene["objects"]["hut"]["transform"]["translation_m"] = [0, 0, 1.5]
    plan = _plan(write_run, scene)
    layers = _layers(plan, tmp_path / "out")
    hut = layers["instance_mask"] == 1
    assert hut.sum() == pytest.approx(64, rel=0.15, abs=0)  # 4 m x 4 m at 0.5 m
    # the roof is level, 3 m above the lowest ground under it: from 3 m above the ground at
    # the downhill (west) wall to 3 m less the 4 m of rise at the uphill one
    rise = 4.0 / _EAST_M
    assert layers["height"][hut].max() == pytest.approx(3.0, abs=0.05)
    assert layers["height"][hut].min() == pytest.approx(3.0 - rise, abs=0.05)
    # ground, away from the pixels the hut shares
    assert np.abs(layers["height"][~ndimage.binary_dilation(hut, iterations=2)]).max() < 0.01
    # ground elevation of each column: 100 m at the middle, rising 1 m a post
    columns = layers["ground_elevation"].shape[1]
    x = (np.arange(columns) + 0.5 - columns / 2) * plan.camera.nadir_gsd_m
    assert layers["ground_elevation"].mean(axis=0) == pytest.approx(100 + x / _EAST_M, abs=0.05)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["terrain"]["mean_ground_elevation_m"] == pytest.approx(100.0, abs=0.1)
    assert summary["terrain"]["credit"] == "Somebody"
    place = summary["georeference"]["footprint_latitude_longitude_deg"]
    assert np.mean(place, axis=0) == pytest.approx([LAT, LON], abs=1e-6)
    assert "Somebody" in (tmp_path / "out" / "ATTRIBUTION.md").read_text()
    assert read_zarr(tmp_path / "out" / PRODUCT_NAME).georeference is not None


def test_wp29b6_tiles_in_any_order(write_run: RunWriter, tmp_path: Path) -> None:
    sha = _dem(tmp_path / "case", _plane(1.0))
    sensor = sensor_document(pixels=160)
    plan = _plan(write_run, _scene(sha), sensor=sensor, samples_per_pixel=4)

    def backwards(tiles: Sequence[Any]) -> Sequence[Any]:
        assert len(tiles) > 1
        return tiles[::-1]

    first = _layers(plan, tmp_path / "a")
    second = _layers(plan, tmp_path / "b", tile_order=backwards)
    for name, values in first.items():
        assert np.array_equal(values, second[name], equal_nan=True), name


def test_wp29b6_a_ridge_outside_the_frame_casts_its_shadow_into_it(
    write_run: RunWriter, tmp_path: Path
) -> None:
    # A triangular ridge with its crest on post 50 + n, east of a 16 m frame, the sun due
    # east at zenith 75: the shadow of the crest ends H tan(75) west of it, which the height H
    # puts at x = 0.
    zenith = 75.0
    crest = 24
    x = (np.arange(101) - 50.0) * _EAST_M
    height = crest * _EAST_M / math.tan(math.radians(zenith))
    half_width = 200.0
    profile = 100.0 + height * np.clip(1 - np.abs(x - crest * _EAST_M) / half_width, 0, None)
    # the posts either side of the ridge's foot bend the flank; the crest is exact
    sha = _dem(tmp_path / "case", profile)
    plan = _plan(write_run, _scene(sha, zenith=zenith, azimuth=90.0, hut=False, surface="facets"))
    assert plan.ground is not None
    assert plan.ground.shading.margin_m >= crest * _EAST_M
    shadow = _layers(plan, tmp_path / "out")["shadow_fraction"]
    gsd = plan.camera.nadir_gsd_m
    columns = shadow.shape[1]
    centres = (np.arange(columns) + 0.5 - columns / 2) * gsd
    # lit west of the edge, shaded east of it, to one pixel
    assert shadow[:, centres < -gsd].max() == 0.0
    assert shadow[:, centres > gsd].min() == 1.0


def test_wp29b6_a_sun_too_low_for_what_was_read_is_said(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = (np.arange(101) - 50.0) * _EAST_M
    profile = 100.0 + 50.0 * np.clip(1 - np.abs(x - 10 * _EAST_M) / 60.0, 0, None)
    sha = _dem(tmp_path / "case", profile)
    monkeypatch.setattr(terrain, "SHADOW_LIMIT_M", 200.0)
    plan = _plan(write_run, _scene(sha, zenith=85.0, azimuth=90.0, hut=False))
    assert plan.ground is not None
    # read 200 m and 50 m of relief seen: missing below atan(50 / 200), about 14 degrees
    assert plan.ground.shading.missing_below_deg == pytest.approx(14.0, abs=0.7)
    assert any("may be missing" in w.message for w in plan.warnings)
    report = execute_run(plan, tmp_path / "out")
    assert any("below 1" in n and "may be missing" in n for n in report.brief)


def test_wp29b6_the_atmosphere_is_over_the_ground_in_view(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(2.0, base=2000.0))
    sensor = sensor_document()
    plan = _plan(
        write_run,
        _scene(sha),
        sensor=sensor,
        atmosphere="us_standard_clear",
        acquisition={"scene_centre_offset_m": [200.0, 0.0]},
    )
    ground = plan.ground
    assert ground is not None
    # seen straight down about x = 200 m: the mean is the plane's height there
    expected = 2000.0 + 2.0 * 200.0 / _EAST_M
    assert ground.mean_elevation_m == pytest.approx(expected, abs=0.1)
    assert plan.atmosphere.state.surface_pressure_hpa == pytest.approx(
        785.0, rel=0.01
    )  # US standard atmosphere at 2025 m
    assert plan.atmosphere.geometry.sensor_altitude_m == pytest.approx(500.0, abs=0.5)


def test_wp29b6_a_stated_elevation_far_from_the_ground_is_refused(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(0.0, base=2000.0))
    atmosphere = {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {
            "type": "standard_profile",
            "profile": "us_standard_1976",
            "surface_elevation_m": 100.0,
        },
    }
    run = write_run(_scene(sha), atmosphere="us_standard_clear")
    (run.parent / "atmosphere.yaml").write_text(json.dumps(atmosphere))
    text = run.read_text().replace("preset: us_standard_clear", "path: atmosphere.yaml")
    run.write_text(text)
    bundle, pack = load_run(run)
    with pytest.raises(SpecValidationError, match="2000 m on average"):
        plan_run(bundle, run.parent, pack=pack)


def test_wp29b6_the_camera_needs_only_to_be_above_the_ground_beneath_it(
    write_run: RunWriter, tmp_path: Path
) -> None:
    x = (np.arange(101) - 50.0) * _EAST_M
    profile = 100.0 + 100.0 * np.clip(1 - np.abs(x - 300.0) / 150.0, 0, None)
    sha = _dem(tmp_path / "case", profile)
    # 20 m above the valley floor, far lower than the crest beside it
    low = sensor_document(altitude_m=20.0, pixels=8, gsd_m=0.05)
    plan = _plan(write_run, _scene(sha, hut=False), sensor=low)
    assert not [p for p in plan.geometry_problems if p.startswith("camera")]
    _layers(plan, tmp_path / "out")
    # seen from the east so far over that the camera is under the ridge
    buried = sensor_document(
        altitude_m=20.0,
        pixels=8,
        gsd_m=0.05,
        view_zenith_deg=math.degrees(math.atan(300.0 / 20.0)),
        view_azimuth_deg=90.0,
    )
    _dem(tmp_path / "buried", profile)
    with pytest.raises(RenderError, match="above the ground beneath it"):
        _layers(_plan(write_run, _scene(sha, hut=False), "buried", sensor=buried), tmp_path / "b")


def test_wp29b6_a_run_too_big_says_what_to_lower(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "memory_budget_bytes", lambda: 8_000_000_000)
    estimate = RunEstimate(
        100, 100, 16, 1.0, 2.0, 11_000_000_000, 1, 1, heaviest=("trees", 40, 16_000_000)
    )
    # 3 GB over, 40 copies of 400 000 triangles at 200 bytes, 80 MB each: 38 too many
    with pytest.raises(RunOutputError, match=r"'trees'.*by about 38 of 40 \(95 %\)"):
        check_resources(estimate, Path("out"))
    with pytest.raises(RunOutputError, match="removing it alone is not enough"):
        check_resources(replace(estimate, memory_bytes=15_000_000_000), Path("out"))


def test_wp29b6_bands_one_atmosphere_height_puts_off_are_named(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(0.0))
    plan = _plan(write_run, _scene(sha))
    assert plan.ground is not None
    assert plan.ground.with_height_note([550.0, 940.0, 1400.0], gas=True).height_note is None
    hilly = replace(plan.ground, off_mean_m=200.0)
    # 200 m: 2.1 % at 550, 3.2 % at 940 and 18 % at 1400 nm with gases; under 1 % at 760 and 865
    note = hilly.with_height_note([550.0, 760.0, 865.0, 940.0, 1400.0], gas=True).height_note
    assert note is not None
    assert "about 18.0 %" in note
    assert "at 550, 940, 1400 nm" in note
    dry = hilly.with_height_note([550.0, 940.0, 1400.0], gas=False).height_note
    assert dry is not None
    assert "at 550 nm" in dry
    # between two measured bands the larger: 1100 nm lies between 1040 and 1130 nm
    between = hilly.with_height_note([1100.0], gas=True).height_note
    assert between is not None
    assert "about 4.4 %" in between
    # and past the last measured band, its value
    assert "about 3.6 %" in (hilly.with_height_note([2500.0], gas=True).height_note or "")


def test_wp29b6_the_estimate_made_first_counts_the_terrain(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # both figures for the Python tracer, which traces terrain
    monkeypatch.setenv("ORSS_CORE", "python")
    sha = _dem(tmp_path / "case", _plane(0.0))
    scene = _scene(sha, max_triangles=1_000_000)
    run = write_run(scene, outputs=_OUTPUTS, noise_estimate=False)
    flat = _scene(sha)
    del flat["origin"]
    flat["ground"] = {"material": "m"}
    plain = write_run(flat, name="flat", outputs=_OUTPUTS, noise_estimate=False)
    with_terrain = estimate_run(load_run(run)[0])
    seated = 200_000_000 + SEATING_BYTES
    assert with_terrain.terrain_bytes == seated
    flat_one = estimate_run(load_run(plain)[0])
    # but for the scratch files, which hold one layer more over terrain
    difference = with_terrain.memory_bytes - with_terrain.mapped_bytes
    assert difference - (flat_one.memory_bytes - flat_one.mapped_bytes) == seated


def test_wp29b6_a_smoothed_run_says_so_and_has_no_sun_note_when_nothing_can_shade(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a hill inside the frame and a low sky: rays leave the mesh low, but none of its ground
    # outside can stand in the sun's way
    # the file reaches 790 m: as far as this run looks
    monkeypatch.setattr(terrain, "SHADOW_LIMIT_M", 500.0)
    x = (np.arange(101) - 50.0) * _EAST_M
    sha = _dem(tmp_path / "case", 100.0 + 3.0 * np.exp(-((x / 40.0) ** 2)))
    plan = _plan(write_run, _scene(sha, zenith=60.0, hut=False))
    assert plan.ground is not None
    assert plan.ground.shadows_covered
    report = execute_run(plan, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["terrain"]["surface"] == "smooth"
    terrain_record = summary["terrain"]
    assert terrain_record["mesh_spacing_m"] < 0.2 * terrain_record["post_spacing_m"]
    assert not [w for w in report.warnings if "rays to the sun" in w]


def test_s1_a_preview_adds_nothing_to_what_a_terrain_run_counts(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = _dem(tmp_path / "case", _plane(3.0))
    run = write_run(_scene(sha), outputs=_OUTPUTS, noise_estimate=False)
    made: list[Any] = []
    prepare = live.LivePreview._prepare

    def keeping(self: live.LivePreview, renderer: Any, tables: Any) -> bool:
        made.append((renderer, self.plan))
        return prepare(self, renderer, tables)

    monkeypatch.setattr(live.LivePreview, "_prepare", keeping)
    _execute(run, tmp_path / "out", Sink())
    renderer, plan = made[0]
    paths = renderer.renderer
    edges = paths.edge_shares()
    missed = dict(paths._missed)
    assert paths._edge
    other = renderer.variant(plan.camera, 1, 5, plan.transfer_nm)
    for window in other.windows():
        other.render(window)
    assert other.renderer._edge
    assert paths.edge_shares() == edges
    assert paths._missed == missed


def _cut_dem(folder: Path, east_posts: int, hole_from: int | None = None) -> str:
    """Level ground round the origin that ends ``east_posts`` posts east of it, with no data
    from ``hole_from`` posts east."""
    values = np.full((101, 51 + east_posts), 100.0, np.float32)
    if hole_from is not None:
        values[:, 50 + hole_from :] = np.nan
    origin = (LON - 50 * STEP_DEG, LAT + 50 * STEP_DEG)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    folder.mkdir(exist_ok=True)
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("azimuth", [90.0, 45.0, 135.0])
def test_b1_a_file_that_ends_towards_the_sun_is_said_with_the_rise_that_matters(
    write_run: RunWriter, tmp_path: Path, azimuth: float
) -> None:
    # The reviewer's case: level ground, the file ending 15 posts east of the origin, the sun
    # low in the east. No relief is seen, but a hill past the end would shade the frame.
    sha = _cut_dem(tmp_path / "case", 15)
    plan = _plan(write_run, _scene(sha, zenith=75.0, azimuth=azimuth, hut=False))
    ground = plan.ground
    assert ground is not None
    half = plan.camera.nadir_gsd_m * plan.camera.columns / 2
    # to the east side along the sun's direction, from the frame's eastern edge
    expected = (15 * _EAST_M - half) / math.sin(math.radians(azimuth))
    assert ground.shading.searched_m == pytest.approx(expected, rel=0.02, abs=1.0)
    assert not ground.shadows_covered
    note = ground.shadow_note
    assert note is not None
    assert f"only {ground.shading.searched_m:.0f} m towards the sun" in note
    rise = ground.shading.searched_m * math.tan(math.radians(15.0))
    assert f"more than {rise:.0f} m above" in note
    assert any("may be missing" in w.message for w in plan.warnings)


def test_b1_missing_posts_towards_the_sun_are_said(write_run: RunWriter, tmp_path: Path) -> None:
    sha = _cut_dem(tmp_path / "case", 50, hole_from=44)
    plan = _plan(write_run, _scene(sha, zenith=30.0, azimuth=90.0, hut=False))
    ground = plan.ground
    assert ground is not None
    assert 0 < ground.shading.searched_m < 44 * _EAST_M
    assert not ground.shadows_covered
    assert "may be missing" in (ground.shadow_note or "")


def test_s3_a_frame_past_the_file_is_refused_when_planning(
    write_run: RunWriter, tmp_path: Path
) -> None:
    # the file's north edge is 50 posts of 0.0002 degrees from the origin: 1111 m
    north_m = 50 * STEP_DEG * 111_132.0
    sha = _dem(tmp_path / "case", _plane(0.0))
    scene = _scene(sha, hut=False)
    half = _plan(write_run, scene).camera
    frame = half.nadir_gsd_m * half.rows
    at = [0.0, north_m - frame / 4]  # a quarter of the frame hangs over
    with pytest.raises(FrameOutsideTerrainError) as refused:
        _plan(write_run, scene, acquisition={"scene_centre_offset_m": at})
    message = str(refused.value)
    assert "north side" in message
    assert "view_zenith_deg" in message
    assert "extent_m" not in message
    beyond = int(re.search(r"up to (\d+) m", message).group(1))  # type: ignore[union-attr]
    assert beyond == pytest.approx(frame / 4, abs=2.0)

    path = write_run(
        scene, outputs=_OUTPUTS, name="case", acquisition={"scene_centre_offset_m": at}
    )
    report = check_run_file(path).geometry
    (problem,) = [p for p in report.problems if p.code == "frame_past_terrain"]
    assert "north side" in problem.message


def _hill_dem(folder: Path, azimuth: float) -> str:
    """Level ground with a 200 m hill 500 m from the origin towards ``azimuth``."""
    index = np.arange(101) - 50.0
    x, y = np.meshgrid(index * _EAST_M, -index * STEP_DEG * 111_132.0)
    east = 500.0 * math.sin(math.radians(azimuth))
    north = 500.0 * math.cos(math.radians(azimuth))
    hill = 200.0 * np.exp(-(((x - east) ** 2 + (y - north) ** 2) / 60.0**2))
    origin = (LON - 50 * STEP_DEG, LAT + 50 * STEP_DEG)
    values = np.asarray(100.0 + hill, np.float32)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    folder.mkdir(exist_ok=True)
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("azimuth", [0.0, 45.0, 135.0, 180.0, 225.0, 315.0])
def test_s6_a_hill_towards_the_sun_shades_the_frame_from_every_side(
    write_run: RunWriter, tmp_path: Path, azimuth: float
) -> None:
    # the sun 15 degrees up; the hill's top, 500 m off, stands 22 degrees up
    sha = _hill_dem(tmp_path / "case", azimuth)
    plan = _plan(write_run, _scene(sha, zenith=75.0, azimuth=azimuth, hut=False, surface="facets"))
    assert plan.ground is not None
    assert plan.ground.shading.margin_m > 400.0
    shadow = _layers(plan, tmp_path / "out")["shadow_fraction"]
    assert shadow.min() == 1.0


def test_s6_pixel_sizes_follow_the_distance_to_the_ground(
    write_run: RunWriter, tmp_path: Path
) -> None:
    # a plane rising east under a camera 40 m up: the pixel is gsd (H - z) / H, and the ray
    # through u on the ground plane meets it at x = u / (1 + s u / H)
    sha = _dem(tmp_path / "case", _plane(3.0))
    sensor = sensor_document(pixels=32, gsd_m=1.0, altitude_m=40.0)
    plan = _plan(write_run, _scene(sha, hut=False, surface="facets"), sensor=sensor)
    assert plan.ground is not None
    slope, half, height = 3.0 / _EAST_M, 16.0, 40.0
    east, west = half / (1 + slope * half / height), -half / (1 - slope * half / height)
    expected = [(height - slope * east) / height, (height - slope * west) / height]
    assert plan.ground.gsd_m == pytest.approx(expected, rel=3e-3, abs=0)


def _step_up(sha_folder: Path) -> str:
    """Level west of x = 15 m, rising 1 m a metre east of it."""
    x = (np.arange(101) - 50.0) * _EAST_M
    return _dem(sha_folder, 100.0 + np.clip(x - 15.0, 0.0, 30.0))


def test_s6_the_farther_end_of_the_relief_and_the_height_over_the_mean(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = _step_up(tmp_path / "case")
    seen: list[Any] = []

    def recording(bundle: Any, *args: Any) -> None:
        seen.append(bundle)

    monkeypatch.setattr(pipeline, "view_angle_error", recording)
    # the frame is wide enough for a view in each pixel, which takes no one-view error figure
    monkeypatch.setattr(pipeline, "frame_views", lambda _: (None, None))
    scene = _scene(sha, hut=False, surface="facets")
    sensor = sensor_document(pixels=64, gsd_m=1.0, altitude_m=300.0)
    plan = _plan(write_run, scene, sensor=sensor, atmosphere="us_standard_clear")
    ground = plan.ground
    assert ground is not None
    heights = _layers(plan, tmp_path / "out")["ground_elevation"]
    low, high = np.percentile(heights, [1.0, 99.0])
    mean = heights.mean()
    assert high - mean > 2 * (mean - low)  # the case tells the two ends apart
    assert ground.off_mean_m == pytest.approx(high - mean, rel=0.1, abs=0)
    # the accuracy figures are worked out for the camera's height over that mean, too
    (used,) = seen
    assert used.acquisition.sensor_altitude_m == pytest.approx(ground.sensor_height_m)
    # and so are the tables of every view
    assert plan.atmosphere.geometry.sensor_altitude_m == pytest.approx(ground.sensor_height_m)
    assert ground.sensor_height_m < 299.0


def test_s6_a_stated_surface_pressure_is_kept(write_run: RunWriter, tmp_path: Path) -> None:
    sha = _dem(tmp_path / "case", _plane(0.0, base=2000.0))
    atmosphere = {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {
            "type": "standard_profile",
            "profile": "us_standard_1976",
            "surface_pressure_hpa": 900.0,
        },
    }
    run = write_run(_scene(sha), atmosphere="us_standard_clear")
    (run.parent / "atmosphere.yaml").write_text(json.dumps(atmosphere))
    text = run.read_text().replace("preset: us_standard_clear", "path: atmosphere.yaml")
    run.write_text(text)
    bundle, pack = load_run(run)
    plan = plan_run(bundle, run.parent, pack=pack)
    assert plan.atmosphere.state.surface_pressure_hpa == pytest.approx(900.0)
    # and no elevation is written beside it: the two together are not a valid atmosphere
    assert plan.atmosphere_bundle is not None
    model = plan.atmosphere_bundle.atmosphere.model
    assert getattr(model, "surface_elevation_m", None) is None


@pytest.mark.parametrize("east_posts", [15, 50])
def test_s6_the_tracer_is_told_of_cover_only_when_all_was_read(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, east_posts: int
) -> None:
    monkeypatch.setattr(terrain, "SHADOW_LIMIT_M", 500.0)
    sha = _cut_dem(tmp_path / "case", east_posts)
    plan = _plan(write_run, _scene(sha, azimuth=90.0, hut=False))
    told: list[bool] = []
    prepare = PathHistoryBackend.prepare

    def keeping(self: PathHistoryBackend, scene: Any, request: Any) -> Any:
        told.append(request.shadows_covered)
        return prepare(self, scene, request)

    monkeypatch.setattr(PathHistoryBackend, "prepare", keeping)
    execute_run(plan, tmp_path / "out")
    assert told == [east_posts == 50]


def test_a_blurred_run_needs_ground_for_its_margin_too(
    write_run: RunWriter, tmp_path: Path
) -> None:
    north_m = 50 * STEP_DEG * 111_132.0  # the file's north edge, from the origin
    sha = _dem(tmp_path / "case", _plane(0.0))
    scene = _scene(sha, hut=False)
    camera = _plan(write_run, scene).camera
    frame = camera.nadir_gsd_m * camera.rows
    # the frame ends one pixel inside the edge; the blur's margin reaches past it
    at = [0.0, north_m - frame / 2 - camera.nadir_gsd_m]
    where = {"scene_centre_offset_m": at}
    _plan(write_run, scene, acquisition=where)
    sensor = sensor_document()
    blur = {"type": "mtf_at_nyquist", "across_track": 0.1, "along_track": 0.1}
    sensor["optics"]["blur"] = blur
    path = write_run(scene, sensor=sensor, outputs=_OUTPUTS, name="case", acquisition=where)
    bundle, pack = load_run(path)
    with pytest.raises(FrameOutsideTerrainError, match="north side"):
        plan_run(bundle, path.parent, pack=pack)
    codes = [p.code for p in check_run_file(path).geometry.problems]
    assert "frame_past_terrain" in codes


def test_an_oblique_view_is_meshed_round_what_it_sees(write_run: RunWriter, tmp_path: Path) -> None:
    sha = _dem(tmp_path / "case", _plane(0.0))
    # 2 km up and 40 degrees off: the camera is 1.7 km to the south of what it looks at
    sensor = sensor_document(altitude_m=2000.0, view_zenith_deg=40.0, view_azimuth_deg=180.0)
    plan = _plan(write_run, _scene(sha, hut=False), sensor=sensor)
    assert plan.ground is not None
    y = plan.ground.surface.vertices_m[..., 1]
    assert -500.0 < y.min() < -150.0
    assert 150.0 < y.max() < 500.0


def test_the_view_layers_of_a_terrain_run_are_measured_to_the_ground(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """A nadir camera H above the target over ground rising east at s: the ray that would
    meet the target's level d metres east meets the slope at x = d / (1 + d tan(s) / H), at
    height x tan(s), so its range is (H - x tan(s)) sqrt(1 + (d / H)^2). Measured to flat
    ground it would be H sqrt(1 + (d / H)^2), 1.3 % out at the edges here."""
    pixels, altitude = 32, 500.0
    sha = _dem(tmp_path / "case", _plane(3.0))
    sensor = sensor_document(pixels=pixels, gsd_m=1.0, altitude_m=altitude)
    run = write_run(
        _scene(sha, hut=False),
        sensor,
        outputs=["radiance", "slant_range_m", "view_zenith_deg"],
        noise_estimate=False,
    )
    bundle, pack = load_run(run)
    layers = _layers(plan_run(bundle, run.parent, pack=pack), tmp_path / "out")
    d = np.arange(pixels) + 0.5 - pixels / 2
    tan_s = 3.0 / _EAST_M
    x = d / (1 + d * tan_s / altitude)
    north = (pixels / 2 - 0.5 - np.arange(pixels))[:, None]
    stretch = np.sqrt(1 + (d**2 + north**2) / altitude**2)
    expected = (altitude - x * tan_s) * stretch
    assert np.ptp(x * tan_s) > 5.0  # metres of relief in the frame
    # 0.1 m: the post spacing is rounded in _EAST_M and the Earth falls away by under 1 mm
    np.testing.assert_allclose(layers["slant_range_m"], expected, atol=0.1)
    np.testing.assert_allclose(
        layers["view_zenith_deg"], np.degrees(np.arctan(np.sqrt(stretch**2 - 1))), atol=0.02
    )
    assert "height" not in layers
    assert "ground_elevation" not in layers


def _graded(sha: str, *boxes: tuple[float, float, float, float], **extra: Any) -> Any:
    scene = _scene(sha, hut=False)
    scene["ground"]["graded"] = [
        {"outer_m": [[a, b], [c, b], [c, d], [a, d]], **extra} for a, b, c, d in boxes
    ]
    return scene


@pytest.mark.parametrize("at", [(-20.0, -20.0, 20.0, 20.0), (340.0, -30.0, 400.0, 30.0)])
def test_b2_a_bank_longer_than_what_was_read_makes_more_be_read(
    write_run: RunWriter, tmp_path: Path, at: tuple[float, float, float, float]
) -> None:
    # 19 % ground and a 1 in 4 bank: it takes about 150 m to close, well over the 30 m read
    # round the pad; the second pad is outside what the camera needs
    sha = _dem(tmp_path / "case", _plane(3.0))
    scene = _graded(sha, at, batter_percent=25)
    run = write_run(scene, outputs=_OUTPUTS, name="case")
    assert not [p for p in check_run_file(run).geometry.problems if p.code.startswith("terrain")]
    plan = _plan(write_run, scene)
    assert plan.ground is not None
    assert plan.ground.surface.earthworks_m[0][1] > 1.0


def test_b2_a_bank_that_runs_off_the_file_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    sha = _dem(tmp_path / "case", _plane(3.0))
    scene = _graded(sha, (680.0, -30.0, 740.0, 30.0), batter_percent=25)
    with pytest.raises(TerrainBankError, match="elevation file"):
        _plan(write_run, scene)


def test_s2_check_and_run_refuse_areas_that_move_each_other(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(3.0))
    scene = _graded(sha, (-40.0, -15.0, 0.0, 15.0), (-10.0, -15.0, 30.0, 15.0))
    with pytest.raises(TerrainError, match=r"ground\.graded\.1.*ground\.graded\.0"):
        check_run_file(write_run(scene, outputs=_OUTPUTS, name="case"))
    with pytest.raises(TerrainError, match=r"ground\.graded\.1.*ground\.graded\.0"):
        _plan(write_run, scene)


def test_check_states_the_cut_and_fill_of_each_area(write_run: RunWriter, tmp_path: Path) -> None:
    sha = _dem(tmp_path / "case", _plane(3.0))
    run = write_run(_graded(sha, (-20.0, -20.0, 20.0, 20.0)), outputs=_OUTPUTS, name="case")
    notes = check_run_file(run).geometry.notes
    (said,) = [n for n in notes if n.startswith("ground.graded.0 cuts")]
    # 14 % more than the 5 % allowed over the 20 m to the edge, and the shoulder of 22 m
    cut = float(said.split("cuts up to ")[1].split(" m")[0])
    assert 3.0 < cut < 8.0


def test_s1_ground_outside_the_mesh_that_hides_the_sky_is_said(
    write_run: RunWriter, tmp_path: Path
) -> None:
    east_m = (np.arange(101) - 50.0) * _EAST_M
    sha = _dem(tmp_path / "case", 100.0 + np.maximum(east_m - 300.0, 0.0))
    scene = _scene(sha, hut=False, zenith=20.0, azimuth=90.0)  # a sunlit floor
    plan = _plan(write_run, scene)
    assert plan.ground is not None
    assert plan.ground.hidden_sky > 0.02
    (said,) = [w for w in plan.ground.warnings if "hides up to" in w.message]
    assert "ground.elevation.extent_m" in said.message
    scene = _scene(sha, hut=False, zenith=20.0, azimuth=90.0, extent_m=[-100, -600, 780, 600])
    _dem(tmp_path / "wide", 100.0 + np.maximum(east_m - 300.0, 0.0))
    plan = _plan(write_run, scene, "wide")
    assert plan.ground is not None
    assert plan.ground.hidden_sky < 0.02


def test_s6_a_hill_towards_an_oblique_camera_is_kept(write_run: RunWriter, tmp_path: Path) -> None:
    # the camera is 800 m east and 460 m up at 60 degrees; a 260 m ridge stands 400 m east,
    # farther than the 200 m of margin from the target, and hides it
    east_m = (np.arange(101) - 50.0) * _EAST_M
    ridge = 100.0 + np.where(np.abs(east_m - 400.0) < 40.0, 260.0, 0.0)
    sha = _dem(tmp_path / "case", ridge)
    sensor = sensor_document(altitude_m=460.0, view_zenith_deg=60.0, view_azimuth_deg=90.0)
    plan = _plan(write_run, _scene(sha, hut=False, surface="facets"), sensor=sensor)
    assert plan.ground is not None
    assert plan.ground.surface.vertices_m[..., 0].max() > 420.0
    ground_m = _layers(plan, tmp_path / "out")["ground_elevation"]
    assert np.median(ground_m) > 150.0  # the ridge's face, not the floor behind it


def test_wp29c1_a_run_says_which_elevation_and_its_resolution_against_the_pixel(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """WP-2.9c (3): in the report, the summary and the notes a user sees first."""
    sha = _dem(tmp_path / "case", _plane(1.0))
    plan = _plan(write_run, _scene(sha, hut=False))
    report = execute_run(plan, tmp_path / "out")
    (said,) = [c for c in report.caveats if c.code == "terrain_elevation"]
    assert said.severity == "note"
    assert re.match(r"[\d.]+ m elevation under [\d.]+ m pixels \(dem\.tif, ", said.text)
    assert said.text in report.brief
    assert said.text in report.notes
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert said.text in summary["key_warnings"]
