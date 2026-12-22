"""Runs of terrain scenes (WP-2.9b-6), against closed forms on planes and a ridge."""

import hashlib
import json
import math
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

from orss.errors import RenderError, RunOutputError, SpecValidationError
from orss.io import read_zarr
from orss.services.run import pipeline, terrain
from orss.services.run.estimate import RunEstimate, estimate_run
from orss.services.run.pipeline import PRODUCT_NAME, check_resources, execute_run
from orss.services.run.plan import RunPlan, load_run, plan_run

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
    assert "Somebody" in (tmp_path / "out" / "attribution.md").read_text()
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
    # 3 GB over, 40 copies of 0.22 GB each: 14 too many
    with pytest.raises(RunOutputError, match=r"'trees'.*by about 14 of 40 \(35 %\)"):
        check_resources(estimate, Path("out"))
    with pytest.raises(RunOutputError, match="removing it alone is not enough"):
        check_resources(replace(estimate, memory_bytes=30_000_000_000), Path("out"))


def test_wp29b6_bands_one_atmosphere_height_puts_off_are_named(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(0.0))
    plan = _plan(write_run, _scene(sha))
    assert plan.ground is not None
    assert plan.ground.with_height_note([550.0, 940.0, 1400.0], gas=True).height_note is None
    hilly = replace(plan.ground, off_mean_m=200.0)
    # 200 m: 1.5 % at 550 and 940 nm, 8 % at 1400 nm with gases; 0.4 % at 865 and 760 nm
    note = hilly.with_height_note([550.0, 760.0, 865.0, 940.0, 1400.0], gas=True).height_note
    assert note is not None
    assert "about 8.0 %" in note
    assert "at 550, 940, 1400 nm" in note
    dry = hilly.with_height_note([550.0, 940.0, 1400.0], gas=False).height_note
    assert dry is not None
    assert "at 550 nm" in dry


def test_wp29b6_the_estimate_made_first_counts_the_terrain(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sha = _dem(tmp_path / "case", _plane(0.0))
    scene = _scene(sha, max_triangles=1_000_000)
    run = write_run(scene, outputs=_OUTPUTS, noise_estimate=False)
    flat = _scene(sha)
    del flat["origin"]
    flat["ground"] = {"material": "m"}
    plain = write_run(flat, name="flat", outputs=_OUTPUTS, noise_estimate=False)
    with_terrain = estimate_run(load_run(run)[0])
    assert with_terrain.terrain_bytes == 200_000_000
    difference = with_terrain.memory_bytes - estimate_run(load_run(plain)[0]).memory_bytes
    assert difference == 200_000_000


def test_wp29b6_a_smoothed_run_says_so_and_has_no_sun_note_when_nothing_can_shade(
    write_run: RunWriter, tmp_path: Path
) -> None:
    # a hill inside the frame and a low sky: rays leave the mesh low, but none of its ground
    # outside can stand in the sun's way
    x = (np.arange(101) - 50.0) * _EAST_M
    sha = _dem(tmp_path / "case", 100.0 + 3.0 * np.exp(-((x / 40.0) ** 2)))
    plan = _plan(write_run, _scene(sha, zenith=60.0, hut=False))
    report = execute_run(plan, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["terrain"]["surface"] == "smooth"
    terrain_record = summary["terrain"]
    assert terrain_record["mesh_spacing_m"] < 0.2 * terrain_record["post_spacing_m"]
    assert not [w for w in report.warnings if "rays to the sun" in w]
