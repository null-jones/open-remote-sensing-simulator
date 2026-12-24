"""WP-2.10m: the pixels of a tilted image lie on its map grid.

The oracle is pyproj (PROJ), which shares no code with ``orss.geo``: a pixel's place on the map is
taken to the scene's frame by PROJ and compared with what the camera sees there.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, sensor_document
from tests.services.run.test_map_grid import (
    PLACES,
    grid_for,
    local_crs,
    move,
    position_of,
    scene,
)
from tests.services.run.test_terrain_run import _dem, _plane, _scene

from orss import rust_core
from orss.errors import SpecValidationError
from orss.io import read_zarr
from orss.render.view_geometry import pixel_geometry
from orss.services.geometry.camera import Camera
from orss.services.run import run_file
from orss.services.run.estimate import run_camera
from orss.services.run.plan import load_run, plan_run
from orss.services.run.renderer import render_camera

#: the work package's acceptance, pixels
TOLERANCE_PX = 0.02
ZENITHS = [0.0, 5.0, 10.0, 20.0, 30.0]
AZIMUTHS = [0.0, 111.0, 225.0, 300.0]
# The grid's north against the scene's: none, west and east of it (convergence), far north.
ORIGINS = {
    **PLACES,
    "reported": (52.3352315, 4.7643215, "EPSG:32631"),
    "arctic": (75.0, 5.99, "EPSG:32631"),
    "west": (52.0, 0.01, "EPSG:32631"),
}


def reported_grid(side: int) -> dict[str, Any]:
    """The grid of the fault as it was found."""
    return {
        "crs": "EPSG:32631",
        "upper_left_easting_m": 620000.0,
        "upper_left_northing_m": 5800000.0,
        "pixel_size_m": 10.0,
        "columns": side,
        "rows": side,
    }


def grid_points(grid: dict[str, Any], origin: tuple[float, float], u: Any, v: Any) -> np.ndarray:
    """``(n, 3)``: where PROJ puts the image points of a grid on the flat ground of the frame."""
    easting = grid["upper_left_easting_m"] + np.asarray(u, float) * grid["pixel_size_m"]
    northing = grid["upper_left_northing_m"] - np.asarray(v, float) * grid["pixel_size_m"]
    x, y = move(grid["crs"], local_crs(*origin), easting, northing)
    return np.stack([x, y, np.zeros_like(x)], axis=-1)


def corner_points(side: int) -> tuple[np.ndarray, np.ndarray]:
    """``u`` and ``v`` of the four corners and the centre of a square image."""
    return (
        np.array([0, side, side, 0, side / 2], float),
        np.array([0, 0, side, side, side / 2], float),
    )


def camera_of(run: Path) -> Camera:
    bundle, _ = load_run(run)
    return Camera.of(bundle.sensor, bundle.acquisition)


def miss_px(camera: Camera, grid: dict[str, Any], origin: tuple[float, float]) -> float:
    """The farthest, in pixels, a marker on the ground at a corner or the centre of the grid is
    from where it is found in the image, both ways: projected, and along the pixel's ray."""
    u, v = corner_points(grid["columns"])
    expected = grid_points(grid, origin, u, v)
    render = render_camera(camera)
    found, _ = render.project(expected)
    projected = np.hypot(found[:, 0] - u, found[:, 1] - v)
    start, direction = render.rays(u, v)
    ground = start - direction * (start[:, 2] / direction[:, 2])[:, None]
    seen = np.linalg.norm(ground - expected, axis=-1) / grid["pixel_size_m"]
    return float(max(projected.max(), seen.max()))


@pytest.mark.parametrize("name", list(ORIGINS))
@pytest.mark.parametrize("zenith", ZENITHS)
def test_wp210m_ac1_markers_at_corners_and_centre_are_found_where_the_grid_says(
    write_run: RunWriter, name: str, zenith: float
) -> None:
    latitude, longitude, code = ORIGINS[name]
    worst = 0.0
    for side, pixel, altitude in ((42, 10.0, 786_000.0), (64, 0.5, 120.0)):
        grid = grid_for(latitude, longitude, code, pixel_m=pixel, side=side)
        for azimuth in AZIMUTHS:
            run = write_run(
                scene(latitude, longitude),
                sensor_document(
                    pixels=side,
                    gsd_m=pixel,
                    altitude_m=altitude,
                    view_zenith_deg=zenith,
                    view_azimuth_deg=azimuth,
                ),
                acquisition={"map_grid": grid},
            )
            worst = max(worst, miss_px(camera_of(run), grid, (latitude, longitude)))
    print(f"{name} {zenith} deg: {worst:.5f} px")  # noqa: T201
    assert worst <= TOLERANCE_PX


@pytest.mark.parametrize("side", [42, 250])
@pytest.mark.parametrize("zenith", ZENITHS)
def test_wp210m_ac1_the_reported_case(write_run: RunWriter, side: int, zenith: float) -> None:
    origin = ORIGINS["reported"][:2]
    grid = reported_grid(side)
    run = write_run(
        scene(*origin),
        sensor_document(
            pixels=side,
            gsd_m=10.0,
            altitude_m=786_000.0,
            view_zenith_deg=zenith,
            view_azimuth_deg=111.0,
        ),
        acquisition={"map_grid": grid},
    )
    worst = miss_px(camera_of(run), grid, origin)
    print(f"{side} px, {zenith} deg: {worst:.5f} px")  # noqa: T201
    assert worst <= TOLERANCE_PX


@pytest.mark.parametrize("zenith", [10.0, 30.0])
def test_wp210m_ac2_neighbouring_images_meet(write_run: RunWriter, zenith: float) -> None:
    """Two images side by side and one below, each with its own camera: what one sees along the
    shared edge the other sees too."""
    origin = ORIGINS["reported"][:2]
    first = reported_grid(250)
    east = dict(first, upper_left_easting_m=first["upper_left_easting_m"] + 2500.0)
    south = dict(first, upper_left_northing_m=first["upper_left_northing_m"] - 2500.0)
    cameras = []
    for name, grid in (("a", first), ("b", east), ("c", south)):
        sensor = sensor_document(
            pixels=250,
            gsd_m=10.0,
            altitude_m=786_000.0,
            view_zenith_deg=zenith,
            view_azimuth_deg=111.0,
        )
        run = write_run(scene(*origin), sensor, name=name, acquisition={"map_grid": grid})
        cameras.append(render_camera(camera_of(run)))
    a, b, c = cameras
    along = np.linspace(0.0, 250.0, 11)

    def ground(camera: Any, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        start, direction = camera.rays(u, v)
        out: np.ndarray = start - direction * (start[:, 2] / direction[:, 2])[:, None]
        return out

    edge = np.full(11, 250.0)
    zero = np.zeros(11)
    for one, two in (
        (ground(a, edge, along), ground(b, zero, along)),
        (ground(a, along, edge), ground(c, along, zero)),
    ):
        assert np.linalg.norm(one - two, axis=-1).max() <= TOLERANCE_PX * 10.0


SIDE, PIXEL_M, PLATE_PX = 64, 0.5, 4
#: pixel corners ``(u, v)`` at the centres of the plates: near the corners and in the middle
PLATES = [(6, 6), (58, 6), (58, 58), (6, 58), (32, 32)]


def plates_scene(grid: dict[str, Any], origin: tuple[float, float]) -> dict[str, Any]:
    document = scene(*origin)
    document["materials"]["white"] = {"reflectance": 0.9}
    u, v = zip(*PLATES, strict=True)
    side_m = PLATE_PX * PIXEL_M
    document["objects"] = {
        f"plate{i}": {
            # thin, so that leaning above the ground is under 0.002 pixel at 30 degrees
            "geometry": {"type": "box", "size_m": [side_m, side_m, 0.001]},
            "transform": {"translation_m": [float(p[0]), float(p[1]), 0.0006]},
            "material": "white",
            "semantic_class": "plate",
            "instance_id": i + 1,
        }
        for i, p in enumerate(grid_points(grid, origin, u, v))
    }
    return document


def centroids(band: np.ndarray) -> list[tuple[float, float]]:
    """``(u, v)`` of each plate: the centre of the share of each pixel that is brighter than the
    ground, in a window round where the plate belongs."""
    ground = float(np.median(band))
    found = []
    for u, v in PLATES:
        window = band[v - 6 : v + 6, u - 6 : u + 6] - ground
        weight = np.where(window > 0.01 * window.max(), window, 0.0)
        down, across = np.indices(window.shape) + 0.5
        found.append(
            (
                float((across * weight).sum() / weight.sum()) + u - 6,
                float((down * weight).sum() / weight.sum()) + v - 6,
            )
        )
    return found


@pytest.mark.parametrize("zenith", [10.0, 30.0])
def test_wp210m_ac1_ac3_rendered_markers_and_both_cores(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zenith: float
) -> None:
    latitude, longitude, code = PLACES["zone_edge"]
    origin = (latitude, longitude)
    grid = grid_for(latitude, longitude, code, pixel_m=PIXEL_M, side=SIDE)
    run = write_run(
        plates_scene(grid, origin),
        sensor_document(
            pixels=SIDE,
            gsd_m=PIXEL_M,
            altitude_m=120.0,
            view_zenith_deg=zenith,
            view_azimuth_deg=111.0,
        ),
        samples_per_pixel=256,
        outputs=["radiance", "instance_mask"],
        acquisition={"map_grid": grid},
    )
    pictures = {}
    cores = ["python"]
    if importlib.util.find_spec("orss_core") or os.environ.get("ORSS_REQUIRE_RUST") == "1":
        cores.append("rust")
    for core in cores:
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, core)
        run_file(run, tmp_path / core)
        with read_zarr(tmp_path / core / "product.zarr") as product:
            pictures[core] = np.asarray(product["radiance"][...], np.float64)
            record = product.provenance.to_dict()["extra"]["core"]
        assert record["name"] == core
    found = centroids(pictures["python"][..., 1])
    miss = [math.dist(f, p) for f, p in zip(found, PLATES, strict=True)]
    print(f"{zenith} deg: {[round(m, 4) for m in miss]} px")  # noqa: T201
    assert max(miss) <= TOLERANCE_PX
    if "rust" in pictures:
        np.testing.assert_allclose(pictures["rust"], pictures["python"], rtol=1e-6, atol=0)


def test_wp210m_ac3_every_user_of_the_camera_sees_the_same_grid(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """The margin traced for the blur, a preview, the views and pixel sizes written per pixel,
    the geometry report and the written transform."""
    origin = ORIGINS["reported"][:2]
    grid = reported_grid(640)
    sensor = sensor_document(
        pixels=640, gsd_m=10.0, altitude_m=786_000.0, view_zenith_deg=30.0, view_azimuth_deg=111.0
    )
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 1.0}
    run = write_run(scene(*origin), sensor, acquisition={"map_grid": grid})
    bundle, pack = load_run(run)
    plan = plan_run(bundle, run.parent, pack=pack)
    camera = plan.camera
    assert plan.margin_px > 0
    traced = render_camera(plan.traced_camera)
    u, v = corner_points(640)
    for inner, outer in zip(
        render_camera(camera).rays(u, v),
        traced.rays(u + plan.margin_px, v + plan.margin_px),
        strict=True,
    ):
        np.testing.assert_allclose(outer, inner, rtol=0, atol=1e-6)

    preview = run_camera(bundle, True)
    assert preview.columns < 640
    coarse = dict(grid, pixel_size_m=10.0 * 640 / preview.columns, columns=preview.columns)
    assert miss_px(preview, coarse, origin) <= TOLERANCE_PX

    # the pixel's sides on the ground are the grid's (in the frame: the map's scale differs by
    # under 0.1 %, and the sphere of the written geometry by under 0.5 %)
    whole = pixel_geometry(render_camera(camera), slice(0, 640, 320), 0.0, 40.0, 150.0)
    assert whole.gsd_across_m == pytest.approx(10.0, rel=5e-3, abs=0)
    assert whole.gsd_along_m == pytest.approx(10.0, rel=5e-3, abs=0)
    size = camera.pixel_size_m(0.5, 0.5)
    assert size == pytest.approx((10.0, 10.0), rel=1e-3, abs=0)
    # seen from 30 degrees off nadir, as asked
    centre = pixel_geometry(
        render_camera(camera), slice(320, 321), 0.0, 40.0, 150.0, columns=slice(320, 321)
    )
    assert centre.view_zenith_deg.item() == pytest.approx(30.0, abs=0.01)
    assert centre.view_azimuth_deg.item() == pytest.approx(111.0, abs=0.01)

    written = position_of(run)["map"]
    assert written["transform"] == [620000.0, 10.0, 0.0, 5800000.0, 0.0, -10.0]
    assert written["error_m"]["camera_and_relief"] <= 0.01


def test_wp210m_ac3_over_terrain_the_grid_is_at_the_reference_height(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Level terrain, seen at a tilt: the transform is written, the camera of the record gives
    the rays of the grid, and the depth of the ground is that of the camera."""
    sha = _dem(tmp_path / "case", _plane(0.0))
    document = _scene(sha, hut=False)
    frame = document["origin"]
    grid = grid_for(
        frame["latitude_deg"], frame["longitude_deg"], "EPSG:32631", pixel_m=0.5, side=16
    )
    run = write_run(
        document,
        sensor_document(pixels=16, altitude_m=100.0, view_zenith_deg=20.0, view_azimuth_deg=111.0),
        acquisition={"map_grid": grid},
    )
    out = tmp_path / "out"
    run_file(run, out)
    record = position_of(run)
    assert record["map"]["transform"] is not None
    assert record["map"]["error_m"]["camera_and_relief"] <= 0.01
    camera = record["camera"]
    position, right, up, forward = (
        np.array(camera[k]) for k in ("position_m", "right", "up", "forward")
    )
    gsd, focal = camera["pixel_on_focal_plane_m"], camera["focal_distance_m"]
    ray = forward * focal - 8 * gsd * right + 8 * gsd * up  # the upper-left corner
    plan = plan_run(load_run(run)[0], run.parent)
    assert plan.ground is not None
    target_z = float(plan.ground.surface.height(*plan.camera.target_m))
    hit = position + ray * (target_z - position[2]) / ray[2]
    expected = grid_points(grid, (frame["latitude_deg"], frame["longitude_deg"]), [0], [0])[0]
    assert np.linalg.norm(hit[:2] - expected[:2]) <= TOLERANCE_PX * 0.5


@pytest.mark.parametrize("atmosphere", ["none", "midlatitude_summer_hazy"])
def test_wp210m_ac4_uniform_ground_has_the_radiance_of_the_ordinary_camera(
    write_run: RunWriter, tmp_path: Path, atmosphere: str
) -> None:
    """At 30 degrees, against the same view without a grid, whose pixels are averaged as
    before. |z| < 5 against the standard error of independent renders."""
    latitude, longitude, code = PLACES["utrecht"]
    seeds = [int(s) for s in np.random.SeedSequence(2101).generate_state(12)]
    means: dict[bool, list[np.ndarray]] = {True: [], False: []}
    for on_grid, its in ((True, seeds[:6]), (False, seeds[6:])):
        extra: dict[str, Any] = {}
        if on_grid:
            grid = grid_for(latitude, longitude, code, pixel_m=10.0, side=8)
            extra["acquisition"] = {"map_grid": grid}
        for i, seed in enumerate(its):
            run = write_run(
                scene(latitude, longitude),
                sensor_document(
                    pixels=8,
                    gsd_m=10.0,
                    altitude_m=786_000.0,
                    view_zenith_deg=30.0,
                    view_azimuth_deg=111.0,
                ),
                atmosphere=atmosphere,
                name=f"{on_grid}-{i}",
                seed=seed,
                **extra,
            )
            out = tmp_path / f"out-{on_grid}-{i}"
            run_file(run, out)
            with read_zarr(out / "product.zarr") as product:
                cube = np.asarray(product["radiance"][...], np.float64)
            means[on_grid].append(cube.mean(axis=(0, 1)))
    a, b = np.array(means[True]), np.array(means[False])
    error = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 6)
    difference = a.mean(axis=0) - b.mean(axis=0)
    # without scattering every sample of a uniform ground is the same: float32 rounding is left
    floor = 1e-6 * b.mean(axis=0)
    print(f"z = {difference / np.maximum(error, floor)}")  # noqa: T201
    assert np.all(np.abs(difference) < 5 * error + floor)


def test_wp210m_ac4_nadir_and_no_grid_are_as_before(write_run: RunWriter) -> None:
    """No mark on their hashes, and at nadir the camera is the ordinary one to the last bit."""
    from orss.services.run.plan import _map_grid_mark

    latitude, longitude, code = PLACES["zone_edge"]
    grid = grid_for(latitude, longitude, code, pixel_m=0.5, side=16)
    for zenith, on_grid, marked in (
        (0.0, True, False),
        (20.0, False, False),
        (0.0, False, False),
        (20.0, True, True),
    ):
        run = write_run(
            scene(latitude, longitude),
            sensor_document(pixels=16, view_zenith_deg=zenith),
            **({"acquisition": {"map_grid": grid}} if on_grid else {}),
        )
        bundle, _ = load_run(run)
        assert bool(_map_grid_mark(bundle)) == marked
        assert render_camera(Camera.of(bundle.sensor, bundle.acquisition)).level == marked


@pytest.mark.parametrize(
    ("atmosphere", "zenith", "words"),
    [
        ("none", 90.0, ["view_zenith_deg", "90"]),
        ("midlatitude_summer_hazy", 75.0, ["view_zenith_deg", "70"]),
        ("none", 89.0, []),
    ],
)
def test_wp210m_ac5_a_view_too_tilted_is_refused_by_field_and_limit(
    write_run: RunWriter, tmp_path: Path, atmosphere: str, zenith: float, words: list[str]
) -> None:
    latitude, longitude, code = PLACES["utrecht"]
    grid = grid_for(latitude, longitude, code, pixel_m=10.0, side=8)
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=8, gsd_m=10.0, altitude_m=786_000.0),
        atmosphere=atmosphere,
        acquisition={"map_grid": grid, "view_zenith_deg": zenith},
    )
    if not words:
        run_file(run, tmp_path / "out")
        return
    with pytest.raises(SpecValidationError) as refused:
        run_file(run, tmp_path / "out")
    assert all(word in str(refused.value) for word in words)


def test_wp210m_points_above_the_camera_are_not_in_the_image() -> None:
    camera = Camera(8, 8, 1.0, 100.0, 30.0, 111.0, level=True)
    found, _ = render_camera(camera).project([[0.0, 0.0, 500.0]])
    assert np.isnan(found).all()
