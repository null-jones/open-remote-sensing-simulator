"""WP-2.10d: an image that knows where it is on the map.

The oracle is pyproj (PROJ), which shares no code with ``orss.geo``; files are read back with
tifffile's GeoTIFF key parser and Spectral Python, not with the writers under test.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
import spectral
import tifffile
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from tests.services.run.test_terrain_run import _dem, _plane, _scene
from typer.testing import CliRunner

from orss.cli.main import app
from orss.errors import InvalidProductError, SpecValidationError, TargetExistsError
from orss.io import read_zarr, write_envi, write_geotiff
from orss.services.geotiff import export_geotiff
from orss.services.products import describe_product
from orss.services.projects import create_project
from orss.services.run import georeference, run_file
from orss.services.run.georeference import map_position
from orss.services.run.plan import load_run, plan_run

WGS84 = pyproj.Geod(ellps="WGS84")
LONLAT = "EPSG:4326"
# name: (latitude, longitude, UTM code) of the scene origin
PLACES = {
    "utrecht": (52.1, 5.1, "EPSG:32631"),
    "south": (-33.9, 18.42, "EPSG:32734"),
    "zone_edge": (52.0, 5.999, "EPSG:32631"),
}
PLATE_M = 3.0


def local_crs(latitude: float, longitude: float) -> pyproj.CRS:
    """The scene's frame as PROJ defines it."""
    return pyproj.CRS(
        f"+proj=tmerc +lat_0={latitude} +lon_0={longitude} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
    )


def move(source: Any, target: Any, x: Any, y: Any) -> tuple[Any, Any]:
    return pyproj.Transformer.from_crs(source, target, always_xy=True).transform(x, y)


def scene(
    latitude: float, longitude: float, plate_xy: Sequence[float] | None = None
) -> dict[str, Any]:
    document = plate_scene(0.1)
    document["origin"] = {"latitude_deg": latitude, "longitude_deg": longitude}
    if plate_xy is not None:
        document["materials"]["white"] = {"reflectance": 0.9}
        document["objects"] = {
            "plate": {
                "geometry": {"type": "box", "size_m": [PLATE_M, PLATE_M, 0.02]},
                "transform": {"translation_m": [plate_xy[0], plate_xy[1], 0.01]},
                "material": "white",
                "semantic_class": "plate",
                "instance_id": 1,
            }
        }
    return document


def grid_for(
    latitude: float, longitude: float, code: str, *, pixel_m: float, side: int
) -> dict[str, Any]:
    """A grid of whole pixels centred near the origin."""
    east, north = move(LONLAT, code, longitude, latitude)
    half = side * pixel_m / 2
    return {
        "crs": code,
        "upper_left_easting_m": round((east - half) / pixel_m) * pixel_m,
        "upper_left_northing_m": round((north + half) / pixel_m) * pixel_m,
        "pixel_size_m": pixel_m,
        "columns": side,
        "rows": side,
    }


def read_geotiff(path: Path) -> tuple[pyproj.CRS, np.ndarray, np.ndarray]:
    """``(crs, matrix, values)``; the matrix maps (column, row, 1) to (x, y)."""
    with tifffile.TiffFile(path) as handle:
        keys = handle.pages[0].geotiff_tags
        values = handle.pages[0].asarray()
    assert int(keys["GTRasterTypeGeoKey"]) == 1  # pixel is area
    if "ModelTransformation" in keys:
        m = np.asarray(keys["ModelTransformation"]).reshape(4, 4)
        matrix = np.array([[m[0, 0], m[0, 1], m[0, 3]], [m[1, 0], m[1, 1], m[1, 3]]])
    else:
        sx, sy, _ = keys["ModelPixelScale"]
        i, j, _, x, y, _ = keys["ModelTiepoint"]
        matrix = np.array([[sx, 0.0, x - i * sx], [0.0, -sy, y + j * sy]])
    projected = int(keys["ProjectedCSTypeGeoKey"])
    if projected != 32767:
        return pyproj.CRS.from_epsg(projected), matrix, values
    assert int(keys["ProjCoordTransGeoKey"]) == 1  # transverse Mercator
    crs = pyproj.CRS(
        f"+proj=tmerc +lat_0={keys['ProjNatOriginLatGeoKey']} "
        f"+lon_0={keys['ProjNatOriginLongGeoKey']} +k={keys['ProjScaleAtNatOriginGeoKey']} "
        f"+x_0={keys['ProjFalseEastingGeoKey']} +y_0={keys['ProjFalseNorthingGeoKey']} "
        "+datum=WGS84 +units=m"
    )
    return crs, matrix, values


def corners(matrix: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Map points of the upper-left, upper-right, lower-right and lower-left corners."""
    at = np.array([[0, 0, 1], [columns, 0, 1], [columns, rows, 1], [0, rows, 1]], float)
    return at @ matrix.T


def distance_m(a: tuple[Any, Any], b: tuple[Any, Any]) -> float:
    """Largest distance between two sets of (longitude, latitude)."""
    return float(np.abs(WGS84.inv(a[0], a[1], b[0], b[1])[2]).max())


def camera_ground(run: Path, u: Sequence[float], v: Sequence[float]) -> tuple[Any, Any]:
    """(longitude, latitude) of what the run's camera sees at image points, on the flat ground:
    the camera's rays met with z = 0, taken to the globe by PROJ."""
    from orss.services.run.renderer import render_camera

    bundle, pack = load_run(run)
    plan = plan_run(bundle, run.parent, pack=pack)
    origin, direction = render_camera(plan.camera).rays(np.asarray(u, float), np.asarray(v, float))
    ground = origin - direction * (origin[..., 2] / direction[..., 2])[..., None]
    place = bundle.scene.origin
    assert place is not None
    frame = local_crs(place.latitude_deg, place.longitude_deg)
    return move(frame, LONLAT, ground[..., 0], ground[..., 1])


def position_of(run: Path) -> dict[str, Any]:
    bundle, pack = load_run(run)
    found = map_position(plan_run(bundle, run.parent, pack=pack))
    assert found is not None
    return found.record


# ------------------------------------------------------------------- the plate in its pixel


@pytest.mark.parametrize("name", list(PLACES))
@pytest.mark.parametrize("on_grid", [True, False])
def test_wp210d_plate_at_a_known_place_is_in_the_pixel_pyproj_names(
    write_run: RunWriter, tmp_path: Path, name: str, on_grid: bool
) -> None:
    latitude, longitude, code = PLACES[name]
    side, pixel = 200, 0.5
    # a plate 40 m east and 31 m north of the origin, given as longitude and latitude
    lon, lat, _ = WGS84.fwd(longitude, latitude, math.degrees(math.atan2(40, 31)), 50.6)
    where = move(LONLAT, local_crs(latitude, longitude), lon, lat)
    extra: dict[str, Any] = {}
    if on_grid:
        extra["acquisition"] = {
            "map_grid": grid_for(latitude, longitude, code, pixel_m=pixel, side=side)
        }
    run = write_run(
        scene(latitude, longitude, where),
        sensor_document(pixels=side, gsd_m=pixel, altitude_m=20_000.0),
        samples_per_pixel=64,
        **extra,
    )
    report = run_file(run, tmp_path / "out")
    crs, matrix, picture = read_geotiff(tmp_path / "out" / "quicklook.tif")
    east, north = move(LONLAT, crs, lon, lat)
    column, row = np.linalg.solve(matrix[:, :2], np.array([east, north]) - matrix[:, 2])
    with read_zarr(tmp_path / "out" / "product.zarr") as product:
        band = np.asarray(product["radiance"][...], np.float64)[..., 1]
    # a pixel is brighter by the share of it the plate covers: the weighted mean of the pixel
    # centres is the plate's centre, to a fraction of a pixel
    weight = band - np.median(band)
    weight[weight < 0.05 * weight.max()] = 0.0
    assert np.count_nonzero(weight) > 20
    centre = (np.indices(band.shape) * weight).sum(axis=(1, 2)) / weight.sum() + 0.5
    assert centre == pytest.approx([row, column], abs=0.1)
    assert picture[int(row), int(column)].mean() > 1.5 * picture[int(row), int(column) - 20].mean()
    assert crs == (pyproj.CRS(code) if on_grid else local_crs(latitude, longitude))
    assert ("EPSG:" + str(crs.to_epsg()) == code) == on_grid
    assert report.place.startswith("image centre ")


# ------------------------------------------------------------------------------- corners


@pytest.mark.parametrize("name", list(PLACES))
@pytest.mark.parametrize(
    ("side", "pixel", "allowed_m"),
    # 1 cm at 0.5 m pixels; over 2.5 km at 10 m pixels, 1 % of a pixel is 0.1 m
    [(128, 0.5, 0.01), (250, 10.0, 0.1)],
)
def test_wp210d_grid_corners_of_the_file_are_where_the_camera_looks(
    write_run: RunWriter, tmp_path: Path, name: str, side: int, pixel: float, allowed_m: float
) -> None:
    latitude, longitude, code = PLACES[name]
    grid = grid_for(latitude, longitude, code, pixel_m=pixel, side=side)
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=side, gsd_m=pixel, altitude_m=786_000.0),
        samples_per_pixel=1,
        acquisition={"map_grid": grid},
    )
    run_file(run, tmp_path / "out")
    crs, matrix, _ = read_geotiff(tmp_path / "out" / "quicklook.tif")
    found = corners(matrix, side, side)
    # exactly the grid that was asked for
    ul = (grid["upper_left_easting_m"], grid["upper_left_northing_m"])
    assert found[0] == pytest.approx(ul, abs=1e-6)
    assert found[2] == pytest.approx((ul[0] + side * pixel, ul[1] - side * pixel), abs=1e-6)
    seen = camera_ground(run, [0, side, side, 0], [0, 0, side, side])
    assert distance_m(move(crs, LONLAT, found[:, 0], found[:, 1]), seen) <= allowed_m


@pytest.mark.parametrize("name", list(PLACES))
@pytest.mark.parametrize("heading", [0.0, 30.0])
def test_wp210d_local_frame_corners(
    write_run: RunWriter, tmp_path: Path, name: str, heading: float
) -> None:
    latitude, longitude, _ = PLACES[name]
    side, pixel = 64, 0.5
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=side, gsd_m=pixel),
        samples_per_pixel=1,
        acquisition={"image_top_azimuth_deg": heading, "scene_centre_offset_m": [120.0, -45.0]},
    )
    run_file(run, tmp_path / "out")
    crs, matrix, _ = read_geotiff(tmp_path / "out" / "quicklook.tif")
    found = corners(matrix, side, side)
    # independently: the corners of a square turned by the heading about the offset point
    a = math.radians(heading)
    half = side * pixel / 2
    right = np.array([-1, 1, 1, -1]) * half
    up = np.array([1, 1, -1, -1]) * half
    x = 120.0 + right * math.cos(a) + up * math.sin(a)
    y = -45.0 - right * math.sin(a) + up * math.cos(a)
    expected = move(local_crs(latitude, longitude), LONLAT, x, y)
    assert distance_m(move(crs, LONLAT, found[:, 0], found[:, 1]), expected) <= 0.01


@pytest.mark.parametrize(("side_m", "allowed_m"), [(500, 0.001), (2500, 0.007), (10_000, 0.1)])
def test_wp210d_remaining_error_of_the_flat_frame_against_utm(
    write_run: RunWriter, side_m: int, allowed_m: float
) -> None:
    """The figures of docs/guides/osm.md: a grid centred on the origin, at 52 degrees north."""
    latitude, longitude, code = PLACES["utrecht"]
    side = side_m // 10
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=side, gsd_m=10.0, altitude_m=786_000.0),
        acquisition={"map_grid": grid_for(latitude, longitude, code, pixel_m=10.0, side=side)},
    )
    record = position_of(run)["map"]
    edge = np.linspace(0, side, 21)
    u = np.concatenate([edge, edge, np.zeros(21), np.full(21, side)])
    v = np.concatenate([np.zeros(21), np.full(21, side), edge, edge])
    x0, a, _, y0, _, e = record["transform"]
    seen = camera_ground(run, u, v)
    said = move(code, LONLAT, x0 + a * u, y0 + e * v)
    largest = distance_m(seen, said)
    print(f"{side_m} m: {largest:.3f} m, recorded {record['error_m']['projection']} m")  # noqa: T201
    assert largest <= allowed_m
    assert record["error_m"]["projection"] == pytest.approx(largest, abs=0.002)


def test_wp210d_a_poor_fit_to_the_grid_is_said(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The misfit over 10 km is some 0.2 of a 0.5 m pixel; the threshold is lowered to see the
    warning."""
    monkeypatch.setattr(georeference, "PROJECTION_WARNING_PX", 1e-3)
    latitude, longitude, code = PLACES["utrecht"]
    grid = grid_for(latitude, longitude, code, pixel_m=2.0, side=1000)
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=1000, gsd_m=2.0, altitude_m=786_000.0),
        samples_per_pixel=1,
        acquisition={"map_grid": grid},
    )
    bundle, pack = load_run(run)
    found = map_position(plan_run(bundle, run.parent, pack=pack))
    assert found is not None
    assert found.record["map"]["transform"] is not None
    assert found.warning is not None
    assert "differ by up to" in found.warning
    run_file(run, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert found.warning in summary["warnings"]
    assert found.warning in summary["key_warnings"]


# ------------------------------------------------------------------ two images, one grid


def test_wp210d_overlapping_renders_share_pixel_corners(
    write_run: RunWriter, tmp_path: Path
) -> None:
    latitude, longitude, code = PLACES["utrecht"]
    pixel, side = 0.5, 80
    first = grid_for(latitude, longitude, code, pixel_m=pixel, side=side)
    second = dict(
        first,
        upper_left_easting_m=first["upper_left_easting_m"] + 23 * pixel,
        upper_left_northing_m=first["upper_left_northing_m"] - 11 * pixel,
    )
    found = []
    for name, grid in (("a", first), ("b", second)):
        run = write_run(
            scene(latitude, longitude, (6.0, -4.0)),
            sensor_document(pixels=side, gsd_m=pixel, altitude_m=20_000.0),
            name=name,
            outputs=["radiance", "instance_mask"],
            acquisition={"map_grid": grid},
        )
        run_file(run, tmp_path / f"out-{name}")
        _, matrix, _ = read_geotiff(tmp_path / f"out-{name}" / "quicklook.tif")
        with read_zarr(tmp_path / f"out-{name}" / "product.zarr") as product:
            mask = np.asarray(product["instance_mask"][...]) == 1
        centre = np.asarray(np.nonzero(mask)).mean(axis=1)[::-1] + 0.5
        found.append((matrix, matrix[:, :2] @ centre + matrix[:, 2]))
    (a, at_a), (b, at_b) = found
    assert np.array_equal(a[:, :2], b[:, :2])
    steps = (b[:, 2] - a[:, 2]) / pixel
    assert steps == pytest.approx([23, -11], abs=1e-6)
    # the plate is at the same place on the map in both, to a tenth of a pixel
    assert at_a == pytest.approx(at_b, abs=0.1 * pixel)


# --------------------------------------------------------------- every product that can


def test_wp210d_zarr_summary_envi_and_layer_geotiff(write_run: RunWriter, tmp_path: Path) -> None:
    latitude, longitude, code = PLACES["utrecht"]
    grid = grid_for(latitude, longitude, code, pixel_m=2.0, side=24)
    run = write_run(
        scene(latitude, longitude, (1.0, 1.0)),
        sensor_document(pixels=24, gsd_m=2.0),
        outputs=["radiance", "instance_mask"],
        acquisition={"map_grid": grid},
    )
    out = tmp_path / "out"
    report = run_file(run, out)
    ul = (grid["upper_left_easting_m"], grid["upper_left_northing_m"])
    summary = json.loads((out / "summary.json").read_text())
    assert "quicklook.tif" in summary["files"]
    assert summary["georeference"]["map"]["transform"] == [ul[0], 2.0, 0.0, ul[1], 0.0, -2.0]
    lines = "\n".join(report.lines())
    assert "Place:   image centre 52." in lines
    assert "EPSG:32631" in lines
    assert f"Map:     {out.resolve() / 'quicklook.tif'}" in lines
    with read_zarr(out / "product.zarr") as product:
        assert product.georeference is not None
        wkt = product.georeference["map"]["crs"]["wkt"]
        assert pyproj.CRS.from_wkt(wkt).to_epsg() == 32631
        cube = np.asarray(product["radiance"][...])
        bundle = write_envi(product, "radiance", tmp_path, "cube.envi")
    # Spectral Python's reader
    header = spectral.envi.read_envi_header(str(bundle / "radiance.hdr"))
    info = header["map info"]
    assert info[0] == "UTM"
    assert [float(v) for v in info[1:7]] == [1.0, 1.0, ul[0], ul[1], 2.0, 2.0]
    assert info[7:9] == ["31", "North"]
    string = header["coordinate system string"]
    text = string if isinstance(string, str) else ",".join(string)
    assert pyproj.CRS.from_wkt(text.strip("{}")).to_epsg() == 32631

    runner = CliRunner()
    result = runner.invoke(app, ["geotiff", str(out), "radiance"])
    assert result.exit_code == 0, result.output
    crs, matrix, values = read_geotiff(tmp_path / "out_radiance.tif")
    assert crs.to_epsg() == 32631
    assert corners(matrix, 24, 24)[0] == pytest.approx(ul, abs=0)
    assert np.array_equal(values, cube)
    with tifffile.TiffFile(tmp_path / "out_radiance.tif") as handle:
        assert "band centres in nm: 450, 550, 850" in handle.pages[0].description
    with pytest.raises(TargetExistsError):
        export_geotiff(out, "radiance")
    export_geotiff(out, "instance_mask")
    assert read_geotiff(tmp_path / "out_instance_mask.tif")[2].max() == 1
    with pytest.raises(InvalidProductError, match="no layer"):
        export_geotiff(out, "nothing")
    failed = runner.invoke(app, ["geotiff", str(out), "nothing"])
    assert failed.exit_code == 2
    with pytest.raises(InvalidProductError, match="values"):
        write_geotiff(tmp_path / "x.tif", np.zeros(3), summary["georeference"])
    with pytest.raises(InvalidProductError, match="no corners"):
        write_geotiff(tmp_path / "x.tif", np.zeros((2, 2)), {"type": "none"})
    again = run_file(run, out, overwrite=True)
    assert again.place == report.place


def test_wp210d_a_turned_image_is_not_written_to_envi(write_run: RunWriter, tmp_path: Path) -> None:
    run = write_run(
        scene(*PLACES["utrecht"][:2]),
        sensor_document(pixels=16),
        acquisition={"image_top_azimuth_deg": 40.0},
    )
    out = tmp_path / "out"
    run_file(run, out)
    with read_zarr(out / "product.zarr") as product:
        with pytest.raises(InvalidProductError, match="drop_georeference"):
            write_envi(product, "radiance", tmp_path, "cube.envi")
        bundle = write_envi(product, "radiance", tmp_path, "c.envi", drop_georeference=True)
    assert "map info" not in (bundle / "radiance.hdr").read_text()
    # the local frame has no EPSG code and ENVI is told its projection by the WKT
    run = write_run(scene(*PLACES["south"][:2]), sensor_document(pixels=16), name="s")
    run_file(run, tmp_path / "south")
    with read_zarr(tmp_path / "south" / "product.zarr") as product:
        bundle = write_envi(product, "radiance", tmp_path, "s.envi")
    header = spectral.envi.read_envi_header(str(bundle / "radiance.hdr"))
    assert header["map info"][0] == "Transverse Mercator"
    string = header["coordinate system string"]
    text = string if isinstance(string, str) else ",".join(string)
    crs = pyproj.CRS.from_wkt(text.strip("{}"))
    x, y = move(local_crs(*PLACES["south"][:2]), LONLAT, 1234.0, -987.0)
    assert distance_m(move(crs, LONLAT, 1234.0, -987.0), (x, y)) < 1e-3


def test_wp210d_preview_keeps_the_ground(write_run: RunWriter, tmp_path: Path) -> None:
    latitude, longitude, code = PLACES["utrecht"]
    grid = grid_for(latitude, longitude, code, pixel_m=1.0, side=640)
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=640, gsd_m=1.0, altitude_m=786_000.0),
        acquisition={"map_grid": grid},
    )
    run_file(run, tmp_path / "out", preview=True)
    _, matrix, picture = read_geotiff(tmp_path / "out" / "quicklook.tif")
    assert picture.shape[:2] == (320, 320)
    assert matrix[0, 0] == pytest.approx(2.0)
    assert corners(matrix, 320, 320)[0] == pytest.approx(
        (grid["upper_left_easting_m"], grid["upper_left_northing_m"]), abs=1e-6
    )


# ---------------------------------------------------------------------- no transform


def test_wp210d_tilted_view_has_corners_and_no_transform(
    write_run: RunWriter, tmp_path: Path
) -> None:
    latitude, longitude, _ = PLACES["utrecht"]
    run = write_run(
        scene(latitude, longitude),
        sensor_document(pixels=64, view_zenith_deg=25.0, view_azimuth_deg=90.0),
    )
    out = tmp_path / "out"
    report = run_file(run, out)
    summary = json.loads((out / "summary.json").read_text())
    block = summary["georeference"]["map"]
    assert block["transform"] is None
    assert "tilted" in block["reason"]
    assert block["reason"] in summary["key_warnings"]
    assert any("tilted" in line for line in report.lines())
    assert "no map transform" in "\n".join(report.lines())
    assert "Map:  " not in "\n".join(report.lines())
    # ground control points: what tifffile reads of the tags, against the camera's rays
    with tifffile.TiffFile(out / "quicklook.tif") as handle:
        keys = handle.pages[0].geotiff_tags
    points = np.asarray(keys["ModelTiepoint"]).reshape(4, 6)
    assert int(keys["GeographicTypeGeoKey"]) == 4326
    seen = camera_ground(run, points[:, 0], points[:, 1])
    assert distance_m((points[:, 3], points[:, 4]), seen) < 0.01
    with (
        read_zarr(out / "product.zarr") as product,
        pytest.raises(InvalidProductError, match="drop_georeference"),
    ):
        write_envi(product, "radiance", tmp_path, "c.envi")


def test_wp210m_a_tilted_grid_is_written_exactly(write_run: RunWriter, tmp_path: Path) -> None:
    """The first user's view: 8 degrees off nadir over a 420 m tile of 10 m pixels."""
    latitude, longitude, code = PLACES["utrecht"]
    run = write_run(
        scene(latitude, longitude),
        sensor_document(
            pixels=42, gsd_m=10.0, altitude_m=786_000.0, view_zenith_deg=8.0, view_azimuth_deg=105.0
        ),
        acquisition={"map_grid": grid_for(latitude, longitude, code, pixel_m=10.0, side=42)},
    )
    record = position_of(run)["map"]
    assert record["transform"] is not None
    # WP-2.10m: every pixel's ground is its grid cell (before, some 1.4 m off at the corners)
    assert record["error_m"]["camera_and_relief"] <= 0.01
    seen = camera_ground(run, [0, 42, 42, 0], [0, 0, 42, 42])
    x0, a, _, y0, _, e = record["transform"]
    said = move(code, LONLAT, x0 + a * np.array([0, 42, 42, 0]), y0 + e * np.array([0, 0, 42, 42]))
    assert distance_m(seen, said) <= record["error_m"]["camera_and_relief"] + 0.05


# ------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("change", "acquisition", "match"),
    [
        ("no_origin", {}, "needs scene:/origin"),
        ("", {"scene_centre_offset_m": [1.0, 2.0]}, "already says where"),
        ("", {"image_top_azimuth_deg": 3.0}, "already says which way|already says where"),
        ("far", {}, "is not within 100 km"),
    ],
)
def test_wp210d_grid_that_cannot_be_used_is_refused(
    write_run: RunWriter, change: str, acquisition: dict[str, Any], match: str
) -> None:
    latitude, longitude, code = PLACES["utrecht"]
    grid = grid_for(latitude, longitude, code, pixel_m=10.0, side=10)
    document = scene(latitude, longitude)
    if change == "no_origin":
        del document["origin"]
    if change == "far":
        grid["upper_left_northing_m"] += 500_000.0
    run = write_run(document, acquisition={"map_grid": grid, **acquisition})
    with pytest.raises(SpecValidationError, match=match):
        load_run(run)


@pytest.mark.parametrize("code", ["EPSG:28992", "EPSG:32661", "32631"])
def test_wp210d_only_utm_grids(write_run: RunWriter, code: str) -> None:
    latitude, longitude, _ = PLACES["utrecht"]
    grid = grid_for(latitude, longitude, "EPSG:32631", pixel_m=10.0, side=10)
    run = write_run(scene(latitude, longitude), acquisition={"map_grid": {**grid, "crs": code}})
    with pytest.raises(SpecValidationError, match="crs"):
        load_run(run)


@pytest.mark.parametrize(("rise_per_post", "written"), [(0.0, True), (20.0, False)])
def test_wp210d_terrain_relief_decides_whether_a_transform_is_written(
    write_run: RunWriter, tmp_path: Path, rise_per_post: float, written: bool
) -> None:
    """Level ground: a transform. A steep slope seen from 100 m: corners and the reason."""
    sha = _dem(tmp_path / "case", _plane(rise_per_post))
    run = write_run(_scene(sha, hut=False), sensor_document(pixels=16, altitude_m=100.0))
    out = tmp_path / "out"
    run_file(run, out)
    georeference = json.loads((out / "summary.json").read_text())["georeference"]
    assert georeference["type"] == "frame_camera_over_terrain"
    assert "camera" in georeference
    block = georeference["map"]
    assert (block["transform"] is not None) == written
    if written:
        assert block["error_m"]["camera_and_relief"] < 0.01
        _, matrix, _ = read_geotiff(out / "quicklook.tif")
        assert matrix[0, 0] == pytest.approx(0.5)
    else:
        assert "terrain's relief" in block["reason"]


# --------------------------------------------------------------------- without a place


def test_wp210d_a_product_without_a_place_has_nothing_new(
    write_run: RunWriter, tmp_path: Path
) -> None:
    report = run_file(write_run(plate_scene(), sensor_document(pixels=16)), tmp_path / "out")
    assert report.place == ""
    assert not [line for line in report.lines() if line.startswith(("Place:", "Map:"))]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "georeference" not in summary
    assert not (tmp_path / "out" / "quicklook.tif").exists()
    with read_zarr(tmp_path / "out" / "product.zarr") as product:
        assert product.georeference is None
    with pytest.raises(InvalidProductError, match="give the scene an origin"):
        export_geotiff(tmp_path / "out", "radiance")


def test_wp210d_studio_opens_a_placed_product(write_run: RunWriter, tmp_path: Path) -> None:
    """The service behind Studio and the HTTP API describes it, position and all."""
    run = write_run(scene(*PLACES["utrecht"][:2]), sensor_document(pixels=16))
    project = tmp_path / "project"
    create_project(project, "placed")
    run_file(run, project / "outputs" / "placed")
    described = describe_product(project, "placed~product.zarr")
    assert described.georeference is not None
    assert json.loads(described.model_dump_json())["georeference"]["map"]["reason"] is None
