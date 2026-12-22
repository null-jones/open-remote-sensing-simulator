"""WP-1.14c: the per-pixel geometry layers of a run."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, sensor_document

from orss.errors import SpecValidationError
from orss.io import read_zarr
from orss.render.view_geometry import slant_range_m
from orss.services.run import run_file
from orss.services.run.plan import refuse_view_layers_on_terrain

PIXELS = 32
LAYERS = {
    "view_zenith_deg": "deg",
    "view_azimuth_deg": "deg",
    "sun_zenith_deg": "deg",
    "sun_azimuth_deg": "deg",
    "slant_range_m": "m",
    "gsd_across_m": "m",
    "gsd_along_m": "m",
}


def _scene() -> dict[str, Any]:
    # seen from the south at 30 degrees, the boresight meets the roof 23 m south of the target
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 45.0, "solar_azimuth_deg": 90.0},
        "ground": {"material": "soil"},
        "objects": {
            "roof": {
                "geometry": {"type": "box", "size_m": [10.0, 10.0, 40.0]},
                "transform": {"translation_m": [0.0, -23.1, 20.0]},
                "material": "soil",
                "semantic_class": "building",
                "instance_id": 1,
            }
        },
        "materials": {"soil": {"reflectance": 0.2}},
    }


def test_the_layers_state_their_units_and_fit_closed_forms(
    write_run: RunWriter, tmp_path: Path
) -> None:
    sensor = sensor_document(
        pixels=PIXELS, altitude_m=500.0, view_zenith_deg=30.0, view_azimuth_deg=180.0
    )
    run = write_run(_scene(), sensor, outputs=["radiance", *LAYERS])
    report = run_file(run, tmp_path / "out", preview=False)
    assert set(LAYERS) <= set(report.layers)
    assert "height" not in report.layers  # used to measure the range, not asked for
    with read_zarr(report.output_dir / report.product) as product:
        data = {name: np.asarray(product[name][...]) for name in LAYERS}
        for name, unit in LAYERS.items():
            assert product[name].unit == unit
            assert data[name].shape == (PIXELS, PIXELS)
    middle = (PIXELS // 2, PIXELS // 2)  # on the roof, 40 m up
    assert data["view_zenith_deg"][middle] == pytest.approx(30.0, abs=0.5)
    assert data["view_azimuth_deg"][middle] == pytest.approx(180.0, abs=1.0)
    assert data["sun_zenith_deg"][middle] == pytest.approx(45.0, abs=1e-3)
    assert data["sun_azimuth_deg"][middle] == pytest.approx(90.0, abs=1e-3)
    cos_z = math.cos(math.radians(30.0))
    to_target = slant_range_m(500.0, 30.0)
    # 0.5 %: the pixel is half a pixel off the boresight
    assert data["slant_range_m"][middle] == pytest.approx(to_target - 40.0 / cos_z, rel=5e-3)
    corner = (0, 0)  # the ground
    assert data["slant_range_m"][corner] > to_target
    across = 0.5 * (to_target - 40.0 / cos_z) / 500.0
    assert data["gsd_across_m"][middle] == pytest.approx(across, rel=5e-3)
    assert data["gsd_along_m"][middle] == pytest.approx(across / cos_z, rel=2e-2)


def test_asking_for_the_layers_changes_no_other_byte(write_run: RunWriter, tmp_path: Path) -> None:
    cubes = []
    for name, outputs in (("plain", ["radiance"]), ("layers", ["radiance", *LAYERS, "height"])):
        run = write_run(_scene(), name=name, outputs=outputs)
        report = run_file(run, tmp_path / f"out-{name}", preview=False)
        with read_zarr(report.output_dir / report.product) as product:
            cubes.append(np.asarray(product["radiance"][...]).tobytes())
        assert ("height" in report.layers) == ("height" in outputs)
    assert cubes[0] == cubes[1]


def _satellite(blur: dict[str, Any] | None) -> dict[str, Any]:
    """Pointed 30 degrees off the ground's vertical from 600 km, 10 m pixels."""
    sensor = sensor_document(pixels=PIXELS, gsd_m=10.0, altitude_m=600_000.0, view_zenith_deg=30.0)
    if blur is not None:
        sensor["optics"]["blur"] = blur
    return sensor


def test_a_blurred_run_writes_the_geometry_of_its_own_pixels(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """The blur traces a margin round the frame; the layers are the frame's, unblurred. At the
    edges of the block a pixel's height is a mean over its samples, so pixels there are left
    out."""
    block = _scene()["objects"]["roof"] | {
        "geometry": {"type": "box", "size_m": [120.0, 120.0, 40.0]},
        "transform": {"translation_m": [30.0, 20.0, 20.0]},
    }
    scene = _scene() | {"objects": {"roof": block}}
    found = {}
    for name, blur in (
        ("sharp", None),
        ("soft", {"type": "mtf_at_nyquist", "across_track": 0.1, "along_track": 0.1}),
    ):
        outputs = ["radiance", "height", *LAYERS]
        run = write_run(scene, _satellite(blur), name=name, outputs=outputs)
        report = run_file(run, tmp_path / f"out-{name}", preview=False)
        with read_zarr(report.output_dir / report.product) as product:
            found[name] = {layer: np.asarray(product[layer][...]) for layer in [*LAYERS, "height"]}
            record = product.provenance
            assert record is not None
            assert ("blur" in record.extra) == (blur is not None)
            seen = record.extra["view_geometry"]
    height = found["sharp"]["height"]
    around = np.lib.stride_tricks.sliding_window_view(np.pad(height, 2, mode="edge"), (5, 5))
    flat = np.ptp(around, axis=(2, 3)) < 1e-3
    assert (height[flat] > 39.0).sum() >= 10  # the roof is among them
    for layer in LAYERS:
        assert found["soft"][layer].shape == (PIXELS, PIXELS)
        np.testing.assert_allclose(
            found["soft"][layer][flat], found["sharp"][layer][flat], rtol=1e-6, atol=1e-6
        )
    # asin(R sin 30 / (R + h)), R 6371008.8 m
    off = math.degrees(math.asin(6_371_008.8 * 0.5 / 6_971_008.8))
    assert seen["view_zenith_deg"] == 30.0
    assert seen["off_nadir_deg"] == pytest.approx(off, abs=1e-9)
    assert seen["slant_range_m"] == pytest.approx(slant_range_m(600_000.0, 30.0), rel=1e-12)
    assert seen["atmosphere_path"] == "one view for the whole frame"
    assert seen["one_view_suffices"] is True


def test_a_sun_due_north_is_never_written_as_360(write_run: RunWriter, tmp_path: Path) -> None:
    """Seen from a satellite pointed north-south the azimuths of a sun at 0 lie a hair to either
    side of 360, which float32 would write as 360."""
    scene = _scene() | {
        "sun": {"type": "angles", "solar_zenith_deg": 45.0, "solar_azimuth_deg": 0.0},
        "objects": {},
    }
    sensor = sensor_document(pixels=24, gsd_m=10.0, altitude_m=600_000.0, view_zenith_deg=30.0)
    run = write_run(scene, sensor, outputs=["radiance", *LAYERS])
    report = run_file(run, tmp_path / "out", preview=False)
    with read_zarr(report.output_dir / report.product) as product:
        for name in ("sun_azimuth_deg", "view_azimuth_deg"):
            values = np.asarray(product[name][...])
            assert np.all((values >= 0.0) & (values < 360.0)), name


def test_an_off_centre_roof_in_a_shifted_scene_is_where_closed_forms_put_it(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Nadir from 500 m onto a target 2 km east and 1 km north of the origin, image top north:
    a 40 m roof whose centre is 4 m north and 2 m east of the target, sun at azimuth 150."""
    scene = _scene() | {
        "sun": {"type": "angles", "solar_zenith_deg": 45.0, "solar_azimuth_deg": 150.0},
        "objects": {
            "roof": _scene()["objects"]["roof"]
            | {
                "geometry": {"type": "box", "size_m": [3.0, 3.0, 40.0]},
                "transform": {"translation_m": [2002.0, 1004.0, 20.0]},
            }
        },
    }
    sensor = sensor_document(pixels=PIXELS, gsd_m=0.5, altitude_m=500.0)
    run = write_run(
        scene,
        sensor,
        outputs=["radiance", "height", *LAYERS],
        acquisition={"scene_centre_offset_m": [2000.0, 1000.0]},
    )
    report = run_file(run, tmp_path / "out", preview=False)
    with read_zarr(report.output_dir / report.product) as product:
        data = {name: np.asarray(product[name][...]) for name in [*LAYERS, "height"]}
    # the roof's centre: 40 m up it is seen 500 / 460 times larger and farther from the middle
    scale = 500.0 / 460.0 / 0.5
    row, column = int(PIXELS / 2 - 4.0 * scale), int(PIXELS / 2 + 2.0 * scale)
    assert data["height"][row, column] == pytest.approx(40.0, abs=1e-3)
    assert data["height"][PIXELS - 1 - row, column] == pytest.approx(0.0, abs=1e-3)
    assert data["slant_range_m"][row, column] == pytest.approx(460.0, abs=0.1)
    assert data["slant_range_m"][PIXELS - 1 - row, column] == pytest.approx(500.0, abs=0.1)
    # north of the target the camera is to the south, east of it to the west
    north, west = 4.0 * 460.0 / 500.0, 2.0 * 460.0 / 500.0
    azimuth = math.degrees(math.atan2(-west, -north)) % 360.0
    assert data["view_azimuth_deg"][row, column] == pytest.approx(azimuth, abs=4.0)
    # the sun is the origin's: at the target its vertical leans by the distance over R
    z, a = math.radians(45.0), math.radians(150.0)
    east_m, north_m = 2002.0, 1004.0
    towards = math.sin(z) * (math.sin(a) * east_m + math.cos(a) * north_m)
    towards /= math.hypot(east_m, north_m)
    expected = 45.0 - math.degrees(math.hypot(east_m, north_m) / 6_371_008.8) * towards / math.sin(
        z
    )
    assert data["sun_zenith_deg"][row, column] == pytest.approx(expected, abs=2e-3)
    assert data["sun_azimuth_deg"][row, column] == pytest.approx(150.0, abs=0.05)


@pytest.mark.parametrize(("gsd_m", "far"), [(3000.0, True), (100.0, False)])
def test_a_large_image_says_what_one_sun_and_flat_ground_leave_out(
    write_run: RunWriter, tmp_path: Path, gsd_m: float, far: bool
) -> None:
    """64 pixels of 3 km are 192 km: the sun turns 1.7 degrees over them and the edge is 96 km
    from the centre."""
    sensor = sensor_document(pixels=64, gsd_m=gsd_m, altitude_m=600_000.0)
    scene = _scene() | {"objects": {}}
    report = run_file(write_run(scene, sensor), tmp_path / "out", preview=False)
    assert any(text.startswith("sun: its zenith angle") for text in report.warnings) == far
    assert any("flat plane" in text for text in report.warnings) == far


def test_view_layers_on_other_than_flat_ground_are_refused_by_name() -> None:
    refuse_view_layers_on_terrain("flat", ["radiance", *LAYERS])
    refuse_view_layers_on_terrain("terrain", ["radiance", "height"])
    with pytest.raises(SpecValidationError, match=r"view_zenith_deg.*terrain ground") as caught:
        refuse_view_layers_on_terrain("terrain", ["radiance", "view_zenith_deg"])
    assert caught.value.issues[0].path == "/outputs"
