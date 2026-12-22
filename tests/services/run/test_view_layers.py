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
    """The blur traces a margin round the frame; the layers are the frame's, unblurred."""
    flat = {"kind": "scene", "schema_version": 0, "ground": {"material": "soil"}}
    scene = _scene() | flat | {"objects": {}}
    found = {}
    for name, blur in (
        ("sharp", None),
        ("soft", {"type": "mtf_at_nyquist", "across_track": 0.1, "along_track": 0.1}),
    ):
        run = write_run(scene, _satellite(blur), name=name, outputs=["radiance", *LAYERS])
        report = run_file(run, tmp_path / f"out-{name}", preview=False)
        with read_zarr(report.output_dir / report.product) as product:
            found[name] = {layer: np.asarray(product[layer][...]) for layer in LAYERS}
            record = product.provenance
            assert record is not None
            assert ("blur" in record.extra) == (blur is not None)
            seen = record.extra["view_geometry"]
    for layer in LAYERS:
        assert found["soft"][layer].shape == (PIXELS, PIXELS)
        np.testing.assert_array_equal(found["soft"][layer], found["sharp"][layer], err_msg=layer)
    # asin(R sin 30 / (R + h)), R 6371008.8 m
    off = math.degrees(math.asin(6_371_008.8 * 0.5 / 6_971_008.8))
    assert seen["view_zenith_deg"] == 30.0
    assert seen["off_nadir_deg"] == pytest.approx(off, abs=1e-9)
    assert seen["slant_range_m"] == pytest.approx(slant_range_m(600_000.0, 30.0), rel=1e-12)
    assert seen["atmosphere_path"] == "one view for the whole frame"
    assert seen["one_view_suffices"] is True


def test_view_layers_on_other_than_flat_ground_are_refused_by_name() -> None:
    refuse_view_layers_on_terrain("flat", ["radiance", *LAYERS])
    refuse_view_layers_on_terrain("terrain", ["radiance", "height"])
    with pytest.raises(SpecValidationError, match=r"view_zenith_deg.*terrain ground") as caught:
        refuse_view_layers_on_terrain("terrain", ["radiance", "view_zenith_deg"])
    assert caught.value.issues[0].path == "/outputs"
