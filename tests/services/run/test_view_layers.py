"""WP-1.14c: the per-pixel geometry layers of a run."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, sensor_document

from orss.io import read_zarr
from orss.render.view_geometry import slant_range_m
from orss.services.run import run_file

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
