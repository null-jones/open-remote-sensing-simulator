"""WP-1.17 step 6: a large run with sensor blur, written as its tiles come, is the run that
holds the whole image."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.services.run import estimate as estimate_module
from orss.services.run import pipeline, streamed_blur
from orss.services.run import renderer as run_renderer
from orss.services.run.api import run_file, run_simulation
from orss.services.run.estimate import estimate_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, plate_scene, sensor_document
from .test_glint_run import _glazed, _mirrored_scene
from .test_streamed import (
    _DETECTOR,
    _digital_numbers_tell,
    _files,
    _layers,
    _same_products,
)

#: more than two rows of tiles, and neither side a multiple of the coarse pixels (2 and 3)
ROWS, COLS = 301, 170
BLUR = {"type": "parts", "gaussian_px": 0.8}
OUTPUTS = [
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "class_mask",
    "abundance",
    "shadow_fraction",
    "height",
    "view_zenith_deg",
    "slant_range_m",
]


def _sensor(rows: int = ROWS, columns: int = COLS) -> dict[str, Any]:
    sensor = sensor_document(gsd_m=0.25, detector=_DETECTOR)
    sensor["camera"] = {  # 0.25 m at 500 m: 10 um / 20 mm
        "type": "framing",
        "focal_length_mm": 20.0,
        "pixel_pitch_um": 10.0,
        "columns": columns,
        "rows": rows,
    }
    sensor["optics"]["blur"] = BLUR
    sensor["bands"]["items"][0]["native_gsd_m"] = 0.75
    sensor["bands"]["items"][2]["native_gsd_m"] = 0.5
    return sensor


def _scene() -> dict[str, Any]:
    scene = plate_scene(0.1)
    scene["materials"]["white"] = {"reflectance": 0.8}
    scene["objects"] = {
        "slab": {
            "geometry": {"type": "box", "size_m": [20.0, 14.0, 3.0]},
            "material": "white",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    return scene


def _case(write_run: RunWriter, **run: Any) -> Path:
    return write_run(
        _scene(),
        _sensor(),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=8,
        **{"outputs": OUTPUTS, **run},
    )


def test_a_streamed_blurred_run_is_the_run_of_the_whole_image(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _case(write_run, surroundings={"reflectance": {"type": "constant", "value": 0.3}})
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    estimate = estimate_run(load_run_bundle(path))
    assert estimate.streamed
    assert estimate.scratch_bytes == 0

    def no_scratch(*args: Any) -> None:
        raise AssertionError("a streamed run made a scratch file")

    monkeypatch.setattr(pipeline, "_memmap", no_scratch)
    monkeypatch.setattr(streamed_blur, "STRIP_BYTES", 500_000)  # many short runs of rows
    run_file(path, tmp_path / "blocks")
    _digital_numbers_tell(tmp_path / "whole")
    a, b = _same_products(tmp_path / "whole", tmp_path / "blocks")
    assert b["blur_mtf"] == a["blur_mtf"]
    # the convolution is a direct sum: not merely close
    whole, blocks = _layers(tmp_path / "whole"), _layers(tmp_path / "blocks")
    for name in ("radiance", "dn", "radiance_noise_560nm"):
        np.testing.assert_array_equal(blocks[name], whole[name], err_msg=name)


def test_the_same_bytes_for_any_order_with_blur_and_a_first_pass(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _case(write_run, outputs=["radiance", "dn"], noise_estimate=False)
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)

    def backwards(windows: Sequence[Any]) -> list[Any]:
        return list(windows)[::-1]

    def files(out: str, **options: Any) -> dict[str, bytes]:
        run_simulation(load_run_bundle(path), path.parent, tmp_path / out, **options)
        return _files(tmp_path / out)

    assert files("a") == files("b", tile_order=backwards)
    old = np.asarray(_layers(tmp_path / "whole")["radiance"], np.float64)
    new = np.asarray(_layers(tmp_path / "a")["radiance"], np.float64)
    assert np.max(np.abs(new - old) / old) < 1e-3


def test_glints_of_a_blurred_run_are_counted_as_for_the_whole_image(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(
        _mirrored_scene(),
        _sensor(64, 70),
        surroundings={"reflectance": {"type": "constant", "value": 0.2}},
        samples_per_pixel=4,
        outputs=["radiance", "dn"],
    )
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    run_file(path, tmp_path / "blocks")
    a, b = _same_products(tmp_path / "whole", tmp_path / "blocks")
    assert b["glint"] == a["glint"]
    assert a["glint"]["pixels"] > 0


def test_glass_blur_and_a_first_pass_together(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(
        _mirrored_scene(),
        _sensor(96, 100),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=16,
        outputs=["radiance", "dn"],
        noise_estimate=False,
    )
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    run_file(path, tmp_path / "blocks")
    whole = np.asarray(_layers(tmp_path / "whole")["radiance"], np.float64)
    blocks = np.asarray(_layers(tmp_path / "blocks")["radiance"], np.float64)
    error = np.abs(blocks - whole)
    assert (error / whole).max() < 1e-3
    a, b = (json.loads((tmp_path / d / "summary.json").read_text()) for d in ("whole", "blocks"))
    record = b["surroundings_first_pass"]
    assert (record["rows"], record["columns"], record["samples_per_pixel"]) == (96, 100, 4)
    bound = np.array(record["radiance_error_bound_w_m2_sr_nm"])
    # 1e-6 for the float32 layers
    assert (error.max(axis=(0, 1)) <= bound + 1e-6 * whole.max(axis=(0, 1))).all()
    assert b["glint"]["pixels"] == a["glint"]["pixels"] > 0
    assert b["blur_mtf"] == a["blur_mtf"]
