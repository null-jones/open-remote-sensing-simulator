"""WP-1.17 with WP-8.3a: a scene with water gives the same product piece by piece."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.services.run import estimate as estimate_module
from orss.services.run.api import run_file
from orss.services.run.estimate import estimate_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, band_list, plate_scene, sensor_document
from .test_streamed import _DETECTOR, _digital_numbers_tell, _layers, _same_products
from .test_streamed_blur import BLUR
from .test_water_run import BANDS, square

OUTPUTS = [
    "radiance",
    "dn",
    "surface_reflectance",
    "class_mask",
    "water_depth",
    "water_depth_below",
]


@pytest.mark.parametrize("blur", [None, BLUR])
def test_a_scene_with_water_is_the_same_piece_by_piece(
    blur: dict[str, Any] | None,
    write_run: RunWriter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = plate_scene(0.3)
    # 150 m of frame: the water ends inside it on every side and spans several tiles
    scene["water"] = {
        "outline": {"areas": square(-50.0, -40.0, 50.0, 40.0)},
        "bottom": {
            "depth": 6.0,
            "zones": [{"depth_m": 1.0, "areas": square(-50.0, -40.0, 0.0, 40.0)}],
        },
    }
    sensor = sensor_document(pixels=300, gsd_m=0.5, detector=_DETECTOR)
    sensor["bands"] = band_list(BANDS)
    if blur is not None:
        sensor["optics"]["blur"] = blur
    path = write_run(
        scene,
        sensor,
        samples_per_pixel=2,
        noise_estimate=False,
        surroundings={"reflectance": {"type": "constant", "value": 0.2}},
        outputs=OUTPUTS,
    )
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    assert estimate_run(load_run_bundle(path)).streamed
    run_file(path, tmp_path / "blocks")

    _digital_numbers_tell(tmp_path / "whole")
    _same_products(tmp_path / "whole", tmp_path / "blocks")
    depth = _layers(tmp_path / "blocks")["water_depth"]
    assert 0.3 < np.isfinite(depth).mean() < 0.4  # 100 m x 80 m of 150 m x 150 m
    seen = depth[np.isfinite(depth)]
    assert {1.0, 6.0} <= set(np.unique(seen).round(3))
    assert seen.max() <= 6.0 + 1e-5  # between the two, and above 1 m, the walls
