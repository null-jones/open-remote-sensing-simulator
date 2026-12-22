"""Seating on the two real elevation files (WP-2.9b-5), read in place.

They are not in the repository: set ``ORSS_DEM_DIR`` or put them in ``data/dem``.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from orss.scene.placement import seat_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.terrain import load_terrain

DEM = Path(os.environ.get("ORSS_DEM_DIR", Path(__file__).parents[2] / "data" / "dem"))
FILES = {
    "usgs": (
        "usgs_3dep_n40w106/USGS_1_n40w106.tif",
        "cdc09ccee50f0f4f2c7d69e044f4dc91c667d6563a53bb39462cc3c276e2755f",
        "NAVD88",
        (39.95, -105.29),
    ),
    "copernicus": (
        "copernicus_glo30_n57_w007/Copernicus_DSM_COG_10_N57_00_W007_00_DEM.tif",
        "4466605da43668147d88624d0362c10fc08e0951f6c9ce1752fdd911ec8f0257",
        "EGM2008",
        (57.22, -6.20),
    ),
}

pytestmark = pytest.mark.external


@pytest.mark.parametrize("name", FILES)
def test_no_wall_leaves_a_gap_on_real_slopes(name: str) -> None:
    path, sha, datum, (latitude, longitude) = FILES[name]
    found = sorted(DEM.rglob(Path(path).name))
    if not found:
        pytest.skip("the elevation file is not here")
    rng = np.random.default_rng(29)
    objects = {}
    for number in range(100):
        x, y = rng.uniform(-900, 900, 2)
        angle = np.sort(rng.uniform(0, 2 * math.pi, 6))
        radius = rng.uniform(3, 40)
        objects[f"b{number:03d}"] = {
            "geometry": {
                "type": "extruded_polygon",
                "outline_m": [[x + radius * math.cos(a), y + radius * math.sin(a)] for a in angle],
                "top_m": 6.0,
            },
            "material": "m",
            "semantic_class": "building",
            "instance_id": number + 1,
        }
    scene = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "origin": {"latitude_deg": latitude, "longitude_deg": longitude},
            "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
            "ground": {
                "type": "terrain",
                "material": "m",
                "elevation": {
                    "path": str(found[0].relative_to(DEM)),
                    "sha256": sha,
                    "vertical_datum": datum,
                    "unit": "m",
                },
            },
            "materials": {"m": {"reflectance": 0.2}},
            "objects": objects,
        }
    )
    surface = load_terrain(scene, DEM)
    seats = seat_scene(scene, surface)
    for key, obj in scene.objects.items():
        outline = np.asarray(obj.geometry.outline_m)  # type: ignore[union-attr]
        for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True):
            along = a + np.linspace(0, 1, 200)[:, None] * (b - a)
            ground = surface.height(along[:, 0], along[:, 1])
            assert seats[key].pivot[2] <= ground.min() + 1e-9, key
    # the slopes are real: the ground varies by metres under many of them
    assert sum(s.ground_high_m - s.ground_low_m > 3.0 for s in seats.values()) > 20
